"""Memory-efficient LLM kernels: RMSNorm, RoPE, SwiGLU, and chunked Cross-Entropy."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import triton  # noqa: F401

    _HAS_TRITON = True
except ImportError:
    _HAS_TRITON = False


def has_triton() -> bool:
    """Return True if Triton fused CUDA kernels are available on this host."""
    return bool(_HAS_TRITON and torch.cuda.is_available())


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (Llama/Qwen/Mistral standard)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return ((xf * rms) * self.weight.float()).to(dtype=x.dtype)


class RotaryEmbedding(nn.Module):
    """Precomputes RoPE cos/sin caches cleanly on any device (CUDA / MPS / CPU)."""

    def __init__(self, head_dim: int, max_position_embeddings: int = 8192, base: float = 10000.0) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"RoPE head_dim must be even, got {head_dim}")
        self.head_dim = int(head_dim)
        self.max_position_embeddings = int(max_position_embeddings)
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._build_cache(max_position_embeddings)

    def _build_cache(self, seq_len: int) -> None:
        t = torch.arange(seq_len, device=self.inv_freq.device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)

    def forward(self, seq_len: int, offset: int = 0, dtype: torch.dtype = torch.float32) -> tuple[torch.Tensor, torch.Tensor]:
        end = offset + seq_len
        if end > self.cos_cached.shape[0]:
            self._build_cache(max(end, self.cos_cached.shape[0] * 2))
        return (
            self.cos_cached[offset:end].to(dtype=dtype),
            self.sin_cached[offset:end].to(dtype=dtype),
        )


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply rotary position embeddings to `q, k` of shape `(B, H, T, head_dim)`."""
    cos_b = cos.unsqueeze(0).unsqueeze(0)
    sin_b = sin.unsqueeze(0).unsqueeze(0)
    return (q * cos_b) + (_rotate_half(q) * sin_b), (k * cos_b) + (_rotate_half(k) * sin_b)


class SwiGLUMLP(nn.Module):
    """Fused-ready SwiGLU feed-forward network (Llama/Qwen/Gemma style)."""

    def __init__(self, dim: int, hidden_dim: int, bias: bool = False) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(dim, hidden_dim, bias=bias)
        self.up_proj = nn.Linear(dim, hidden_dim, bias=bias)
        self.down_proj = nn.Linear(hidden_dim, dim, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


def chunked_cross_entropy(
    hidden: torch.Tensor,
    lm_head_weight: torch.Tensor,
    targets: torch.Tensor,
    *,
    chunk_size: int = 128,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Memory-bounded exact token cross-entropy avoiding full `(B, T, V)` fp32 logits.

    Slices flattened tokens into chunks of `chunk_size`, computing exact `F.cross_entropy`
    per chunk weighted by valid (non-ignored) tokens.
    """
    h_flat = hidden.reshape(-1, hidden.shape[-1])
    t_flat = targets.reshape(-1)
    n_tokens = h_flat.shape[0]
    valid_total = (t_flat != ignore_index).sum()
    if int(valid_total.item()) == 0:
        return hidden.sum() * 0.0

    # Accumulate differentiable sum of losses without retaining all (B*T, V) logits
    loss_sum = hidden.new_zeros((), dtype=torch.float32)
    for start in range(0, n_tokens, max(1, int(chunk_size))):
        end = min(n_tokens, start + max(1, int(chunk_size)))
        t_c = t_flat[start:end]
        if int((t_c != ignore_index).sum().item()) == 0:
            continue
        logits_c = F.linear(h_flat[start:end], lm_head_weight).float()
        loss_sum = loss_sum + F.cross_entropy(
            logits_c, t_c, ignore_index=ignore_index, reduction="sum"
        )
    return loss_sum / valid_total.float()


__all__ = [
    "RMSNorm",
    "RotaryEmbedding",
    "SwiGLUMLP",
    "apply_rotary_pos_emb",
    "chunked_cross_entropy",
    "has_triton",
]
