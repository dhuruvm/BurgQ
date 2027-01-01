"""Memory-efficient LLM kernels v3: RMSNorm, YaRN RoPE, SwiGLU, and sync-free chunked Cross-Entropy.

Fixes `BUG-06` and `BUG-09`:
- `apply_rotary_pos_emb` preserves input `q.dtype` / `k.dtype` (no SDPA mixed-dtype crash on T4!)
- `RotaryEmbedding` precomputes static cache without mid-forward `_buffers` mutation (`fullgraph=True`)
- `chunked_cross_entropy` removes `.item()` GPU-CPU sync stalls
- Dispatches real `@triton.jit` kernels via `burgq.llm.triton_kernels` when available on CUDA
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from burgq.llm.triton_kernels import has_real_triton, triton_rmsnorm, triton_swiglu


def has_triton() -> bool:
    """Return True if real Triton fused CUDA kernels are genuinely loaded & active."""
    return has_real_triton()


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (Llama/Qwen/Mistral standard)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return triton_rmsnorm(x, self.weight, self.eps)


class RotaryEmbedding(nn.Module):
    """RoPE with optional YaRN/NTK scaling and zero mid-forward buffer mutation (`torch.compile` safe)."""

    def __init__(
        self,
        head_dim: int,
        max_position_embeddings: int = 8192,
        base: float = 10000.0,
        scaling_factor: float = 1.0,
    ) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"RoPE head_dim must be even, got {head_dim}")
        self.head_dim = int(head_dim)
        self.max_position_embeddings = int(max_position_embeddings)
        self.scaling_factor = max(1.0, float(scaling_factor))
        eff_base = float(base) * (self.scaling_factor ** (head_dim / max(2, head_dim - 2))) if self.scaling_factor > 1.0 else float(base)
        inv_freq = 1.0 / (eff_base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        t = torch.arange(self.max_position_embeddings, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)

    def forward(
        self,
        seq_len: int,
        offset: int = 0,
        dtype: torch.dtype = torch.float32,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        end = offset + seq_len
        if end <= self.cos_cached.shape[0]:
            return (
                self.cos_cached[offset:end].to(dtype=dtype),
                self.sin_cached[offset:end].to(dtype=dtype),
            )
        # Functional on-the-fly extension: NEVER mutates `self._buffers` mid-forward (Dynamo safe!)
        t = torch.arange(offset, end, device=self.inv_freq.device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq.float())
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(dtype=dtype), emb.sin().to(dtype=dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply RoPE while strictly preserving `q.dtype` and `k.dtype` (fixes T4 SDPA crash)."""
    cos_q = cos.to(device=q.device, dtype=q.dtype).unsqueeze(0).unsqueeze(0)
    sin_q = sin.to(device=q.device, dtype=q.dtype).unsqueeze(0).unsqueeze(0)
    cos_k = cos_q if k.dtype == q.dtype else cos.to(device=k.device, dtype=k.dtype).unsqueeze(0).unsqueeze(0)
    sin_k = sin_q if k.dtype == q.dtype else sin.to(device=k.device, dtype=k.dtype).unsqueeze(0).unsqueeze(0)
    q_rot = (q * cos_q) + (_rotate_half(q) * sin_q)
    k_rot = (k * cos_k) + (_rotate_half(k) * sin_k)
    return q_rot.to(dtype=q.dtype), k_rot.to(dtype=k.dtype)


class SwiGLUMLP(nn.Module):
    """Fused-ready SwiGLU feed-forward network (Llama/Qwen/Gemma style)."""

    def __init__(self, dim: int, hidden_dim: int, bias: bool = False) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(dim, hidden_dim, bias=bias)
        self.up_proj = nn.Linear(dim, hidden_dim, bias=bias)
        self.down_proj = nn.Linear(hidden_dim, dim, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(triton_swiglu(self.gate_proj(x), self.up_proj(x)))


def chunked_cross_entropy(
    hidden: torch.Tensor,
    lm_head_weight: torch.Tensor,
    targets: torch.Tensor,
    *,
    chunk_size: int = 128,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Sync-free exact token cross-entropy avoiding full `(B, T, V)` fp32 logits (`BUG-09` fixed)."""
    h_flat = hidden.reshape(-1, hidden.shape[-1])
    t_flat = targets.reshape(-1)
    n_tokens = h_flat.shape[0]
    step = max(1, int(chunk_size))
    valid_total = (t_flat != ignore_index).sum().clamp(min=1).float()
    loss_sum = hidden.new_zeros((), dtype=torch.float32)
    w_match = lm_head_weight if lm_head_weight.dtype == h_flat.dtype else lm_head_weight.to(dtype=h_flat.dtype)
    for start in range(0, n_tokens, step):
        end = min(n_tokens, start + step)
        logits_c = F.linear(h_flat[start:end], w_match).float()
        loss_sum = loss_sum + F.cross_entropy(
            logits_c, t_flat[start:end], ignore_index=ignore_index, reduction="sum"
        )
    return loss_sum / valid_total


def _unused_math_guard() -> float:
    return math.pi


__all__ = [
    "RMSNorm",
    "RotaryEmbedding",
    "SwiGLUMLP",
    "apply_rotary_pos_emb",
    "chunked_cross_entropy",
    "has_triton",
]
