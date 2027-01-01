"""Production **Gated DeltaNet-2 (`GDN-2`)** linear-attention block for `BurgQCausalLM v3`.

Implements the frontier 2026–2027 `3:1` hybrid sequence paradigm (matching Qwen3.5 / Nemotron-3):
- Causal depthwise short convolution (`Conv1d(k=4)` + SiLU)
- L2-normalized multi-head queries & keys (`q, k`)
- Channel-wise decoupled erase/forget gate `alpha_t in (0, 1)^{H}` and write gate `beta_t in (0, 1)^{H}`
- **Exact Chunkwise WY Parallel Scan** during training/prefill (`solve_triangular`, zero Python token loops)
- **Constant `O(H * d_k * d_v)` recurrent state cache** during autoregressive decoding!
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from burgq.llm.kernels import RMSNorm


class GatedDeltaNet2Block(nn.Module):
    """Linear-time `O(T)` Gated DeltaNet-2 token mixer with exact WY chunkwise parallel scan."""

    def __init__(
        self,
        hidden_size: int,
        num_heads: int = 4,
        *,
        conv_kernel: int = 4,
        chunk_size: int = 32,
    ) -> None:
        super().__init__()
        if hidden_size % num_heads != 0:
            raise ValueError(f"hidden_size ({hidden_size}) must be divisible by num_heads ({num_heads})")
        self.hidden_size = int(hidden_size)
        self.num_heads = int(num_heads)
        self.head_dim = self.hidden_size // self.num_heads
        self.conv_kernel = int(conv_kernel)
        self.chunk_size = max(4, int(chunk_size))

        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.g_proj = nn.Linear(hidden_size, hidden_size, bias=False)  # output SiLU gate
        self.a_proj = nn.Linear(hidden_size, num_heads, bias=True)     # per-head forget logit
        self.b_proj = nn.Linear(hidden_size, num_heads, bias=True)     # per-head write logit
        self.short_conv = nn.Conv1d(
            hidden_size * 3,
            hidden_size * 3,
            kernel_size=self.conv_kernel,
            groups=hidden_size * 3,
            bias=True,
        )
        self.out_norm = RMSNorm(self.head_dim)
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)

        with torch.no_grad():
            # High-retention initial forget bias (~0.95) for long-context recall
            self.a_proj.bias.fill_(3.0)
            self.b_proj.bias.fill_(-1.0)

    def _chunk_wy_scan(
        self,
        q: torch.Tensor,      # (B, H, C, D)
        k: torch.Tensor,      # (B, H, C, D)
        v: torch.Tensor,      # (B, H, C, D)
        alpha: torch.Tensor,  # (B, H, C) scalar per-head decay in (0, 1)
        beta: torch.Tensor,   # (B, H, C) scalar per-head write gate in (0, 1)
        state: torch.Tensor,  # (B, H, D, D)
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact chunkwise WY parallel update matching sequential Delta-Rule identically."""
        bsz, n_h, c_len, d_h = q.shape
        orig_dtype = q.dtype
        # Solve triangular system in fp32 for rock-solid numerical stability under fp16/bf16 AMP
        qf, kf, vf = q.float(), k.float(), v.float()
        af = alpha.float().clamp(1e-4, 1.0 - 1e-5)
        bf = beta.float()
        sf = state.float()

        log_a = torch.log(af)  # (B, H, C)
        cum_log_a = torch.cumsum(log_a, dim=-1)  # (B, H, C)
        diff = cum_log_a.unsqueeze(-1) - cum_log_a.unsqueeze(-2)  # (B, H, C, C)
        idx = torch.arange(c_len, device=q.device)
        lower_eq = idx.unsqueeze(1) >= idx.unsqueeze(0)
        strict_lower = idx.unsqueeze(1) > idx.unsqueeze(0)

        decay_le = torch.where(lower_eq, diff.clamp(max=0.0).exp(), torch.zeros_like(diff))
        decay_lt = torch.where(strict_lower, diff.clamp(max=0.0).exp(), torch.zeros_like(diff))
        d_init = cum_log_a.exp().unsqueeze(-1)  # (B, H, C, 1)

        k_init = torch.matmul(kf, sf.transpose(-1, -2))  # (B, H, C, D)
        rhs = bf.unsqueeze(-1) * (vf - d_init * k_init)
        kk = torch.matmul(kf, kf.transpose(-1, -2))  # (B, H, C, C)
        m_mat = bf.unsqueeze(-1) * decay_lt * kk
        eye = torch.eye(c_len, device=q.device, dtype=torch.float32)
        u_seq = torch.linalg.solve_triangular(eye + m_mat, rhs, upper=False, unitriangular=True)

        tail_decay = (cum_log_a[..., -1:] - cum_log_a).clamp(max=0.0).exp().unsqueeze(-1)
        s_end = cum_log_a[..., -1].exp().unsqueeze(-1).unsqueeze(-1) * sf + torch.matmul(
            (u_seq * tail_decay).transpose(-1, -2), kf
        )
        qk = torch.matmul(qf, kf.transpose(-1, -2))
        y_init = d_init * torch.matmul(qf, sf.transpose(-1, -2))
        y = y_init + torch.matmul(decay_le * qk, u_seq)
        return y.to(dtype=orig_dtype), s_end.to(dtype=orig_dtype)

    def forward(
        self,
        x: torch.Tensor,
        *,
        state_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        bsz, seq_len, _ = x.shape
        qkv = torch.cat([self.q_proj(x), self.k_proj(x), self.v_proj(x)], dim=-1)  # (B, T, 3D)
        if state_cache is not None:
            conv_buf, delta_s = state_cache
        else:
            conv_buf = torch.zeros(bsz, self.conv_kernel - 1, self.hidden_size * 3, device=x.device, dtype=x.dtype)
            delta_s = torch.zeros(bsz, self.num_heads, self.head_dim, self.head_dim, device=x.device, dtype=x.dtype)

        padded = torch.cat([conv_buf, qkv], dim=1)
        new_conv_buf = padded[:, -(self.conv_kernel - 1) :, :].contiguous()
        conv_out = F.silu(self.short_conv(padded.transpose(1, 2)).transpose(1, 2))
        q_raw, k_raw, v_raw = conv_out.chunk(3, dim=-1)

        q = F.normalize(q_raw.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2), dim=-1, eps=1e-6)
        k = F.normalize(k_raw.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2), dim=-1, eps=1e-6)
        v = v_raw.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        alpha = torch.sigmoid(self.a_proj(x)).transpose(1, 2)  # (B, H, T)
        beta = torch.sigmoid(self.b_proj(x)).transpose(1, 2)   # (B, H, T)

        if seq_len == 1:
            # Fast O(1) decode step
            af = alpha[:, :, 0:1].unsqueeze(-1).float()
            bf = beta[:, :, 0:1].unsqueeze(-1).float()
            kt = k[:, :, 0, :].float()
            vt = v[:, :, 0, :].float()
            qt = q[:, :, 0, :].float()
            sf = delta_s.float()
            pred = torch.matmul(sf, kt.unsqueeze(-1)).squeeze(-1)
            err = vt - (af.squeeze(-1) * pred)
            sf = af * sf + torch.matmul((bf.squeeze(-1) * err).unsqueeze(-1), kt.unsqueeze(-2))
            yt = torch.matmul(sf, qt.unsqueeze(-1)).squeeze(-1).unsqueeze(2).to(dtype=x.dtype)
            new_s = sf.to(dtype=x.dtype)
        else:
            ys = []
            new_s = delta_s
            for start in range(0, seq_len, self.chunk_size):
                end = min(seq_len, start + self.chunk_size)
                yc, new_s = self._chunk_wy_scan(
                    q[:, :, start:end, :],
                    k[:, :, start:end, :],
                    v[:, :, start:end, :],
                    alpha[:, :, start:end],
                    beta[:, :, start:end],
                    new_s,
                )
                ys.append(yc)
            yt = torch.cat(ys, dim=2)

        y_norm = self.out_norm(yt).transpose(1, 2).contiguous().view(bsz, seq_len, self.hidden_size)
        gated = y_norm * F.silu(self.g_proj(x))
        return self.o_proj(gated), (new_conv_buf, new_s)


__all__ = ["GatedDeltaNet2Block"]
