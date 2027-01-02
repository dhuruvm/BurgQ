"""Real `@triton.jit` fused CUDA kernels for BURG Q v3 (`RMSNorm`, `SwiGLU`).

Fixes `BUG-09`: no dead `import triton`! Automatically dispatches Triton kernels when CUDA +
`triton` are genuinely installed and falls back transparently to pure-PyTorch ops on Windows/CPU/MPS.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


def has_real_triton() -> bool:
    """Return True only when Triton JIT kernels are genuinely loaded AND CUDA is available."""
    return bool(_HAS_TRITON and torch.cuda.is_available())


if _HAS_TRITON:

    @triton.jit
    def _rmsnorm_fwd_kernel(
        X_ptr,
        W_ptr,
        Y_ptr,
        stride_x,
        N,
        eps,
        BLOCK_SIZE: tl.constexpr,
    ):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK_SIZE)
        mask = cols < N
        x = tl.load(X_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        var = tl.sum(x * x, axis=0) / N
        rstd = tl.rsqrt(var + eps)
        y = x * rstd * w
        tl.store(Y_ptr + row * stride_x + cols, y, mask=mask)

    @triton.jit
    def _swiglu_fwd_kernel(
        G_ptr,
        U_ptr,
        Y_ptr,
        n_elements,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        g = tl.load(G_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(U_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        silu_g = g * tl.sigmoid(g)
        tl.store(Y_ptr + offs, silu_g * u, mask=mask)


def triton_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Fused RMSNorm using Triton on CUDA (inference/no-grad) or exact PyTorch autograd fallback."""
    needs_grad = torch.is_grad_enabled() and (x.requires_grad or weight.requires_grad)
    if (
        has_real_triton()
        and x.is_cuda
        and weight.device == x.device
        and x.numel() > 0
        and x.ndim >= 1
        and weight.ndim == 1
        and weight.shape[0] == x.shape[-1]
        and not needs_grad
    ):
        orig_shape = x.shape
        n_cols = orig_shape[-1]
        block = triton.next_power_of_2(n_cols)
        if block <= 8192:
            x2d = x.contiguous().reshape(-1, n_cols)
            y2d = torch.empty_like(x2d)
            _rmsnorm_fwd_kernel[(x2d.shape[0],)](
                x2d, weight.contiguous(), y2d, x2d.stride(0), n_cols, eps, BLOCK_SIZE=block
            )
            return y2d.reshape(orig_shape)
    xf = x.float()
    rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return ((xf * rms) * weight.float()).to(dtype=x.dtype)


def triton_swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Fused SwiGLU `silu(gate) * up` using Triton on CUDA or exact PyTorch fallback."""
    needs_grad = torch.is_grad_enabled() and (gate.requires_grad or up.requires_grad)
    if (
        has_real_triton()
        and gate.is_cuda
        and up.device == gate.device
        and gate.shape == up.shape
        and gate.numel() > 0
        and not needs_grad
    ):
        g = gate.contiguous()
        u = up.contiguous()
        y = torch.empty_like(g)
        n = g.numel()
        grid = (triton.cdiv(n, 1024),)
        _swiglu_fwd_kernel[grid](g, u, y, n, BLOCK_SIZE=1024)
        return y
    return F.silu(gate) * up


__all__ = ["has_real_triton", "triton_rmsnorm", "triton_swiglu"]
