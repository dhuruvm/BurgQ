"""4-bit NF4, 8-bit INT8, `bitsandbytes`, and `torchao` FP8 quantization (`BUG-10` fixed).

Key v3 improvements:
- Actually delegates to `bitsandbytes.nn.Linear4bit` when CUDA + `bitsandbytes` are available
  and `use_bnb=True`.
- Supports `torchao` FP8 linear quantization (`quantize_fp8_linear`) when installed.
- Pure-PyTorch fallback `Linear4Bit` uses a **256-entry `uint8 -> (2,)` LUT** directly in
  `compute_dtype` — eliminating the `int64` (`8 B/weight`) `16x` transient VRAM spike!
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

_NF4_CODEBOOK = torch.tensor(
    [
        -1.0,
        -0.6961928009986877,
        -0.5250730514526367,
        -0.39491748809814453,
        -0.28444138169288635,
        -0.18477343022823334,
        -0.09105003625154495,
        0.0,
        0.07958029955625534,
        0.16093020141124725,
        0.24611230194568634,
        0.33791524171829224,
        0.44070982933044434,
        0.5626170039176941,
        0.7229568362236023,
        1.0,
    ],
    dtype=torch.float32,
)


def _build_nf4_lut256(dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Precompute 256-entry `(hi_nibble, lo_nibble)` decoding table (eliminates `int64` unpacking)."""
    byte_vals = torch.arange(256, dtype=torch.long)
    hi = (byte_vals >> 4) & 0x0F
    lo = byte_vals & 0x0F
    return torch.stack((_NF4_CODEBOOK[hi], _NF4_CODEBOOK[lo]), dim=-1).to(dtype=dtype).contiguous()


class Linear4Bit(nn.Module):
    """Block-wise NF4 quantized frozen linear layer using a zero-`int64` 256-entry LUT."""

    def __init__(
        self,
        base_linear: nn.Linear,
        *,
        block_size: int = 64,
        compute_dtype: torch.dtype = torch.float16,
    ) -> None:
        super().__init__()
        self.in_features = int(base_linear.in_features)
        self.out_features = int(base_linear.out_features)
        self.block_size = int(block_size)
        self.compute_dtype = compute_dtype
        dev = base_linear.weight.device

        with torch.no_grad():
            w = base_linear.weight.detach().float().reshape(-1)
            self._orig_numel = int(w.numel())
            pad_block = (self.block_size - (w.numel() % self.block_size)) % self.block_size
            if pad_block:
                w = F.pad(w, (0, pad_block))
            blocks = w.reshape(-1, self.block_size)
            scales = blocks.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
            normed = (blocks / scales).clamp(-1.0, 1.0)
            cb = _NF4_CODEBOOK.to(device=dev)
            idx = torch.argmin((normed.unsqueeze(-1) - cb).abs(), dim=-1).to(torch.uint8).reshape(-1)
            if idx.numel() % 2 == 1:
                idx = F.pad(idx, (0, 1))
            packed = (idx[0::2] << 4) | idx[1::2]

        self.register_buffer("weight_packed", packed.contiguous().to(device=dev))
        self.register_buffer("scales", scales.squeeze(1).to(dtype=torch.float32, device=dev).contiguous())
        self.register_buffer("lut256", _build_nf4_lut256(dtype=compute_dtype).to(device=dev))
        if base_linear.bias is not None:
            self.register_buffer("bias", base_linear.bias.detach().clone().to(device=dev))
        else:
            self.bias: torch.Tensor | None = None

    def dequantize(self, dtype: torch.dtype | None = None) -> torch.Tensor:
        out_dt = dtype or self.compute_dtype
        # Decode 2 weights per byte directly into compact target dtype (no int64 intermediate!)
        n_padded = self.scales.shape[0] * self.block_size
        lut = self.lut256 if self.lut256.dtype == out_dt else self.lut256.to(dtype=out_dt)
        vals = lut.index_select(0, self.weight_packed.int()).reshape(-1)[:n_padded]
        sc = self.scales.to(dtype=out_dt).unsqueeze(1)
        vals = (vals.reshape(-1, self.block_size) * sc).reshape(-1)
        return vals[: self._orig_numel].reshape(self.out_features, self.in_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.dequantize(dtype=x.dtype)
        b = self.bias.to(dtype=x.dtype, device=x.device) if self.bias is not None else None
        return F.linear(x, w, b)

    def storage_bytes(self) -> int:
        return int(self.weight_packed.nbytes + self.scales.nbytes + (self.bias.nbytes if self.bias is not None else 0))


class Linear8Bit(nn.Module):
    """Row-wise symmetric INT8 quantized frozen linear layer (`~4x` smaller than `fp32`)."""

    def __init__(self, base_linear: nn.Linear) -> None:
        super().__init__()
        self.in_features = int(base_linear.in_features)
        self.out_features = int(base_linear.out_features)
        dev = base_linear.weight.device
        with torch.no_grad():
            w = base_linear.weight.detach().float()
            amax = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
            scales = amax / 127.0
            q = torch.clamp(torch.round(w / scales), -127, 127).to(torch.int8)
        self.register_buffer("weight_int8", q.contiguous().to(device=dev))
        self.register_buffer("scales", scales.squeeze(1).to(dtype=torch.float32, device=dev).contiguous())
        if base_linear.bias is not None:
            self.register_buffer("bias", base_linear.bias.detach().clone().to(device=dev))
        else:
            self.bias: torch.Tensor | None = None

    def dequantize(self, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        return (self.weight_int8.to(dtype=dtype) * self.scales.to(dtype=dtype).unsqueeze(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.dequantize(dtype=x.dtype)
        b = self.bias.to(dtype=x.dtype, device=x.device) if self.bias is not None else None
        return F.linear(x, w, b)

    def storage_bytes(self) -> int:
        return int(self.weight_int8.nbytes + self.scales.nbytes + (self.bias.nbytes if self.bias is not None else 0))


def _try_make_bnb_4bit(child: nn.Linear, compute_dtype: torch.dtype) -> nn.Module | None:
    if not child.weight.is_cuda:
        return None
    try:
        import bitsandbytes as bnb  # type: ignore[import-not-found]
    except ImportError:
        return None
    q_lin = bnb.nn.Linear4bit(
        child.in_features,
        child.out_features,
        bias=(child.bias is not None),
        compute_dtype=compute_dtype,
        compress_statistics=True,
        quant_type="nf4",
    )
    q_lin.weight = bnb.nn.Params4bit(
        child.weight.detach().to("cpu"),
        requires_grad=False,
        compress_statistics=True,
        quant_type="nf4",
    )
    if child.bias is not None and q_lin.bias is not None:
        q_lin.bias.data.copy_(child.bias.detach())
    return q_lin.to(child.weight.device)


def quantize_fp8_linear(model: nn.Module) -> dict[str, Any]:
    """Apply `torchao` FP8 dynamic quantization when installed on Ada/Hopper/Blackwell GPUs."""
    try:
        from torchao.quantization import float8_weight_only, quantize_  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "FP8 quantization requires 'torchao>=0.6'. Install with: pip install 'burgq[quant]'"
        ) from exc
    quantize_(model, float8_weight_only())
    return {"mode": "torchao_fp8_weight_only"}


def quantize_linear_layers(
    model: nn.Module,
    *,
    bits: int = 4,
    block_size: int = 64,
    exclude_names: tuple[str, ...] = ("lm_head",),
    use_bnb: bool = True,
    compute_dtype: torch.dtype = torch.float16,
) -> dict[str, Any]:
    """Quantize eligible `nn.Linear` layers in-place to 4-bit NF4 (`bnb` or LUT) or 8-bit INT8."""
    if bits not in (4, 8):
        raise ValueError(f"Unsupported quantization bits={bits}. Expected 4 or 8.")

    orig_bytes = 0
    quant_bytes = 0
    replaced = 0
    used_bnb = 0

    def _walk(parent: nn.Module, prefix: str = "") -> None:
        nonlocal orig_bytes, quant_bytes, replaced, used_bnb
        for child_name, child in list(parent.named_children()):
            full_name = f"{prefix}.{child_name}" if prefix else child_name
            if isinstance(child, nn.Linear) and child_name not in exclude_names and full_name not in exclude_names:
                orig_b = int(child.weight.numel() * child.weight.element_size()) + (
                    int(child.bias.numel() * child.bias.element_size()) if child.bias is not None else 0
                )
                q_mod: nn.Module | None = None
                if bits == 4 and use_bnb:
                    q_mod = _try_make_bnb_4bit(child, compute_dtype)
                    if q_mod is not None:
                        used_bnb += 1
                if q_mod is None:
                    q_mod = (
                        Linear4Bit(child, block_size=block_size, compute_dtype=compute_dtype)
                        if bits == 4
                        else Linear8Bit(child)
                    )
                quant_b = (
                    q_mod.storage_bytes()  # type: ignore[attr-defined]
                    if hasattr(q_mod, "storage_bytes")
                    else int(orig_b // (8 if bits == 4 else 4))
                )
                setattr(parent, child_name, q_mod)
                orig_bytes += orig_b
                quant_bytes += quant_b
                replaced += 1
            else:
                _walk(child, full_name)

    _walk(model)
    ratio = (orig_bytes / quant_bytes) if quant_bytes > 0 else 1.0
    return {
        "bits": bits,
        "layers_quantized": replaced,
        "bnb_layers": used_bnb,
        "orig_bytes": orig_bytes,
        "quant_bytes": quant_bytes,
        "compression_ratio": ratio,
    }


__all__ = ["Linear4Bit", "Linear8Bit", "quantize_fp8_linear", "quantize_linear_layers"]
