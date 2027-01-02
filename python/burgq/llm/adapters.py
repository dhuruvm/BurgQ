"""Device-aware, activation-space LoRA, DoRA, RSLoRA & QuantumLoRA adapters (`BUG-07`, `BUG-11` fixed).

Key v3 improvements:
- Adapter parameters ALWAYS inherit `base_layer`'s `device` (fixes `cuda:0 vs cpu` crash!)
- `use_dora=True` computes outputs in **activation space** with detached chunked row-norms
  (`~5x` less VRAM than dense `lora_b @ lora_a` autograd materialization)
- `use_rslora=True` uses rank-stabilized scaling `alpha / sqrt(r)`
- `disable_adapters(model)` context manager enables **zero-VRAM reference passes** in `DPO`/`GRPO`/`GSPO`
"""

from __future__ import annotations

import contextlib
import math
import re
from collections.abc import Iterator, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from burgq.backends import QuantumBackend
from burgq.layers.quantum import QuantumLayer
from burgq.llm.quantization import Linear4Bit, Linear8Bit


def _infer_layer_device(mod: nn.Module) -> torch.device:
    for p in mod.parameters(recurse=False):
        return p.device
    for b in mod.buffers(recurse=False):
        return b.device
    for t in mod.parameters():
        return t.device
    for t in mod.buffers():
        return t.device
    return torch.device("cpu")


class LoRALinear(nn.Module):
    """Wraps a frozen linear layer (`nn.Linear`, `Linear4Bit`, `Linear8Bit`, `bnb`) with LoRA/DoRA/RSLoRA."""

    def __init__(
        self,
        base_layer: nn.Module,
        *,
        r: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.0,
        use_dora: bool = False,
        use_rslora: bool = False,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.base_layer = base_layer
        for p in self.base_layer.parameters():
            p.requires_grad_(False)
        dev = _infer_layer_device(base_layer)
        in_f = int(base_layer.in_features)  # type: ignore[arg-type]
        out_f = int(base_layer.out_features)  # type: ignore[arg-type]
        self.in_features = in_f
        self.out_features = out_f
        self.r = int(r)
        self.alpha = float(alpha)
        self.use_rslora = bool(use_rslora)
        self.scaling = self.alpha / (math.sqrt(max(1, self.r)) if self.use_rslora else max(1, self.r))
        self.use_dora = bool(use_dora)
        self.adapter_enabled = True
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        gen = torch.Generator().manual_seed(seed)
        # Trainable master weights ALWAYS kept in fp32 on the EXACT base_layer device (`BUG-06`, `BUG-07`!)
        self.lora_a = nn.Parameter(
            (torch.randn(self.r, in_f, generator=gen, dtype=torch.float32) * (1.0 / math.sqrt(in_f))).to(device=dev)
        )
        self.lora_b = nn.Parameter(torch.zeros(out_f, self.r, dtype=torch.float32, device=dev))

        if self.use_dora:
            with torch.no_grad():
                w0 = self._base_weight(torch.float32)
                self.dora_m = nn.Parameter(torch.linalg.vector_norm(w0, dim=1).clamp(min=1e-6).to(device=dev))
        else:
            self.register_parameter("dora_m", None)

    def _base_weight(self, dtype: torch.dtype) -> torch.Tensor:
        if isinstance(self.base_layer, (Linear4Bit, Linear8Bit)):
            return self.base_layer.dequantize(dtype=dtype)
        w = self.base_layer.weight  # type: ignore[union-attr]
        # Support bitsandbytes Linear4bit / Linear8bitLt packed weights cleanly
        if hasattr(w, "quant_state") and w.quant_state is not None:
            import bitsandbytes.functional as bnb_F  # type: ignore[import-not-found]

            return bnb_F.dequantize_4bit(w.data, w.quant_state).to(dtype=dtype)
        if hasattr(self.base_layer, "state") and hasattr(w, "SCB") and w.SCB is not None:
            return (w.data.to(dtype=torch.float32) * (w.SCB.to(dtype=torch.float32).unsqueeze(1) / 127.0)).to(dtype=dtype)
        return w.to(dtype=dtype)

    def _dora_row_norm_detached(self) -> torch.Tensor:
        """Compute `||W_0 + s * B @ A||_row` chunk-by-chunk with no autograd dense matrix (`BUG-11` fixed)."""
        with torch.no_grad():
            w0 = self._base_weight(torch.float32)
            out_f = w0.shape[0]
            norms = torch.empty(out_f, dtype=torch.float32, device=w0.device)
            a_f = self.lora_a.detach().float()
            b_f = self.lora_b.detach().float()
            chunk = 512
            for start in range(0, out_f, chunk):
                end = min(out_f, start + chunk)
                w_eff = w0[start:end] + (b_f[start:end] @ a_f) * self.scaling
                norms[start:end] = torch.linalg.vector_norm(w_eff, dim=1).clamp(min=1e-6)
            return norms

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base_layer(x)
        if not self.adapter_enabled:
            return base_out
        delta_out = F.linear(
            F.linear(self.dropout(x), self.lora_a.to(dtype=x.dtype, device=x.device)),
            self.lora_b.to(dtype=x.dtype, device=x.device),
        )
        if self.use_dora and self.dora_m is not None:
            bias = getattr(self.base_layer, "bias", None)
            if bias is not None:
                b_t = bias.to(dtype=x.dtype, device=x.device)
                lin_out = (base_out - b_t) + self.scaling * delta_out
            else:
                b_t = None
                lin_out = base_out + self.scaling * delta_out
            col_norm = self._dora_row_norm_detached().to(dtype=x.dtype, device=x.device)
            scale_vec = (self.dora_m.to(dtype=x.dtype, device=x.device) / col_norm)
            out = lin_out * scale_vec
            return out + b_t if b_t is not None else out
        return base_out + self.scaling * delta_out

    def merge_weights(self) -> nn.Linear:
        """Merge LoRA/DoRA adapter into a standalone dense `nn.Linear` for serving/export."""
        has_bias = getattr(self.base_layer, "bias", None) is not None
        with torch.no_grad():
            w_base = self._base_weight(torch.float32)
            dev = w_base.device
            merged = nn.Linear(self.in_features, self.out_features, bias=has_bias, device=dev, dtype=torch.float32)
            delta = (self.lora_b.to(device=dev, dtype=torch.float32) @ self.lora_a.to(device=dev, dtype=torch.float32)) * self.scaling
            w_eff = w_base + delta
            if self.use_dora and self.dora_m is not None:
                col_norm = torch.linalg.vector_norm(w_eff, dim=1, keepdim=True).clamp(min=1e-6)
                w_eff = (self.dora_m.to(device=dev, dtype=torch.float32).unsqueeze(1) / col_norm) * w_eff
            merged.weight.copy_(w_eff)
            if has_bias and merged.bias is not None:
                merged.bias.copy_(self.base_layer.bias.to(device=dev, dtype=torch.float32))  # type: ignore[union-attr]
        return merged


class QuantizedQuantumLoRALayer(nn.Module):
    """Device-aware QuantumLoRA supporting `nn.Linear`, `Linear4Bit`, `Linear8Bit`, and `bnb`."""

    def __init__(
        self,
        base_layer: nn.Module,
        *,
        qubits: int = 4,
        q_layers: int = 1,
        alpha: float = 4.0,
        circuit: str = "data_reuploading",
        backend: str | QuantumBackend = "torch_simulator",
        gradient: str = "auto",
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.base_layer = base_layer
        for p in self.base_layer.parameters():
            p.requires_grad_(False)
        dev = _infer_layer_device(base_layer)
        in_f = int(base_layer.in_features)  # type: ignore[arg-type]
        out_f = int(base_layer.out_features)  # type: ignore[arg-type]
        self.in_features = in_f
        self.out_features = out_f
        self.qubits = int(qubits)
        self.scaling = float(alpha) / max(1, self.qubits)
        self.adapter_enabled = True

        gen = torch.Generator().manual_seed(seed)
        self.lora_a = nn.Linear(in_f, self.qubits, bias=False).to(device=dev)
        with torch.no_grad():
            self.lora_a.weight.copy_(
                (torch.randn(self.qubits, in_f, generator=gen) * (1.0 / math.sqrt(in_f))).to(device=dev)
            )
        self.quantum = QuantumLayer(
            qubits=self.qubits,
            circuit=circuit,
            n_layers=q_layers,
            backend=backend,
            gradient=gradient,
            in_features=self.qubits,
            auto_project_inputs=False,
            init_strategy="identity_block",
            trainable_scaling=True,
            seed=seed,
        ).to(device=dev)
        self.lora_b = nn.Linear(self.quantum.out_features, out_f, bias=False).to(device=dev)
        with torch.no_grad():
            self.lora_b.weight.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base_layer(x)
        if not self.adapter_enabled:
            return base_out
        angles = torch.tanh(F.linear(x, self.lora_a.weight.to(dtype=x.dtype, device=x.device))) * math.pi
        q_out = self.quantum(angles)
        delta = F.linear(q_out.to(dtype=x.dtype), self.lora_b.weight.to(dtype=x.dtype, device=x.device))
        return base_out + self.scaling * delta


def has_adapters(model: nn.Module) -> bool:
    """Return True if `model` contains any toggleable BURG Q LoRA/DoRA/QuantumLoRA adapters."""
    return any(hasattr(m, "adapter_enabled") for m in model.modules())


@contextlib.contextmanager
def disable_adapters(model: nn.Module) -> Iterator[None]:
    """Zero-copy context manager disabling LoRA/DoRA/QuantumLoRA adapters for reference passes.

    Fixes `BUG-08`: enables exact `DPO`/`GRPO`/`GSPO`/`KTO` reference logprobs with `0 MB` extra VRAM!
    """
    mods = [m for m in model.modules() if hasattr(m, "adapter_enabled")]
    prev = [bool(getattr(m, "adapter_enabled")) for m in mods]
    try:
        for m in mods:
            setattr(m, "adapter_enabled", False)
        yield
    finally:
        for m, state in zip(mods, prev):
            setattr(m, "adapter_enabled", state)


def inject_adapters(
    model: nn.Module,
    *,
    mode: str = "qlora_quantum",
    target_modules: Sequence[str] | str | None = r".*(q_proj|v_proj)$",
    r: int = 8,
    alpha: float = 16.0,
    dropout: float = 0.0,
    use_rslora: bool = False,
    quantum_qubits: int = 4,
    quantum_layers: int = 1,
    quantum_backend: str | QuantumBackend = "torch_simulator",
    quantum_gradient: str = "auto",
    seed: int = 42,
) -> nn.Module:
    """Freeze a model and inject device-aware `lora`, `dora`, `rslora`, or `qlora_quantum` adapters."""
    m = mode.lower()
    if m == "full":
        for p in model.parameters():
            p.requires_grad_(True)
        return model
    if m not in ("lora", "dora", "rslora", "qlora_quantum"):
        raise ValueError(
            f"Unsupported adapter mode '{mode}'. Expected: lora, dora, rslora, qlora_quantum, full."
        )

    for p in model.parameters():
        p.requires_grad_(False)

    pattern: re.Pattern[str] | None = re.compile(target_modules) if isinstance(target_modules, str) else None
    targets = set(target_modules) if (target_modules is not None and not isinstance(target_modules, str)) else None
    replaced = 0

    def _matches(child_name: str, full_name: str) -> bool:
        if pattern is not None:
            return bool(pattern.search(full_name) or pattern.search(child_name))
        if targets is None:
            return True
        if child_name in targets or full_name in targets:
            return True
        return any(
            (any(ch in pat for ch in ".+*?[]()^$|") and bool(re.search(pat, full_name) or re.search(pat, child_name)))
            for pat in targets
        )

    def _is_adaptable_linear(mod: nn.Module) -> bool:
        if isinstance(mod, (nn.Linear, Linear4Bit, Linear8Bit)):
            return True
        # Support bitsandbytes Linear4bit / Linear8bitLt dynamically
        return mod.__class__.__name__ in ("Linear4bit", "Linear8bitLt") and hasattr(mod, "in_features")

    def _walk(parent: nn.Module, prefix: str = "") -> None:
        nonlocal replaced
        for child_name, child in list(parent.named_children()):
            full_name = f"{prefix}.{child_name}" if prefix else child_name
            if _is_adaptable_linear(child) and _matches(child_name, full_name):
                if m in ("lora", "dora", "rslora"):
                    adapter: nn.Module = LoRALinear(
                        child,
                        r=r,
                        alpha=alpha,
                        dropout=dropout,
                        use_dora=(m == "dora"),
                        use_rslora=(use_rslora or m == "rslora"),
                        seed=seed + replaced * 19,
                    )
                else:
                    adapter = QuantizedQuantumLoRALayer(
                        child,
                        qubits=quantum_qubits,
                        q_layers=quantum_layers,
                        alpha=alpha,
                        backend=quantum_backend,
                        gradient=quantum_gradient,
                        seed=seed + replaced * 37,
                    )
                setattr(parent, child_name, adapter)
                replaced += 1
                continue
            _walk(child, full_name)

    _walk(model)
    if replaced == 0:
        raise ValueError(f"No linear/quantized layers matched target_modules={target_modules!r}")
    return model


__all__ = [
    "LoRALinear",
    "QuantizedQuantumLoRALayer",
    "disable_adapters",
    "has_adapters",
    "inject_adapters",
]
