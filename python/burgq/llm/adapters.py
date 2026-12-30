"""Universal LoRA, DoRA, and QuantumLoRA adapters working on fp32/bf16, 4-bit NF4, and 8-bit INT8 layers."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from burgq.backends import QuantumBackend
from burgq.layers.quantum import QuantumLayer
from burgq.llm.quantization import Linear4Bit, Linear8Bit


class LoRALinear(nn.Module):
    """Wraps a frozen linear layer (standard, 4-bit NF4, or 8-bit INT8) with LoRA or DoRA."""

    def __init__(
        self,
        base_layer: nn.Module,
        *,
        r: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.0,
        use_dora: bool = False,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.base_layer = base_layer
        for p in self.base_layer.parameters():
            p.requires_grad_(False)
        in_f = int(base_layer.in_features)  # type: ignore[arg-type]
        out_f = int(base_layer.out_features)  # type: ignore[arg-type]
        self.in_features = in_f
        self.out_features = out_f
        self.r = int(r)
        self.alpha = float(alpha)
        self.scaling = self.alpha / max(1, self.r)
        self.use_dora = bool(use_dora)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        gen = torch.Generator().manual_seed(seed)
        self.lora_a = nn.Parameter(torch.randn(self.r, in_f, generator=gen) * (1.0 / math.sqrt(in_f)))
        self.lora_b = nn.Parameter(torch.zeros(out_f, self.r))

        if self.use_dora:
            with torch.no_grad():
                w0 = self._base_weight(torch.float32)
                self.dora_m = nn.Parameter(torch.linalg.vector_norm(w0, dim=1).clamp(min=1e-6))
        else:
            self.register_parameter("dora_m", None)

    def _base_weight(self, dtype: torch.dtype) -> torch.Tensor:
        if isinstance(self.base_layer, (Linear4Bit, Linear8Bit)):
            return self.base_layer.dequantize(dtype=dtype)
        return self.base_layer.weight.to(dtype=dtype)  # type: ignore[union-attr]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_dora and self.dora_m is not None:
            w_base = self._base_weight(x.dtype)
            delta = (self.lora_b @ self.lora_a) * self.scaling
            w_eff = w_base + delta
            col_norm = torch.linalg.vector_norm(w_eff, dim=1, keepdim=True).clamp(min=1e-6)
            w_dora = (self.dora_m.to(dtype=x.dtype, device=x.device).unsqueeze(1) / col_norm) * w_eff
            bias = getattr(self.base_layer, "bias", None)
            b_t = bias.to(dtype=x.dtype, device=x.device) if bias is not None else None
            return F.linear(x, w_dora, b_t)
        base_out = self.base_layer(x)
        delta_out = F.linear(F.linear(self.dropout(x), self.lora_a.to(dtype=x.dtype)), self.lora_b.to(dtype=x.dtype))
        return base_out + self.scaling * delta_out

    def merge_weights(self) -> nn.Linear:
        """Merge LoRA/DoRA adapter into a standalone dense `nn.Linear` for serving/export."""
        has_bias = getattr(self.base_layer, "bias", None) is not None
        merged = nn.Linear(self.in_features, self.out_features, bias=has_bias)
        with torch.no_grad():
            w_base = self._base_weight(torch.float32)
            delta = (self.lora_b.float() @ self.lora_a.float()) * self.scaling
            w_eff = w_base + delta
            if self.use_dora and self.dora_m is not None:
                col_norm = torch.linalg.vector_norm(w_eff, dim=1, keepdim=True).clamp(min=1e-6)
                w_eff = (self.dora_m.float().unsqueeze(1) / col_norm) * w_eff
            merged.weight.copy_(w_eff)
            if has_bias and merged.bias is not None:
                merged.bias.copy_(self.base_layer.bias.float())  # type: ignore[union-attr]
        return merged


class QuantizedQuantumLoRALayer(nn.Module):
    """QuantumLoRA supporting `nn.Linear`, `Linear4Bit` (NF4), and `Linear8Bit` base layers."""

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
        in_f = int(base_layer.in_features)  # type: ignore[arg-type]
        out_f = int(base_layer.out_features)  # type: ignore[arg-type]
        self.in_features = in_f
        self.out_features = out_f
        self.qubits = int(qubits)
        self.scaling = float(alpha) / max(1, self.qubits)

        gen = torch.Generator().manual_seed(seed)
        self.lora_a = nn.Linear(in_f, self.qubits, bias=False)
        with torch.no_grad():
            self.lora_a.weight.copy_(torch.randn(self.qubits, in_f, generator=gen) * (1.0 / math.sqrt(in_f)))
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
        )
        self.lora_b = nn.Linear(self.quantum.out_features, out_f, bias=False)
        with torch.no_grad():
            self.lora_b.weight.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base_layer(x)
        angles = torch.tanh(self.lora_a(x)) * math.pi
        q_out = self.quantum(angles)
        return base_out + self.scaling * self.lora_b(q_out)


def inject_adapters(
    model: nn.Module,
    *,
    mode: str = "qlora_quantum",
    target_modules: Sequence[str] | str | None = r".*(q_proj|v_proj)$",
    r: int = 8,
    alpha: float = 16.0,
    dropout: float = 0.0,
    quantum_qubits: int = 4,
    quantum_layers: int = 1,
    quantum_backend: str | QuantumBackend = "torch_simulator",
    quantum_gradient: str = "auto",
    seed: int = 42,
) -> nn.Module:
    """Freeze a model and inject `lora`, `dora`, or `qlora_quantum` adapters (or unfreeze for `full`)."""
    m = mode.lower()
    if m == "full":
        for p in model.parameters():
            p.requires_grad_(True)
        return model
    if m not in ("lora", "dora", "qlora_quantum"):
        raise ValueError(f"Unsupported adapter mode '{mode}'. Expected: lora, dora, qlora_quantum, full.")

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

    def _walk(parent: nn.Module, prefix: str = "") -> None:
        nonlocal replaced
        for child_name, child in list(parent.named_children()):
            full_name = f"{prefix}.{child_name}" if prefix else child_name
            if isinstance(child, (nn.Linear, Linear4Bit, Linear8Bit)) and _matches(child_name, full_name):
                if m in ("lora", "dora"):
                    adapter: nn.Module = LoRALinear(
                        child, r=r, alpha=alpha, dropout=dropout, use_dora=(m == "dora"), seed=seed + replaced * 19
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


__all__ = ["LoRALinear", "QuantizedQuantumLoRALayer", "inject_adapters"]
