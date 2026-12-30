"""Parameter-efficient Quantum-LoRA adapters for adapting frozen pretrained PyTorch models."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import torch
import torch.nn as nn

from burgq.backends import QuantumBackend
from burgq.layers.quantum import QuantumLayer


class QuantumLoRALayer(nn.Module):
    """Wraps a frozen `nn.Linear` with a low-rank parameterized quantum residual branch.

    Output: `base_linear(x) + (alpha / qubits) * lora_B(PQC(tanh(lora_A(x)) * pi))`
    Initializing `lora_B` to zeros guarantees exact base-model preservation at step 0.
    """

    def __init__(
        self,
        base_linear: nn.Linear,
        *,
        qubits: int = 4,
        q_layers: int = 1,
        alpha: float = 4.0,
        circuit: str = "data_reuploading",
        backend: str | QuantumBackend = "rust_simulator",
        gradient: str = "auto",
        shots: int | None = None,
        zero_init_head: bool = True,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.base_linear = base_linear
        for p in self.base_linear.parameters():
            p.requires_grad_(False)

        in_f = base_linear.in_features
        out_f = base_linear.out_features
        self.qubits = int(qubits)
        self.alpha = float(alpha)
        self.scaling = self.alpha / max(1, self.qubits)

        gen = torch.Generator().manual_seed(seed)
        self.lora_a = nn.Linear(in_f, self.qubits, bias=False)
        with torch.no_grad():
            self.lora_a.weight.copy_(
                torch.randn(self.qubits, in_f, generator=gen) * (1.0 / math.sqrt(in_f))
            )

        self.quantum = QuantumLayer(
            qubits=self.qubits,
            circuit=circuit,
            n_layers=q_layers,
            backend=backend,
            gradient=gradient,
            shots=shots,
            in_features=self.qubits,
            auto_project_inputs=False,
            init_strategy="identity_block",
            trainable_scaling=True,
            seed=seed,
        )
        self.lora_b = nn.Linear(self.quantum.out_features, out_f, bias=False)
        with torch.no_grad():
            if zero_init_head:
                self.lora_b.weight.zero_()
            else:
                self.lora_b.weight.copy_(
                    torch.randn(out_f, self.quantum.out_features, generator=gen) * 0.02
                )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base_linear(x)
        angles = torch.tanh(self.lora_a(x)) * math.pi
        q_out = self.quantum(angles)
        return base_out + self.scaling * self.lora_b(q_out)


def inject_quantum_lora(
    model: nn.Module,
    target_modules: Sequence[str] | None = None,
    *,
    qubits: int = 4,
    q_layers: int = 1,
    alpha: float = 4.0,
    circuit: str = "data_reuploading",
    backend: str | QuantumBackend = "rust_simulator",
    gradient: str = "auto",
    shots: int | None = None,
    zero_init_head: bool = True,
    seed: int = 42,
) -> nn.Module:
    """Freeze a PyTorch backbone and inject QuantumLoRA adapters into target `nn.Linear` layers."""
    for p in model.parameters():
        p.requires_grad_(False)

    targets = set(target_modules) if target_modules is not None else None
    replaced = 0

    def _walk(parent: nn.Module, prefix: str = "") -> None:
        nonlocal replaced
        for child_name, child in list(parent.named_children()):
            full_name = f"{prefix}.{child_name}" if prefix else child_name
            if isinstance(child, nn.Linear):
                if targets is None or child_name in targets or full_name in targets:
                    adapter = QuantumLoRALayer(
                        child,
                        qubits=qubits,
                        q_layers=q_layers,
                        alpha=alpha,
                        circuit=circuit,
                        backend=backend,
                        gradient=gradient,
                        shots=shots,
                        zero_init_head=zero_init_head,
                        seed=seed + replaced * 37,
                    )
                    setattr(parent, child_name, adapter)
                    replaced += 1
                    continue
            _walk(child, full_name)

    _walk(model)
    if replaced == 0:
        raise ValueError(
            f"No nn.Linear layers matched target_modules={list(target_modules) if target_modules else None}"
        )
    return model


def adapter_summary(model: nn.Module) -> dict[str, Any]:
    """Summarize frozen vs trainable adapter parameters."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    q_layers = sum(1 for m in model.modules() if isinstance(m, QuantumLayer))
    lora_modules = sum(1 for m in model.modules() if isinstance(m, QuantumLoRALayer))
    return {
        "total_params": total,
        "trainable_params": trainable,
        "frozen_params": total - trainable,
        "trainable_pct": (100.0 * trainable / total) if total > 0 else 0.0,
        "lora_modules": lora_modules,
        "quantum_layers": q_layers,
    }


def adapter_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """Extract only trainable adapter parameters for compact saving."""
    return {
        name: param.detach().cpu().clone()
        for name, param in model.named_parameters()
        if param.requires_grad
    }
