"""Hybrid optimization coordination with differential LR, Barren-Plateau monitoring, and QNG."""

from __future__ import annotations

import collections
import math
from typing import Any

import torch
import torch.nn as nn

from burgq import _burgq_core
from burgq.layers.quantum import QuantumLayer


class BarrenPlateauMonitor:
    """Tracks quantum parameter gradient norms & variance across steps to flag vanishing gradients."""

    def __init__(self, threshold: float = 1e-6, window: int = 5, max_history: int = 2048) -> None:
        self.threshold = float(threshold)
        self.window = max(1, int(window))
        self._max_history = max(self.window, int(max_history))
        self.norm_history: collections.deque[float] = collections.deque(maxlen=self._max_history)
        self.var_history: collections.deque[float] = collections.deque(maxlen=self._max_history)

    def update(self, q_params: list[torch.nn.Parameter]) -> dict[str, Any]:
        grads = [p.grad.detach().cpu().reshape(-1).double() for p in q_params if p.grad is not None]
        if not grads:
            return {"norm": 0.0, "variance": 0.0, "warning": False}
        cat = torch.cat(grads)
        norm = float(torch.linalg.vector_norm(cat).item())
        var = float(cat.var(unbiased=False).item()) if cat.numel() > 1 else norm * norm
        self.norm_history.append(norm)
        self.var_history.append(var)
        warning = False
        if len(self.var_history) >= self.window:
            recent = list(self.var_history)[-self.window :]
            warning = all(math.isfinite(v) and v < self.threshold for v in recent)
        return {"norm": norm, "variance": var, "warning": warning}


class QuantumNaturalGradientOptimizer:
    """Preconditions quantum circuit gradients with the damped Fubini-Study metric tensor.

    Solves `(F_ema + damping * I) * g_nat = g` for each QuantumLayer using Rust's exact
    forward-tangent Fubini-Study geometric tensor engine, while updating classical parameters
    (including trainable input/output scaling) with Adam.
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        learning_rate: float = 0.02,
        quantum_learning_rate: float | None = None,
        weight_decay: float = 0.0,
        damping: float = 0.02,
        ema_decay: float = 0.8,
        metric_samples: int = 16,
        gradient_clip: float | None = 1.0,
    ) -> None:
        self.model = model
        self.damping = float(damping)
        self.ema_decay = float(ema_decay)
        self.metric_samples = int(metric_samples)
        self.gradient_clip = gradient_clip
        self.q_layers = [m for m in model.modules() if isinstance(m, QuantumLayer) and m.weights.requires_grad]
        seen_q: set[int] = set()
        self.quantum_params = []
        for m in self.q_layers:
            if id(m.weights) not in seen_q:
                seen_q.add(id(m.weights))
                self.quantum_params.append(m.weights)
        q_ids = seen_q
        self.classical_params = [
            p for p in model.parameters() if p.requires_grad and id(p) not in q_ids
        ]
        q_lr = learning_rate if quantum_learning_rate is None else quantum_learning_rate
        groups: list[dict[str, Any]] = []
        if self.classical_params:
            groups.append({"params": self.classical_params, "lr": learning_rate, "weight_decay": weight_decay})
        if self.quantum_params:
            groups.append({"params": self.quantum_params, "lr": q_lr, "weight_decay": 0.0})
        if not groups:
            raise ValueError("Model has no trainable parameters.")
        self.inner = torch.optim.Adam(groups)
        self._metric_ema: dict[int, torch.Tensor] = {}
        self.bp_monitor = BarrenPlateauMonitor()

    def zero_grad(self) -> None:
        self.inner.zero_grad(set_to_none=True)

    @torch.no_grad()
    def _precondition_quantum_grads(self) -> None:
        import warnings

        for ql in self.q_layers:
            if ql.weights.grad is None or ql._last_x_angles is None:
                continue
            if ql.num_weights == 0:
                continue
            if ql.num_qubits > 18:
                warnings.warn(
                    f"QNG skipped for {ql.num_qubits}-qubit layer (exceeds 18-qubit block-diagonal limit); "
                    "falling back to Adam step.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                continue
            x_all = ql._last_x_angles
            if x_all.shape[0] > self.metric_samples:
                x_sub = x_all[: self.metric_samples]
            else:
                x_sub = x_all
            try:
                if ql.num_qubits <= 12:
                    f_raw = _burgq_core.run_fubini_study_metric(
                        ql.circuit,
                        x_sub.tolist(),
                        ql.weights.detach().cpu().double().tolist(),
                        True,
                    )
                else:
                    f_raw = _burgq_core.run_fubini_study_block_metric(
                        ql.circuit,
                        x_sub.tolist(),
                        ql.weights.detach().cpu().double().tolist(),
                        16,
                    )
            except Exception as exc:
                warnings.warn(
                    f"QNG metric evaluation failed for layer '{ql.circuit_name}': {exc}; falling back to Adam.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                continue
            f_mat = torch.tensor(f_raw, dtype=torch.float64, device="cpu")
            lid = id(ql)
            if lid in self._metric_ema:
                f_mat = self.ema_decay * self._metric_ema[lid] + (1.0 - self.ema_decay) * f_mat
            self._metric_ema[lid] = f_mat
            eye = torch.eye(f_mat.shape[0], dtype=torch.float64, device="cpu")
            g = ql.weights.grad.detach().cpu().double()
            try:
                g_nat = torch.linalg.solve(f_mat + self.damping * eye, g)
                if torch.isfinite(g_nat).all():
                    ql.weights.grad.copy_(g_nat.to(device=ql.weights.device, dtype=ql.weights.dtype))
            except Exception as exc:
                warnings.warn(
                    f"QNG linear solve failed ({exc}); keeping raw gradient for Adam step.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                continue

    def step(self, *, scaler: torch.amp.GradScaler | None = None) -> dict[str, Any]:
        c_grads = [p.grad.detach().cpu().reshape(-1).double() for p in self.classical_params if p.grad is not None]
        c_norm = float(torch.linalg.vector_norm(torch.cat(c_grads)).item()) if c_grads else 0.0
        bp = self.bp_monitor.update(self.quantum_params)

        self._precondition_quantum_grads()

        if self.gradient_clip is not None and self.gradient_clip > 0.0:
            all_params = [p for p in self.classical_params + self.quantum_params if p.grad is not None]
            if all_params:
                torch.nn.utils.clip_grad_norm_(all_params, self.gradient_clip)

        if scaler is not None:
            scaler.step(self.inner)
        else:
            self.inner.step()
        return {
            "classical_grad_norm": c_norm,
            "quantum_grad_norm": bp["norm"],
            "quantum_grad_variance": bp["variance"],
            "barren_plateau_warning": bp["warning"],
            "has_nonfinite_grad": (not math.isfinite(c_norm)) or (not math.isfinite(bp["norm"])),
        }

    def state_dict(self) -> dict[str, Any]:
        sd = self.inner.state_dict()
        if self._metric_ema:
            sd["burgq_metric_ema"] = {
                str(idx): self._metric_ema[id(ql)].detach().cpu()
                for idx, ql in enumerate(self.q_layers)
                if id(ql) in self._metric_ema
            }
        return sd

    def load_state_dict(self, state: dict[str, Any]) -> None:
        raw = dict(state)
        ema_blob = raw.pop("burgq_metric_ema", None)
        self.inner.load_state_dict(raw)
        if isinstance(ema_blob, dict):
            self._metric_ema.clear()
            for idx_str, mat in ema_blob.items():
                idx = int(idx_str)
                if 0 <= idx < len(self.q_layers):
                    self._metric_ema[id(self.q_layers[idx])] = mat.detach().cpu().double()


class HybridOptimizer:
    """Wraps a PyTorch optimizer with separate parameter groups for classical and quantum weights."""

    def __init__(
        self,
        model: nn.Module,
        optimizer: str | torch.optim.Optimizer = "adam",
        learning_rate: float = 0.005,
        quantum_learning_rate: float | None = None,
        weight_decay: float = 0.0,
        gradient_clip: float | None = 1.0,
    ) -> None:
        self.model = model
        self.gradient_clip = gradient_clip
        seen_q: set[int] = set()
        self.quantum_params = []
        for m in model.modules():
            if isinstance(m, QuantumLayer) and m.weights.requires_grad and id(m.weights) not in seen_q:
                seen_q.add(id(m.weights))
                self.quantum_params.append(m.weights)
        q_ids = seen_q
        self.classical_params = [
            p for p in model.parameters() if p.requires_grad and id(p) not in q_ids
        ]

        q_lr = learning_rate if quantum_learning_rate is None else quantum_learning_rate
        if isinstance(optimizer, torch.optim.Optimizer):
            self.inner = optimizer
        else:
            groups: list[dict[str, Any]] = []
            if self.classical_params:
                groups.append(
                    {"params": self.classical_params, "lr": learning_rate, "weight_decay": weight_decay}
                )
            if self.quantum_params:
                # Avoid decaying periodic rotation angles toward zero by default
                groups.append({"params": self.quantum_params, "lr": q_lr, "weight_decay": 0.0})
            if not groups:
                raise ValueError("Model has no trainable parameters.")

            opt_name = optimizer.lower()
            if opt_name == "adam":
                self.inner = torch.optim.Adam(groups)
            elif opt_name == "adamw":
                self.inner = torch.optim.AdamW(groups)
            elif opt_name == "sgd":
                self.inner = torch.optim.SGD(groups, momentum=0.9)
            elif opt_name == "rmsprop":
                self.inner = torch.optim.RMSprop(groups)
            else:
                raise ValueError(
                    f"Unsupported optimizer '{optimizer}'. Expected: adam, adamw, sgd, rmsprop, qng."
                )
        self.bp_monitor = BarrenPlateauMonitor()

    def zero_grad(self) -> None:
        self.inner.zero_grad(set_to_none=True)

    def step(self, *, scaler: torch.amp.GradScaler | None = None) -> dict[str, Any]:
        c_grads = [p.grad.detach().cpu().reshape(-1).double() for p in self.classical_params if p.grad is not None]
        c_norm = float(torch.linalg.vector_norm(torch.cat(c_grads)).item()) if c_grads else 0.0
        bp = self.bp_monitor.update(self.quantum_params)

        if self.gradient_clip is not None and self.gradient_clip > 0.0:
            all_params = [p for p in self.classical_params + self.quantum_params if p.grad is not None]
            if all_params:
                torch.nn.utils.clip_grad_norm_(all_params, self.gradient_clip)

        if scaler is not None:
            scaler.step(self.inner)
        else:
            self.inner.step()
        return {
            "classical_grad_norm": c_norm,
            "quantum_grad_norm": bp["norm"],
            "quantum_grad_variance": bp["variance"],
            "barren_plateau_warning": bp["warning"],
            "has_nonfinite_grad": (not math.isfinite(c_norm)) or (not math.isfinite(bp["norm"])),
        }

    def state_dict(self) -> dict[str, Any]:
        return self.inner.state_dict()

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.inner.load_state_dict(state)


__all__ = ["BarrenPlateauMonitor", "HybridOptimizer", "QuantumNaturalGradientOptimizer"]
