"""Universal architecture-aware Automatic Mixed Precision (`AMPOrchestrator`).

Fixes `BUG-06` permanently across Colab Tesla T4 (`sm_75`), Ampere/Ada (`sm_80`/`sm_89`),
Hopper/Blackwell (`sm_90`/`sm_100`/`sm_120`), Apple MPS, and CPU:
- On CUDA `sm_70`/`sm_75` (or explicit `amp_dtype="fp16"`): promotes trainable `fp16` parameters
  to `fp32` master weights BEFORE creating `GradScaler`, guaranteeing `unscale_()` NEVER raises
  `ValueError: Attempting to unscale FP16 gradients.`
- On CUDA `sm_80+`: defaults cleanly to `bf16` (no `GradScaler` needed).
"""

from __future__ import annotations

import contextlib
from typing import Any, Iterator

import torch
import torch.nn as nn


class AMPOrchestrator:
    """Centralized mixed-precision & GradScaler coordinator for all BURG Q trainers."""

    def __init__(
        self,
        device: torch.device,
        *,
        amp_dtype: str | None = "auto",
        promote_fp16_masters: bool = True,
    ) -> None:
        self.device = device
        self.promote_fp16_masters = bool(promote_fp16_masters)
        self.compute_dtype: torch.dtype | None = self._resolve_dtype(device, amp_dtype)
        self.use_grad_scaler: bool = bool(
            device.type == "cuda" and self.compute_dtype == torch.float16
        )
        self.scaler: torch.amp.GradScaler | None = (
            torch.amp.GradScaler("cuda") if self.use_grad_scaler else None
        )

    @staticmethod
    def _resolve_dtype(device: torch.device, spec: str | None) -> torch.dtype | None:
        if spec is None:
            return None
        s = str(spec).strip().lower()
        if s in ("none", "fp32", "float32", "off"):
            return None
        if s in ("bf16", "bfloat16"):
            return torch.bfloat16
        if s in ("fp16", "float16"):
            return torch.float16
        if s == "auto":
            if device.type == "cuda":
                major, _ = torch.cuda.get_device_capability(device)
                return torch.bfloat16 if major >= 8 else torch.float16
            return None
        raise ValueError(f"Unsupported amp_dtype '{spec}'. Expected: auto, bf16, fp16, fp32, None.")

    def prepare_model(self, model: nn.Module) -> int:
        """Promote trainable `fp16` parameters to `fp32` master weights when `GradScaler` is active."""
        if not (self.use_grad_scaler and self.promote_fp16_masters):
            return 0
        promoted = 0
        for p in model.parameters():
            if p.requires_grad and p.dtype == torch.float16:
                p.data = p.data.float()
                p.grad = None
                promoted += 1
        return promoted

    def clear_stale_fp16_grads(self, model: nn.Module) -> None:
        if not self.use_grad_scaler:
            return
        for p in model.parameters():
            if p.grad is not None and p.grad.dtype == torch.float16:
                if p.dtype == torch.float16:
                    p.data = p.data.float()
                p.grad = p.grad.float()

    @contextlib.contextmanager
    def autocast(self) -> Iterator[None]:
        if self.compute_dtype is None:
            yield
            return
        if self.device.type == "cpu" and self.compute_dtype == torch.float16:
            # PyTorch CPU autocast only supports bfloat16; run fp32 cleanly on CPU.
            yield
            return
        with torch.autocast(device_type=self.device.type, dtype=self.compute_dtype):
            yield

    def backward(self, loss: torch.Tensor) -> None:
        if self.scaler is not None:
            self.scaler.scale(loss).backward()
        else:
            loss.backward()

    def step(
        self,
        optimizer: torch.optim.Optimizer,
        params: Any,
        *,
        max_grad_norm: float | None = 1.0,
    ) -> None:
        param_list = list(params)
        if self.scaler is not None:
            # Guarantee no stray fp16 param/grad ever crashes GradScaler.unscale_()
            for p in param_list:
                if p.grad is not None and p.grad.dtype == torch.float16:
                    if p.dtype == torch.float16:
                        p.data = p.data.float()
                    p.grad = p.grad.float()
            self.scaler.unscale_(optimizer)
            if max_grad_norm is not None and max_grad_norm > 0.0:
                torch.nn.utils.clip_grad_norm_(param_list, max_grad_norm)
            self.scaler.step(optimizer)
            self.scaler.update()
        else:
            if max_grad_norm is not None and max_grad_norm > 0.0:
                torch.nn.utils.clip_grad_norm_(param_list, max_grad_norm)
            optimizer.step()

    def summary(self) -> dict[str, Any]:
        return {
            "device": str(self.device),
            "compute_dtype": str(self.compute_dtype) if self.compute_dtype else "fp32",
            "use_grad_scaler": self.use_grad_scaler,
        }


__all__ = ["AMPOrchestrator"]
