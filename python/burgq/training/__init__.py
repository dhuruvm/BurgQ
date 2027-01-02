"""Training subsystem exports for BURG Q.

PyTorch-dependent training classes (`Trainer`, `EpochMetrics`, `verify_layer_gradients`,
`classification_metrics`) are lazy-loaded via `__getattr__` so bare Torch-free tools like
`burgq inspect-checkpoint` and `burgq.training.checkpoints` never require PyTorch.
"""

from __future__ import annotations

from typing import Any

from burgq.training.checkpoints import inspect_checkpoint, load_checkpoint, save_checkpoint
from burgq.training.metrics import QuantumExecutionTracker

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "EpochMetrics": ("burgq.training.trainer", "EpochMetrics"),
    "Trainer": ("burgq.training.trainer", "Trainer"),
    "classification_metrics": ("burgq.training.metrics", "classification_metrics"),
    "verify_layer_gradients": ("burgq.training.gradients", "verify_layer_gradients"),
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_EXPORTS:
        mod_path, attr = _LAZY_EXPORTS[name]
        import importlib

        mod = importlib.import_module(mod_path)
        return getattr(mod, attr)
    raise AttributeError(f"module 'burgq.training' has no attribute {name!r}")


__all__ = [
    "EpochMetrics",
    "QuantumExecutionTracker",
    "Trainer",
    "classification_metrics",
    "inspect_checkpoint",
    "load_checkpoint",
    "save_checkpoint",
    "verify_layer_gradients",
]
