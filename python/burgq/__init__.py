"""BURG Q — Universal Hybrid Quantum-Classical AI Training Library (Python, Rust, Q#).

Uses PEP 562 lazy attribute loading (`__getattr__`) so bare core imports (`burgq`,
`burgq._burgq_core`, `burgq.compiler`, `burgq.errors`, `burgq.backends.simulator`,
`burgq.export`) work even in PyTorch-free environments (VG-2).
"""

from __future__ import annotations

import importlib
from typing import Any

__version__ = "2.0.0"

_LAZY_SUBMODULES = {
    "_burgq_core",
    "adapters",
    "backends",
    "compiler",
    "config",
    "data",
    "data_pipeline",
    "distributed",
    "errors",
    "eval",
    "export",
    "jax",
    "keras",
    "layers",
    "llm",
    "memory",
    "mitigation",
    "models",
    "observability",
    "optim",
    "posttrain",
    "recipes",
    "serve",
    "training",
}

_LAZY_SYMBOLS: dict[str, tuple[str, str]] = {
    "EpisodicContextStore": ("burgq.memory", "EpisodicContextStore"),
    "ExperimentConfig": ("burgq.config", "ExperimentConfig"),
    "FastQuantumModel": ("burgq.llm", "FastQuantumModel"),
    "BurgQCausalLM": ("burgq.llm", "BurgQCausalLM"),
    "BurgQLMConfig": ("burgq.llm", "BurgQLMConfig"),
    "SFTTrainer": ("burgq.posttrain", "SFTTrainer"),
    "DPOTrainer": ("burgq.posttrain", "DPOTrainer"),
    "GRPOTrainer": ("burgq.posttrain", "GRPOTrainer"),
    "KTOTrainer": ("burgq.posttrain", "KTOTrainer"),
    "HybridModel": ("burgq.models", "HybridModel"),
    "HybridQuantumTransformer": ("burgq.models", "HybridQuantumTransformer"),
    "HybridSequential": ("burgq.models", "HybridSequential"),
    "LongContextQuantumTransformer": ("burgq.models", "LongContextQuantumTransformer"),
    "VisionQuantumHybrid": ("burgq.models", "VisionQuantumHybrid"),
    "TimeSeriesQuantumHybrid": ("burgq.models", "TimeSeriesQuantumHybrid"),
    "ProvenanceRecord": ("burgq.config", "ProvenanceRecord"),
    "QuantumLayer": ("burgq.layers", "QuantumLayer"),
    "QuantumLoRALayer": ("burgq.adapters", "QuantumLoRALayer"),
    "ReadoutErrorMitigator": ("burgq.mitigation", "ReadoutErrorMitigator"),
    "Trainer": ("burgq.training", "Trainer"),
    "ZeroNoiseExtrapolator": ("burgq.mitigation", "ZeroNoiseExtrapolator"),
    "inject_quantum_lora": ("burgq.adapters", "inject_quantum_lora"),
    "seed_everything": ("burgq.config", "seed_everything"),
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_SUBMODULES:
        mod = importlib.import_module(f"burgq.{name}")
        globals()[name] = mod
        return mod
    if name in _LAZY_SYMBOLS:
        mod_name, attr_name = _LAZY_SYMBOLS[name]
        mod = importlib.import_module(mod_name)
        val = getattr(mod, attr_name)
        globals()[name] = val
        return val
    raise AttributeError(f"module 'burgq' has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | _LAZY_SUBMODULES | set(_LAZY_SYMBOLS))


__all__ = sorted({"__version__"} | _LAZY_SUBMODULES | set(_LAZY_SYMBOLS))
