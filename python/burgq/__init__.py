"""BURG Q — Industrial Hybrid Quantum-Classical AI, VLM, Agentic & FTQC/QEC Library.

Uses PEP 562 lazy attribute loading (`__getattr__`) so bare core imports (`burgq`,
`burgq._burgq_core`, `burgq.compiler`, `burgq.errors`, `burgq.backends.simulator`,
`burgq.export`, `burgq.mitigation`) work cleanly even in PyTorch-free environments.
"""

from __future__ import annotations

import importlib
from typing import Any

__version__ = "3.0.0"

_LAZY_SUBMODULES = {
    "_burgq_core",
    "adapters",
    "agents",
    "amp",
    "backends",
    "compiler",
    "config",
    "cutting",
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
    "qec",
    "recipes",
    "serve",
    "training",
    "upcycle",
    "verifiers",
    "vlm",
}

_LAZY_SYMBOLS: dict[str, tuple[str, str]] = {
    "AMPOrchestrator": ("burgq.amp", "AMPOrchestrator"),
    "BurgQCausalLM": ("burgq.llm", "BurgQCausalLM"),
    "BurgQLMConfig": ("burgq.llm", "BurgQLMConfig"),
    "BurgQOmniVLM": ("burgq.vlm", "BurgQOmniVLM"),
    "CliffordDataRegression": ("burgq.mitigation", "CliffordDataRegression"),
    "DPOTrainer": ("burgq.posttrain", "DPOTrainer"),
    "EpisodicContextStore": ("burgq.memory", "EpisodicContextStore"),
    "ExperimentConfig": ("burgq.config", "ExperimentConfig"),
    "FastQuantumModel": ("burgq.llm", "FastQuantumModel"),
    "GatedDeltaNet2Block": ("burgq.llm.gdn2", "GatedDeltaNet2Block"),
    "GRPOTrainer": ("burgq.posttrain", "GRPOTrainer"),
    "GSPOTrainer": ("burgq.posttrain", "GSPOTrainer"),
    "HybridModel": ("burgq.models", "HybridModel"),
    "HybridQuantumTransformer": ("burgq.models", "HybridQuantumTransformer"),
    "HybridSequential": ("burgq.models", "HybridSequential"),
    "KTOTrainer": ("burgq.posttrain", "KTOTrainer"),
    "LongContextQuantumTransformer": ("burgq.models", "LongContextQuantumTransformer"),
    "MCPClient": ("burgq.agents", "MCPClient"),
    "MCPToolServer": ("burgq.agents", "MCPToolServer"),
    "MirageVisionTower": ("burgq.vlm", "MirageVisionTower"),
    "NeuralSyndromeDecoder": ("burgq.qec", "NeuralSyndromeDecoder"),
    "ObscuraBrowserEnv": ("burgq.agents", "ObscuraBrowserEnv"),
    "PauliTwirlingMitigator": ("burgq.mitigation", "PauliTwirlingMitigator"),
    "ProbabilisticErrorCancellation": ("burgq.mitigation", "ProbabilisticErrorCancellation"),
    "ProvenanceRecord": ("burgq.config", "ProvenanceRecord"),
    "QuantumLayer": ("burgq.layers", "QuantumLayer"),
    "QuantumLoRALayer": ("burgq.adapters", "QuantumLoRALayer"),
    "QuantumMitigator": ("burgq.mitigation", "QuantumMitigator"),
    "ReadoutErrorMitigator": ("burgq.mitigation", "ReadoutErrorMitigator"),
    "SFTTrainer": ("burgq.posttrain", "SFTTrainer"),
    "SkillRegistry": ("burgq.agents", "SkillRegistry"),
    "TimeSeriesQuantumHybrid": ("burgq.models", "TimeSeriesQuantumHybrid"),
    "Trainer": ("burgq.training", "Trainer"),
    "VisionQuantumHybrid": ("burgq.models", "VisionQuantumHybrid"),
    "ZeroNoiseExtrapolator": ("burgq.mitigation", "ZeroNoiseExtrapolator"),
    "disable_adapters": ("burgq.llm.adapters", "disable_adapters"),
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
