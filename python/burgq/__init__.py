"""BURG Q — Hybrid Quantum-Classical AI Training Framework (Python, Rust, Q#)."""

from burgq import (
    adapters,
    backends,
    compiler,
    data,
    errors,
    layers,
    memory,
    mitigation,
    models,
    optim,
    training,
)
from burgq.adapters import QuantumLoRALayer, inject_quantum_lora
from burgq.config import ExperimentConfig, ProvenanceRecord, seed_everything
from burgq.layers import QuantumLayer
from burgq.memory import EpisodicContextStore
from burgq.mitigation import ReadoutErrorMitigator, ZeroNoiseExtrapolator
from burgq.models import (
    HybridModel,
    HybridQuantumTransformer,
    HybridSequential,
    LongContextQuantumTransformer,
)
from burgq.training import Trainer

__version__ = "0.2.0"

__all__ = [
    "EpisodicContextStore",
    "ExperimentConfig",
    "HybridModel",
    "HybridQuantumTransformer",
    "HybridSequential",
    "LongContextQuantumTransformer",
    "ProvenanceRecord",
    "QuantumLayer",
    "QuantumLoRALayer",
    "ReadoutErrorMitigator",
    "Trainer",
    "ZeroNoiseExtrapolator",
    "__version__",
    "adapters",
    "backends",
    "compiler",
    "data",
    "errors",
    "inject_quantum_lora",
    "layers",
    "memory",
    "mitigation",
    "models",
    "optim",
    "seed_everything",
    "training",
]
