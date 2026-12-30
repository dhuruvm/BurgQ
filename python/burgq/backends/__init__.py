"""Backend registry for BURG Q."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from burgq.backends.azure_hardware import AzureQuantumBackend
from burgq.backends.base import (
    BackendCapabilities,
    ExecutionResult,
    HardwareAuthStatus,
    QuantumBackend,
    VJPResult,
)
from burgq.backends.hardware_twin import CalibratedHardwareTwinBackend
from burgq.backends.ibm_hardware import IBMQuantumBackend, circuit_spec_to_qiskit
from burgq.backends.qsharp_backend import QSharpBackend
from burgq.backends.simulator import NoisySimulatorBackend, RustSimulatorBackend
from burgq.errors import BackendError

_REGISTRY: dict[str, Callable[..., QuantumBackend]] = {
    "rust_simulator": lambda **kw: RustSimulatorBackend(**kw),
    "simulator": lambda **kw: RustSimulatorBackend(**kw),
    "noisy_simulator": lambda **kw: NoisySimulatorBackend(**kw),
    "noisy_superconducting": lambda **kw: NoisySimulatorBackend.superconducting_preset(**kw),
    "noisy_trapped_ion": lambda **kw: NoisySimulatorBackend.trapped_ion_preset(**kw),
    "hardware_twin": lambda **kw: CalibratedHardwareTwinBackend(**kw),
    "qsharp": lambda **kw: QSharpBackend(**kw),
    "ibm_quantum": lambda **kw: IBMQuantumBackend(**kw),
    "azure_quantum": lambda **kw: AzureQuantumBackend(**kw),
}


def register_backend(name: str, factory: Callable[..., QuantumBackend]) -> None:
    """Register a custom backend factory by name."""
    _REGISTRY[name.lower()] = factory


def list_backends() -> list[str]:
    """Return sorted list of registered backend identifiers."""
    return sorted(_REGISTRY.keys())


def get_backend(backend: str | QuantumBackend = "rust_simulator", **kwargs: Any) -> QuantumBackend:
    """Resolve a backend instance from a name, provider prefix, or existing QuantumBackend."""
    if isinstance(backend, QuantumBackend):
        return backend
    key = backend.strip().lower()
    if key in _REGISTRY:
        return _REGISTRY[key](**kwargs)
    if key.startswith("ibm_quantum:"):
        target = backend.split(":", 1)[1]
        return IBMQuantumBackend(backend_name=target, **kwargs)
    if key.startswith("azure_quantum:"):
        target = backend.split(":", 1)[1]
        return AzureQuantumBackend(target=target, **kwargs)
    raise BackendError(
        f"Unknown backend '{backend}'. Available backends: {', '.join(list_backends())}"
    )


__all__ = [
    "AzureQuantumBackend",
    "BackendCapabilities",
    "CalibratedHardwareTwinBackend",
    "ExecutionResult",
    "HardwareAuthStatus",
    "IBMQuantumBackend",
    "NoisySimulatorBackend",
    "QSharpBackend",
    "QuantumBackend",
    "RustSimulatorBackend",
    "VJPResult",
    "circuit_spec_to_qiskit",
    "get_backend",
    "list_backends",
    "register_backend",
]
