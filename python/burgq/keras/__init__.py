"""Keras 3 backend-agnostic quantum layer bridge (`torch`, `jax`, and `tensorflow` backends)."""

from __future__ import annotations

from typing import Any

from burgq.errors import BackendUnavailableError


def _require_keras() -> Any:
    try:
        import keras
    except ImportError as exc:
        raise BackendUnavailableError(
            "Keras 3 integration requires 'keras'. Install with: pip install 'burgq[keras]'"
        ) from exc
    return keras


def build_keras_quantum_layer(
    qubits: int = 4,
    circuit: str = "variational",
    *,
    n_layers: int = 1,
    backend: str = "torch_simulator",
    seed: int = 42,
) -> Any:
    """Construct a backend-agnostic `keras.layers.Layer` wrapping BURG Q's Rust/Torch core."""
    keras = _require_keras()
    active = keras.backend.backend()

    if active == "torch":
        from burgq.layers.quantum import QuantumLayer

        q_mod = QuantumLayer(qubits=qubits, circuit=circuit, n_layers=n_layers, backend=backend, seed=seed)

        class _TorchBackedKerasQuantum(keras.layers.Layer):
            def __init__(self) -> None:
                super().__init__()
                self.q_mod = q_mod

            def call(self, inputs: Any) -> Any:
                return self.q_mod(inputs)

        return _TorchBackedKerasQuantum()

    if active == "jax":
        from burgq.jax import JaxQuantumLayer

        jq = JaxQuantumLayer(qubits=qubits, circuit=circuit, n_layers=n_layers, seed=seed)

        class _JaxBackedKerasQuantum(keras.layers.Layer):
            def call(self, inputs: Any) -> Any:
                return jq(inputs)

        return _JaxBackedKerasQuantum()

    raise BackendUnavailableError(
        f"Keras backend '{active}' is not supported yet. Use KERAS_BACKEND=torch or KERAS_BACKEND=jax."
    )


class KerasQuantumLayer:
    """Public factory wrapper raising actionable install guidance if `keras` is absent."""

    def __new__(cls, *args: Any, **kwargs: Any) -> Any:
        return build_keras_quantum_layer(*args, **kwargs)


__all__ = ["KerasQuantumLayer", "build_keras_quantum_layer"]
