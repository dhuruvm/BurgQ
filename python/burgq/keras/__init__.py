"""Keras 3 backend-agnostic quantum layer bridge v3 (`torch`, `jax`, and `tensorflow` backends).

Fixes `BUG-21`: registers trainable weights properly via `self.add_weight(...)` on JAX/TF
backends so Keras 3 optimizers actually update quantum circuit parameters!
"""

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
    """Construct a trainable backend-agnostic `keras.layers.Layer` wrapping BURG Q's core."""
    keras = _require_keras()
    active = keras.backend.backend()

    if active == "torch":
        from burgq.layers.quantum import QuantumLayer

        q_mod = QuantumLayer(qubits=qubits, circuit=circuit, n_layers=n_layers, backend=backend, seed=seed)
        if hasattr(keras.layers, "TorchModuleWrapper"):
            return keras.layers.TorchModuleWrapper(q_mod)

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
            def build(self, input_shape: Any) -> None:
                del input_shape
                self.q_weights = self.add_weight(
                    name="quantum_weights",
                    shape=(int(jq.circuit.num_weights),),
                    initializer="zeros",
                    trainable=True,
                )
                super().build(None)

            def call(self, inputs: Any) -> Any:
                return jq(inputs, weights=self.q_weights.value)

        return _JaxBackedKerasQuantum()

    if active == "tensorflow":
        import numpy as np
        import tensorflow as tf
        from burgq import _burgq_core

        spec = _burgq_core.CircuitSpec.from_template(circuit, qubits, n_layers, "angle_ry", "linear", None)

        class _TfBackedKerasQuantum(keras.layers.Layer):
            def build(self, input_shape: Any) -> None:
                del input_shape
                self.q_weights = self.add_weight(
                    name="quantum_weights",
                    shape=(int(spec.num_weights),),
                    initializer="zeros",
                    trainable=True,
                )
                super().build(None)

            def call(self, inputs: Any) -> Any:
                orig_dtype = inputs.dtype
                in_shape = tf.shape(inputs)
                last_dim = inputs.shape[-1] if inputs.shape[-1] is not None else in_shape[-1]
                x_flat = tf.reshape(inputs, (-1, last_dim))

                @tf.custom_gradient
                def _op(x_tf: Any, w_tf: Any) -> Any:
                    def _fwd(xn: np.ndarray, wn: np.ndarray) -> np.ndarray:
                        bsz = int(xn.shape[0])
                        if bsz == 0:
                            return np.empty((0, spec.num_observables), dtype=np.float64)
                        x64 = np.ascontiguousarray(xn, dtype=np.float64)
                        w64 = np.ascontiguousarray(wn, dtype=np.float64)
                        raw, _ = _burgq_core.run_batch_forward_bytes(
                            spec, x64.tobytes(), bsz, w64.tobytes(), shots=None, noise=None, seed=seed
                        )
                        return np.frombuffer(raw, dtype=np.float64).reshape(bsz, spec.num_observables).copy()

                    y = tf.numpy_function(_fwd, [x_tf, w_tf], tf.float64)
                    y.set_shape([x_tf.shape[0], spec.num_observables])

                    def _grad(dy: Any) -> tuple[Any, Any]:
                        def _bwd(xn: np.ndarray, wn: np.ndarray, gon: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
                            bsz = int(xn.shape[0])
                            if bsz == 0:
                                return np.empty(xn.shape, dtype=np.float64), np.zeros(wn.shape, dtype=np.float64)
                            x64 = np.ascontiguousarray(xn, dtype=np.float64)
                            w64 = np.ascontiguousarray(wn, dtype=np.float64)
                            go64 = np.ascontiguousarray(gon, dtype=np.float64)
                            gw_b, gx_b, _ = _burgq_core.run_batch_vjp_bytes(
                                spec, x64.tobytes(), bsz, w64.tobytes(), go64.tobytes(),
                                method="adjoint", compute_input_grad=True, shots=None, noise=None, seed=seed,
                            )
                            gw = np.frombuffer(gw_b, dtype=np.float64).copy()
                            gx = np.frombuffer(gx_b, dtype=np.float64).reshape(x64.shape).copy() if gx_b is not None else np.zeros_like(x64)
                            return gx, gw

                        gx_t, gw_t = tf.numpy_function(_bwd, [x_tf, w_tf, dy], [tf.float64, tf.float64])
                        gx_t.set_shape(x_tf.shape)
                        gw_t.set_shape(w_tf.shape)
                        return gx_t, gw_t

                    return y, _grad

                y_flat = _op(tf.cast(x_flat, tf.float64), tf.cast(self.q_weights, tf.float64))
                out_shape = tf.concat([in_shape[:-1], [spec.num_observables]], axis=0)
                return tf.cast(tf.reshape(y_flat, out_shape), orig_dtype)

        return _TfBackedKerasQuantum()

    raise BackendUnavailableError(
        f"Keras backend '{active}' is not supported. Use KERAS_BACKEND=torch, jax, or tensorflow."
    )


class KerasQuantumLayer:
    def __new__(cls, *args: Any, **kwargs: Any) -> Any:
        return build_keras_quantum_layer(*args, **kwargs)


__all__ = ["KerasQuantumLayer", "build_keras_quantum_layer"]
