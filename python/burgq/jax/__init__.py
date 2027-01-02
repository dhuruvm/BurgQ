"""JAX / Flax NNX differentiable bridge to BURG Q's Rust quantum runtime."""

from __future__ import annotations

from typing import Any

from burgq import _burgq_core
from burgq.errors import BackendUnavailableError


def _require_jax() -> tuple[Any, Any]:
    try:
        import jax
        import jax.numpy as jnp
    except ImportError as exc:
        raise BackendUnavailableError(
            "JAX integration requires 'jax'. Install with: pip install 'burgq[jax]'"
        ) from exc
    return jax, jnp


def build_jax_quantum_fn(circuit: _burgq_core.CircuitSpec, *, method: str = "adjoint", seed: int = 42) -> Any:
    """Return a `jax.custom_vjp` function `(inputs_2d, weights_1d) -> expectations_2d`."""
    jax, jnp = _require_jax()
    import numpy as np

    n_obs = circuit.num_observables

    def _fwd_call(x_np: np.ndarray, w_np: np.ndarray) -> np.ndarray:
        out_dtype = x_np.dtype
        bsz = int(x_np.shape[0])
        if bsz == 0:
            return np.empty((0, n_obs), dtype=out_dtype)
        x64 = np.ascontiguousarray(x_np, dtype=np.float64)
        w64 = np.ascontiguousarray(w_np, dtype=np.float64)
        raw, _ = _burgq_core.run_batch_forward_bytes(
            circuit, x64.tobytes(), bsz, w64.tobytes(), shots=None, noise=None, seed=seed
        )
        return np.frombuffer(raw, dtype=np.float64).reshape(bsz, n_obs).astype(out_dtype, copy=True)

    def _vjp_call(x_np: np.ndarray, w_np: np.ndarray, go_np: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x_dtype = x_np.dtype
        w_dtype = w_np.dtype
        bsz = int(x_np.shape[0])
        if bsz == 0:
            return np.empty(x_np.shape, dtype=x_dtype), np.zeros(w_np.shape, dtype=w_dtype)
        x64 = np.ascontiguousarray(x_np, dtype=np.float64)
        w64 = np.ascontiguousarray(w_np, dtype=np.float64)
        go64 = np.ascontiguousarray(go_np, dtype=np.float64)
        gw_b, gx_b, _ = _burgq_core.run_batch_vjp_bytes(
            circuit, x64.tobytes(), bsz, w64.tobytes(), go64.tobytes(),
            method=method, compute_input_grad=True, shots=None, noise=None, seed=seed,
        )
        gw = np.frombuffer(gw_b, dtype=np.float64).astype(w_dtype, copy=True)
        gx = (
            np.frombuffer(gx_b, dtype=np.float64).reshape(x64.shape).astype(x_dtype, copy=True)
            if gx_b is not None
            else np.zeros(x64.shape, dtype=x_dtype)
        )
        return gx, gw

    @jax.custom_vjp
    def _quantum_fn(x_2d: Any, weights: Any) -> Any:
        out_spec = jax.ShapeDtypeStruct((x_2d.shape[0], n_obs), x_2d.dtype)
        return jax.pure_callback(_fwd_call, out_spec, x_2d, weights)

    def _f_fwd(x_2d: Any, weights: Any) -> tuple[Any, tuple[Any, Any]]:
        return _quantum_fn(x_2d, weights), (x_2d, weights)

    def _f_bwd(res: tuple[Any, Any], g_out: Any) -> tuple[Any, Any]:
        x_2d, weights = res
        spec = (
            jax.ShapeDtypeStruct(x_2d.shape, x_2d.dtype),
            jax.ShapeDtypeStruct(weights.shape, weights.dtype),
        )
        return jax.pure_callback(_vjp_call, spec, x_2d, weights, g_out)

    _quantum_fn.defvjp(_f_fwd, _f_bwd)
    return _quantum_fn


class JaxQuantumLayer:
    """JAX-compatible quantum layer backed by BURG Q's Rust Adjoint/Param-Shift engine."""

    def __init__(self, qubits: int = 4, circuit: str = "variational", *, n_layers: int = 1, seed: int = 42) -> None:
        jax, jnp = _require_jax()
        self.circuit = _burgq_core.CircuitSpec.from_template(circuit, qubits, n_layers, "angle_ry", "linear", None)
        self._fn = build_jax_quantum_fn(self.circuit, seed=seed)
        key = jax.random.PRNGKey(seed)
        self.weights = jax.random.uniform(key, (self.circuit.num_weights,), minval=-0.2, maxval=0.2, dtype=jnp.float64)

    def __call__(self, x_2d: Any, weights: Any | None = None) -> Any:
        return self._fn(x_2d, self.weights if weights is None else weights)


__all__ = ["JaxQuantumLayer", "build_jax_quantum_fn"]
