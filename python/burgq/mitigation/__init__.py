"""Quantum error mitigation: Zero-Noise Extrapolation (ZNE) and Readout Error Mitigation."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from burgq import _burgq_core


def _richardson_weights(scale_factors: Sequence[float]) -> np.ndarray:
    """Compute exact Lagrange / Vandermonde extrapolation coefficients at x = 0."""
    xs = np.asarray(scale_factors, dtype=np.float64)
    k = len(xs)
    w = np.ones(k, dtype=np.float64)
    for i in range(k):
        for j in range(k):
            if i != j:
                w[i] *= (0.0 - xs[j]) / (xs[i] - xs[j])
    return w


class ReadoutErrorMitigator:
    """Rescales k-local Pauli expectations to invert symmetric per-qubit readout bit-flip bias.

    Under symmetric readout error `e_q`, `<P_q>_{noisy} = (1 - 2*e_q) * <P_q>_{ideal}`.
    For a multi-qubit Pauli term acting on subset `S`, the attenuation factor is
    `prod_{q in S} (1 - 2*e_q)`.
    """

    def __init__(self, readout_error: float | Sequence[float] = 0.0) -> None:
        if isinstance(readout_error, (int, float)):
            self._scalar = float(readout_error)
            self._per_qubit: list[float] | None = None
        else:
            self._scalar = 0.0
            self._per_qubit = [float(e) for e in readout_error]

    def calibrate(
        self,
        backend: Any,
        num_qubits: int,
        *,
        shots: int = 2048,
        seed: int = 42,
    ) -> list[float]:
        """Estimate per-qubit readout error empirically by preparing |0...0> and |1...1>."""
        c0 = _burgq_core.CircuitSpec("cal_0", num_qubits, 0, 0)
        c1 = _burgq_core.CircuitSpec("cal_1", num_qubits, 0, 0)
        for q in range(num_qubits):
            c1.add_gate("X", [q])
            c0.add_observable(f"Z{q}")
            c1.add_observable(f"Z{q}")

        r0 = backend.execute_batch_forward(c0, [[]], [], shots=shots, seed=seed).expectations[0]
        r1 = backend.execute_batch_forward(c1, [[]], [], shots=shots, seed=seed + 1).expectations[0]
        errs = []
        for q in range(num_qubits):
            # p(1|0) = (1 - <Z>_0)/2, p(0|1) = (1 + <Z>_1)/2
            e0 = max(0.0, (1.0 - float(r0[q])) * 0.5)
            e1 = max(0.0, (1.0 + float(r1[q])) * 0.5)
            errs.append(min(0.45, 0.5 * (e0 + e1)))
        self._per_qubit = errs
        return errs

    def _error_for_qubit(self, q: int) -> float:
        if self._per_qubit is not None and q < len(self._per_qubit):
            return self._per_qubit[q]
        return self._scalar

    def apply(
        self,
        circuit: _burgq_core.CircuitSpec,
        expectations: list[list[float]],
    ) -> list[list[float]]:
        """Invert readout attenuation on a batch of observable expectation vectors."""
        obs_dicts = circuit.observables_as_dicts()
        scales = []
        for obs in obs_dicts:
            # Exact for single-term Pauli observables; weighted average factor for sums
            num = 0.0
            den = 0.0
            for term in obs["terms"]:
                coeff = abs(float(term["coeff"]))
                factor = 1.0
                for q, _ in term["ops"]:
                    factor *= max(0.1, 1.0 - 2.0 * self._error_for_qubit(int(q)))
                num += coeff * factor
                den += coeff
            scales.append(den / num if num > 0 else 1.0)
        return [
            [float(np.clip(val * sc, -1.0, 1.0)) for val, sc in zip(row, scales)]
            for row in expectations
        ]


class ZeroNoiseExtrapolator:
    """Global unitary-folding Zero-Noise Extrapolation (ZNE) for noisy simulators and QPUs."""

    def __init__(
        self,
        scale_factors: Sequence[int] = (1, 3, 5),
        *,
        method: str = "richardson",
    ) -> None:
        factors = tuple(int(s) for s in scale_factors)
        if not factors or any(s <= 0 or s % 2 == 0 for s in factors):
            raise ValueError(f"ZNE scale_factors must be positive odd integers, got {factors}")
        if method not in ("richardson", "linear"):
            raise ValueError(f"Unsupported ZNE method '{method}'. Expected: richardson, linear.")
        self.scale_factors = factors
        self.method = method
        self._weights = _richardson_weights(factors) if method == "richardson" else None

    def mitigate_batch(
        self,
        backend: Any,
        circuit: _burgq_core.CircuitSpec,
        batch_inputs: list[list[float]],
        weights: list[float],
        *,
        shots: int | None = None,
        seed: int = 42,
        readout_mitigator: ReadoutErrorMitigator | None = None,
    ) -> tuple[list[list[float]], int, int]:
        """Execute folded circuits across `scale_factors` and extrapolate to zero noise.

        Returns `(mitigated_expectations, total_circuits, total_shots)`.
        """
        curves: list[np.ndarray] = []
        total_circs = 0
        total_shots = 0
        for idx, sf in enumerate(self.scale_factors):
            folded = circuit.fold(sf)
            res = backend.execute_batch_forward(
                folded,
                batch_inputs,
                weights,
                shots=shots,
                seed=seed + idx * 97,
            )
            exps = res.expectations
            if readout_mitigator is not None:
                exps = readout_mitigator.apply(circuit, exps)
            curves.append(np.asarray(exps, dtype=np.float64))
            total_circs += int(res.forward_circuits)
            total_shots += int(res.total_shots)

        stacked = np.stack(curves, axis=0)  # (K, B, M)
        if self.method == "richardson" and self._weights is not None:
            extrap = np.tensordot(self._weights, stacked, axes=([0], [0]))
        else:
            xs = np.asarray(self.scale_factors, dtype=np.float64)
            x_mean = float(np.mean(xs))
            denom = float(np.sum((xs - x_mean) ** 2))
            if denom < 1e-12:
                extrap = stacked[0]
            else:
                y_mean = np.mean(stacked, axis=0)
                slope = np.sum((xs[:, None, None] - x_mean) * (stacked - y_mean[None, :, :]), axis=0) / denom
                extrap = y_mean - slope * x_mean

        mitigated = np.clip(extrap, -1.0, 1.0).tolist()
        return mitigated, total_circs, total_shots


class CompositeMitigator:
    """Combines Readout Error Mitigation with Zero-Noise Extrapolation."""

    def __init__(
        self,
        *,
        zne: ZeroNoiseExtrapolator | None = None,
        readout: ReadoutErrorMitigator | None = None,
    ) -> None:
        self.zne = zne
        self.readout = readout

    def execute_forward(
        self,
        backend: Any,
        circuit: _burgq_core.CircuitSpec,
        batch_inputs: list[list[float]],
        weights: list[float],
        *,
        shots: int | None = None,
        seed: int = 42,
    ) -> tuple[list[list[float]], int, int]:
        if self.zne is not None:
            return self.zne.mitigate_batch(
                backend,
                circuit,
                batch_inputs,
                weights,
                shots=shots,
                seed=seed,
                readout_mitigator=self.readout,
            )
        res = backend.execute_batch_forward(circuit, batch_inputs, weights, shots=shots, seed=seed)
        exps = res.expectations
        if self.readout is not None:
            exps = self.readout.apply(circuit, exps)
        return exps, int(res.forward_circuits), int(res.total_shots)


class MitigatedBackendWrapper:
    """Backend adapter wrapping a base QuantumBackend with a CompositeMitigator/ZNE/Readout.

    Ensures both forward AND backward (parameter-shift / SPSA / finite-diff) passes
    route through the exact same mitigated expectation channel so VJP gradients are
    mathematically consistent with the mitigated forward pass (resolving F-04).
    """

    def __init__(self, backend: Any, mitigator: Any) -> None:
        from burgq.backends.base import QuantumBackend  # local import avoids cycles

        self._base_cls = QuantumBackend
        self.backend = backend
        self.mitigator = mitigator

    @property
    def name(self) -> str:
        return f"mitigated:{self.backend.name}"

    @property
    def capabilities(self) -> Any:
        return self.backend.capabilities

    def execute_batch_forward(
        self,
        circuit: _burgq_core.CircuitSpec,
        batch_inputs: list[list[float]],
        weights: list[float],
        shots: int | None = None,
        seed: int = 42,
    ) -> Any:
        import time

        from burgq.backends.base import ExecutionResult

        t0 = time.perf_counter()
        exps, circs, tot_shots = self.mitigator.execute_forward(
            self.backend, circuit, batch_inputs, weights, shots=shots, seed=seed
        )
        elapsed_us = int((time.perf_counter() - t0) * 1_000_000)
        return ExecutionResult(
            expectations=exps,
            forward_circuits=circs,
            backward_circuits=0,
            total_shots=tot_shots,
            circuit_depth=circuit.depth,
            two_qubit_gates=circuit.two_qubit_gates,
            execution_time_us=elapsed_us,
            backend_name=self.name,
            is_hardware=bool(self.backend.capabilities.is_hardware),
            noise_active=bool(self.backend.capabilities.is_noisy_simulator),
            qwc_groups=max(1, len(circuit.qwc_groups())),
            calibration_metadata={"mitigated": True},
        )

    def execute_batch_vjp(
        self,
        circuit: _burgq_core.CircuitSpec,
        batch_inputs: list[list[float]],
        weights: list[float],
        grad_outputs: list[list[float]],
        method: str = "parameter_shift",
        compute_input_grad: bool = True,
        shots: int | None = None,
        seed: int = 42,
        epsilon: float = 1e-6,
        perturbation: float = 0.05,
        spsa_samples: int = 4,
    ) -> Any:
        """Compute VJP by routing every shifted evaluation through `self.execute_batch_forward`."""
        import math
        import time

        from burgq.backends.base import VJPResult, _clone_circuit_with_shift

        t0 = time.perf_counter()
        n_w = circuit.num_weights
        n_x = circuit.num_inputs
        b_size = len(batch_inputs)
        grad_w = [0.0] * n_w
        grad_x = [[0.0] * n_x for _ in range(b_size)] if compute_input_grad else None
        method_l = method.lower()
        backward_circuits = 0
        total_shots = 0

        if method_l == "parameter_shift":
            gates = circuit.gates_as_dicts()
            c_pos_1 = (math.sqrt(2.0) + 1.0) / (4.0 * math.sqrt(2.0))
            c_pos_2 = -(math.sqrt(2.0) - 1.0) / (4.0 * math.sqrt(2.0))
            for gi, gate in enumerate(gates):
                param = gate["param"]
                if param is None or param["type"] == "constant":
                    continue
                is_weight = param["type"] == "weight"
                if not is_weight and not compute_input_grad:
                    continue
                scale = float(param["scale"])
                p_idx = int(param["index"])
                kind = gate["kind"]
                if kind in ("Rx", "Ry", "Rz", "Rxx", "Ryy", "Rzz"):
                    shifts = [(math.pi / 2.0, 0.5), (-math.pi / 2.0, -0.5)]
                elif kind in ("CRx", "CRy", "CRz"):
                    shifts = [
                        (math.pi / 2.0, c_pos_1),
                        (-math.pi / 2.0, -c_pos_1),
                        (3.0 * math.pi / 2.0, c_pos_2),
                        (-3.0 * math.pi / 2.0, -c_pos_2),
                    ]
                else:
                    raise ValueError(f"Gate '{kind}' is not supported by parameter_shift")
                for s_idx, (delta, coeff) in enumerate(shifts):
                    shifted = _clone_circuit_with_shift(circuit, gi, delta)
                    res = self.execute_batch_forward(
                        shifted,
                        batch_inputs,
                        weights,
                        shots=shots,
                        seed=seed + gi * 31 + s_idx * 7,
                    )
                    backward_circuits += res.forward_circuits
                    total_shots += res.total_shots
                    for bi in range(b_size):
                        dot_val = sum(
                            res.expectations[bi][oi] * grad_outputs[bi][oi]
                            for oi in range(len(grad_outputs[bi]))
                        )
                        contrib = coeff * scale * dot_val
                        if is_weight:
                            grad_w[p_idx] += contrib
                        elif grad_x is not None:
                            grad_x[bi][p_idx] += contrib
        elif method_l == "finite_diff":
            for j in range(n_w):
                wp = list(weights)
                wm = list(weights)
                wp[j] += epsilon
                wm[j] -= epsilon
                rp = self.execute_batch_forward(circuit, batch_inputs, wp, shots=shots, seed=seed + j * 2 + 1)
                rm = self.execute_batch_forward(circuit, batch_inputs, wm, shots=shots, seed=seed + j * 2 + 2)
                backward_circuits += rp.forward_circuits + rm.forward_circuits
                total_shots += rp.total_shots + rm.total_shots
                for bi in range(b_size):
                    fp = sum(rp.expectations[bi][o] * grad_outputs[bi][o] for o in range(len(grad_outputs[bi])))
                    fm = sum(rm.expectations[bi][o] * grad_outputs[bi][o] for o in range(len(grad_outputs[bi])))
                    grad_w[j] += (fp - fm) / (2.0 * epsilon)
            if compute_input_grad and grad_x is not None:
                for k in range(n_x):
                    xp = [list(r) for r in batch_inputs]
                    xm = [list(r) for r in batch_inputs]
                    for bi in range(b_size):
                        xp[bi][k] += epsilon
                        xm[bi][k] -= epsilon
                    rp = self.execute_batch_forward(circuit, xp, weights, shots=shots, seed=seed + 5000 + k * 2 + 1)
                    rm = self.execute_batch_forward(circuit, xm, weights, shots=shots, seed=seed + 5000 + k * 2 + 2)
                    backward_circuits += rp.forward_circuits + rm.forward_circuits
                    total_shots += rp.total_shots + rm.total_shots
                    for bi in range(b_size):
                        fp = sum(rp.expectations[bi][o] * grad_outputs[bi][o] for o in range(len(grad_outputs[bi])))
                        fm = sum(rm.expectations[bi][o] * grad_outputs[bi][o] for o in range(len(grad_outputs[bi])))
                        grad_x[bi][k] = (fp - fm) / (2.0 * epsilon)
        elif method_l == "spsa":
            rng = np.random.default_rng(seed)
            for s in range(max(1, spsa_samples)):
                dw = rng.choice([-1.0, 1.0], size=n_w).tolist()
                wp = [w + perturbation * d for w, d in zip(weights, dw)]
                wm = [w - perturbation * d for w, d in zip(weights, dw)]
                if compute_input_grad:
                    dx = rng.choice([-1.0, 1.0], size=(b_size, n_x)).tolist()
                    xp = [[batch_inputs[b][k] + perturbation * dx[b][k] for k in range(n_x)] for b in range(b_size)]
                    xm = [[batch_inputs[b][k] - perturbation * dx[b][k] for k in range(n_x)] for b in range(b_size)]
                else:
                    dx = None
                    xp = batch_inputs
                    xm = batch_inputs
                rp = self.execute_batch_forward(circuit, xp, wp, shots=shots, seed=seed + s * 2 + 1)
                rm = self.execute_batch_forward(circuit, xm, wm, shots=shots, seed=seed + s * 2 + 2)
                backward_circuits += rp.forward_circuits + rm.forward_circuits
                total_shots += rp.total_shots + rm.total_shots
                for bi in range(b_size):
                    fp = sum(rp.expectations[bi][o] * grad_outputs[bi][o] for o in range(len(grad_outputs[bi])))
                    fm = sum(rm.expectations[bi][o] * grad_outputs[bi][o] for o in range(len(grad_outputs[bi])))
                    coeff = (fp - fm) / (2.0 * perturbation * max(1, spsa_samples))
                    for j in range(n_w):
                        grad_w[j] += coeff * dw[j]
                    if compute_input_grad and grad_x is not None and dx is not None:
                        for k in range(n_x):
                            grad_x[bi][k] += coeff * dx[bi][k]
        else:
            raise ValueError(
                f"MitigatedBackendWrapper does not support gradient method '{method}'. "
                "Supported: parameter_shift, finite_diff, spsa."
            )

        elapsed_us = int((time.perf_counter() - t0) * 1_000_000)
        return VJPResult(
            grad_weights=grad_w,
            grad_inputs=grad_x,
            backward_circuits=backward_circuits,
            total_shots=total_shots,
            execution_time_us=elapsed_us,
            backend_name=self.name,
        )


__all__ = [
    "CompositeMitigator",
    "MitigatedBackendWrapper",
    "ReadoutErrorMitigator",
    "ZeroNoiseExtrapolator",
]
