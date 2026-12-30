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


__all__ = [
    "CompositeMitigator",
    "ReadoutErrorMitigator",
    "ZeroNoiseExtrapolator",
]
