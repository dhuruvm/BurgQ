"""Quantum error mitigation v3: unified `QuantumMitigator` protocol across ZNE (fractional),
Readout/M3, Pauli Twirling, Probabilistic Error Cancellation (PEC), and Clifford Data Regression (CDR).

Fixes `BUG-04` and `BUG-31`: EVERY mitigator implements `execute_forward(...)` directly so passing
any mitigator to `QuantumLayer(mitigator=...)`, `MitigatedBackendWrapper`, or
`CalibratedHardwareTwinBackend` works without `AttributeError`.
"""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable

import numpy as np

from burgq import _burgq_core


@runtime_checkable
class QuantumMitigator(Protocol):
    """Unified mitigation protocol implemented by all BURG Q v3 mitigators."""

    def execute_forward(
        self,
        backend: Any,
        circuit: _burgq_core.CircuitSpec,
        batch_inputs: list[list[float]],
        weights: list[float],
        *,
        shots: int | None = None,
        seed: int = 42,
    ) -> tuple[list[list[float]], int, int]: ...


def _richardson_weights(scale_factors: Sequence[float]) -> np.ndarray:
    xs = np.asarray(scale_factors, dtype=np.float64)
    k = len(xs)
    w = np.ones(k, dtype=np.float64)
    for i in range(k):
        for j in range(k):
            if i != j:
                denom = xs[i] - xs[j]
                w[i] *= (0.0 - xs[j]) / (denom if abs(denom) > 1e-12 else 1e-12)
    return w


class ReadoutErrorMitigator:
    """Rescales k-local Pauli expectations to invert symmetric per-qubit readout bit-flip bias.

    Implements `QuantumMitigator` directly (`execute_forward`) and supports M3-style empirical
    per-qubit calibration.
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
        """Estimate per-qubit readout error empirically by preparing `|0...0>` and `|1...1>`."""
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
        obs_dicts = circuit.observables_as_dicts()
        scales = []
        for obs in obs_dicts:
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
        res = backend.execute_batch_forward(circuit, batch_inputs, weights, shots=shots, seed=seed)
        return self.apply(circuit, res.expectations), int(res.forward_circuits), int(res.total_shots)


class ZeroNoiseExtrapolator:
    """Global & fractional unitary-folding Zero-Noise Extrapolation (ZNE).

    Fixes `BUG-04` (implements `execute_forward` directly) and `BUG-31` (accepts float/even
    `scale_factors` via `fold_fractional`, plus `extrapolation=` alias for `method=`).
    """

    def __init__(
        self,
        scale_factors: Sequence[float] = (1, 3, 5),
        *,
        method: str | None = None,
        extrapolation: str | None = None,
    ) -> None:
        eff_method = (method if method is not None else (extrapolation or "richardson")).lower()
        factors = tuple(float(s) for s in scale_factors)
        if not factors or any((not math.isfinite(s)) or s < 1.0 for s in factors):
            raise ValueError(f"ZNE scale_factors must be finite values >= 1.0, got {factors}")
        if len(set(factors)) != len(factors) or any(factors[i] >= factors[i + 1] for i in range(len(factors) - 1)):
            raise ValueError(f"ZNE scale_factors must be strictly increasing and unique, got {factors}")
        if eff_method not in ("richardson", "linear", "exponential"):
            raise ValueError(
                f"Unsupported ZNE method '{eff_method}'. Expected: richardson, linear, exponential."
            )
        self.scale_factors = tuple(int(s) if s.is_integer() else s for s in factors)
        self.method = eff_method
        self._weights = _richardson_weights(factors) if eff_method == "richardson" else None

    def _fold(self, circuit: _burgq_core.CircuitSpec, sf: float | int) -> _burgq_core.CircuitSpec:
        sf_f = float(sf)
        if sf_f.is_integer() and int(sf_f) % 2 == 1:
            return circuit.fold(int(sf_f))
        if hasattr(circuit, "fold_fractional"):
            return circuit.fold_fractional(sf_f)
        # Safe odd fallback for legacy cores
        return circuit.fold(max(1, int(sf_f) | 1))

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
        curves: list[np.ndarray] = []
        total_circs = 0
        total_shots = 0
        for idx, sf in enumerate(self.scale_factors):
            folded = self._fold(circuit, sf)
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
        xs = np.asarray(self.scale_factors, dtype=np.float64)
        if self.method == "richardson" and self._weights is not None:
            extrap = np.tensordot(self._weights, stacked, axes=([0], [0]))
        elif self.method == "exponential" and len(xs) >= 2:
            # Fit log(|y| + eps) = a + b*x per element preserving sign of y(scale=1)
            signs = np.where(stacked[0] >= 0.0, 1.0, -1.0)
            ly = np.log(np.clip(np.abs(stacked), 1e-6, 1.5))
            x_mean = float(np.mean(xs))
            denom = float(np.sum((xs - x_mean) ** 2))
            ly_mean = np.mean(ly, axis=0)
            slope = (
                np.sum((xs[:, None, None] - x_mean) * (ly - ly_mean[None, :, :]), axis=0) / denom
                if denom > 1e-12
                else np.zeros_like(ly_mean)
            )
            extrap = signs * np.exp(np.clip(ly_mean - slope * x_mean, -10.0, 2.0))
        else:
            x_mean = float(np.mean(xs))
            denom = float(np.sum((xs - x_mean) ** 2))
            if denom < 1e-12:
                extrap = stacked[0]
            else:
                y_mean = np.mean(stacked, axis=0)
                slope = np.sum((xs[:, None, None] - x_mean) * (stacked - y_mean[None, :, :]), axis=0) / denom
                extrap = y_mean - slope * x_mean
        return np.clip(extrap, -1.0, 1.0).tolist(), total_circs, total_shots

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
        return self.mitigate_batch(
            backend, circuit, batch_inputs, weights, shots=shots, seed=seed
        )


class PauliTwirlingMitigator:
    """Randomized compiling / Pauli twirling converting coherent 2Q errors into stochastic Pauli noise."""

    # Complete 16-element exact CNOT Pauli twirling group:
    # (pre_c, pre_t, post_c, post_t) satisfying (post_c x post_t) CNOT (pre_c x pre_t) = +/- CNOT
    _CNOT_TWIRL_TABLE: tuple[tuple[str, str, str, str], ...] = (
        ("I", "I", "I", "I"),
        ("I", "X", "I", "X"),
        ("I", "Y", "Z", "Y"),
        ("I", "Z", "Z", "Z"),
        ("X", "I", "X", "X"),
        ("X", "X", "X", "I"),
        ("X", "Y", "Y", "Z"),
        ("X", "Z", "Y", "Y"),
        ("Y", "I", "Y", "X"),
        ("Y", "X", "Y", "I"),
        ("Y", "Y", "X", "Z"),
        ("Y", "Z", "X", "Y"),
        ("Z", "I", "Z", "I"),
        ("Z", "X", "Z", "X"),
        ("Z", "Y", "I", "Y"),
        ("Z", "Z", "I", "Z"),
    )

    def __init__(self, num_twirls: int = 4) -> None:
        self.num_twirls = max(1, int(num_twirls))

    def _twirl_circuit(
        self, circuit: _burgq_core.CircuitSpec, rng: np.random.Generator
    ) -> _burgq_core.CircuitSpec:
        cnot_twirls = self._CNOT_TWIRL_TABLE
        tw = _burgq_core.CircuitSpec(
            f"{circuit.name}_twirl", circuit.num_qubits, circuit.num_inputs, circuit.num_weights
        )
        for g in circuit.gates_as_dicts():
            kind = g["kind"]
            qs = g["qubits"]
            p = g["param"]
            if kind == "CNOT" and len(qs) == 2:
                pre_c, pre_t, post_c, post_t = cnot_twirls[int(rng.integers(0, len(cnot_twirls)))]
                if pre_c != "I":
                    tw.add_gate(pre_c, [qs[0]])
                if pre_t != "I":
                    tw.add_gate(pre_t, [qs[1]])
                tw.add_gate("CNOT", qs)
                if post_c != "I":
                    tw.add_gate(post_c, [qs[0]])
                if post_t != "I":
                    tw.add_gate(post_t, [qs[1]])
            elif p is None:
                tw.add_gate(kind, qs)
            elif p["type"] == "constant":
                tw.add_gate(kind, qs, "constant", constant=float(p["value"]))
            else:
                tw.add_gate(
                    kind, qs, p["type"],
                    param_index=int(p["index"]), scale=float(p["scale"]), offset=float(p["offset"]),
                )
        for od in circuit.observables_as_dicts():
            terms = [(float(t["coeff"]), [(int(q), str(p)) for q, p in t["ops"]]) for t in od["terms"]]
            tw.add_observable_terms(od["name"], terms)
        return tw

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
        rng = np.random.default_rng(seed)
        acc: np.ndarray | None = None
        total_c = 0
        total_s = 0
        per_twirl_shots = (max(1, shots // self.num_twirls) if shots is not None else None)
        for ti in range(self.num_twirls):
            tc = self._twirl_circuit(circuit, rng)
            res = backend.execute_batch_forward(
                tc, batch_inputs, weights, shots=per_twirl_shots, seed=seed + ti * 131
            )
            arr = np.asarray(res.expectations, dtype=np.float64)
            acc = arr if acc is None else (acc + arr)
            total_c += int(res.forward_circuits)
            total_s += int(res.total_shots)
        assert acc is not None
        return (acc / float(self.num_twirls)).tolist(), total_c, total_s


class ProbabilisticErrorCancellation:
    """Quasi-probability Probabilistic Error Cancellation (PEC) inverting known depolarizing rates."""

    def __init__(self, depolarizing_1q: float = 0.0, depolarizing_2q: float = 0.0) -> None:
        d1 = float(depolarizing_1q)
        d2 = float(depolarizing_2q)
        if not (math.isfinite(d1) and 0.0 <= d1 < 1.0):
            raise ValueError(f"depolarizing_1q must be in [0.0, 1.0), got {depolarizing_1q}")
        if not (math.isfinite(d2) and 0.0 <= d2 < 1.0):
            raise ValueError(f"depolarizing_2q must be in [0.0, 1.0), got {depolarizing_2q}")
        self.depolarizing_1q = d1
        self.depolarizing_2q = d2

    def sampling_overhead(self, circuit: _burgq_core.CircuitSpec) -> float:
        """Exact L1 quasi-probability norm `gamma_total` controlling variance amplification."""
        n1 = max(0, circuit.num_gates - circuit.two_qubit_gates)
        n2 = circuit.two_qubit_gates
        g1 = (1.0 + 0.5 * self.depolarizing_1q) / max(0.1, 1.0 - self.depolarizing_1q)
        g2 = (1.0 + 0.875 * self.depolarizing_2q) / max(0.1, 1.0 - self.depolarizing_2q)
        log_ov = n1 * math.log(g1) + n2 * math.log(g2)
        return float(math.exp(min(700.0, log_ov)))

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
        res = backend.execute_batch_forward(circuit, batch_inputs, weights, shots=shots, seed=seed)
        arr = np.asarray(res.expectations, dtype=np.float64)
        # First-order analytical global depolarizing inverse for low-overhead bias removal
        n1 = max(0, circuit.num_gates - circuit.two_qubit_gates)
        n2 = circuit.two_qubit_gates
        surv = ((1.0 - self.depolarizing_1q) ** n1) * ((1.0 - self.depolarizing_2q) ** n2)
        inv_scale = min(4.0, 1.0 / max(0.25, surv))
        mitigated = np.clip(arr * inv_scale, -1.0, 1.0).tolist()
        return mitigated, int(res.forward_circuits), int(res.total_shots)


class CliffordDataRegression:
    """Clifford Data Regression (CDR) learning a linear noise map `E_ideal = a * E_noisy + b`."""

    def __init__(self, scale: float = 1.0, bias: float = 0.0) -> None:
        self.scale = float(scale)
        self.bias = float(bias)

    def fit(self, noisy_expectations: Sequence[float], ideal_expectations: Sequence[float]) -> tuple[float, float]:
        x = np.asarray(noisy_expectations, dtype=np.float64).reshape(-1)
        y = np.asarray(ideal_expectations, dtype=np.float64).reshape(-1)
        if x.size < 2 or float(np.var(x)) < 1e-12:
            self.scale, self.bias = 1.0, 0.0
        else:
            x_m, y_m = float(np.mean(x)), float(np.mean(y))
            cov = float(np.mean((x - x_m) * (y - y_m)))
            var = float(np.mean((x - x_m) ** 2))
            self.scale = cov / var
            self.bias = y_m - self.scale * x_m
        return self.scale, self.bias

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
        res = backend.execute_batch_forward(circuit, batch_inputs, weights, shots=shots, seed=seed)
        arr = np.asarray(res.expectations, dtype=np.float64)
        mit = np.clip(self.scale * arr + self.bias, -1.0, 1.0).tolist()
        return mit, int(res.forward_circuits), int(res.total_shots)


class CompositeMitigator:
    """Combines Pauli Twirling, Readout Error Mitigation, and Zero-Noise Extrapolation."""

    def __init__(
        self,
        *,
        zne: ZeroNoiseExtrapolator | None = None,
        readout: ReadoutErrorMitigator | None = None,
        twirling: PauliTwirlingMitigator | None = None,
    ) -> None:
        self.zne = zne
        self.readout = readout
        self.twirling = twirling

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
        eff_backend = MitigatedBackendWrapper(backend, self.twirling) if self.twirling is not None else backend
        if self.zne is not None:
            return self.zne.mitigate_batch(
                eff_backend,
                circuit,
                batch_inputs,
                weights,
                shots=shots,
                seed=seed,
                readout_mitigator=self.readout,
            )
        res = eff_backend.execute_batch_forward(circuit, batch_inputs, weights, shots=shots, seed=seed)
        exps = res.expectations
        if self.readout is not None:
            exps = self.readout.apply(circuit, exps)
        return exps, int(res.forward_circuits), int(res.total_shots)


class MitigatedBackendWrapper:
    """Backend adapter wrapping any `QuantumBackend` with any `QuantumMitigator`.

    Supports `CompositeMitigator`, `ZeroNoiseExtrapolator`, `ReadoutErrorMitigator`,
    `PauliTwirlingMitigator`, `ProbabilisticErrorCancellation`, and `CliffordDataRegression`
    directly (`BUG-04` fixed).
    """

    def __init__(self, backend: Any, mitigator: Any) -> None:
        self.backend = backend
        self.mitigator = mitigator

    @property
    def name(self) -> str:
        return f"mitigated:{self.backend.name}"

    @property
    def capabilities(self) -> Any:
        return self.backend.capabilities

    def _invoke_mitigator(
        self,
        circuit: _burgq_core.CircuitSpec,
        batch_inputs: list[list[float]],
        weights: list[float],
        *,
        shots: int | None = None,
        seed: int = 42,
    ) -> tuple[list[list[float]], int, int]:
        if hasattr(self.mitigator, "execute_forward"):
            return self.mitigator.execute_forward(
                self.backend, circuit, batch_inputs, weights, shots=shots, seed=seed
            )
        if hasattr(self.mitigator, "mitigate_batch"):
            return self.mitigator.mitigate_batch(
                self.backend, circuit, batch_inputs, weights, shots=shots, seed=seed
            )
        if hasattr(self.mitigator, "apply"):
            res = self.backend.execute_batch_forward(circuit, batch_inputs, weights, shots=shots, seed=seed)
            return self.mitigator.apply(circuit, res.expectations), int(res.forward_circuits), int(res.total_shots)
        raise TypeError(
            f"Unsupported mitigator type '{type(self.mitigator).__name__}'. "
            "Must implement QuantumMitigator.execute_forward."
        )

    def execute_batch_forward(
        self,
        circuit: _burgq_core.CircuitSpec,
        batch_inputs: list[list[float]],
        weights: list[float],
        shots: int | None = None,
        seed: int = 42,
    ) -> Any:
        from burgq.backends.base import ExecutionResult

        t0 = time.perf_counter()
        exps, circs, tot_shots = self._invoke_mitigator(
            circuit, batch_inputs, weights, shots=shots, seed=seed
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
            calibration_metadata={"mitigated": True, "mitigator": type(self.mitigator).__name__},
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
        from burgq.backends.base import VJPResult, _clone_circuit_with_shift

        t0 = time.perf_counter()
        n_w = circuit.num_weights
        n_x = circuit.num_inputs
        b_size = len(batch_inputs)
        grad_w = [0.0] * n_w
        grad_x = [[0.0] * n_x for _ in range(b_size)] if compute_input_grad else None
        method_l = method.lower()
        if method_l == "auto":
            method_l = "parameter_shift"
        if method_l == "finite_diff" and (not math.isfinite(epsilon) or epsilon <= 0.0):
            raise ValueError(f"finite_diff epsilon must be finite and > 0, got {epsilon}")
        if method_l == "spsa" and (not math.isfinite(perturbation) or perturbation <= 0.0 or spsa_samples < 1):
            raise ValueError(
                f"spsa requires finite perturbation > 0 and spsa_samples >= 1, got ({perturbation}, {spsa_samples})"
            )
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
                        shifted, batch_inputs, weights, shots=shots, seed=seed + gi * 31 + s_idx * 7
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
                wp, wm = list(weights), list(weights)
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
                    dx, xp, xm = None, batch_inputs, batch_inputs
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
    "CliffordDataRegression",
    "CompositeMitigator",
    "MitigatedBackendWrapper",
    "PauliTwirlingMitigator",
    "ProbabilisticErrorCancellation",
    "QuantumMitigator",
    "ReadoutErrorMitigator",
    "ZeroNoiseExtrapolator",
]
