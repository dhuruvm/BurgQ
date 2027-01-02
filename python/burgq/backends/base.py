"""Abstract interfaces and capability descriptors for BURG Q quantum backends."""

from __future__ import annotations

import abc
import dataclasses
from typing import Any

from burgq import _burgq_core


@dataclasses.dataclass(frozen=True)
class BackendCapabilities:
    """Explicit capability metadata declared by every backend adapter."""

    name: str
    provider: str
    max_qubits: int
    supports_statevector: bool
    supports_shots: bool
    supports_noise: bool
    supports_adjoint: bool
    supports_parameter_shift: bool
    supports_spsa: bool
    is_hardware: bool
    is_noisy_simulator: bool
    target_profile: str

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclasses.dataclass(frozen=True)
class HardwareAuthStatus:
    """Transparent credential check status for live cloud QPU adapters."""

    authenticated: bool
    provider: str
    reason: str
    account_hint: str = ""

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclasses.dataclass
class ExecutionResult:
    """Standardized output and telemetry returned by every quantum backend."""

    expectations: list[list[float]]
    forward_circuits: int
    backward_circuits: int
    total_shots: int
    circuit_depth: int
    two_qubit_gates: int
    execution_time_us: int
    backend_name: str
    is_hardware: bool
    noise_active: bool = False
    qwc_groups: int = 1
    std_errors: list[list[float]] | None = None
    job_id: str | None = None
    calibration_metadata: dict[str, Any] = dataclasses.field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclasses.dataclass
class VJPResult:
    """Vector-Jacobian product returned by a backend backward pass."""

    grad_weights: list[float]
    grad_inputs: list[list[float]] | None
    backward_circuits: int
    total_shots: int
    execution_time_us: int
    backend_name: str


class QuantumBackend(abc.ABC):
    """Unified execution contract for simulators, Q#, and real QPU adapters."""

    @property
    @abc.abstractmethod
    def name(self) -> str:
        """Canonical backend name."""

    @property
    @abc.abstractmethod
    def capabilities(self) -> BackendCapabilities:
        """Declared capabilities and limits."""

    @abc.abstractmethod
    def execute_batch_forward(
        self,
        circuit: _burgq_core.CircuitSpec,
        batch_inputs: list[list[float]],
        weights: list[float],
        shots: int | None = None,
        seed: int = 42,
    ) -> ExecutionResult:
        """Evaluate observable expectation values for a batch of inputs."""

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
    ) -> VJPResult:
        """Generic backend-agnostic VJP implementation supporting parameter-shift,
        4-term controlled rotation shift, SPSA, and central finite differences.
        High-performance backends (like RustSimulatorBackend) override this method.
        """
        import math
        import time

        t0 = time.perf_counter()
        n_w = circuit.num_weights
        n_x = circuit.num_inputs
        b_size = len(batch_inputs)
        if len(grad_outputs) != b_size:
            raise ValueError(
                f"grad_outputs batch size ({len(grad_outputs)}) != batch_inputs size ({b_size})"
            )
        if not math.isfinite(epsilon) or float(epsilon) <= 0.0:
            raise ValueError(f"epsilon must be finite and > 0, got {epsilon}")
        if not math.isfinite(perturbation) or float(perturbation) <= 0.0:
            raise ValueError(f"perturbation must be finite and > 0, got {perturbation}")
        if int(spsa_samples) < 1:
            raise ValueError(f"spsa_samples must be >= 1, got {spsa_samples}")
        grad_w = [0.0] * n_w
        grad_x = [[0.0] * n_x for _ in range(b_size)] if compute_input_grad else None
        method_l = method.lower()
        if method_l == "auto":
            method_l = "parameter_shift"
        if b_size == 0:
            return VJPResult(
                grad_weights=grad_w,
                grad_inputs=grad_x,
                backward_circuits=0,
                total_shots=0,
                execution_time_us=0,
                backend_name=self.name,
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
            import numpy as np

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
                f"Backend '{self.name}' does not support gradient method '{method}'. "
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


def _clone_circuit_with_shift(
    circuit: _burgq_core.CircuitSpec,
    gate_index: int,
    delta: float,
) -> _burgq_core.CircuitSpec:
    """Create a shifted CircuitSpec by offsetting a single gate's parameter expression."""
    cloned = _burgq_core.CircuitSpec(
        circuit.name,
        circuit.num_qubits,
        circuit.num_inputs,
        circuit.num_weights,
    )
    for gi, gate in enumerate(circuit.gates_as_dicts()):
        param = gate["param"]
        if param is None:
            cloned.add_gate(gate["kind"], gate["qubits"])
        elif param["type"] == "constant":
            val = float(param["value"]) + (delta if gi == gate_index else 0.0)
            cloned.add_gate(gate["kind"], gate["qubits"], "constant", constant=val)
        else:
            off = float(param["offset"]) + (delta if gi == gate_index else 0.0)
            cloned.add_gate(
                gate["kind"],
                gate["qubits"],
                param["type"],
                param_index=int(param["index"]),
                scale=float(param["scale"]),
                offset=off,
            )
    for obs in circuit.observables_as_dicts():
        terms = [(float(t["coeff"]), [(int(q), str(p)) for q, p in t["ops"]]) for t in obs["terms"]]
        cloned.add_observable_terms(obs["name"], terms)
    return cloned
