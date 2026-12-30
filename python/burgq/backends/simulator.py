"""High-performance Rust-backed exact statevector, shot, and Kraus noisy simulators."""

from __future__ import annotations

from burgq import _burgq_core
from burgq.backends.base import BackendCapabilities, ExecutionResult, QuantumBackend, VJPResult

_UNSET: object = object()


class RustSimulatorBackend(QuantumBackend):
    """Exact statevector & deterministic QWC shot simulator executed in Rust with Rayon."""

    def __init__(self, name: str = "rust_simulator") -> None:
        self._name = name
        info = _burgq_core.rust_core_info()
        self._caps = BackendCapabilities(
            name=name,
            provider="burgq_rust",
            max_qubits=int(info["max_simulator_qubits"]),
            supports_statevector=True,
            supports_shots=True,
            supports_noise=False,
            supports_adjoint=True,
            supports_parameter_shift=True,
            supports_spsa=True,
            is_hardware=False,
            is_noisy_simulator=False,
            target_profile="unrestricted_statevector",
        )

    @property
    def name(self) -> str:
        return self._name

    @property
    def capabilities(self) -> BackendCapabilities:
        return self._caps

    def execute_batch_forward(
        self,
        circuit: _burgq_core.CircuitSpec,
        batch_inputs: list[list[float]],
        weights: list[float],
        shots: int | None = None,
        seed: int = 42,
    ) -> ExecutionResult:
        exps, meta = _burgq_core.run_batch_forward(
            circuit,
            batch_inputs,
            weights,
            shots=shots,
            noise=None,
            seed=int(seed),
        )
        return ExecutionResult(
            expectations=exps,
            forward_circuits=meta.forward_circuits,
            backward_circuits=meta.backward_circuits,
            total_shots=meta.total_shots,
            circuit_depth=meta.circuit_depth,
            two_qubit_gates=meta.two_qubit_gates,
            execution_time_us=meta.execution_time_us,
            backend_name=self._name,
            is_hardware=False,
            noise_active=meta.noise_active,
            qwc_groups=meta.qwc_groups,
        )

    def execute_batch_vjp(
        self,
        circuit: _burgq_core.CircuitSpec,
        batch_inputs: list[list[float]],
        weights: list[float],
        grad_outputs: list[list[float]],
        method: str = "adjoint",
        compute_input_grad: bool = True,
        shots: int | None = None,
        seed: int = 42,
        epsilon: float = 1e-6,
        perturbation: float = 0.05,
        spsa_samples: int = 4,
    ) -> VJPResult:
        resolved = method.lower()
        if resolved == "auto":
            resolved = "adjoint" if shots is None else "parameter_shift"
        gw, gx, meta = _burgq_core.run_batch_vjp(
            circuit,
            batch_inputs,
            weights,
            grad_outputs,
            method=resolved,
            compute_input_grad=compute_input_grad,
            shots=shots,
            noise=None,
            seed=int(seed),
            epsilon=float(epsilon),
            perturbation=float(perturbation),
            spsa_samples=int(spsa_samples),
        )
        return VJPResult(
            grad_weights=gw,
            grad_inputs=gx,
            backward_circuits=meta.backward_circuits,
            total_shots=meta.total_shots,
            execution_time_us=meta.execution_time_us,
            backend_name=self._name,
        )


class NoisySimulatorBackend(QuantumBackend):
    """Kraus density-matrix (<=8 qubits) and Monte Carlo trajectory (>8 qubits) noisy simulator."""

    def __init__(
        self,
        depolarizing_1q: float = 1e-3,
        depolarizing_2q: float = 1e-2,
        phase_damping: float = 2e-3,
        amplitude_damping: float = 1e-3,
        readout_error: float = 1.5e-2,
        default_shots: int | None = 1024,
        name: str = "noisy_simulator",
    ) -> None:
        self._name = name
        self.noise_config = _burgq_core.NoiseConfig(
            depolarizing_1q=depolarizing_1q,
            depolarizing_2q=depolarizing_2q,
            phase_damping=phase_damping,
            amplitude_damping=amplitude_damping,
            readout_error=readout_error,
        )
        self.default_shots = default_shots
        info = _burgq_core.rust_core_info()
        self._caps = BackendCapabilities(
            name=name,
            provider="burgq_rust_kraus",
            max_qubits=int(info["max_simulator_qubits"]),
            supports_statevector=False,
            supports_shots=True,
            supports_noise=True,
            supports_adjoint=False,
            supports_parameter_shift=True,
            supports_spsa=True,
            is_hardware=False,
            is_noisy_simulator=True,
            target_profile="density_matrix_and_trajectories",
        )

    @classmethod
    def superconducting_preset(cls, shots: int | None = 1024) -> NoisySimulatorBackend:
        """Preset approximating typical NISQ superconducting gate and readout error rates."""
        return cls(
            depolarizing_1q=1.5e-3,
            depolarizing_2q=1.2e-2,
            phase_damping=2.5e-3,
            amplitude_damping=1.5e-3,
            readout_error=2.0e-2,
            default_shots=shots,
            name="noisy_superconducting",
        )

    @classmethod
    def trapped_ion_preset(cls, shots: int | None = 1024) -> NoisySimulatorBackend:
        """Preset approximating typical trapped-ion gate and readout error rates."""
        return cls(
            depolarizing_1q=3e-4,
            depolarizing_2q=3e-3,
            phase_damping=5e-4,
            amplitude_damping=2e-4,
            readout_error=4e-3,
            default_shots=shots,
            name="noisy_trapped_ion",
        )

    @property
    def name(self) -> str:
        return self._name

    @property
    def capabilities(self) -> BackendCapabilities:
        return self._caps

    def execute_batch_forward(
        self,
        circuit: _burgq_core.CircuitSpec,
        batch_inputs: list[list[float]],
        weights: list[float],
        shots: int | None | object = _UNSET,
        seed: int = 42,
    ) -> ExecutionResult:
        eff_shots = self.default_shots if shots is _UNSET else shots  # type: ignore[assignment]
        exps, meta = _burgq_core.run_batch_forward(
            circuit,
            batch_inputs,
            weights,
            shots=eff_shots,
            noise=self.noise_config,
            seed=int(seed),
        )
        return ExecutionResult(
            expectations=exps,
            forward_circuits=meta.forward_circuits,
            backward_circuits=meta.backward_circuits,
            total_shots=meta.total_shots,
            circuit_depth=meta.circuit_depth,
            two_qubit_gates=meta.two_qubit_gates,
            execution_time_us=meta.execution_time_us,
            backend_name=self._name,
            is_hardware=False,
            noise_active=meta.noise_active,
            qwc_groups=meta.qwc_groups,
        )

    def execute_batch_vjp(
        self,
        circuit: _burgq_core.CircuitSpec,
        batch_inputs: list[list[float]],
        weights: list[float],
        grad_outputs: list[list[float]],
        method: str = "parameter_shift",
        compute_input_grad: bool = True,
        shots: int | None | object = _UNSET,
        seed: int = 42,
        epsilon: float = 1e-6,
        perturbation: float = 0.05,
        spsa_samples: int = 4,
    ) -> VJPResult:
        eff_shots = self.default_shots if shots is _UNSET else shots  # type: ignore[assignment]
        resolved = "parameter_shift" if method.lower() == "auto" else method.lower()
        gw, gx, meta = _burgq_core.run_batch_vjp(
            circuit,
            batch_inputs,
            weights,
            grad_outputs,
            method=resolved,
            compute_input_grad=compute_input_grad,
            shots=eff_shots,
            noise=self.noise_config,
            seed=int(seed),
            epsilon=float(epsilon),
            perturbation=float(perturbation),
            spsa_samples=int(spsa_samples),
        )
        return VJPResult(
            grad_weights=gw,
            grad_inputs=gx,
            backward_circuits=meta.backward_circuits,
            total_shots=meta.total_shots,
            execution_time_us=meta.execution_time_us,
            backend_name=self._name,
        )


class CliffordSimulatorBackend(QuantumBackend):
    """Pure-Rust Aaronson-Gottesman stabilizer tableau simulator (`1..=2048` qubits).

    Executes Clifford-only circuits (`H, S, Sdg, X, Y, Z, CNOT, CZ, SWAP`) in polynomial time
    (`O(n^2)` memory, `O(n)` per gate) and rejects non-Clifford gates honestly.
    """

    def __init__(self, name: str = "clifford_simulator") -> None:
        self._name = name
        info = _burgq_core.rust_core_info()
        self._caps = BackendCapabilities(
            name=name,
            provider="burgq_rust_clifford",
            max_qubits=int(info.get("max_clifford_qubits", 2048)),
            supports_statevector=False,
            supports_shots=False,
            supports_noise=False,
            supports_adjoint=False,
            supports_parameter_shift=False,
            supports_spsa=False,
            is_hardware=False,
            is_noisy_simulator=False,
            target_profile="stabilizer_tableau_2048q",
        )

    @property
    def name(self) -> str:
        return self._name

    @property
    def capabilities(self) -> BackendCapabilities:
        return self._caps

    def execute_batch_forward(
        self,
        circuit: _burgq_core.CircuitSpec,
        batch_inputs: list[list[float]],
        weights: list[float],
        shots: int | None = None,
        seed: int = 42,
    ) -> ExecutionResult:
        del weights, shots, seed
        exps, meta = _burgq_core.run_clifford_forward(circuit)
        n_batch = max(1, len(batch_inputs))
        return ExecutionResult(
            expectations=[list(exps) for _ in range(n_batch)],
            forward_circuits=meta.forward_circuits,
            backward_circuits=0,
            total_shots=0,
            circuit_depth=meta.circuit_depth,
            two_qubit_gates=meta.two_qubit_gates,
            execution_time_us=meta.execution_time_us,
            backend_name=self._name,
            is_hardware=False,
            noise_active=False,
            qwc_groups=meta.qwc_groups,
        )
