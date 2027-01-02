"""Calibrated offline hardware digital twin combining ISA routing, Kraus noise, and mitigation."""

from __future__ import annotations

from collections import OrderedDict
import hashlib
import time
from typing import Any

from burgq import _burgq_core
from burgq.backends.base import BackendCapabilities, ExecutionResult, QuantumBackend
from burgq.backends.ibm_hardware import circuit_spec_to_qiskit
from burgq.backends.simulator import NoisySimulatorBackend
from burgq.errors import BackendUnavailableError


def _qiskit_isa_to_burgq(isa_qc: Any, mapped_obs: list[Any], name: str) -> _burgq_core.CircuitSpec:
    """Convert a Qiskit ISA circuit (basis `rx, ry, rz, cx`) and mapped observables to CircuitSpec."""
    n_q = int(isa_qc.num_qubits)
    spec = _burgq_core.CircuitSpec(f"{name}_isa", n_q, 0, 0)
    qubit_map = {q: idx for idx, q in enumerate(isa_qc.qubits)}
    for instr in isa_qc.data:
        op_name = instr.operation.name.lower()
        qs = [qubit_map[q] for q in instr.qubits]
        params = [float(p) for p in instr.operation.params]
        if op_name in ("id", "barrier", "reset"):
            continue
        elif op_name == "rx":
            spec.add_gate("Rx", qs, "constant", constant=params[0])
        elif op_name == "ry":
            spec.add_gate("Ry", qs, "constant", constant=params[0])
        elif op_name == "rz":
            spec.add_gate("Rz", qs, "constant", constant=params[0])
        elif op_name == "cx":
            spec.add_gate("CNOT", qs)
        elif op_name == "cz":
            spec.add_gate("CZ", qs)
        elif op_name == "swap":
            spec.add_gate("SWAP", qs)
        elif op_name == "h":
            spec.add_gate("H", qs)
        elif op_name == "x":
            spec.add_gate("X", qs)
        elif op_name == "y":
            spec.add_gate("Y", qs)
        elif op_name == "z":
            spec.add_gate("Z", qs)
        elif op_name == "s":
            spec.add_gate("S", qs)
        elif op_name == "sdg":
            spec.add_gate("Sdg", qs)
        elif op_name == "t":
            spec.add_gate("T", qs)
        elif op_name == "tdg":
            spec.add_gate("Tdg", qs)
        elif op_name == "rzz":
            spec.add_gate("Rzz", qs, "constant", constant=params[0])
        elif op_name == "rxx":
            spec.add_gate("Rxx", qs, "constant", constant=params[0])
        elif op_name == "ryy":
            spec.add_gate("Ryy", qs, "constant", constant=params[0])
        elif op_name == "crx":
            spec.add_gate("CRx", qs, "constant", constant=params[0])
        elif op_name == "cry":
            spec.add_gate("CRy", qs, "constant", constant=params[0])
        elif op_name == "crz":
            spec.add_gate("CRz", qs, "constant", constant=params[0])
        else:
            raise ValueError(f"Unsupported ISA gate '{op_name}' in hardware twin")

    for oi, obs in enumerate(mapped_obs):
        terms = []
        for pauli_str, coeff in obs.to_list():
            ops = []
            # Qiskit Pauli string is big-endian (rightmost char is qubit 0)
            for q_rev, ch in enumerate(reversed(pauli_str)):
                if ch != "I":
                    ops.append((q_rev, ch))
            terms.append((float(coeff.real), ops))
        spec.add_observable_terms(f"obs_{oi}", terms)
    return spec


class CalibratedHardwareTwinBackend(QuantumBackend):
    """Offline digital twin coupling Qiskit ISA topology routing with Rust Kraus noise simulation.

    Explicitly marks `is_hardware=False` and `is_noisy_simulator=True` so simulation results
    are never misrepresented as physical QPU execution.
    """

    def __init__(
        self,
        *,
        num_qubits: int = 5,
        coupling_map: list[tuple[int, int]] | None = None,
        depolarizing_1q: float = 1.5e-3,
        depolarizing_2q: float = 1.2e-2,
        phase_damping: float = 2.5e-3,
        amplitude_damping: float = 1.5e-3,
        readout_error: float = 2.0e-2,
        default_shots: int | None = None,
        optimization_level: int = 2,
        mitigator: Any | None = None,
        router: str = "rust_sabre",
        name: str = "hardware_twin",
    ) -> None:
        self._name = name
        self.num_qubits = int(num_qubits)
        self.coupling_map = coupling_map or [(i, i + 1) for i in range(self.num_qubits - 1)]
        self.optimization_level = int(optimization_level)
        self.default_shots = default_shots
        self.mitigator = mitigator
        self.router = router.lower()
        self._route_cache: OrderedDict[tuple[Any, ...], _burgq_core.CircuitSpec] = OrderedDict()
        self._noisy = NoisySimulatorBackend(
            depolarizing_1q=depolarizing_1q,
            depolarizing_2q=depolarizing_2q,
            phase_damping=phase_damping,
            amplitude_damping=amplitude_damping,
            readout_error=readout_error,
            default_shots=default_shots,
            name=f"{name}_kraus",
        )
        self._caps = BackendCapabilities(
            name=name,
            provider="burgq_hardware_twin",
            max_qubits=self.num_qubits,
            supports_statevector=False,
            supports_shots=True,
            supports_noise=True,
            supports_adjoint=False,
            supports_parameter_shift=True,
            supports_spsa=True,
            is_hardware=False,
            is_noisy_simulator=True,
            target_profile="isa_routed_kraus_twin",
        )

    @property
    def name(self) -> str:
        return self._name

    @property
    def capabilities(self) -> BackendCapabilities:
        return self._caps

    def _get_or_route_sabre(self, circuit: _burgq_core.CircuitSpec, n_phys: int) -> _burgq_core.CircuitSpec:
        """Route circuit onto physical topology using a full structural BHIR hash cache key."""
        bhir_digest = hashlib.blake2b(
            circuit.to_bhir_json("parameter_shift", self._name).encode("utf-8"),
            digest_size=16,
        ).hexdigest()
        rkey = (bhir_digest, n_phys, tuple(self.coupling_map))
        cached = self._route_cache.get(rkey)
        if cached is not None:
            self._route_cache.move_to_end(rkey)
            return cached
        routed_spec, _layout = circuit.route_sabre(
            n_phys,
            [(int(u), int(v)) for u, v in self.coupling_map],
        )
        self._route_cache[rkey] = routed_spec
        while len(self._route_cache) > 256:
            self._route_cache.popitem(last=False)
        return routed_spec

    def execute_batch_forward(
        self,
        circuit: _burgq_core.CircuitSpec,
        batch_inputs: list[list[float]],
        weights: list[float],
        shots: int | None = None,
        seed: int = 42,
    ) -> ExecutionResult:
        t0 = time.perf_counter()
        eff_shots = shots if shots is not None else self.default_shots
        n_phys = max(self.num_qubits, circuit.num_qubits)

        use_rust = self.router == "rust_sabre" and hasattr(circuit, "route_sabre")
        if use_rust:
            routed_spec = self._get_or_route_sabre(circuit, n_phys)
            if self.mitigator is not None:
                from burgq.mitigation import MitigatedBackendWrapper

                mw = MitigatedBackendWrapper(self._noisy, self.mitigator)
                res_m = mw.execute_batch_forward(routed_spec, batch_inputs, weights, shots=eff_shots, seed=seed)
                exps = res_m.expectations
                total_circs = res_m.forward_circuits
                total_shots = res_m.total_shots
            else:
                res = self._noisy.execute_batch_forward(
                    routed_spec, batch_inputs, weights, shots=eff_shots, seed=seed
                )
                exps = res.expectations
                total_circs = res.forward_circuits
                total_shots = res.total_shots
            elapsed_us = int((time.perf_counter() - t0) * 1_000_000)
            return ExecutionResult(
                expectations=exps,
                forward_circuits=total_circs,
                backward_circuits=0,
                total_shots=total_shots,
                circuit_depth=routed_spec.depth,
                two_qubit_gates=routed_spec.two_qubit_gates,
                execution_time_us=elapsed_us,
                backend_name=self._name,
                is_hardware=False,
                noise_active=True,
                qwc_groups=max(1, len(circuit.qwc_groups())),
                calibration_metadata={
                    "coupling_map_qubits": n_phys,
                    "mitigated": self.mitigator is not None,
                    "router": "rust_sabre",
                },
            )

        try:
            from qiskit.transpiler import CouplingMap
            from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
        except ImportError as exc:
            raise BackendUnavailableError(
                "CalibratedHardwareTwinBackend with router='qiskit' requires qiskit. Install with: pip install 'burgq[qiskit]'"
            ) from exc

        cmap = CouplingMap(self.coupling_map)
        pm = generate_preset_pass_manager(
            optimization_level=self.optimization_level,
            basis_gates=["rx", "ry", "rz", "cx"],
            coupling_map=cmap if circuit.num_qubits <= len(cmap.physical_qubits) else None,
            seed_transpiler=42,
        )

        out_exps: list[list[float]] = []
        total_circs = 0
        total_shots = 0
        max_depth = 0
        max_2q = 0

        for bi, inputs in enumerate(batch_inputs):
            qc, q_obs = circuit_spec_to_qiskit(circuit, inputs, weights)
            isa_qc = pm.run(qc)
            mapped_obs = [
                obs.apply_layout(isa_qc.layout) if getattr(isa_qc, "layout", None) is not None else obs
                for obs in q_obs
            ]
            twin_spec = _qiskit_isa_to_burgq(isa_qc, mapped_obs, circuit.name)
            max_depth = max(max_depth, twin_spec.depth)
            max_2q = max(max_2q, twin_spec.two_qubit_gates)

            if self.mitigator is not None:
                exps_b, circs_b, shots_b = self.mitigator.execute_forward(
                    self._noisy, twin_spec, [[]], [], shots=eff_shots, seed=seed + bi * 131
                )
                out_exps.append(exps_b[0])
                total_circs += circs_b
                total_shots += shots_b
            else:
                res = self._noisy.execute_batch_forward(
                    twin_spec, [[]], [], shots=eff_shots, seed=seed + bi * 131
                )
                out_exps.append(res.expectations[0])
                total_circs += res.forward_circuits
                total_shots += res.total_shots

        elapsed_us = int((time.perf_counter() - t0) * 1_000_000)
        return ExecutionResult(
            expectations=out_exps,
            forward_circuits=total_circs,
            backward_circuits=0,
            total_shots=total_shots,
            circuit_depth=max_depth,
            two_qubit_gates=max_2q,
            execution_time_us=elapsed_us,
            backend_name=self._name,
            is_hardware=False,
            noise_active=True,
            qwc_groups=max(1, len(circuit.qwc_groups())),
            calibration_metadata={"coupling_map_qubits": n_phys, "mitigated": self.mitigator is not None, "router": "qiskit"},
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
        if self.router == "rust_sabre" and hasattr(circuit, "route_sabre"):
            n_phys = max(self.num_qubits, circuit.num_qubits)
            routed_spec = self._get_or_route_sabre(circuit, n_phys)
            if self.mitigator is not None:
                from burgq.mitigation import MitigatedBackendWrapper

                wrapper = MitigatedBackendWrapper(self._noisy, self.mitigator)
                return wrapper.execute_batch_vjp(
                    routed_spec,
                    batch_inputs,
                    weights,
                    grad_outputs,
                    method=method,
                    compute_input_grad=compute_input_grad,
                    shots=shots if shots is not None else self.default_shots,
                    seed=seed,
                    epsilon=epsilon,
                    perturbation=perturbation,
                    spsa_samples=spsa_samples,
                )
            return self._noisy.execute_batch_vjp(
                routed_spec,
                batch_inputs,
                weights,
                grad_outputs,
                method=method,
                compute_input_grad=compute_input_grad,
                shots=shots if shots is not None else self.default_shots,
                seed=seed,
                epsilon=epsilon,
                perturbation=perturbation,
                spsa_samples=spsa_samples,
            )
        return super().execute_batch_vjp(
            circuit,
            batch_inputs,
            weights,
            grad_outputs,
            method=method,
            compute_input_grad=compute_input_grad,
            shots=shots if shots is not None else self.default_shots,
            seed=seed,
            epsilon=epsilon,
            perturbation=perturbation,
            spsa_samples=spsa_samples,
        )
