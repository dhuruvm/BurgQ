"""IBM Quantum hardware adapter using Qiskit 2.x and qiskit-ibm-runtime EstimatorV2."""

from __future__ import annotations

import os
import time
from typing import Any

from burgq import _burgq_core
from burgq.backends.base import (
    BackendCapabilities,
    ExecutionResult,
    HardwareAuthStatus,
    QuantumBackend,
)
from burgq.errors import (
    BackendUnavailableError,
    HardwareAuthenticationError,
    HardwareCapabilityError,
)


def _import_qiskit() -> tuple[Any, Any, Any]:
    try:
        from qiskit import QuantumCircuit
        from qiskit.quantum_info import SparsePauliOp
        from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
    except ImportError as exc:
        raise BackendUnavailableError(
            "Qiskit is not installed. Install with: pip install qiskit qiskit-ibm-runtime"
        ) from exc
    return QuantumCircuit, SparsePauliOp, generate_preset_pass_manager


def circuit_spec_to_qiskit(
    circuit: _burgq_core.CircuitSpec,
    inputs: list[float],
    weights: list[float],
) -> tuple[Any, list[Any]]:
    """Convert a BURG Q CircuitSpec + concrete parameters to Qiskit QuantumCircuit and SparsePauliOps.

    Uses `SparsePauliOp.from_sparse_list` with explicit integer qubit indices to guarantee
    100% endianness consistency with Rust and Q#.
    """
    QuantumCircuit, SparsePauliOp, _ = _import_qiskit()
    n_q = circuit.num_qubits
    qc = QuantumCircuit(n_q, name=circuit.name)
    tape = circuit.to_qsharp_tape(inputs, weights)
    # Apply via gate dicts to preserve exact types
    gates = circuit.gates_as_dicts()
    angles = tape["angles"]
    for g, theta in zip(gates, angles):
        kind = g["kind"]
        qs = g["qubits"]
        if kind == "H":
            qc.h(qs[0])
        elif kind == "X":
            qc.x(qs[0])
        elif kind == "Y":
            qc.y(qs[0])
        elif kind == "Z":
            qc.z(qs[0])
        elif kind == "S":
            qc.s(qs[0])
        elif kind == "Sdg":
            qc.sdg(qs[0])
        elif kind == "T":
            qc.t(qs[0])
        elif kind == "Tdg":
            qc.tdg(qs[0])
        elif kind == "Rx":
            qc.rx(theta, qs[0])
        elif kind == "Ry":
            qc.ry(theta, qs[0])
        elif kind == "Rz":
            qc.rz(theta, qs[0])
        elif kind == "CNOT":
            qc.cx(qs[0], qs[1])
        elif kind == "CZ":
            qc.cz(qs[0], qs[1])
        elif kind == "SWAP":
            qc.swap(qs[0], qs[1])
        elif kind == "Rxx":
            qc.rxx(theta, qs[0], qs[1])
        elif kind == "Ryy":
            qc.ryy(theta, qs[0], qs[1])
        elif kind == "Rzz":
            qc.rzz(theta, qs[0], qs[1])
        elif kind == "CRx":
            qc.crx(theta, qs[0], qs[1])
        elif kind == "CRy":
            qc.cry(theta, qs[0], qs[1])
        elif kind == "CRz":
            qc.crz(theta, qs[0], qs[1])
        else:
            raise ValueError(f"Unsupported gate '{kind}' in Qiskit adapter")

    obs_list = []
    for obs in circuit.observables_as_dicts():
        sparse_entries = []
        for term in obs["terms"]:
            coeff = float(term["coeff"])
            ops = term["ops"]
            if not ops:
                sparse_entries.append(("I", [0], coeff))
            else:
                labels = "".join(str(p) for _, p in ops)
                indices = [int(q) for q, _ in ops]
                sparse_entries.append((labels, indices, coeff))
        obs_list.append(SparsePauliOp.from_sparse_list(sparse_entries, num_qubits=n_q))
    return qc, obs_list


class IBMQuantumBackend(QuantumBackend):
    """Hardware adapter for IBM Quantum QPUs via Qiskit Runtime EstimatorV2.

    Supports offline ISA transpilation, observable layout mapping, OpenQASM 3.0 export,
    and honest credential validation without ever fabricating hardware results.
    """

    def __init__(
        self,
        backend_name: str | None = None,
        *,
        channel: str | None = None,
        instance: str | None = None,
        optimization_level: int = 2,
        default_shots: int = 1024,
        max_qubits: int = 127,
    ) -> None:
        self.target_backend_name = backend_name
        self.channel = channel
        self.instance = instance
        self.optimization_level = optimization_level
        self.default_shots = default_shots
        self._caps = BackendCapabilities(
            name=f"ibm_quantum:{backend_name or 'least_busy'}",
            provider="ibm_quantum",
            max_qubits=max_qubits,
            supports_statevector=False,
            supports_shots=True,
            supports_noise=False,
            supports_adjoint=False,
            supports_parameter_shift=True,
            supports_spsa=True,
            is_hardware=True,
            is_noisy_simulator=False,
            target_profile="ibm_isa_estimator_v2",
        )

    @property
    def name(self) -> str:
        return self._caps.name

    @property
    def capabilities(self) -> BackendCapabilities:
        return self._caps

    def check_credentials(self) -> HardwareAuthStatus:
        """Inspect environment variables and saved Qiskit Runtime accounts."""
        env_token = os.environ.get("IBM_QUANTUM_TOKEN") or os.environ.get("QISKIT_IBM_TOKEN")
        if env_token:
            return HardwareAuthStatus(
                authenticated=True,
                provider="ibm_quantum",
                reason="Token present in environment (IBM_QUANTUM_TOKEN / QISKIT_IBM_TOKEN).",
                account_hint="env-token",
            )
        try:
            from qiskit_ibm_runtime import QiskitRuntimeService

            saved = QiskitRuntimeService.saved_accounts()
            if saved:
                return HardwareAuthStatus(
                    authenticated=True,
                    provider="ibm_quantum",
                    reason=f"Found {len(saved)} saved Qiskit Runtime account(s).",
                    account_hint=", ".join(sorted(saved.keys())),
                )
        except Exception as exc:
            return HardwareAuthStatus(
                authenticated=False,
                provider="ibm_quantum",
                reason=f"Unable to inspect saved Qiskit Runtime accounts: {exc}",
            )
        return HardwareAuthStatus(
            authenticated=False,
            provider="ibm_quantum",
            reason=(
                "No IBM Quantum credentials found. Set IBM_QUANTUM_TOKEN (or QISKIT_IBM_TOKEN) "
                "or run QiskitRuntimeService.save_account(token='...')."
            ),
        )

    def to_qiskit_circuit(
        self,
        circuit: _burgq_core.CircuitSpec,
        inputs: list[float],
        weights: list[float],
    ) -> tuple[Any, list[Any]]:
        return circuit_spec_to_qiskit(circuit, inputs, weights)

    def to_openqasm3(
        self,
        circuit: _burgq_core.CircuitSpec,
        inputs: list[float],
        weights: list[float],
        measure_basis: list[str] | None = None,
    ) -> str:
        return circuit.to_openqasm3(inputs, weights, measure_basis)

    def transpile_for_target(
        self,
        circuit: _burgq_core.CircuitSpec,
        inputs: list[float],
        weights: list[float],
        *,
        target_backend: Any | None = None,
        optimization_level: int | None = None,
    ) -> dict[str, Any]:
        """Transpile circuit and map observables into target backend ISA layout."""
        _, _, generate_preset_pass_manager = _import_qiskit()
        qc, obs_list = circuit_spec_to_qiskit(circuit, inputs, weights)
        if target_backend is not None and qc.num_qubits > target_backend.num_qubits:
            raise HardwareCapabilityError(
                f"Circuit needs {qc.num_qubits} qubits, target supports {target_backend.num_qubits}"
            )
        level = self.optimization_level if optimization_level is None else optimization_level
        pm = generate_preset_pass_manager(optimization_level=level, backend=target_backend)
        isa_qc = pm.run(qc)
        mapped_obs = [
            obs.apply_layout(isa_qc.layout) if getattr(isa_qc, "layout", None) is not None else obs
            for obs in obs_list
        ]
        two_q_ops = sum(1 for instr in isa_qc.data if instr.operation.num_qubits == 2)
        return {
            "isa_circuit": isa_qc,
            "mapped_observables": mapped_obs,
            "original_depth": qc.depth(),
            "isa_depth": isa_qc.depth(),
            "original_gates": len(qc.data),
            "isa_gates": len(isa_qc.data),
            "isa_two_qubit_gates": two_q_ops,
        }

    def execute_batch_forward(
        self,
        circuit: _burgq_core.CircuitSpec,
        batch_inputs: list[list[float]],
        weights: list[float],
        shots: int | None = None,
        seed: int = 42,
    ) -> ExecutionResult:
        auth = self.check_credentials()
        if not auth.authenticated:
            raise HardwareAuthenticationError(
                f"Live IBM Quantum execution blocked: {auth.reason} "
                "BURG Q never fakes hardware results. Use backend='rust_simulator', 'qsharp', "
                "or 'noisy_simulator' for local execution, or configure IBM Quantum credentials."
            )
        if circuit.num_qubits > self._caps.max_qubits:
            raise HardwareCapabilityError(
                f"Circuit requires {circuit.num_qubits} qubits, exceeding adapter limit {self._caps.max_qubits}."
            )

        from qiskit_ibm_runtime import EstimatorV2, QiskitRuntimeService

        t0 = time.perf_counter()
        eff_shots = int(shots if shots is not None else self.default_shots)
        service_kwargs: dict[str, Any] = {}
        env_token = os.environ.get("IBM_QUANTUM_TOKEN") or os.environ.get("QISKIT_IBM_TOKEN")
        if env_token:
            service_kwargs["token"] = env_token
        if self.channel:
            service_kwargs["channel"] = self.channel
        if self.instance:
            service_kwargs["instance"] = self.instance
        service = QiskitRuntimeService(**service_kwargs)
        if self.target_backend_name:
            backend = service.backend(self.target_backend_name)
        else:
            backend = service.least_busy(
                operational=True,
                simulator=False,
                min_num_qubits=circuit.num_qubits,
            )

        pubs = []
        isa_depths = []
        isa_2q = []
        for inputs in batch_inputs:
            t_res = self.transpile_for_target(circuit, inputs, weights, target_backend=backend)
            pubs.append((t_res["isa_circuit"], t_res["mapped_observables"]))
            isa_depths.append(int(t_res["isa_depth"]))
            isa_2q.append(int(t_res["isa_two_qubit_gates"]))

        estimator = EstimatorV2(mode=backend)
        estimator.options.default_shots = eff_shots
        job = estimator.run(pubs)
        results = job.result()

        exps = [[float(v) for v in res.data.evs] for res in results]
        stds = [[float(v) for v in res.data.stds] for res in results]

        calibration: dict[str, Any] = {"backend_name": getattr(backend, "name", str(backend))}
        try:
            status = backend.status()
            calibration["pending_jobs"] = getattr(status, "pending_jobs", None)
        except Exception:
            pass
        try:
            props = backend.properties()
            if props is not None:
                calibration["last_update_date"] = str(getattr(props, "last_update_date", ""))
        except Exception:
            pass

        elapsed_us = int((time.perf_counter() - t0) * 1_000_000)
        return ExecutionResult(
            expectations=exps,
            forward_circuits=len(pubs) * max(1, len(circuit.qwc_groups())),
            backward_circuits=0,
            total_shots=eff_shots * len(pubs),
            circuit_depth=max(isa_depths) if isa_depths else circuit.depth,
            two_qubit_gates=max(isa_2q) if isa_2q else circuit.two_qubit_gates,
            execution_time_us=elapsed_us,
            backend_name=f"ibm_quantum:{calibration['backend_name']}",
            is_hardware=True,
            noise_active=True,
            qwc_groups=max(1, len(circuit.qwc_groups())),
            std_errors=stds,
            job_id=str(job.job_id()),
            calibration_metadata=calibration,
        )
