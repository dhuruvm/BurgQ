"""IBM Quantum hardware adapter using Qiskit 2.x and qiskit-ibm-runtime EstimatorV2."""

from __future__ import annotations

from collections import OrderedDict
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


def circuit_spec_to_qiskit_symbolic(
    circuit: _burgq_core.CircuitSpec,
) -> tuple[Any, list[Any], list[Any], list[Any]]:
    """Convert a BURG Q CircuitSpec into a parametric Qiskit QuantumCircuit with ParameterVectors.

    Returns `(qc, obs_list, input_params, weight_params)` so ISA transpilation executes ONCE
    per circuit topology rather than once per batch sample or parameter-shift evaluation.
    """
    QuantumCircuit, SparsePauliOp, _ = _import_qiskit()
    from qiskit.circuit import ParameterVector

    n_q = circuit.num_qubits
    in_vec = ParameterVector("x", circuit.num_inputs)
    w_vec = ParameterVector("w", circuit.num_weights)
    qc = QuantumCircuit(n_q, name=circuit.name)

    for g in circuit.gates_as_dicts():
        kind = g["kind"]
        qs = g["qubits"]
        param = g["param"]
        if param is None:
            theta: Any = None
        elif param["type"] == "constant":
            theta = float(param["value"])
        elif param["type"] == "input":
            idx = int(param["index"])
            sc = float(param["scale"])
            off = float(param["offset"])
            theta = in_vec[idx] * sc + off
        else:
            idx = int(param["index"])
            sc = float(param["scale"])
            off = float(param["offset"])
            theta = w_vec[idx] * sc + off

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
    return qc, obs_list, list(in_vec), list(w_vec)


class IBMQuantumBackend(QuantumBackend):
    """Hardware adapter for IBM Quantum QPUs via Qiskit Runtime EstimatorV2.

    Supports offline symbolic `ParameterVector` ISA transpilation caching, single-PUB
    batched EstimatorV2 execution, durable SQLite `JobLedger`, `CostBudget` circuit
    breakers, and honest credential validation without ever fabricating hardware results.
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
        ledger: Any | None = None,
        cost_budget: Any | None = None,
    ) -> None:
        if int(default_shots) < 1:
            raise ValueError(f"default_shots must be >= 1, got {default_shots}")
        self.target_backend_name = backend_name
        self.channel = channel
        self.instance = instance
        self.optimization_level = optimization_level
        self.default_shots = int(default_shots)
        self.ledger = ledger
        self.cost_budget = cost_budget
        self._isa_cache: OrderedDict[tuple[str, str, int], dict[str, Any]] = OrderedDict()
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

    def get_or_transpile_symbolic(
        self,
        circuit: _burgq_core.CircuitSpec,
        *,
        target_backend: Any | None = None,
        optimization_level: int | None = None,
    ) -> dict[str, Any]:
        """Cache and return a transpiled parametric ISA circuit + mapped observables."""
        _, _, generate_preset_pass_manager = _import_qiskit()
        level = self.optimization_level if optimization_level is None else optimization_level
        target_id = getattr(target_backend, "name", "none") if target_backend is not None else "none"
        key = (circuit.to_bhir_json("parameter_shift", self.name), str(target_id), int(level))
        cached = self._isa_cache.get(key)
        if cached is not None:
            self._isa_cache.move_to_end(key)
            return cached
        qc, obs_list, in_params, w_params = circuit_spec_to_qiskit_symbolic(circuit)
        if target_backend is not None and qc.num_qubits > target_backend.num_qubits:
            raise HardwareCapabilityError(
                f"Circuit needs {qc.num_qubits} qubits, target supports {target_backend.num_qubits}"
            )
        pm = generate_preset_pass_manager(optimization_level=level, backend=target_backend)
        isa_qc = pm.run(qc)
        mapped_obs = [
            obs.apply_layout(isa_qc.layout) if getattr(isa_qc, "layout", None) is not None else obs
            for obs in obs_list
        ]
        two_q_ops = sum(1 for instr in isa_qc.data if instr.operation.num_qubits == 2)
        entry = {
            "isa_circuit": isa_qc,
            "mapped_observables": mapped_obs,
            "input_params": in_params,
            "weight_params": w_params,
            "original_depth": qc.depth(),
            "isa_depth": isa_qc.depth(),
            "original_gates": len(qc.data),
            "isa_gates": len(isa_qc.data),
            "isa_two_qubit_gates": two_q_ops,
        }
        self._isa_cache[key] = entry
        while len(self._isa_cache) > 64:
            self._isa_cache.popitem(last=False)
        return entry

    def _build_param_matrix(
        self,
        isa_entry: dict[str, Any],
        batch_inputs: list[list[float]],
        weights: list[float],
    ) -> Any:
        """Align `(x, w)` values to `isa_circuit.parameters` shaped `(B, 1, P)` for EstimatorV2 `(B, M)` broadcasting."""
        import numpy as np

        isa_params = list(isa_entry["isa_circuit"].parameters)
        in_map = {p: i for i, p in enumerate(isa_entry["input_params"])}
        w_map = {p: i for i, p in enumerate(isa_entry["weight_params"])}
        rows = []
        for inputs in batch_inputs:
            row = []
            for p in isa_params:
                if p in in_map:
                    row.append(float(inputs[in_map[p]]))
                elif p in w_map:
                    row.append(float(weights[w_map[p]]))
                else:
                    row.append(0.0)
            rows.append(row)
        arr = np.asarray(rows, dtype=np.float64)
        return arr.reshape(len(batch_inputs), 1, len(isa_params))

    def _resolve_estimator_backend(self, min_qubits: int) -> Any:
        from qiskit_ibm_runtime import QiskitRuntimeService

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
            return service.backend(self.target_backend_name)
        return service.least_busy(
            operational=True,
            simulator=False,
            min_num_qubits=min_qubits,
        )

    def execute_batch_forward(
        self,
        circuit: _burgq_core.CircuitSpec,
        batch_inputs: list[list[float]],
        weights: list[float],
        shots: int | None = None,
        seed: int = 42,
    ) -> ExecutionResult:
        del seed
        auth = self.check_credentials()
        if not auth.authenticated:
            raise HardwareAuthenticationError(
                f"Live IBM Quantum execution blocked: {auth.reason} "
                "BURG Q never fakes hardware results. Use backend='rust_simulator', 'torch_simulator', "
                "'qsharp', or 'noisy_simulator' for local execution, or configure IBM Quantum credentials."
            )
        if circuit.num_qubits > self._caps.max_qubits:
            raise HardwareCapabilityError(
                f"Circuit requires {circuit.num_qubits} qubits, exceeding adapter limit {self._caps.max_qubits}."
            )

        eff_shots = int(shots if shots is not None else self.default_shots)
        if eff_shots < 1:
            raise ValueError(f"shots must be >= 1, got {eff_shots}")
        if not batch_inputs:
            return ExecutionResult(
                expectations=[],
                forward_circuits=0,
                backward_circuits=0,
                total_shots=0,
                circuit_depth=circuit.depth,
                two_qubit_gates=circuit.two_qubit_gates,
                execution_time_us=0,
                backend_name=self.name,
                is_hardware=True,
                noise_active=True,
                qwc_groups=max(1, len(circuit.qwc_groups())),
            )
        if self.cost_budget is not None:
            self.cost_budget.check_and_consume(shots=eff_shots * len(batch_inputs), jobs=1)

        from qiskit_ibm_runtime import EstimatorV2
        from burgq.backends.ledger import retry_with_backoff

        t0 = time.perf_counter()
        backend = self._resolve_estimator_backend(circuit.num_qubits)
        t_res = self.get_or_transpile_symbolic(circuit, target_backend=backend)
        param_arr = self._build_param_matrix(t_res, batch_inputs, weights)

        # Single-PUB broadcasting: observables (M,) x params (B, 1, P) -> exact (B, M) expectations!
        pub = (t_res["isa_circuit"], t_res["mapped_observables"], param_arr)
        estimator = EstimatorV2(mode=backend)
        estimator.options.default_shots = eff_shots
        job = retry_with_backoff(lambda: estimator.run([pub]))
        job_id = str(job.job_id())
        target_name = str(getattr(backend, "name", str(backend)))
        if self.ledger is not None:
            self.ledger.record_submitted(
                job_id=job_id,
                provider="ibm_quantum",
                target=target_name,
                circuit_name=circuit.name,
                shots=eff_shots * len(batch_inputs),
            )
        try:
            pub_result = job.result()[0]
            evs_arr = pub_result.data.evs
            stds_arr = pub_result.data.stds
            # EstimatorV2 returns shape (B, M) or (M, B) depending on pub broadcast order
            import numpy as np

            evs_np = np.asarray(evs_arr, dtype=np.float64)
            stds_np = np.asarray(stds_arr, dtype=np.float64)
            if evs_np.ndim == 1:
                evs_np = evs_np.reshape(1, -1)
                stds_np = stds_np.reshape(1, -1)
            elif evs_np.shape[0] != len(batch_inputs) and evs_np.shape[1] == len(batch_inputs):
                evs_np = evs_np.T
                stds_np = stds_np.T
            exps = evs_np.tolist()
            stds = stds_np.tolist()
            if self.ledger is not None:
                self.ledger.record_completed(job_id, {"shape": list(evs_np.shape)})
        except Exception as exc:
            if self.ledger is not None:
                self.ledger.record_failed(job_id, str(exc))
            raise

        calibration: dict[str, Any] = {"backend_name": target_name, "single_pub_batched": True}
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
            forward_circuits=len(batch_inputs) * max(1, len(circuit.qwc_groups())),
            backward_circuits=0,
            total_shots=eff_shots * len(batch_inputs),
            circuit_depth=int(t_res["isa_depth"]),
            two_qubit_gates=int(t_res["isa_two_qubit_gates"]),
            execution_time_us=elapsed_us,
            backend_name=f"ibm_quantum:{target_name}",
            is_hardware=True,
            noise_active=True,
            qwc_groups=max(1, len(circuit.qwc_groups())),
            std_errors=stds,
            job_id=job_id,
            calibration_metadata=calibration,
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
        """Single-PUB batched parameter-shift VJP minimizing QPU queue jobs."""
        import math

        import numpy as np
        from burgq.backends.base import VJPResult

        if method.lower() not in ("auto", "parameter_shift"):
            return super().execute_batch_vjp(
                circuit, batch_inputs, weights, grad_outputs,
                method=method, compute_input_grad=compute_input_grad, shots=shots,
                seed=seed, epsilon=epsilon, perturbation=perturbation, spsa_samples=spsa_samples,
            )
        auth = self.check_credentials()
        if not auth.authenticated:
            raise HardwareAuthenticationError(
                f"Live IBM Quantum VJP blocked: {auth.reason} BURG Q never fakes hardware results."
            )

        # Detect parameter reuse across multiple gates (e.g., data_reuploading): shifting a
        # shared parameter vector entry would perturb multiple gates simultaneously, so fall back
        # to exact per-gate circuit shifting via super().execute_batch_vjp.
        gates = circuit.gates_as_dicts()
        param_usage: dict[tuple[str, int], int] = {}
        for gate in gates:
            param = gate["param"]
            if param is None or param["type"] == "constant":
                continue
            pkey = (str(param["type"]), int(param["index"]))
            param_usage[pkey] = param_usage.get(pkey, 0) + 1
        if any(cnt > 1 for cnt in param_usage.values()):
            return super().execute_batch_vjp(
                circuit, batch_inputs, weights, grad_outputs,
                method="parameter_shift", compute_input_grad=compute_input_grad, shots=shots,
                seed=seed, epsilon=epsilon, perturbation=perturbation, spsa_samples=spsa_samples,
            )

        # Build ALL shifted parameter vectors into a single batched EstimatorV2 PUB!
        b_size = len(batch_inputs)
        n_w = circuit.num_weights
        n_x = circuit.num_inputs
        c_pos_1 = (math.sqrt(2.0) + 1.0) / (4.0 * math.sqrt(2.0))
        c_pos_2 = -(math.sqrt(2.0) - 1.0) / (4.0 * math.sqrt(2.0))

        shift_meta: list[tuple[bool, int, float, int]] = []  # (is_weight, p_idx, coeff*scale, sample_idx)
        param_configs: list[tuple[list[float], list[float]]] = []
        for gi, gate in enumerate(gates):
            param = gate["param"]
            if param is None or param["type"] == "constant":
                continue
            is_weight = param["type"] == "weight"
            if not is_weight and not compute_input_grad:
                continue
            scale = float(param["scale"])
            if abs(scale) < 1e-15:
                continue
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
            for delta, coeff in shifts:
                for bi in range(b_size):
                    x_s = list(batch_inputs[bi])
                    w_s = list(weights)
                    if is_weight:
                        w_s[p_idx] += delta / scale
                    else:
                        x_s[p_idx] += delta / scale
                    param_configs.append((x_s, w_s))
                    shift_meta.append((is_weight, p_idx, coeff * scale, bi))

        if not param_configs:
            return VJPResult(
                grad_weights=[0.0] * n_w,
                grad_inputs=[[0.0] * n_x for _ in range(b_size)] if compute_input_grad else None,
                backward_circuits=0,
                total_shots=0,
                execution_time_us=0,
                backend_name=self.name,
            )

        eff_shots = int(shots if shots is not None else self.default_shots)
        if eff_shots < 1:
            raise ValueError(f"shots must be >= 1, got {eff_shots}")
        if self.cost_budget is not None:
            self.cost_budget.check_and_consume(shots=eff_shots * len(param_configs), jobs=1)

        from qiskit_ibm_runtime import EstimatorV2
        from burgq.backends.ledger import retry_with_backoff

        t0 = time.perf_counter()
        backend = self._resolve_estimator_backend(circuit.num_qubits)
        t_res = self.get_or_transpile_symbolic(circuit, target_backend=backend)
        isa_params = list(t_res["isa_circuit"].parameters)
        in_map = {p: i for i, p in enumerate(t_res["input_params"])}
        w_map = {p: i for i, p in enumerate(t_res["weight_params"])}
        rows = [
            [
                float(xs[in_map[p]]) if p in in_map else (float(ws[w_map[p]]) if p in w_map else 0.0)
                for p in isa_params
            ]
            for xs, ws in param_configs
        ]
        param_arr = np.asarray(rows, dtype=np.float64).reshape(len(param_configs), 1, len(isa_params))
        estimator = EstimatorV2(mode=backend)
        estimator.options.default_shots = eff_shots
        job = retry_with_backoff(lambda: estimator.run([(t_res["isa_circuit"], t_res["mapped_observables"], param_arr)]))
        evs_np = np.asarray(job.result()[0].data.evs, dtype=np.float64)
        if evs_np.ndim == 1:
            evs_np = evs_np.reshape(1, -1)
        elif evs_np.shape[0] != len(param_configs) and evs_np.shape[1] == len(param_configs):
            evs_np = evs_np.T

        grad_w = [0.0] * n_w
        grad_x = [[0.0] * n_x for _ in range(b_size)] if compute_input_grad else None
        for row_i, (is_weight, p_idx, factor, bi) in enumerate(shift_meta):
            dot_val = float(np.dot(evs_np[row_i], np.asarray(grad_outputs[bi], dtype=np.float64)))
            contrib = factor * dot_val
            if is_weight:
                grad_w[p_idx] += contrib
            elif grad_x is not None:
                grad_x[bi][p_idx] += contrib

        return VJPResult(
            grad_weights=grad_w,
            grad_inputs=grad_x,
            backward_circuits=len(param_configs),
            total_shots=eff_shots * len(param_configs),
            execution_time_us=int((time.perf_counter() - t0) * 1_000_000),
            backend_name=f"ibm_quantum:{getattr(backend, 'name', str(backend))}",
        )
