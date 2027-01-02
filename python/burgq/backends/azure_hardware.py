"""Azure Quantum hardware adapter compiling Q# circuits to Base/Adaptive QIR."""

from __future__ import annotations

import math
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
from burgq.backends.qsharp_backend import QSharpBackend
from burgq.errors import (
    BackendUnavailableError,
    HardwareAuthenticationError,
    HardwareCapabilityError,
)

AZURE_TARGET_SPECS: dict[str, dict[str, Any]] = {
    "ionq.qpu.aria-1": {"max_qubits": 25, "profile": "base", "is_hardware": True},
    "ionq.qpu.forte-1": {"max_qubits": 36, "profile": "base", "is_hardware": True},
    "ionq.simulator": {"max_qubits": 29, "profile": "base", "is_hardware": False},
    "quantinuum.qpu.h1-1": {"max_qubits": 20, "profile": "adaptive_ri", "is_hardware": True},
    "quantinuum.sim.h1-1e": {"max_qubits": 20, "profile": "adaptive_ri", "is_hardware": False},
    "rigetti.qpu.ankaa-3": {"max_qubits": 82, "profile": "base", "is_hardware": True},
}


def parse_azure_histogram(
    hist: dict[Any, Any],
    num_qubits: int,
    eff_shots: int,
) -> list[list[int]]:
    """Parse Azure Quantum result histograms across Q# tuple strings, bitstrings, and int keys.

    - Never inflates zero-probability buckets into fabricated shots.
    - Supports Q# tuple keys `"(Zero, One)"`, compact bitstrings `"010"`, and integer bitmasks `2`.
    """
    if eff_shots < 1 or num_qubits < 1:
        return []
    bit_rows: list[list[int]] = []
    positive_entries: list[tuple[float, list[int]]] = []
    for key, prob in hist.items():
        p_val = float(prob)
        if not math.isfinite(p_val) or p_val <= 0.0:
            continue
        if isinstance(key, int) and not isinstance(key, bool):
            bits = [(key >> q) & 1 for q in range(num_qubits)]
        else:
            raw = str(key).strip().strip("()[] ")
            if "," in raw:
                bits = [
                    1 if tok.strip().lower() in ("1", "one", "true") else 0
                    for tok in raw.split(",")
                    if tok.strip()
                ]
            elif raw and all(ch in ("0", "1") for ch in raw):
                bits = [int(ch) for ch in raw]
            elif raw.isdigit():
                iv = int(raw)
                bits = [(iv >> q) & 1 for q in range(num_qubits)]
            else:
                bits = [
                    1 if tok.strip().lower() in ("1", "one", "true") else 0
                    for tok in raw.split()
                    if tok.strip()
                ]
        if len(bits) < num_qubits:
            bits = bits + [0] * (num_qubits - len(bits))
        elif len(bits) > num_qubits:
            bits = bits[:num_qubits]
        positive_entries.append((p_val, bits))
        count = int(round(p_val * eff_shots))
        if count > 0:
            bit_rows.extend([bits] * count)
    if not bit_rows and positive_entries:
        _, best_bits = max(positive_entries, key=lambda item: item[0])
        bit_rows.append(best_bits)
    return bit_rows


class AzureQuantumBackend(QuantumBackend):
    """Submits Q#-compiled QIR jobs to Azure Quantum targets (IonQ, Quantinuum, Rigetti).

    Offline QIR compilation and job payload validation always work locally through
    Microsoft's Q# compiler. Live job submission strictly requires Azure Quantum workspace
    credentials and never fakes execution results.
    """

    def __init__(
        self,
        target: str = "ionq.qpu.aria-1",
        *,
        resource_id: str | None = None,
        location: str | None = None,
        default_shots: int = 1024,
        job_timeout_s: float = 600.0,
        ledger: Any | None = None,
        cost_budget: Any | None = None,
        fallback_backend: QuantumBackend | None = None,
    ) -> None:
        if int(default_shots) < 1:
            raise ValueError(f"default_shots must be >= 1, got {default_shots}")
        spec = AZURE_TARGET_SPECS.get(
            target,
            {"max_qubits": 20, "profile": "base", "is_hardware": True},
        )
        self.target = target
        self.resource_id = resource_id or os.environ.get("AZURE_QUANTUM_RESOURCE_ID")
        self.location = location or os.environ.get("AZURE_QUANTUM_LOCATION")
        self.default_shots = int(default_shots)
        self.job_timeout_s = float(job_timeout_s)
        self.ledger = ledger
        self.cost_budget = cost_budget
        self.fallback_backend = fallback_backend
        self._qsharp = QSharpBackend()
        self._name = f"azure_quantum:{target}"
        self._caps = BackendCapabilities(
            name=self._name,
            provider="azure_quantum",
            max_qubits=int(spec["max_qubits"]),
            supports_statevector=False,
            supports_shots=True,
            supports_noise=False,
            supports_adjoint=False,
            supports_parameter_shift=True,
            supports_spsa=True,
            is_hardware=bool(spec["is_hardware"]),
            is_noisy_simulator=False,
            target_profile=str(spec["profile"]),
        )

    @property
    def name(self) -> str:
        return self._caps.name

    @property
    def capabilities(self) -> BackendCapabilities:
        return self._caps

    def check_credentials(self) -> HardwareAuthStatus:
        if self.resource_id:
            return HardwareAuthStatus(
                authenticated=True,
                provider="azure_quantum",
                reason="AZURE_QUANTUM_RESOURCE_ID configured.",
                account_hint=self.target,
            )
        return HardwareAuthStatus(
            authenticated=False,
            provider="azure_quantum",
            reason=(
                "No Azure Quantum workspace configured. Set AZURE_QUANTUM_RESOURCE_ID "
                "(and AZURE_QUANTUM_LOCATION if required) and authenticate via Azure CLI or DefaultAzureCredential."
            ),
        )

    def prepare_qir_job_payload(
        self,
        circuit: _burgq_core.CircuitSpec,
        inputs: list[float],
        weights: list[float],
        shots: int | None = None,
    ) -> dict[str, Any]:
        """Compile authentic QIR LLVM IR payloads for every QWC measurement basis."""
        if circuit.num_qubits > self._caps.max_qubits:
            raise HardwareCapabilityError(
                f"Circuit requires {circuit.num_qubits} qubits, exceeding '{self.target}' "
                f"limit of {self._caps.max_qubits}."
            )
        eff_shots = int(shots if shots is not None else self.default_shots)
        qwc_groups = circuit.qwc_groups()
        programs = []
        for grp in qwc_groups:
            basis = [str(p) for p in grp["basis"]]
            qir_ir = self._qsharp.compile_qir(
                circuit,
                inputs,
                weights,
                measure_basis=basis,
                target_profile=self._caps.target_profile,
            )
            programs.append(
                {
                    "basis": basis,
                    "members": grp["members"],
                    "qir_llvm_ir": qir_ir,
                    "entry_point": "BurgQEntry",
                    "qir_bytes": len(qir_ir.encode("utf-8")),
                }
            )
        return {
            "provider": "azure_quantum",
            "target": self.target,
            "target_profile": self._caps.target_profile,
            "shots": eff_shots,
            "num_qubits": circuit.num_qubits,
            "circuit_depth": circuit.depth,
            "two_qubit_gates": circuit.two_qubit_gates,
            "qwc_programs": programs,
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
            if self.fallback_backend is not None:
                fb_res = self.fallback_backend.execute_batch_forward(
                    circuit, batch_inputs, weights, shots=shots, seed=seed
                )
                fb_res.is_hardware = False
                fb_res.calibration_metadata = {
                    **dict(fb_res.calibration_metadata or {}),
                    "fallback_from": self._name,
                    "fallback_reason": auth.reason,
                }
                return fb_res
            raise HardwareAuthenticationError(
                f"Live Azure Quantum submission blocked: {auth.reason} "
                "Use prepare_qir_job_payload() for offline QIR validation or choose a local simulator."
            )
        eff_shots = int(shots if shots is not None else self.default_shots)
        if eff_shots < 1:
            raise ValueError(f"shots must be >= 1, got {eff_shots}")
        try:
            from azure.quantum import Workspace
        except ImportError as exc:
            raise BackendUnavailableError(
                "Optional 'azure-quantum' SDK is not installed. Install with: pip install 'burgq[azure]'"
            ) from exc

        if not batch_inputs:
            return ExecutionResult(
                expectations=[],
                forward_circuits=0,
                backward_circuits=0,
                total_shots=0,
                circuit_depth=circuit.depth,
                two_qubit_gates=circuit.two_qubit_gates,
                execution_time_us=0,
                backend_name=self._name,
                is_hardware=self._caps.is_hardware,
                noise_active=self._caps.is_hardware,
                qwc_groups=max(1, len(circuit.qwc_groups())),
                calibration_metadata={"target": self.target, "profile": self._caps.target_profile},
            )

        if self.cost_budget is not None:
            self.cost_budget.check_and_consume(
                shots=eff_shots * len(batch_inputs) * max(1, len(circuit.qwc_groups())),
                jobs=len(batch_inputs) * max(1, len(circuit.qwc_groups())),
            )

        t0 = time.perf_counter()
        ws_kwargs: dict[str, Any] = {"resource_id": self.resource_id}
        if self.location:
            ws_kwargs["location"] = self.location
        workspace = Workspace(**ws_kwargs)
        target = workspace.get_targets(name=self.target)
        if target is None:
            raise HardwareCapabilityError(f"Azure Quantum target '{self.target}' not found in workspace.")

        obs_dicts = circuit.observables_as_dicts()
        batch_exps: list[list[float]] = []
        last_job_id: str | None = None
        forward_circuits = 0
        total_shots = 0

        for inputs in batch_inputs:
            payload = self.prepare_qir_job_payload(circuit, inputs, weights, shots=eff_shots)
            exps = [0.0] * circuit.num_observables
            for oi, od in enumerate(obs_dicts):
                for term in od["terms"]:
                    if not term["ops"]:
                        exps[oi] += float(term["coeff"])
            for prog in payload["qwc_programs"]:
                from burgq.backends.ledger import retry_with_backoff

                job = retry_with_backoff(
                    lambda _p=prog: target.submit(
                        input_data=_p["qir_llvm_ir"],
                        name=f"burgq-{circuit.name}",
                        shots=eff_shots,
                    )
                )
                last_job_id = str(job.id)
                if self.ledger is not None:
                    self.ledger.record_submitted(
                        job_id=last_job_id,
                        provider="azure_quantum",
                        target=self.target,
                        circuit_name=circuit.name,
                        shots=eff_shots,
                    )
                try:
                    try:
                        result = job.get_results(timeout_secs=self.job_timeout_s)
                    except TypeError:
                        result = job.get_results()
                except Exception as exc:
                    if self.ledger is not None:
                        self.ledger.record_failed(last_job_id, str(exc))
                    raise
                if self.ledger is not None:
                    self.ledger.record_completed(last_job_id, {"target": self.target})
                hist = result.get("histogram") if isinstance(result, dict) else result
                bit_rows: list[list[int]] = []
                if isinstance(hist, dict):
                    bit_rows = parse_azure_histogram(hist, circuit.num_qubits, eff_shots)
                agg = _burgq_core.aggregate_qsharp_shots(
                    circuit,
                    [(int(oi), int(ti)) for oi, ti in prog["members"]],
                    bit_rows,
                )
                for oi, val in agg:
                    exps[int(oi)] += float(val)
                forward_circuits += 1
                total_shots += eff_shots
            batch_exps.append(exps)

        elapsed_us = int((time.perf_counter() - t0) * 1_000_000)
        return ExecutionResult(
            expectations=batch_exps,
            forward_circuits=forward_circuits,
            backward_circuits=0,
            total_shots=total_shots,
            circuit_depth=circuit.depth,
            two_qubit_gates=circuit.two_qubit_gates,
            execution_time_us=elapsed_us,
            backend_name=self._name,
            is_hardware=self._caps.is_hardware,
            noise_active=self._caps.is_hardware,
            qwc_groups=max(1, len(circuit.qwc_groups())),
            job_id=last_job_id,
            calibration_metadata={"target": self.target, "profile": self._caps.target_profile},
        )
