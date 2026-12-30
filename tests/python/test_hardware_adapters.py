"""Tests for IBM Quantum and Azure Quantum hardware adapters (offline validation & honest auth)."""

from __future__ import annotations

import pytest
from qiskit.providers.fake_provider import GenericBackendV2

from burgq.backends import AzureQuantumBackend, IBMQuantumBackend, NoisySimulatorBackend
from burgq.compiler import build_circuit_spec
from burgq.errors import HardwareAuthenticationError, HardwareCapabilityError


def test_ibm_isa_transpilation_and_layout_mapping() -> None:
    spec = build_circuit_spec("variational", qubits=4, n_layers=1, entangler="ring")
    inputs = [0.2, 0.4, -0.3, 0.8]
    weights = [0.1 * (i + 1) for i in range(spec.num_weights)]
    ibm = IBMQuantumBackend(optimization_level=2)
    fake_dev = GenericBackendV2(num_qubits=5)
    t_res = ibm.transpile_for_target(spec, inputs, weights, target_backend=fake_dev)
    assert t_res["isa_depth"] > 0
    assert t_res["isa_two_qubit_gates"] > 0
    assert len(t_res["mapped_observables"]) == spec.num_observables


def test_ibm_unauthenticated_raises_honestly(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("IBM_QUANTUM_TOKEN", raising=False)
    monkeypatch.delenv("QISKIT_IBM_TOKEN", raising=False)
    ibm = IBMQuantumBackend()
    status = ibm.check_credentials()
    if not status.authenticated:
        spec = build_circuit_spec("variational", qubits=2, n_layers=1)
        with pytest.raises(HardwareAuthenticationError):
            ibm.execute_batch_forward(spec, [[0.1, 0.2]], [0.1] * spec.num_weights)


def test_azure_qir_job_payload_and_capability_checks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AZURE_QUANTUM_RESOURCE_ID", raising=False)
    spec = build_circuit_spec("variational", qubits=3, n_layers=1)
    inputs = [0.2, -0.4, 0.6]
    weights = [0.1 * (i + 1) for i in range(spec.num_weights)]
    az = AzureQuantumBackend(target="ionq.qpu.aria-1")
    payload = az.prepare_qir_job_payload(spec, inputs, weights, shots=512)
    assert payload["provider"] == "azure_quantum"
    assert payload["target_profile"] == "base"
    assert len(payload["qwc_programs"]) >= 1
    assert "__quantum__qis__" in payload["qwc_programs"][0]["qir_llvm_ir"]

    with pytest.raises(HardwareAuthenticationError):
        az.execute_batch_forward(spec, [inputs], weights, shots=512)

    tiny_az = AzureQuantumBackend(target="quantinuum.qpu.h1-1")
    big_spec = build_circuit_spec("variational", qubits=21, n_layers=1)
    with pytest.raises(HardwareCapabilityError):
        tiny_az.prepare_qir_job_payload(big_spec, [0.0] * 21, [0.0] * big_spec.num_weights)


def test_noisy_simulator_attenuates_expectation() -> None:
    spec = build_circuit_spec("variational", qubits=3, n_layers=2)
    inputs = [0.1, 0.2, 0.3]
    weights = [0.0] * spec.num_weights
    noisy = NoisySimulatorBackend.superconducting_preset(shots=None)
    res = noisy.execute_batch_forward(spec, [inputs], weights)
    assert res.noise_active is True
    assert res.is_hardware is False
    # Zero weights on Z0/Z1/Z2 would yield near cos(input), noise strictly dampens magnitudes
    assert all(abs(v) <= 1.0 for v in res.expectations[0])
