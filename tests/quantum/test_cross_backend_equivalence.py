"""Cross-backend equivalence: Rust Simulator vs Q# Simulator vs Qiskit Statevector."""

from __future__ import annotations

import numpy as np
from qiskit.quantum_info import Statevector

from burgq import _burgq_core
from burgq.backends import QSharpBackend, circuit_spec_to_qiskit, get_backend


def _build_asymmetric_all_gates_circuit() -> _burgq_core.CircuitSpec:
    spec = _burgq_core.CircuitSpec("asym_equiv", 3, 3, 6)
    spec.add_gate("H", [0])
    spec.add_gate("Ry", [0], "input", param_index=0)
    spec.add_gate("Rx", [1], "input", param_index=1)
    spec.add_gate("Rz", [2], "input", param_index=2)
    spec.add_gate("S", [1])
    spec.add_gate("T", [2])
    spec.add_gate("CNOT", [0, 1])
    spec.add_gate("CZ", [1, 2])
    spec.add_gate("SWAP", [0, 2])
    spec.add_gate("Rxx", [0, 1], "weight", param_index=0)
    spec.add_gate("Ryy", [1, 2], "weight", param_index=1)
    spec.add_gate("Rzz", [0, 2], "weight", param_index=2)
    spec.add_gate("CRx", [0, 1], "weight", param_index=3)
    spec.add_gate("CRy", [1, 2], "weight", param_index=4)
    spec.add_gate("CRz", [2, 0], "weight", param_index=5)
    for obs in ["Z0", "Z1", "Z2", "X0", "Y1", "Z0 Z1", "X0 Y1", "Y0 Z2", "X0 Y1 Z2"]:
        spec.add_observable(obs)
    return spec


def test_three_way_backend_equivalence_all_gates() -> None:
    spec = _build_asymmetric_all_gates_circuit()
    inputs = [0.7, 1.3, -0.5]
    weights = [0.35, -0.82, 1.15, 0.44, -0.61, 0.93]

    rust_exp = np.array(
        get_backend("rust_simulator").execute_batch_forward(spec, [inputs], weights).expectations[0]
    )
    qsharp_exp = np.array(
        QSharpBackend().execute_batch_forward(spec, [inputs], weights, shots=None).expectations[0]
    )
    qc, q_obs = circuit_spec_to_qiskit(spec, inputs, weights)
    sv = Statevector.from_instruction(qc)
    qiskit_exp = np.array([float(sv.expectation_value(op).real) for op in q_obs])

    np.testing.assert_allclose(rust_exp, qiskit_exp, atol=1e-10)
    np.testing.assert_allclose(rust_exp, qsharp_exp, atol=1e-10)
    np.testing.assert_allclose(qsharp_exp, qiskit_exp, atol=1e-10)


def test_qubit_endianness_asymmetric_two_qubit() -> None:
    spec = _burgq_core.CircuitSpec("endian_check", 2, 2, 0)
    spec.add_gate("Rx", [0], "input", param_index=0)
    spec.add_gate("Ry", [1], "input", param_index=1)
    spec.add_observable("Z0")
    spec.add_observable("Z1")
    spec.add_observable("Y0")
    spec.add_observable("X1")
    x = [0.7, 1.3]
    rust_e = np.array(get_backend("rust_simulator").execute_batch_forward(spec, [x], []).expectations[0])
    qsharp_e = np.array(QSharpBackend().execute_batch_forward(spec, [x], [], shots=None).expectations[0])
    qc, q_obs = circuit_spec_to_qiskit(spec, x, [])
    sv = Statevector.from_instruction(qc)
    qiskit_e = np.array([float(sv.expectation_value(op).real) for op in q_obs])

    expected = np.array([np.cos(0.7), np.cos(1.3), -np.sin(0.7), np.sin(1.3)])
    np.testing.assert_allclose(rust_e, expected, atol=1e-12)
    np.testing.assert_allclose(qsharp_e, expected, atol=1e-10)
    np.testing.assert_allclose(qiskit_e, expected, atol=1e-12)
