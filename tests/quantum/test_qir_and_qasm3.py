"""Tests for authentic QIR LLVM IR generation and OpenQASM 3.0 round-trip simulation."""

from __future__ import annotations

import numpy as np
from qiskit import qasm3
from qiskit.quantum_info import Statevector

from burgq.backends import QSharpBackend, get_backend
from burgq.compiler import build_circuit_spec


def test_qir_base_profile_generation() -> None:
    spec = build_circuit_spec("variational", qubits=4, n_layers=1)
    inputs = [0.2, -0.4, 0.7, 1.1]
    weights = [0.15 * (i + 1) for i in range(spec.num_weights)]
    ir = QSharpBackend().compile_qir(spec, inputs, weights, target_profile="base")
    assert "define" in ir
    assert "__quantum__qis__" in ir
    assert "__quantum__rt__result_record_output" in ir or "__quantum__qis__mresetz" in ir


def test_openqasm3_roundtrip_matches_rust() -> None:
    spec = build_circuit_spec("strongly_entangling", qubits=3, n_layers=1, observables=["Z0", "Z1", "Z2"])
    inputs = [0.3, -0.6, 0.9]
    weights = [0.2 * (i + 1) for i in range(spec.num_weights)]
    qasm_str = spec.to_openqasm3(inputs, weights)
    assert qasm_str.startswith("OPENQASM 3.0;")

    qc = qasm3.loads(qasm_str)
    sv = Statevector.from_instruction(qc)
    from qiskit.quantum_info import SparsePauliOp

    q_exps = np.array(
        [
            float(sv.expectation_value(SparsePauliOp.from_sparse_list([("Z", [q], 1.0)], num_qubits=3)).real)
            for q in range(3)
        ]
    )
    rust_exps = np.array(get_backend("rust_simulator").execute_batch_forward(spec, [inputs], weights).expectations[0])
    np.testing.assert_allclose(q_exps, rust_exps, atol=1e-10)
