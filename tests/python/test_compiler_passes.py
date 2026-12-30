"""Tests for BURG Q compiler passes, BHIR/MLIR emission, and compatibility validation."""

from __future__ import annotations

import json

import numpy as np
import pytest

from burgq import _burgq_core
from burgq.backends import get_backend
from burgq.compiler import build_circuit_spec, compile_circuit
from burgq.errors import IncompatibleGradientError


def test_gate_cancellation_and_rotation_merging_preserve_outputs() -> None:
    spec = _burgq_core.CircuitSpec("redund", 2, 1, 1)
    spec.add_gate("H", [0])
    spec.add_gate("H", [0])
    spec.add_gate("Ry", [0], "constant", constant=0.35)
    spec.add_gate("Ry", [0], "constant", constant=0.55)
    spec.add_gate("CNOT", [0, 1])
    spec.add_gate("CNOT", [0, 1])
    spec.add_gate("Rz", [1], "weight", param_index=0)
    spec.add_gate("Rz", [1], "weight", param_index=0)
    spec.add_gate("Rx", [0], "input", param_index=0)
    spec.add_gate("Rx", [1], "constant", constant=0.0)
    spec.add_observable("Z0")
    spec.add_observable("Z1")

    art = compile_circuit(spec, optimize=True)
    assert art.optimization_stats["cancelled_gates"] == 4
    assert art.optimization_stats["merged_rotations"] == 2
    assert art.optimization_stats["dropped_identity_rotations"] == 1
    assert art.optimization_stats["optimized_gates"] < art.optimization_stats["original_gates"]

    bk = get_backend("rust_simulator")
    orig_e = np.array(bk.execute_batch_forward(spec, [[0.7]], [0.4]).expectations[0])
    opt_e = np.array(bk.execute_batch_forward(art.circuit, [[0.7]], [0.4]).expectations[0])
    np.testing.assert_allclose(orig_e, opt_e, atol=1e-12)


def test_mlir_and_bhir_emission() -> None:
    spec = build_circuit_spec("variational", qubits=3, n_layers=1)
    art = compile_circuit(spec, gradient_method="adjoint", backend_name="rust_simulator")
    assert "builtin.module" in art.mlir_text
    assert "burgq.qalloc" in art.mlir_text
    assert "burgq.gate" in art.mlir_text
    assert "burgq.measure_expval" in art.mlir_text
    bhir = json.loads(art.bhir_json)
    assert bhir["gradient_method"] == "adjoint"
    assert len(bhir["circuits"]) == 1


def test_incompatible_gradient_modes_rejected() -> None:
    spec = build_circuit_spec("variational", qubits=2, n_layers=1)
    with pytest.raises(IncompatibleGradientError):
        compile_circuit(spec, gradient_method="adjoint", shots=128, backend_name="rust_simulator")
    with pytest.raises(IncompatibleGradientError):
        compile_circuit(spec, gradient_method="adjoint", has_noise=True, backend_name="rust_simulator")
    with pytest.raises(IncompatibleGradientError):
        compile_circuit(spec, gradient_method="adjoint", backend_name="qsharp")
