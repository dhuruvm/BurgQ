"""Direct tests for the Q# operations, measurements, and circuit library in `qsharp/`."""

from __future__ import annotations

import math

import numpy as np

from burgq.backends import QSharpBackend


def test_qsharp_bell_state_correlations() -> None:
    bk = QSharpBackend()
    shots = 256
    results = bk.run_expression("BurgQ.Circuits.PrepareBellState()", shots=shots, seed=42)
    assert len(results) == shots
    same = sum(1 for r0, r1 in results if str(r0) == str(r1))
    assert same == shots, "Ideal Bell state must always yield identical Z measurements"


def test_qsharp_ghz_state() -> None:
    bk = QSharpBackend()
    shots = 128
    results = bk.run_expression("BurgQ.Circuits.PrepareGHZState(3)", shots=shots, seed=7)
    for row in results:
        bits = [str(x) for x in row]
        assert bits == ["Zero", "Zero", "Zero"] or bits == ["One", "One", "One"]


def test_qsharp_variational_and_attention_templates() -> None:
    bk = QSharpBackend()
    var_res = bk.run_expression(
        "BurgQ.Circuits.RunVariationalLayer(3, [0.2, -0.5, 0.8], [0.1, 0.2, 0.3, 0.4, 0.5, 0.6], 1, 1, [3, 3, 3])",
        shots=64,
        seed=11,
    )
    assert len(var_res) == 64
    assert len(var_res[0]) == 3

    reup_res = bk.run_expression(
        "BurgQ.Circuits.RunDataReuploading(2, [0.3, 0.4], [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8], 2, [1, 2])",
        shots=32,
        seed=13,
    )
    assert len(reup_res) == 32
    assert len(reup_res[0]) == 2

    attn_res = bk.run_expression(
        "BurgQ.Circuits.RunQuantumAttentionPair(2, [0.4, -0.2], [0.1, 0.7], [0.2, 0.3, 0.5], [3, 3])",
        shots=32,
        seed=17,
    )
    assert len(attn_res) == 32
    assert len(attn_res[0]) == 2


def test_qsharp_shot_convergence_to_exact() -> None:
    from burgq import _burgq_core

    spec = _burgq_core.CircuitSpec("single_ry", 1, 1, 0)
    spec.add_gate("Ry", [0], "input", param_index=0)
    spec.add_observable("Z0")
    theta = 0.85
    expected = math.cos(theta)

    bk = QSharpBackend()
    exact = bk.execute_batch_forward(spec, [[theta]], [], shots=None).expectations[0][0]
    sampled = bk.execute_batch_forward(spec, [[theta]], [], shots=4000, seed=99).expectations[0][0]
    assert abs(exact - expected) < 1e-10
    assert abs(sampled - expected) < 0.06
    assert np.isfinite(sampled)
