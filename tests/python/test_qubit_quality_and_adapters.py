"""Tests for Fubini-Study QNG, unitary folding, ZNE/Readout mitigation, hardware twin, and QuantumLoRA."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

import burgq as bq
from burgq import _burgq_core
from burgq.adapters import adapter_state_dict, adapter_summary, inject_quantum_lora
from burgq.backends import CalibratedHardwareTwinBackend, NoisySimulatorBackend, get_backend
from burgq.compiler import build_circuit_spec
from burgq.mitigation import CompositeMitigator, ReadoutErrorMitigator, ZeroNoiseExtrapolator


def test_fubini_study_metric_and_qng_training() -> None:
    # Single-qubit Ry(theta)|0> -> F_00 = 0.25 identically
    c1 = _burgq_core.CircuitSpec("ry1", 1, 0, 1)
    c1.add_gate("Ry", [0], "weight", param_index=0)
    c1.add_observable("Z0")
    f_mat = _burgq_core.run_fubini_study_metric(c1, [[]], [0.73], True)
    assert abs(f_mat[0][0] - 0.25) < 1e-12

    (X_tr, y_tr), (X_te, y_te) = bq.data.make_quantum_moons(n_samples=120, noise=0.12, seed=42)
    model = bq.HybridModel(
        classical=bq.layers.Dense(4, activation="tanh"),
        quantum=bq.layers.QuantumLayer(
            qubits=4,
            circuit="variational",
            n_layers=1,
            init_strategy="identity_block",
            trainable_scaling=True,
            trainable_output_scale=True,
            seed=42,
        ),
        output=bq.layers.Dense(2),
    )
    trainer = bq.Trainer(
        model,
        optimizer="qng",
        learning_rate=0.05,
        quantum_learning_rate=0.08,
        grad_accum_steps=2,
        lr_scheduler="cosine",
        seed=42,
        verbose=False,
    )
    hist = trainer.fit((X_tr, y_tr), val_data=(X_te, y_te), epochs=10, batch_size=30)
    assert hist[-1].train_loss < hist[0].train_loss * 0.75
    assert hist[-1].val_acc is not None and hist[-1].val_acc >= 0.85


def test_unitary_folding_and_zne_readout_mitigation_and_twin() -> None:
    spec = build_circuit_spec("variational", qubits=3, n_layers=1, entangler="linear")
    xs = [[0.4, -0.6, 0.9]]
    ws = [0.25 * (i + 1) for i in range(spec.num_weights)]

    rust = get_backend("rust_simulator")
    exact = np.array(rust.execute_batch_forward(spec, xs, ws).expectations[0])
    folded3 = spec.fold(3)
    f3_exact = np.array(rust.execute_batch_forward(folded3, xs, ws).expectations[0])
    np.testing.assert_allclose(exact, f3_exact, atol=1e-12)

    noisy = NoisySimulatorBackend(
        depolarizing_1q=2e-3,
        depolarizing_2q=2e-2,
        phase_damping=2e-3,
        amplitude_damping=0.0,
        readout_error=3e-2,
        default_shots=None,
    )
    raw = np.array(noisy.execute_batch_forward(spec, xs, ws, shots=None).expectations[0])
    mit = CompositeMitigator(
        zne=ZeroNoiseExtrapolator(scale_factors=(1, 3, 5), method="richardson"),
        readout=ReadoutErrorMitigator(readout_error=3e-2),
    )
    mitigated, circs, _ = mit.execute_forward(noisy, spec, xs, ws, shots=None)
    assert circs >= 3
    rmse_raw = float(np.sqrt(np.mean((raw - exact) ** 2)))
    rmse_mit = float(np.sqrt(np.mean((np.array(mitigated[0]) - exact) ** 2)))
    assert rmse_mit < rmse_raw, f"Expected mitigated RMSE ({rmse_mit:.4f}) < raw ({rmse_raw:.4f})"

    # Calibrated Hardware Twin end-to-end check
    twin = CalibratedHardwareTwinBackend(num_qubits=4, mitigator=mit)
    twin_res = twin.execute_batch_forward(spec, xs, ws, shots=None)
    assert twin_res.is_hardware is False
    assert twin_res.noise_active is True
    assert len(twin_res.expectations[0]) == spec.num_observables


def test_quantum_lora_freezes_base_preserves_step0_and_adapts() -> None:
    torch.manual_seed(7)
    model = nn.Sequential(
        nn.Linear(2, 24),
        nn.Tanh(),
        nn.Linear(24, 24),
        nn.Tanh(),
        nn.Linear(24, 2),
    )
    x = torch.randn(4, 2)
    base_out = model(x).detach().clone()
    base_w = model[2].weight.detach().clone()

    inject_quantum_lora(model, target_modules=["2"], qubits=3, q_layers=1, zero_init_head=True, seed=7)
    # Zero-initialized lora_B preserves exact base output at step 0
    adapted_out = model(x).detach()
    assert torch.allclose(base_out, adapted_out, atol=1e-6)

    s = adapter_summary(model)
    assert s["frozen_params"] > 0 and s["trainable_params"] < s["total_params"]
    assert len(adapter_state_dict(model)) > 0

    (X_tr, y_tr), (X_te, y_te) = bq.data.make_quantum_moons(n_samples=120, noise=0.1, seed=7)
    trainer = bq.Trainer(model, optimizer="adam", learning_rate=0.05, amp_dtype="bf16", seed=7, verbose=False)
    hist = trainer.fit((X_tr, y_tr), val_data=(X_te, y_te), epochs=10, batch_size=30)
    assert hist[-1].train_loss < hist[0].train_loss
    # Frozen base weights remain bit-exact unchanged
    assert torch.equal(model[2].base_linear.weight.detach().cpu(), base_w)
