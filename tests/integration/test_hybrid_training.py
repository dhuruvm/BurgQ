"""End-to-end integration tests for hybrid training, Q# training, and seed reproducibility."""

from __future__ import annotations

import numpy as np
import torch

import burgq as bq


def test_spec_snippet_hybrid_classifier_trains_on_moons() -> None:
    (X_train, y_train), (X_test, y_test) = bq.data.make_quantum_moons(n_samples=160, noise=0.12, seed=42)
    model = bq.HybridModel(
        classical=bq.layers.Dense(16),
        quantum=bq.layers.QuantumLayer(qubits=4, circuit="variational_layer", n_layers=1, seed=42),
        output=bq.layers.Dense(2),
    )
    trainer = bq.Trainer(
        model=model,
        optimizer="adam",
        learning_rate=0.04,
        seed=42,
        verbose=False,
    )
    hist = trainer.fit((X_train, y_train), val_data=(X_test, y_test), epochs=18, batch_size=32)
    assert hist[-1].train_loss < hist[0].train_loss * 0.6
    ev = trainer.evaluate((X_test, y_test))
    assert ev["accuracy"] >= 0.85, f"Expected >= 85% accuracy on moons, got {ev['accuracy']:.3f}"


def test_hybrid_model_trains_directly_on_qsharp_backend() -> None:
    (X_train, y_train), _ = bq.data.make_quantum_moons(n_samples=32, noise=0.1, seed=12)
    model = bq.HybridModel(
        classical=bq.layers.Dense(2, activation="tanh"),
        quantum=bq.layers.QuantumLayer(
            qubits=2,
            circuit="variational",
            n_layers=1,
            backend="qsharp",
            gradient="parameter_shift",
            shots=None,
            seed=12,
        ),
        output=bq.layers.Dense(2),
    )
    trainer = bq.Trainer(model=model, optimizer="adam", learning_rate=0.08, seed=12, verbose=False)
    hist = trainer.fit((X_train, y_train), epochs=4, batch_size=16)
    assert hist[-1].train_loss < hist[0].train_loss
    assert all(m.forward_circuits > 0 and m.backward_circuits > 0 for m in hist)


def test_deterministic_training_reproducibility() -> None:
    tr, _ = bq.data.make_quantum_moons(n_samples=64, seed=7)
    runs = []
    for _ in range(2):
        m = bq.HybridModel(
            classical=bq.layers.Dense(4, activation="tanh"),
            quantum=bq.layers.QuantumLayer(qubits=2, circuit="variational", n_layers=1, seed=77),
            output=bq.layers.Dense(2),
        )
        t = bq.Trainer(m, optimizer="adam", learning_rate=0.03, seed=77, verbose=False)
        hist = t.fit(tr, epochs=3, batch_size=16)
        runs.append(np.array([h.train_loss for h in hist]))
    np.testing.assert_allclose(runs[0], runs[1], atol=1e-12)
