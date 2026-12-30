"""Example 2: Hybrid Quantum-Classical Classifier vs Classical Baseline on Two Moons."""

from __future__ import annotations

import burgq as bq
from burgq.models import ClassicalMLPBaseline


def main() -> None:
    print("=== BURG Q: Hybrid Classifier vs Classical Baseline (Moons) ===")
    (X_train, y_train), (X_test, y_test) = bq.data.make_quantum_moons(n_samples=240, noise=0.15, seed=42)

    hybrid_model = bq.HybridModel(
        classical=bq.layers.Dense(16, activation="tanh"),
        quantum=bq.layers.QuantumLayer(qubits=4, circuit="variational_layer", n_layers=2, seed=42),
        output=bq.layers.Dense(2),
        name="moons_hybrid",
    )
    hybrid_trainer = bq.Trainer(
        model=hybrid_model,
        optimizer="adam",
        learning_rate=0.02,
        quantum_learning_rate=0.05,
        seed=42,
        log_interval=5,
    )
    hybrid_trainer.fit((X_train, y_train), val_data=(X_test, y_test), epochs=20, batch_size=32)
    h_eval = hybrid_trainer.evaluate((X_test, y_test))
    print("\nHybrid Model Summary:", hybrid_model.parameter_summary())
    print("Hybrid Test Metrics:", h_eval)

    classical_model = ClassicalMLPBaseline(in_features=2, hidden_dim=16, out_features=2, n_hidden_layers=1)
    c_trainer = bq.Trainer(
        model=classical_model,
        optimizer="adam",
        learning_rate=0.02,
        seed=42,
        verbose=False,
    )
    c_trainer.fit((X_train, y_train), val_data=(X_test, y_test), epochs=20, batch_size=32)
    c_eval = c_trainer.evaluate((X_test, y_test))
    print("Classical Baseline Summary:", classical_model.parameter_summary())
    print("Classical Test Metrics:", c_eval)


if __name__ == "__main__":
    main()
