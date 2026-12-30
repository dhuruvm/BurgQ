"""Example 3: Hybrid Neural Network using Data Re-uploading Quantum Circuits on Iris."""

from __future__ import annotations

import burgq as bq
from burgq.training.gradients import verify_layer_gradients


def main() -> None:
    print("=== BURG Q: Data Re-uploading Hybrid Network (Iris) ===")
    (X_train, y_train), (X_test, y_test) = bq.data.load_iris_dataset(seed=42)

    q_layer = bq.layers.QuantumLayer(
        qubits=4,
        circuit="data_reuploading",
        n_layers=3,
        entangler="ring",
        measurements="zz_corr",
        gradient="adjoint",
        auto_project_inputs=False,
        seed=42,
    )
    grad_check = verify_layer_gradients(q_layer)
    print("Gradient Check:", grad_check)

    model = bq.HybridModel(
        layers=[
            q_layer,
            bq.layers.Dense(3),
        ],
        name="iris_reuploading_qnn",
    )
    trainer = bq.Trainer(
        model=model,
        optimizer="adam",
        learning_rate=0.05,
        quantum_learning_rate=0.05,
        seed=42,
        log_interval=5,
    )
    trainer.fit((X_train, y_train), val_data=(X_test, y_test), epochs=25, batch_size=24)
    print("\nIris Test Metrics:", trainer.evaluate((X_test, y_test)))
    print("Model Summary:", model.parameter_summary())


if __name__ == "__main__":
    main()
