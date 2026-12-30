"""Example 4: Experimental Quantum Transformer Ablation Study across Section 7 Placements."""

from __future__ import annotations

import time

import burgq as bq
from burgq.models import VALID_PLACEMENTS, HybridQuantumTransformer


def main() -> None:
    print("=== BURG Q: Hybrid Quantum Transformer Ablation Study ===")
    tr, te = bq.data.make_symbolic_sequence_dataset(n_samples=320, seq_len=8, vocab_size=12, seed=42)

    print(f"{'Placement':<22} | {'Params':>7} | {'QParams':>7} | {'Test Acc':>8} | {'Macro F1':>8} | {'Circuits':>8} | {'Time(s)':>7}")
    print("-" * 82)
    for placement in VALID_PLACEMENTS:
        t0 = time.perf_counter()
        model = HybridQuantumTransformer(
            placement=placement,
            vocab_size=12,
            d_model=16,
            n_heads=2,
            n_layers=2,
            d_ff=32,
            max_seq_len=16,
            num_classes=2,
            qubits=4,
            q_layers=1,
            seed=42,
        )
        trainer = bq.Trainer(
            model=model,
            optimizer="adam",
            learning_rate=0.015,
            quantum_learning_rate=0.03,
            seed=42,
            verbose=False,
        )
        hist = trainer.fit(tr, val_data=te, epochs=10, batch_size=32)
        ev = trainer.evaluate(te)
        elapsed = time.perf_counter() - t0
        ps = model.parameter_summary()
        total_circs = sum(m.forward_circuits + m.backward_circuits for m in hist)
        print(
            f"{placement:<22} | {ps['total_params']:>7d} | {ps['quantum_params']:>7d} | "
            f"{ev['accuracy']:>8.3f} | {ev['macro_f1']:>8.3f} | {total_circs:>8d} | {elapsed:>7.2f}"
        )


if __name__ == "__main__":
    main()
