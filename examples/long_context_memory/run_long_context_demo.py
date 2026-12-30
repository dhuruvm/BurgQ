"""Example 5: Long-Context Quantum Memory, QuantumLoRA Adaptation & Error-Mitigated Hardware Twin."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

import burgq as bq
from burgq.adapters import adapter_summary, inject_quantum_lora
from burgq.backends import CalibratedHardwareTwinBackend, get_backend
from burgq.compiler import build_circuit_spec
from burgq.memory import EpisodicContextStore, get_memory_stats, reset_memory_stats
from burgq.mitigation import CompositeMitigator, ReadoutErrorMitigator, ZeroNoiseExtrapolator
from burgq.models import ClassicalTransformerBaseline, LongContextQuantumTransformer


def main() -> None:
    print("=== BURG Q v0.2.0: Long-Context Memory, QuantumLoRA & Error Mitigation ===\n")

    # Part A: Long-context recall (signal at tokens 0..3, query at token 127)
    reset_memory_stats()
    tr, te = bq.data.make_long_context_recall_dataset(
        n_samples=240, seq_len=128, vocab_size=16, signal_tokens=4, seed=42
    )
    store = EpisodicContextStore(key_dim=16, value_dim=16, capacity=512)
    lc_model = LongContextQuantumTransformer(
        vocab_size=16,
        d_model=16,
        n_heads=2,
        n_layers=1,
        d_ff=32,
        window_size=16,
        num_memory_tokens=4,
        num_classes=2,
        qubits=4,
        q_layers=1,
        activation_checkpointing=True,
        episodic_store=store,
        seed=42,
    )
    lc_trainer = bq.Trainer(lc_model, optimizer="adam", learning_rate=0.03, seed=42, verbose=False)
    lc_trainer.fit(tr, val_data=te, epochs=24, batch_size=32)
    lc_eval = lc_trainer.evaluate(te)

    # Compare against truncated window=16 classical Transformer seeing only last 16 tokens
    trunc_tr = (tr[0][:, -16:], tr[1])
    trunc_te = (te[0][:, -16:], te[1])
    trunc_model = ClassicalTransformerBaseline(
        vocab_size=16, d_model=16, n_heads=2, n_layers=1, d_ff=32, max_seq_len=16, num_classes=2
    )
    trunc_trainer = bq.Trainer(trunc_model, optimizer="adam", learning_rate=0.03, seed=42, verbose=False)
    trunc_trainer.fit(trunc_tr, val_data=trunc_te, epochs=24, batch_size=32)
    trunc_eval = trunc_trainer.evaluate(trunc_te)

    mem_stats = get_memory_stats()
    print(f"[Part A] Long-Context Recall (seq_len=128, window=16, 8 segments, CPU only)")
    print(f"  LongContextQuantumTransformer acc : {lc_eval['accuracy']:.3f} (params={lc_model.parameter_summary()['total_params']})")
    print(f"  Truncated Classical (last 16) acc : {trunc_eval['accuracy']:.3f}")
    print(f"  Rust Arena pooled_reuses={mem_stats['pooled_reuses']} peak_mb={mem_stats['peak_mb']:.4f} cache_hits={mem_stats['cache_hits']}")

    # Part B: QuantumLoRA adaptation on frozen classical backbone
    print("\n[Part B] QuantumLoRA Parameter-Efficient Adaptation (Moons)")
    (X_tr, y_tr), (X_te, y_te) = bq.data.make_quantum_moons(n_samples=200, noise=0.12, seed=42)
    backbone = nn.Sequential(
        nn.Linear(2, 32),
        nn.Tanh(),
        nn.Linear(32, 32),
        nn.Tanh(),
        nn.Linear(32, 2),
    )
    inject_quantum_lora(backbone, target_modules=["2"], qubits=4, q_layers=1, alpha=4.0, seed=42)
    ad_sum = adapter_summary(backbone)
    lora_trainer = bq.Trainer(backbone, optimizer="adam", learning_rate=0.04, seed=42, verbose=False)
    lora_trainer.fit((X_tr, y_tr), val_data=(X_te, y_te), epochs=15, batch_size=32)
    lora_eval = lora_trainer.evaluate((X_te, y_te))
    print(f"  Trainable params: {ad_sum['trainable_params']} / {ad_sum['total_params']} ({ad_sum['trainable_pct']:.1f}%)")
    print(f"  Adapted Test Accuracy: {lora_eval['accuracy']:.3f}")

    # Part C: Zero-Noise Extrapolation + Readout Mitigation on Calibrated Hardware Twin
    print("\n[Part C] Error Mitigation on CalibratedHardwareTwinBackend (4q linear topology)")
    spec = build_circuit_spec("variational", qubits=4, n_layers=1, entangler="linear")
    xs = [0.35, -0.5, 0.7, -0.25]
    ws = [0.2 * (i + 1) for i in range(spec.num_weights)]
    exact = np.array(get_backend("rust_simulator").execute_batch_forward(spec, [xs], ws).expectations[0])

    twin_raw = CalibratedHardwareTwinBackend(num_qubits=5, mitigator=None)
    raw = np.array(twin_raw.execute_batch_forward(spec, [xs], ws, shots=None).expectations[0])

    mit = CompositeMitigator(
        zne=ZeroNoiseExtrapolator(scale_factors=(1, 3, 5), method="richardson"),
        readout=ReadoutErrorMitigator(readout_error=0.02),
    )
    twin_mit = CalibratedHardwareTwinBackend(num_qubits=5, mitigator=mit)
    mitigated = np.array(twin_mit.execute_batch_forward(spec, [xs], ws, shots=None).expectations[0])

    rmse_raw = float(np.sqrt(np.mean((raw - exact) ** 2)))
    rmse_mit = float(np.sqrt(np.mean((mitigated - exact) ** 2)))
    print(f"  Unmitigated Hardware Twin RMSE : {rmse_raw:.4f}")
    print(f"  ZNE + Readout Mitigated RMSE   : {rmse_mit:.4f}")


if __name__ == "__main__":
    main()
