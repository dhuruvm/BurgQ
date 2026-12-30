# Training Guide & Release Criteria

## Fast Tiered Installation

Use the bootstrap helpers (`scripts/bootstrap.ps1` on Windows or `scripts/bootstrap.sh` on Linux/macOS) to place the Python environment on a fast local NTFS/SSD drive (avoiding slow FAT32 removable USB copies) and install packages with `uv` hardlinks:

```powershell
# Windows PowerShell
.\scripts\bootstrap.ps1
```

Or install only the extras your workflow needs:
- Core: `pip install -e .` (`numpy`, `pyyaml`, `click`, `torch` + Rust `_burgq_core`)
- ML helpers: `pip install -e ".[ml]"` (`scipy`, `scikit-learn`; pure-NumPy fallbacks work without it)
- Q# & QIR: `pip install -e ".[qsharp]"`
- IBM Quantum / Qiskit: `pip install -e ".[qiskit]"`
- Azure Quantum live QPU: `pip install -e ".[azure]"`
- Full local dev stack: `pip install -e ".[all,dev]"`

## Quick Hybrid Training Example

```python
import burgq as bq

(X_train, y_train), (X_test, y_test) = bq.data.make_quantum_moons(seed=42)

model = bq.HybridModel(
    classical=bq.layers.Dense(16),
    quantum=bq.layers.QuantumLayer(
        qubits=4,
        circuit="variational",
        init_strategy="identity_block",
        trainable_scaling=True,
    ),
    output=bq.layers.Dense(2),
)

trainer = bq.Trainer(
    model=model,
    optimizer="adam",
    learning_rate=0.04,
    quantum_learning_rate=0.05,
    lr_scheduler="cosine",
    grad_accum_steps=1,
    memory_budget_mb=1024.0,
    seed=42,
)
history = trainer.fit((X_train, y_train), val_data=(X_test, y_test), epochs=20)
print(trainer.evaluate((X_test, y_test)))
```

## Memory-Bounded & Low-GPU/CPU Training

- `memory_budget_mb`: Scopes the Rust `burgq-memory` global allocator budget for the training run and rejects oversized statevector allocations explicitly instead of OOM-crashing.
- `burgq memory`: Prints current Rust pool/cache statistics and estimated MB per qubit count (`statevector`, `adjoint 4x`, `density matrix`).
- `grad_accum_steps`: Accumulates gradients over multiple micro-batches before stepping the optimizer to keep peak memory small.
- `amp_dtype`: Optional `"bf16"` or `"fp16"` mixed precision via `torch.autocast` on supported devices.
- `lr_scheduler="cosine"`: Wraps `torch.optim.lr_scheduler.CosineAnnealingLR` around the inner optimizer.
- `micro_batch_size` on `QuantumLayer`: Splits large batch dispatches into bounded chunks before calling Rust/Q# backends.

## Long-Context Quantum Memory

`LongContextQuantumTransformer` processes arbitrarily long sequences in bounded windows without O(T²) attention matrices:
- **Streaming multiscale coordinates**: `_multiscale_pos_features` combines horizon decay basis functions and geometric sinusoidal phases directly from token index `start..start+seg_len` (no fixed `max_seq_len`).
- **Cross-window causal short-conv**: Carries only a `3`-token depthwise cache across windows (`O(B·3·D)` memory).
- **Online log-sum-exp salience pooling**: Decouples positional bias from content values (`val_seg = tok_seg + (out_seg - seg)`) and aggregates across all segments with `K >= 4` heads and learnable multi-timescale `horizon_slopes` in `O(B·K·D)` memory (`-inf`-free).
- **Persistent hybrid memory**: Pairs `QuantumMemoryCell` (recurrent dual-input qubit compressor), a high-retention gated residual highway, activation checkpointing, and an optional CPU-resident `EpisodicContextStore`.
- **Empirical check**: On `make_long_context_recall_dataset` (`T=128`, `window=16`, 8 segments, CPU only), `LongContextQuantumTransformer` achieves `1.000` test accuracy vs `0.550` for a truncated (`last 16`) classical Transformer, with linear forward latency scaling (`T=128: 64.7 ms`, `T=256: 121.3 ms`, `T=512: 253.1 ms`).

## High-Fidelity Qubit Training & `QuantumLoRA`

- **Barren-plateau mitigation**: Set `init_strategy="identity_block"`, `trainable_scaling=True`, and `trainable_output_scale=True` on `QuantumLayer`.
- **Quantum Natural Gradient (`optimizer="qng"`)**: Uses Rust's exact forward-tangent Fubini-Study Quantum Geometric Tensor to precondition quantum parameter updates. Note: On shallow 4-qubit Two Moons, verified benchmarks show Adam `0.925` vs QNG `0.875`; evaluate empirically per circuit family rather than assuming QNG always dominates.
- **`QuantumLoRA` (`burgq.adapters.inject_quantum_lora`)**: Freezes a pretrained classical backbone and inserts zero-initialized trainable quantum low-rank residual adapters (`268/1486` = `18.0%` trainable params, reaching `0.900–0.960` on Moons).

## Practical Training Telemetry

Every epoch emits an `EpochMetrics` record (and optional JSONL telemetry log) exposing:
- `train_loss`, `train_acc`, `val_loss`, `val_acc`, `val_macro_f1`
- `classical_grad_norm`, `quantum_grad_norm`, `quantum_grad_variance`, `barren_plateau_warning`
- `forward_circuits`, `backward_circuits`, `total_shots`
- `wall_time_s`, `quantum_time_s`

## Release Criteria

| ID | Criterion | Verification Method |
| --- | --- | --- |
| RC-1 | All **10** Rust crates (incl. `burgq-memory`) compile cleanly with zero clippy warnings and pass unit tests | `cargo test --workspace` & `cargo clippy --workspace -- -D warnings` |
| RC-2 | Native PyO3 extension `_burgq_core` (`v0.2.0`) builds in release mode and installs into venv | `maturin develop --release` |
| RC-3 | Rust, Q#, and Qiskit exact statevectors agree within `1e-10` on all supported gates/observables | `pytest tests/quantum/` |
| RC-4 | Adjoint & Parameter-Shift (2-term & 4-term) match finite differences within `1e-5` (and pass `torch.autograd.gradcheck`) | `pytest tests/python/test_gradients.py` & `burgq verify-gradients` |
| RC-5 | Authentic Base-Profile QIR LLVM IR (`__quantum__qis__`) & OpenQASM 3.0 round-trip succeed | `pytest tests/quantum/test_qir_and_qasm3.py` & `burgq qir` |
| RC-6 | Hybrid models train on both Rust and Q# backends with deterministic seed replay, SHA-256 checkpoints, all 4 Quantum Transformer placements, `LongContextQuantumTransformer` recall, `QuantumLoRA`, QNG, and ZNE+Readout mitigation | `pytest tests/` (**43/43** passed) |
| RC-7 | All **5** examples, CLI commands (`info`, `doctor`, `memory`, `verify-gradients`, `qir`), and the **8-category** reproducible benchmark suite run cleanly and report real measured metrics (honestly flagging unconfigured live QPU access) | `burgq benchmark --output-dir benchmarks/results` |
