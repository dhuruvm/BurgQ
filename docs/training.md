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

## Quick Hybrid Training Example (GPU & CPU Native)

```python
import torch
import burgq as bq

(X_train, y_train), (X_test, y_test) = bq.data.make_quantum_moons(seed=42)

model = bq.HybridModel(
    classical=bq.layers.Dense(16),
    quantum=bq.layers.QuantumLayer(
        qubits=4,
        circuit="variational",
        backend="torch_simulator",  # native CUDA / Apple MPS / CPU; or "rust_simulator"
        gradient="backprop",        # supports create_graph=True & torch.compile(fullgraph=True)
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
    device="auto",                  # resolves cuda > mps > cpu honestly
    lr_scheduler="cosine",
    restore_best_weights=True,
    memory_budget_mb=1024.0,
    seed=42,
)
history = trainer.fit((X_train, y_train), val_data=(X_test, y_test), epochs=20)
print(trainer.evaluate((X_test, y_test)))
```

`torch.compile(model, fullgraph=True)` runs with **0 Dynamo graph breaks** on both `torch_simulator` and `rust_simulator` (via `burgq::quantum_layer_exec` / `burgq::quantum_layer_bwd` custom ops). Checkpoints save in zero-pickle **SHA-256 `BQCKPT02`** format (`save_checkpoint`, `inspect_checkpoint`, `load_checkpoint`, `resume_from=...`), with legacy `BQCKPT01` blocked unless `allow_unsafe_pickle=True`.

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
- **Empirical check**: On `make_long_context_recall_dataset` (`T=128`, `window=16`, 8 segments, CPU only), `LongContextQuantumTransformer` achieves **`1.000`** test accuracy with linear forward latency scaling (`T=128: 63.4 ms`, `T=256: 117.7 ms`, `T=512: 236.3 ms`). With the **v1.0 Gated Delta-Rule associative matrix memory** (`delta_decay_logit=8.5`, sparse write bias `-3.0`, residual key/query projections, `delta_head`), it also solves multi-key associative recall at **`T=512`** (`>= 0.95` accuracy vs `0.25` random chance) and supports `task="causal_lm"` with `O(1)`-state `forward_step` decoding via `QuantumRecurrentCache`.

## High-Fidelity Qubit Training & `QuantumLoRA`

- **Barren-plateau mitigation**: Set `init_strategy="identity_block"`, `trainable_scaling=True`, and `trainable_output_scale=True` on `QuantumLayer`.
- **Quantum Natural Gradient (`optimizer="qng"`)**: Uses Rust's exact forward-tangent Fubini-Study Quantum Geometric Tensor (`<= 12q` full, `13..=18q` block-diagonal `run_fubini_study_block_metric`, explicit `RuntimeWarning` fallback above `18q`). On v1.0 Two Moons benchmark, **QNG reaches `0.950`** vs Adam `0.925`.
- **`QuantumLoRA` (`burgq.adapters.inject_quantum_lora`)**: Freezes a pretrained classical backbone, supports regex `target_modules` matching, persists compact zero-pickle adapters via `save_lora_adapter` / `load_lora_adapter`, and reaches `0.900` on Moons with only `18.0%` (`268/1486`) trainable parameters.

## Practical Training Telemetry

Every epoch emits an `EpochMetrics` record (and optional JSONL telemetry log) exposing:
- `train_loss`, `train_acc`, `val_loss`, `val_acc`, `val_macro_f1`
- `classical_grad_norm`, `quantum_grad_norm`, `quantum_grad_variance`, `barren_plateau_warning`
- `forward_circuits`, `backward_circuits`, `total_shots`
- `wall_time_s`, `quantum_time_s`

## Release Criteria

| ID | Criterion | Verification Method |
| --- | --- | --- |
| RC-1 | All **11** Rust crates (incl. `burgq-memory` & `burgq-mps`) compile cleanly with zero clippy warnings and pass unit tests | `cargo test --workspace --release` (**19/19**) & `cargo clippy --workspace -- -D warnings` |
| RC-2 | Native PyO3 extension `_burgq_core` (`v1.0.0`) builds in release mode and installs into venv | `maturin develop --release` |
| RC-3 | Torch (`fp64`), Rust, Q#, and Qiskit exact statevectors agree within `1e-12` / `7.77e-16` on all 20 gates/observables | `pytest tests/quantum/` & `test_rg5` |
| RC-4 | Adjoint, Backprop, & Parameter-Shift (2-term & 4-term) match finite differences (`<= 3.8e-10`), `create_graph=True` HVP works, and `torch.compile(fullgraph=True)` has `0` Dynamo graph breaks | `pytest tests/python/test_gradients.py`, `test_rg5`, & `burgq verify-gradients` |
| RC-5 | Authentic Base-Profile QIR LLVM IR, symbolic parametric QIR (`@BurgQParametricEntry`), DAG/ZYZ/SABRE passes, & OpenQASM 3.0 round-trip succeed | `pytest tests/quantum/test_qir_and_qasm3.py`, `test_rg7`, & `burgq qir` |
| RC-6 | Zero-pickle `BQCKPT02`, `MitigatedBackendWrapper` VJP, `T_1` Quantum-Jump (`-0.6000`), `8q` Kraus DM (`37.6 ms`), `64q` MPS (`0.23 ms`), `T=512` Delta-Rule recall (`>= 0.95`), `causal_lm`, QNG (`0.950`), `QuantumLoRA`, `JobLedger`, & Studio TUI all pass | `pytest tests/ -v` (**57/57**) |
| RC-7 | CLI commands (`info`, `doctor`, `memory`, `themes`, `jobs`, `verify-gradients`) and the **8-category** reproducible benchmark suite run cleanly and report real measured metrics (honestly flagging unconfigured live QPU access and CPU-only PyTorch host) | `burgq benchmark --output-dir benchmarks/results` |
