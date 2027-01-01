# Quickstart Guide

This guide takes you from a fresh clone of **BURG Q** to verified simulation, hybrid training, checkpoint inspection, and running all 5 examples.

## Prerequisites

- **Python** `3.11`, `3.12`, or `3.13`
- **Rust toolchain** (`stable`, with `cargo`, `rustc`, and `clippy` — see [rust-lang.org](https://rustup.rs/))
- **C/C++ build tools** (MSVC Build Tools on Windows, `build-essential` on Linux, Xcode CLT on macOS)
- **Recommended:** [`uv`](https://docs.astral.sh/uv/) for fast hardlink package installation

## 1. Clone & Bootstrap (Recommended)

```bash
git clone https://github.com/Obscuro-Studio/BurgQ.git
cd BurgQ
```

### Windows (PowerShell)

`scripts/bootstrap.ps1` automatically detects slow FAT32/exFAT/removable drives and places the virtual environment on a fast NTFS SSD (`%LOCALAPPDATA%\burgq-venv`), enables `UV_LINK_MODE=hardlink`, installs dependencies, and builds the release PyO3 extension `_burgq_core`.

```powershell
# Full local stack (PyTorch, Q#, Qiskit, sklearn, pytest, maturin)
.\scripts\bootstrap.ps1

# Or minimal core only (PyTorch, numpy, pyyaml, click, pytest, maturin)
.\scripts\bootstrap.ps1 -Profile minimal
```

### Linux / macOS

```bash
# Full local stack
./scripts/bootstrap.sh all

# Minimal core only
./scripts/bootstrap.sh minimal
```

## 2. Manual Build (Optional)

If you manage your own virtual environment:

```bash
pip install -e ".[all,dev]"
maturin develop --release
```

## 3. Verify Environment Health

```bash
burgq info
burgq doctor
burgq memory
burgq verify-gradients
```

`burgq doctor` validates the native Rust core, `rust_simulator`, `qsharp_simulator`, and Base-Profile QIR compiler. If IBM Quantum or Azure Quantum credentials are not set, `doctor` reports `authenticated: false` honestly without failing local checks.

## 4. Train Your First Hybrid Model

```python
import burgq as bq

(X_train, y_train), (X_test, y_test) = bq.data.make_quantum_moons(seed=42)

model = bq.HybridModel(
    classical=bq.layers.Dense(16, activation="tanh"),
    quantum=bq.layers.QuantumLayer(
        qubits=4,
        circuit="variational",
        n_layers=2,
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
    memory_budget_mb=1024.0,
    seed=42,
)
trainer.fit(
    (X_train, y_train),
    val_data=(X_test, y_test),
    epochs=20,
    checkpoint_dir="runs/moons",
)
print(trainer.evaluate((X_test, y_test)))
```

## 5. Inspect a SHA-256 Verified Checkpoint (`BQCKPT01`)

```bash
burgq inspect-checkpoint runs/moons/best.bqckpt
```

Every checkpoint includes a binary header and SHA-256 digest checked by Rust (`burgq-serialization`) to detect corruption or tampering.

## 6. Run All 5 Examples

```bash
python examples/basic_quantum_circuit/run_basic_circuit.py
python examples/hybrid_classifier/train_hybrid_classifier.py
python examples/hybrid_neural_network/train_data_reuploading.py
python examples/transformer_experiment/run_transformer_study.py
python examples/long_context_memory/run_long_context_demo.py
```

## 7. Run Tests & Reproducible Benchmarks

```bash
cargo clippy --workspace -- -D warnings
cargo test --workspace
pytest tests/ -v
burgq benchmark --output-dir benchmarks/results
```
