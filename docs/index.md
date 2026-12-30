# BURG Q Documentation Hub

Welcome to the official documentation for **BURG Q v0.2.0** — a modular, reproducible hybrid quantum–classical AI training framework built with **Python**, **Rust** (10 crates), and **Q# / QIR v1.7**.

## Core Guides

| Document | Description |
| --- | --- |
| [Quickstart Guide](quickstart.md) | Prerequisites, fast NTFS/SSD setup, `burgq doctor`, first training run, checkpoints, and running all 5 examples |
| [Architecture & IR](architecture.md) | Layered system diagram, 10 Rust crates, BHIR/MLIR dialect, and long-context memory architecture |
| [Mathematical Foundation](mathematics.md) | Little-endian conventions, Adjoint VJP, 2/4-term Parameter-Shift, Kraus channels, Fubini-Study QNG, unitary folding ZNE |
| [Backends & Hardware Adapters](backends.md) | `rust_simulator`, `noisy_*`, `hardware_twin`, `qsharp`, `ibm_quantum`, `azure_quantum`, and honest credential limits |
| [Training Guide & Release Criteria](training.md) | Memory-bounded training, long-context streaming memory, `QuantumLoRA`, QNG vs Adam, and Release Criteria (`RC-1`–`RC-7`) |
| [API Reference](api_reference.md) | Public Python modules, classes, and constructor signatures |
| [CLI Reference](cli.md) | Complete reference for all 14 `burgq` CLI commands, interactive Studio REPL, themes, and flags |
| [v1.0 Production Build & Forensic Spec](BURG_Q_v1_Production_Build_Spec.md) | Complete forensic audit of `v0.2.0` (18 verified findings) and `v1.0.0 LTS` production build blueprint (`M1`–`M6`, `RG-1`–`RG-12`) |

## Examples & Empirical Evidence

- **Runnable Examples:**
  1. [`examples/basic_quantum_circuit/run_basic_circuit.py`](../examples/basic_quantum_circuit/run_basic_circuit.py) — Cross-backend simulation & QIR/OpenQASM 3.0 lowering
  2. [`examples/hybrid_classifier/train_hybrid_classifier.py`](../examples/hybrid_classifier/train_hybrid_classifier.py) — End-to-end hybrid classifier on Two Moons
  3. [`examples/hybrid_neural_network/train_data_reuploading.py`](../examples/hybrid_neural_network/train_data_reuploading.py) — Data re-uploading & gradient checks
  4. [`examples/transformer_experiment/run_transformer_study.py`](../examples/transformer_experiment/run_transformer_study.py) — Controlled 4-placement Quantum Transformer ablation
  5. [`examples/long_context_memory/run_long_context_demo.py`](../examples/long_context_memory/run_long_context_demo.py) — Long-context recall (`T=128`), `QuantumLoRA`, and error-mitigated hardware twin
- **Latest Verified Benchmark Report:** [`benchmarks/results/latest_report.md`](../benchmarks/results/latest_report.md)
- **Machine-Readable Benchmark JSON:** [`benchmarks/results/latest_results.json`](../benchmarks/results/latest_results.json)

## Community & Project Governance

- [Changelog](../CHANGELOG.md)
- [Contributing Guide](../CONTRIBUTING.md)
- [Code of Conduct](../CODE_OF_CONDUCT.md)
- [Security Policy](../SECURITY.md)
- [Citation Metadata (`CITATION.cff`)](../CITATION.cff)
