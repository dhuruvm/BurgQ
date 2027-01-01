<div align="center">
  <img src="../assets/burgq-banner.png" alt="BURG Q by Obscuro Studio" width="100%" />
  <p><img src="../assets/burgq-icon.png" alt="BurgQ Icon" width="44" align="absmiddle" /> &nbsp;<strong>Published by Obscuro Studio</strong></p>
</div>

# BURG Q Documentation Hub

Welcome to the official documentation for **BURG Q v3.0.0** by **Obscuro Studio** — an industrial hybrid quantum–classical AI, VLM, agentic & FTQC/QEC library built with **Python**, **Rust** (13 crates), and **Q# / QIR v1.7**.

## Core Guides

| Document | Description |
| --- | --- |
| [Quickstart Guide](quickstart.md) | Prerequisites, fast NTFS/SSD setup, `burgq doctor`, first training run, checkpoints, and running all 5 examples |
| [Architecture & IR](architecture.md) | Layered system diagram, 11 Rust crates, BHIR/MLIR dialect, and long-context memory architecture |
| [Mathematical Foundation](mathematics.md) | Little-endian conventions, Adjoint VJP, 2/4-term Parameter-Shift, Kraus channels, Fubini-Study QNG, unitary folding ZNE |
| [Backends & Hardware Adapters](backends.md) | `torch_simulator`, `mps_simulator`, `rust_simulator`, `noisy_*`, `hardware_twin`, `qsharp`, `ibm_quantum`, `azure_quantum` |
| [Training Guide & Release Criteria](training.md) | Native GPU/CPU training, memory-bounded training, long-context memory, `QuantumLoRA`, QNG vs Adam, and Release Criteria |
| [API Reference](api_reference.md) | Public Python modules, classes, and constructor signatures |
| [CLI Reference](cli.md) | Complete reference for all `burgq` CLI commands, interactive Studio REPL, themes, and flags |
| [v1.0 Production Build & Forensic Spec](BURG_Q_v1_Production_Build_Spec.md) | Forensic audit of `v0.2.0` (18 verified findings), `v1.0.0` blueprint, and Section 7 verification record |
| [v2.0 Universal Library Launch Spec](BURG_Q_v2_Universal_Library_Spec.md) | Full `pip install burgq` launch plan: Unsloth-class LLMs, NeMo-class recipes/RL/FSDP2, JAX/Keras 3/ONNX/GGUF/vLLM, `burgq-gpu`, `burgq-clifford` |
| [Burg Mantis (46.15M) Real Training & Ollama Report](BURG_MANTIS_REAL_TRAINING_REPORT.md) | End-to-end from-scratch `46.15M` LLM pretraining + SFT on 13 HF datasets (`90.11M` tokens, RTX 5050 `33.3k tok/s`), native Ollama `GGUF v3 (Q8_0)` export (`1,319 tok/s`), and live 12-turn evaluation |

## Examples & Empirical Evidence

- **Runnable Examples:**
  1. [`examples/basic_quantum_circuit/run_basic_circuit.py`](../examples/basic_quantum_circuit/run_basic_circuit.py) — Cross-backend simulation & QIR/OpenQASM 3.0 lowering
  2. [`examples/hybrid_classifier/train_hybrid_classifier.py`](../examples/hybrid_classifier/train_hybrid_classifier.py) — End-to-end hybrid classifier on Two Moons
  3. [`examples/hybrid_neural_network/train_data_reuploading.py`](../examples/hybrid_neural_network/train_data_reuploading.py) — Data re-uploading & gradient checks
  4. [`examples/transformer_experiment/run_transformer_study.py`](../examples/transformer_experiment/run_transformer_study.py) — Controlled 4-placement Quantum Transformer ablation
  5. [`examples/long_context_memory/run_long_context_demo.py`](../examples/long_context_memory/run_long_context_demo.py) — Long-context recall (`T=128`), `QuantumLoRA`, and error-mitigated hardware twin
- **Latest Verified Benchmark Report:** [`benchmarks/results/latest_report.md`](../benchmarks/results/latest_report.md)
- **Machine-Readable Benchmark JSON:** [`benchmarks/results/latest_results.json`](../benchmarks/results/latest_results.json)
- **Real From-Scratch LLM Training & Ollama GGUF Test Suite (`Burg Mantis 46.15M`):** [`results/burg_mantis_real_test/`](../results/burg_mantis_real_test/README.md) & [`benchmarks/results/burg_mantis_real_training/`](../benchmarks/results/burg_mantis_real_training/README.md)

## Community & Project Governance

- [Changelog](../CHANGELOG.md)
- [Contributing Guide](../CONTRIBUTING.md)
- [Code of Conduct](../CODE_OF_CONDUCT.md)
- [Security Policy](../SECURITY.md)
- [Citation Metadata (`CITATION.cff`)](../CITATION.cff)
