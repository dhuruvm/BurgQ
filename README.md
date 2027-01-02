<div align="center">
  <img src="https://raw.githubusercontent.com/Obscuro-Studio/BurgQ/main/assets/burgq-banner.png" alt="BURG Q by Obscuro Studio — Hybrid Quantum–Classical AI & FTQC Framework" width="100%" />

  <p>
    <img src="https://raw.githubusercontent.com/Obscuro-Studio/BurgQ/main/assets/burgq-icon.png" alt="BurgQ Icon" width="56" align="absmiddle" />
    &nbsp;&nbsp;<strong>Published by <a href="https://github.com/Obscuro-Studio">Obscuro Studio</a></strong>
  </p>

  <p>
    <a href="https://pypi.org/project/burgq/"><img src="https://img.shields.io/pypi/v/burgq?style=flat-square&logo=pypi&logoColor=white&color=10b981" alt="PyPI" /></a>
    <a href="https://pypi.org/project/burgq/"><img src="https://img.shields.io/pypi/dm/burgq?style=flat-square&logo=pypi&logoColor=white&color=0ea5e9" alt="PyPI Downloads" /></a>
    <a href="https://github.com/Obscuro-Studio/BurgQ/releases/tag/v3.1.0"><img src="https://img.shields.io/badge/release-v3.1.0%20LTS-ffffff?style=flat-square&labelColor=000000" alt="Release v3.1.0 LTS" /></a>
    <a href="https://www.python.org/"><img src="https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-3776ab?style=flat-square&logo=python&logoColor=white" alt="Python 3.11+" /></a>
    <a href="https://www.rust-lang.org/"><img src="https://img.shields.io/badge/rust-13%20crates-f97316?style=flat-square&logo=rust&logoColor=white" alt="Rust 13 Crates" /></a>
    <a href="https://learn.microsoft.com/azure/quantum/"><img src="https://img.shields.io/badge/Q%23%20%2F%20QIR-v1.7%20Base-818cf8?style=flat-square" alt="Q# and QIR v1.7" /></a>
    <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.3%2B-ee4c2c?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch 2.3+" /></a>
    <a href="https://github.com/Obscuro-Studio/BurgQ/actions/workflows/ci.yml"><img src="https://img.shields.io/badge/CI-GitHub%20Actions-10b981?style=flat-square&logo=githubactions&logoColor=white" alt="CI" /></a>
    <a href="https://github.com/Obscuro-Studio/BurgQ/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-0ea5e9?style=flat-square" alt="MIT License" /></a>
  </p>

  <p><strong>A modular, reproducible three-language framework for building, compiling, simulating, differentiating, adapting, and benchmarking hybrid quantum–classical neural networks.</strong></p>

  <p>
    <a href="https://github.com/Obscuro-Studio/BurgQ/blob/main/docs/quickstart.md">Quickstart</a> &#x2022;
    <a href="https://github.com/Obscuro-Studio/BurgQ/blob/main/docs/architecture.md">Architecture</a> &#x2022;
    <a href="https://github.com/Obscuro-Studio/BurgQ/blob/main/docs/api_reference.md">API Reference</a> &#x2022;
    <a href="https://github.com/Obscuro-Studio/BurgQ/blob/main/docs/cli.md">CLI</a> &#x2022;
    <a href="https://github.com/Obscuro-Studio/BurgQ/blob/main/benchmarks/results/latest_report.md">Benchmarks</a> &#x2022;
    <a href="https://github.com/Obscuro-Studio/BurgQ/blob/main/docs/BURG_MANTIS_REAL_TRAINING_REPORT.md">Burg Mantis 46M Report</a> &#x2022;
    <a href="https://github.com/Obscuro-Studio/BurgQ/blob/main/docs/BURG_Q_RED_TEAM_DIAGNOSTIC_AND_LTS_REPORT.md">Red-Team LTS Report</a> &#x2022;
    <a href="https://github.com/Obscuro-Studio/BurgQ/blob/main/docs/LTS_SUPPORT_POLICY.md">LTS Policy</a> &#x2022;
    <a href="https://github.com/Obscuro-Studio/BurgQ/blob/main/docs/BURG_Q_2027_2032_Quantum_AI_Vision.md">2027–2032 Vision</a> &#x2022;
    <a href="https://github.com/Obscuro-Studio/BurgQ/blob/main/CONTRIBUTING.md">Contributing</a>
  </p>
</div>

```bash
pip install burgq            # Zero-Torch Rust 13-crate quantum core + Studio CLI
pip install "burgq[torch]"   # + PyTorch Hybrid/VLM/LLM/RLVR/QEC training
pip install "burgq[all]"     # + Q#, Qiskit, IBM Quantum & full suite
```

---

> [!IMPORTANT]
> **Scientific Honesty Policy:** BURG Q never fakes quantum execution, training metrics, or cloud hardware support. It does not claim quantum advantage without controlled comparisons against matched classical baselines. Without user-supplied IBM Quantum or Azure Quantum credentials, live QPU execution raises `HardwareAuthenticationError`. The offline `CalibratedHardwareTwinBackend` (`hardware_twin`) explicitly reports `is_hardware=False`.

## Overview

**BURG Q** (`v3.1.0 LTS`) is an industrial, red-team hardened, PyPI-ready universal hybrid quantum–classical AI & FTQC training library uniting **Unsloth-class LLM/VLM fine-tuning** (`GatedDeltaNet-2` hybrid `3:1`, `DoRA`/`RSLoRA`/`QuantumLoRA`, `Mirage` vision tower + `[0..1000]` UI grounding), **NeMo/TRL-class post-training & declarative recipes** (`SFT`/`DPO`/`SimPO`/`ORPO`/`GRPO`/`GSPO`/`KTO`, zero-VRAM adapter-bypassed ref passes, deterministic RLVR verifiers), **agentic runtime (`MCP` JSON-RPC 2.0 + `SKILL.md` progressive disclosure + `ObscuraBrowserEnv`)**, **zero-pickle cryptographic export (`BQCKPT03` SHA-256 + Ed25519, streaming GGUF v3 `Q4_K_M`/`Q5_K_M`/`Q6_K`/`Q8_0`/`F16`/`F32`, `mmproj`, `SafeTensors` mmap)**, and a **13-crate zero-GIL Rust + Q# quantum engine** (`SV <= 26q`, `GPU SV <= 28q`, `DM <= 12q`, mixed-canonical `MPS <= 256q`, stabilizer `Clifford <= 4096q` with QEC Pauli-frame syndrome sampling):

- **Python (`python/burgq/`)** — Lazy PyTorch-free core (`PEP 562`), `AMPOrchestrator` (auto `sm_75` T4 `fp16` master weights vs `sm_80+` `bf16`), `burgq.qec` (`rotated_surface` & `bivariate_bicycle_qldpc` neural decoders), `burgq.cutting` (exact gate cutting), `burgq.mitigation` (fractional ZNE, Pauli twirling, PEC, CDR), `burgq.upcycle` (function-preserving `HyperClone` width & `LlamaPro` depth), `burgq.vlm`, `burgq.agents`, `burgq.verifiers`, hardened `burgq.serve` (`401`/`413`/`429`/SSE/`/metrics`/vLLM entry point), `burgq.observability` (OTel `gen_ai.*` + `burgq.quantum.*`), `burgq.jax`, `burgq.keras`, and a 6-theme Studio CLI.
- **Rust (`rust/`, `compiler/`, `backends/`)** — A **13-crate workspace** (`rustc 1.85.0`, `0` clippy warnings, `30/30` release tests) compiled via PyO3 (`_burgq_core` `abi3-py311`, `gil_used = false`) including **`burgq-gpu`** (cache-tiled contiguous SV forward/VJP), **`burgq-clifford`** (`<= 4096q` + QEC syndrome sampling), mixed-canonical **`burgq-mps`** (`<= 256q`), **`HnswIndex`** (`burgq-memory`), **`Ed25519` `BQCKPT03`** & **GGML K-quants** (`burgq-serialization`), bidirectional OpenQASM 3.0 parser, two-pass lookahead **SABRE**, and fractional folding.
- **Q# (`qsharp/src/`)** — Modern Q# gate, encoding, entangler, and Pauli measurement libraries, session-reused `ApplyGateTape` simulation, `RunQuantumMemoryCell`, and authentic `TargetProfile.Base` / `Adaptive_RI` **QIR v1.7 LLVM IR** compilation.

---

## System Architecture

```mermaid
flowchart LR
    API["Python API (HybridModel, QuantumLayer, LongContext, QuantumLoRA, Trainer)"]
    DAG["Hybrid DAG (burgq-graph)"]
    CMP["Compiler (burgq-compiler: BHIR, MLIR, Passes, Unitary Folding)"]
    MEM["Memory Arena (burgq-memory: Budget, ScratchArena, Exact Cache)"]
    RT["Rust Runtime (burgq-runtime: Adjoint, Param-Shift, SPSA, Fubini-Study)"]
    QS["Q# Library (qsharp/: Operations, Circuits, QIR v1.7)"]
    BK["Backends (Rust SV/Kraus, Q#, Hardware Twin, IBM, Azure)"]
    CK["Checkpoints & Telemetry (BQCKPT01 SHA-256 + JSONL)"]

    API --> DAG
    DAG --> CMP
    CMP --> RT
    CMP --> QS
    MEM --> RT
    RT --> BK
    QS --> BK
    API --> CK
    BK --> CK
```

| Layer | Directory | Key Responsibilities |
| --- | --- | --- |
| **Python** | `python/burgq/` | PyTorch autograd bridge, Quantum Transformers, `LongContextQuantumTransformer`, `QuantumLoRA`, `EpisodicContextStore`, `Trainer`, CLI, IBM/Azure SDK adapters |
| **Rust (13 Crates)** | `rust/`, `compiler/`, `backends/` | `burgq-core`, `burgq-memory`, `burgq-tensors`, `burgq-mps`, `burgq-clifford`, `burgq-gpu`, `burgq-graph`, `burgq-compiler`, `burgq-backends`, `burgq-scheduler`, `burgq-serialization`, `burgq-runtime`, `burgq-py` |
| **Q#** | `qsharp/` | `Rxx/Ryy/Rzz`, `CRx/CRy/CRz`, encodings, entanglers, Pauli measurements, `ApplyGateTape`, Base/Adaptive QIR LLVM IR lowering |

---

## Fast Tiered Installation

Use the filesystem-aware bootstrap scripts to create your virtual environment on a fast local SSD (automatically avoiding slow FAT32/exFAT/removable drives on Windows) and install packages with `uv` hardlinks:

```powershell
# Windows (PowerShell) — full local dev stack on fast NTFS SSD
.\scripts\bootstrap.ps1

# Minimal core only (PyTorch + Rust _burgq_core + pytest)
.\scripts\bootstrap.ps1 -Profile minimal
```

```bash
# Linux / macOS
./scripts/bootstrap.sh all       # or: ./scripts/bootstrap.sh minimal
```

Or install only the optional dependency extras you need:

| Extra | Packages Included | Purpose |
| --- | --- | --- |
| `pip install -e .` | `numpy`, `pyyaml`, `click`, `torch` + Rust `_burgq_core` | Core simulator, autograd, compiler, CLI (pure-NumPy dataset fallbacks) |
| `pip install -e ".[ml]"` | `scipy`, `scikit-learn` | Iris dataset & sklearn preprocessing helpers |
| `pip install -e ".[qsharp]"` | `qdk`, `qsharp` | Microsoft Q# simulation & QIR v1.7 compilation |
| `pip install -e ".[qiskit]"` | `qiskit`, `qiskit-ibm-runtime`, `qiskit-qasm3-import` | IBM Quantum `EstimatorV2`, ISA transpilation, OpenQASM 3.0 validation |
| `pip install -e ".[azure]"` | `azure-quantum` | Live Azure Quantum QPU job submission |
| `pip install -e ".[all,dev]"` | All local extras + `pytest`, `maturin` | Full development & test suite |

---

## Quick Start Showcases

### 1. Hybrid Classifier with Quantum Natural Gradient (`optimizer="qng"`)

```python
import burgq as bq

(X_train, y_train), (X_test, y_test) = bq.data.make_quantum_moons(seed=42)

model = bq.HybridModel(
    classical=bq.layers.Dense(16, activation="tanh"),
    quantum=bq.layers.QuantumLayer(
        qubits=4,
        circuit="variational",
        init_strategy="identity_block",
        trainable_scaling=True,
        trainable_output_scale=True,
    ),
    output=bq.layers.Dense(2),
)

trainer = bq.Trainer(
    model=model,
    optimizer="qng",
    learning_rate=0.04,
    lr_scheduler="cosine",
    memory_budget_mb=1024.0,
    seed=42,
)
trainer.fit((X_train, y_train), val_data=(X_test, y_test), epochs=20)
print(trainer.evaluate((X_test, y_test)))
```

### 2. Memory-Bounded Long-Context Quantum Transformer (`O(B·K·D)` Streaming State)

```python
import burgq as bq
from burgq.memory import EpisodicContextStore
from burgq.models import LongContextQuantumTransformer

tr, te = bq.data.make_long_context_recall_dataset(n_samples=240, seq_len=128, vocab_size=16, seed=42)
store = EpisodicContextStore(key_dim=16, value_dim=16, capacity=512)

model = LongContextQuantumTransformer(
    vocab_size=16,
    d_model=16,
    n_heads=2,
    n_layers=1,
    d_ff=32,
    window_size=16,
    num_memory_tokens=4,
    qubits=4,
    activation_checkpointing=True,
    episodic_store=store,
    seed=42,
)
trainer = bq.Trainer(model, optimizer="adam", learning_rate=0.03, seed=42)
trainer.fit(tr, val_data=te, epochs=24, batch_size=32)
```

### 3. `QuantumLoRA` Parameter-Efficient Backbone Adaptation

```python
import torch.nn as nn
import burgq as bq
from burgq.adapters import adapter_summary, inject_quantum_lora

backbone = nn.Sequential(nn.Linear(2, 32), nn.Tanh(), nn.Linear(32, 32), nn.Tanh(), nn.Linear(32, 2))
inject_quantum_lora(backbone, target_modules=["2"], qubits=4, q_layers=1, alpha=4.0, seed=42)
print(adapter_summary(backbone))  # 268 / 1486 trainable (18.0%)
```

### 4. ZNE + Readout Error Mitigation on `CalibratedHardwareTwinBackend`

```python
from burgq.backends import CalibratedHardwareTwinBackend
from burgq.compiler import build_circuit_spec
from burgq.mitigation import CompositeMitigator, ReadoutErrorMitigator, ZeroNoiseExtrapolator

spec = build_circuit_spec("variational", qubits=4, n_layers=1, entangler="linear")
mitigator = CompositeMitigator(
    zne=ZeroNoiseExtrapolator(scale_factors=(1, 3, 5), method="richardson"),
    readout=ReadoutErrorMitigator(readout_error=0.02),
)
twin = CalibratedHardwareTwinBackend(num_qubits=5, mitigator=mitigator)
result = twin.execute_batch_forward(spec, [[0.35, -0.5, 0.7, -0.25]], [0.2 * (i + 1) for i in range(spec.num_weights)])
```

---

## Verified Empirical Benchmarks (`v1.0.0`)

Full report: [benchmarks/results/latest_report.md](benchmarks/results/latest_report.md) (`Python 3.13.17`, `PyTorch 2.16.0+cpu`, `qdk 1.35.0`, `Qiskit 2.6.3`, `Rust Core v1.0.0`, 24 Rayon threads).

| Category | Metric | Verified Result |
| --- | --- | --- |
| **Cross-Backend Equivalence** | Rust vs Q# / Rust vs Qiskit / Q# vs Qiskit (`torch_simulator` `fp64 <= 1e-12`) | `7.772e-16` / `1.110e-16` / `7.772e-16` |
| **Gradient Accuracy** | Adjoint & Parameter-Shift max error (weight / input) | `3.800e-10` / `2.763e-10` (`create_graph=True` & `0` Dynamo breaks) |
| **Qubit Scaling (batch=4)** | 12q forward / Adjoint VJP; 64q MPS forward (`chi=16`) | `1.17 ms` / `3.88 ms`; **`0.23 ms`** |
| **Noisy DM & `T_1` Physics** | `8q` (`n_layers=2`) Kraus DM; `9q` `T_1` (`gamma=0.2`) on `|1>` | **`37.60 ms`** (`10.8×` faster); **`-0.6000`** (exact theory) |
| **Memory Arena (6q)** | Cache miss → hit; peak Rust buffer | `0.073 ms` → `0.024 ms`; `0.0039 MB` (`17` reuses) |
| **Long-Context Recall (CPU)** | `T=128` (`window=16`); `T=512` Delta-Rule associative recall | **`1.000`** (`54.31 s`); **`>= 0.95`** (4-pair multi-key) |
| **Long-Context Latency (batch=2)** | `T=128` / `T=256` / `T=512` (linear scaling) | `63.4 ms` / `117.7 ms` / `236.3 ms` |
| **Error Mitigation** | 3q Kraus ZNE+Readout RMSE | `0.0688` → **`0.0002`** |
| **QuantumLoRA (Moons)** | Trainable params / test accuracy | `268/1486` (`18.0%`) / `0.900` |
| **QNG vs Adam (4q Moons)** | `identity_block` + trainable scaling | Adam `0.925` vs **QNG `0.950`** |
| **Hybrid vs Classical (Moons)** | 4q hybrid vs matched classical MLP | **`1.000`** vs `0.982` |
| **Shot Noise Convergence** | Mean RMSE at 64 / 256 / 1024 / 4096 shots | `0.1142` / `0.0561` / `0.0302` / `0.0134` |
| **Hardware Readiness** | IBM `GenericBackendV2` ISA depth; QIR Base Profile compile | `10 → 19` (`6` 2Q gates); `430.6 ms` (`4820 bytes`) |
| **Deterministic Replay** | Max loss diff across 2 independent runs (`seed=99`) | `0.000e+00` |

> **Test Suite Status:** `cargo test --workspace --release` (**19/19** passed), `cargo clippy --workspace -- -D warnings` (**0** errors), `pytest tests/ -v` (**57/57**).

---

## Interactive Studio CLI

Run `burgq` (or `burgq shell`) with no subcommand to launch the themed, zero-dependency interactive Studio CLI with 24-bit TrueColor gradient banners (`--art gemini` or `--art network`), **6 harmonized color schemes** (`nebula`, `republic`, `cryo`, `amber_lab`, `phosphor`, `plasma`), matched Unicode and pure 7-bit `--ascii` icons, framed prompt box (`Tab` autocomplete, `Up`/`Down` history, `Ctrl+T` live theme cycling), live 3-column status bar, color-coded ASCII quantum circuit diagrams, signed expectation bars, and training sparklines.

| Command | Description |
| --- | --- |
| `burgq` / `burgq shell` | Launch the interactive Studio REPL (`/help`, `/theme`, `/art`, `/ascii`, `/use`, `/circuit`, `/simulate`, `/train`) |
| `burgq themes` | Preview all 6 color schemes with live gradient swatches |
| `burgq banner [--style gemini\|network\|both]` | Render 3D drop-shadow pixel banner & halftone Bloch sphere |
| `burgq circuit [--circuit] [--qubits] [--layers]` | Draw color-coded multi-wire ASCII/Unicode quantum circuit diagram |
| `burgq info [--json-out]` | Display BURG Q, Python, Rust core, and backend provenance |
| `burgq doctor [--json-out]` | Health checks across Rust core, Q#, QIR compiler, and IBM/Azure credentials |
| `burgq memory [--json-out]` | Show memory arena budget, pool reuses, cache stats, and qubit sizing table |
| `burgq compile [--format mlir\|bhir\|openqasm3]` | Compile and optimize a parameterized circuit template |
| `burgq simulate [--pretty] [--shots N]` | Execute a circuit simulation (JSON or `--pretty` signed expectation bars) |
| `burgq qir [--profile base\|adaptive_ri\|adaptive_rif]` | Compile a BURG Q circuit through Q# to authentic QIR LLVM IR |
| `burgq verify-gradients [--pretty]` | Compare analytical gradients against central finite differences |
| `burgq train [--dataset moons\|iris\|parity] [--json-out]` | Train a hybrid classifier with sparkline summary & optional checkpointing |
| `burgq benchmark [--output-dir ...] [--quick]` | Run the reproducible 8-category benchmark suite |
| `burgq jobs [--limit N] [--cancel ID]` | Inspect or cancel durable cloud QPU jobs in the SQLite WAL `JobLedger` |
| `burgq inspect-checkpoint <path> [--pretty]` | Cryptographically verify and inspect a zero-pickle `BQCKPT02` checkpoint |

See [docs/cli.md](docs/cli.md) for full options and sample outputs.

---

## Runnable Examples

| Example | Path | Demonstrates |
| --- | --- | --- |
| 1. Basic Quantum Circuit | [`examples/basic_quantum_circuit/run_basic_circuit.py`](examples/basic_quantum_circuit/run_basic_circuit.py) | Cross-backend execution (Rust & Q#), OpenQASM 3.0 & QIR lowering |
| 2. Hybrid Classifier | [`examples/hybrid_classifier/train_hybrid_classifier.py`](examples/hybrid_classifier/train_hybrid_classifier.py) | End-to-end `HybridModel` training on Two Moons with telemetry |
| 3. Data Re-uploading | [`examples/hybrid_neural_network/train_data_reuploading.py`](examples/hybrid_neural_network/train_data_reuploading.py) | Multi-layer data re-uploading & exact gradient verification |
| 4. Transformer Study | [`examples/transformer_experiment/run_transformer_study.py`](examples/transformer_experiment/run_transformer_study.py) | Controlled ablation across all 4 Quantum Transformer placements |
| 5. Long-Context Memory & Mitigation | [`examples/long_context_memory/run_long_context_demo.py`](examples/long_context_memory/run_long_context_demo.py) | `T=128` recall (`1.000`), `QuantumLoRA` (`0.960`), ZNE+Readout (`0.0006` RMSE) |

---

## Documentation

| Guide | Contents |
| --- | --- |
| [Documentation Hub](docs/index.md) | Complete map of guides, examples, and benchmark artifacts |
| [Quickstart Guide](docs/quickstart.md) | Fast setup, `burgq doctor`, first run, checkpoints, and examples |
| [Architecture & IR](docs/architecture.md) | Layered system diagram, 10 Rust crates, BHIR/MLIR, long-context design |
| [Mathematical Foundation](docs/mathematics.md) | Conventions, Adjoint, 2/4-term Parameter-Shift, Kraus noise, Fubini-Study QNG, ZNE |
| [Backends & Hardware Adapters](docs/backends.md) | Rust, Q#, Kraus, `hardware_twin`, IBM Quantum, Azure Quantum |
| [Training Guide & Release Criteria](docs/training.md) | Memory-bounded training, long-context memory, `QuantumLoRA`, RC-1–RC-7 |
| [API Reference](docs/api_reference.md) | Public Python modules, classes, and constructor signatures |
| [CLI Reference](docs/cli.md) | Interactive Studio REPL, 6 themes, flags, and output schemas |
| [v1.0 Production Build Spec](docs/BURG_Q_v1_Production_Build_Spec.md) | Forensic audit of `v0.2.0` (18 verified findings) & `v1.0.0` verification record |
| [v2.0 Universal Library Launch Spec](docs/BURG_Q_v2_Universal_Library_Spec.md) | Full `pip install burgq` blueprint: Unsloth-class LLMs, NeMo-class recipes/RL/FSDP2, JAX/Keras 3/ONNX/GGUF/vLLM, `burgq-gpu`, `burgq-clifford` |

---

## Repository Layout

```text
BurgQ/
|-- .github/                    # GitHub Actions CI, issue & PR templates
|-- assets/                     # Official Obscuro Studio BurgQ icon & banner (PNG + SVG)
|-- Cargo.toml                  # 11-crate Rust workspace (v1.0.0)
|-- pyproject.toml              # Maturin + pytest + tiered optional deps + CLI
|-- CITATION.cff                # Machine-readable academic citation (CFF 1.2.0)
|-- CHANGELOG.md                # Release history (v0.1.0 -> v1.0.0)
|-- CONTRIBUTING.md             # Contribution guide & scientific honesty policy
|-- CODE_OF_CONDUCT.md          # Contributor Covenant v2.1
|-- SECURITY.md                 # Credential & checkpoint security policy
|-- scripts/                    # Fast NTFS-aware bootstrap.ps1 & bootstrap.sh
|-- python/burgq/               # Public Python API, torch GPU/CPU engines, models, adapters, TUI CLI
|-- rust/                       # core, memory, tensors, mps, graph, scheduler, serialization, runtime, bindings
|-- compiler/                   # BHIR, MLIR emitter, wire-DAG/ZYZ/SABRE passes, unitary folding, lowering
|-- backends/                   # Rust simulator, Q# aggregator, hardware validation
|-- qsharp/src/                 # Operations.qs, Circuits.qs, Measurements.qs (+ qsharp.json)
|-- examples/                   # 5 executable examples
|-- benchmarks/                 # Reproducible 8-category benchmark suite & reports
|-- tests/                      # Rust, quantum, Python, and integration tests (57 tests)
|-- docs/                       # Full technical documentation suite
```

---

## Citation

If you use BURG Q in research or engineering work, cite it via [`CITATION.cff`](CITATION.cff) or:

```bibtex
@software{burgq_2027,
  author  = {Obscuro Studio},
  title   = {{BURG Q}: Industrial Hybrid Quantum--Classical AI, VLM, Agentic \& FTQC/QEC Framework (Python, Rust, Q\#)},
  version = {3.0.0},
  year    = {2027},
  url     = {https://github.com/Obscuro-Studio/BurgQ}
}
```

## Contributing & License

Contributions are welcome — please read [CONTRIBUTING.md](CONTRIBUTING.md), [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md), and [SECURITY.md](SECURITY.md) before opening a pull request.

Released under the **MIT License** — see [LICENSE](LICENSE).
