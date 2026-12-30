# BURG Q Architecture

BURG Q is a modular three-language hybrid quantum-classical AI training framework combining **Python**, **Rust**, and **Q#**.

## Layered System Architecture

```mermaid
flowchart TD
    API["Python API (burgq: HybridModel, QuantumLayer, Trainer, CLI)"]
    DAG["Model & Graph Builder (burgq-graph HybridGraph DAG)"]
    CMP["Hybrid Compiler (burgq-compiler: BHIR, MLIR dialect, Optimization Passes)"]
    RT["Rust Core Runtime (burgq-runtime + burgq-scheduler Rayon Pool)"]
    QS["Q# Library (qsharp/: Operations, Circuits, Measurements)"]
    CL["Classical Backend (PyTorch Autograd + Tensor Engine)"]
    QA["Quantum Adapters (Rust SV/Kraus, Q#, QIR, IBM Quantum, Azure Quantum)"]
    CK["Checkpoints & Telemetry (burgq-serialization SHA-256 + JSONL)"]

    API --> DAG
    DAG --> CMP
    CMP --> RT
    CMP --> QS
    RT --> CL
    RT --> QA
    QS --> QA
    CL --> CK
    QA --> CK
```

## Language Responsibilities

| Language | Directory | Responsibilities |
| --- | --- | --- |
| **Python** | `python/burgq/` | Public ML API, PyTorch `nn.Module` & autograd bridge, datasets, optimizers, Transformers, CLI, cloud hardware SDK adapters |
| **Rust** | `rust/`, `compiler/`, `backends/` | `Complex64` statevector & Kraus density-matrix engines, Hybrid DAG, BHIR/MLIR compiler & optimizer passes, OpenQASM 3.0 & Q# tape lowering, Rayon parallel scheduler, exact Adjoint / 2-term & 4-term Parameter-Shift / SPSA engines, SHA-256 checkpoints, PyO3 bindings |
| **Q#** | `qsharp/` | Parameterized gate library (`RXX/RYY/RZZ`, `CRX/CRY/CRZ`), angle & IQP encodings, linear/ring/full entanglers, Pauli-basis `MResetZ` measurements, `ExecuteGateTape`, and authentic `TargetProfile.Base` / `Adaptive_RI` QIR LLVM IR compilation |

## Rust Workspace Crates (10 Crates, v0.2.0)

1. `burgq-core` — Unified error types, `ParamExpr` affine bindings, `GateKind`/`GateOp`, `PauliTerm`/`Observable`, `CircuitSpec`, `NoiseConfig`, `GradientMethod`, `ExecutionMetadata`, deterministic SplitMix64 seed derivation.
2. `burgq-memory` — Global hard memory budget enforcement, thread-local reusable `Complex64` scratch arena (`MAX_POOLED_QUBITS = 18`), collision-free IEEE-754 bit-exact FIFO `ExpectationCache`, and atomic telemetry (`pooled_reuses`, `peak_bytes`, `cache_hits`, `budget_rejections`).
3. `burgq-tensors` — Little-endian `StateVector` ($2^n$) with capacity-reusing reset & Pauli application, exact `DensityMatrix` ($2^n \times 2^n$) with Kraus noise channels, and `ParameterBuffer`.
4. `burgq-graph` — Hybrid computational DAG with Kahn's topological sort, cycle detection, shape verification, and classical vs quantum parameter summaries.
5. `burgq-compiler` — Circuit templates (including `quantum_memory_cell`), `BhirModule` IR, textual MLIR `burgq` dialect emitter, compatibility validator, gate cancellation & rotation merging passes, global unitary folding (`fold_circuit_unitary`) for ZNE, and lowering to OpenQASM 3.0, Q# integer gate tapes, and Base-Profile Q# source.
6. `burgq-backends` — Exact statevector simulator (memory-budgeted & cached), QWC shot-grouped deterministic simulator, Kraus density-matrix / Monte Carlo trajectory simulator, Q# bitstring aggregator, and hardware coupling-map validator.
7. `burgq-scheduler` — Rayon parallel batch execution preserving deterministic result ordering.
8. `burgq-serialization` — `BQCKPT01` binary checkpoint envelope with SHA-256 payload integrity verification.
9. `burgq-runtime` — Chunked batched forward execution, zero-allocation pooled Adjoint VJP, exact 2-term & 4-term Parameter-Shift VJP, SPSA, central Finite Differences, full Jacobian calculation, and exact forward-tangent **Fubini-Study Quantum Geometric Tensor** (`compute_fubini_study_metric`).
10. `burgq-py` (`burgq._burgq_core`) — PyO3 `abi3-py311` bindings exposing Rust capabilities to Python.

## Long-Context & AI Infrastructure Layers (v0.2.0)

- **`LongContextQuantumTransformer`** (`python/burgq/models/long_context.py`): streaming multiscale horizon + sinusoidal positional features (`_multiscale_pos_features`, no fixed `max_seq_len` ceiling), `LayerNorm`-balanced embeddings (`embed_norm`), O(1)-state cross-window causal depthwise `short_conv`, $O(W \cdot d)$ `QuantumLinearAttention`, value-decoupled multi-head online log-sum-exp streaming salience pooling with learnable multi-timescale `horizon_slopes`, dual-input `QuantumMemoryCell`, high-retention gated residual memory highway, activation checkpointing (`torch.utils.checkpoint`), residual skip readout (`head_skip + head`), and optional CPU-resident `EpisodicContextStore`.
- **`QuantumLoRALayer` / `inject_quantum_lora`** (`python/burgq/adapters/qlora.py`): freezes pretrained PyTorch `nn.Linear` layers and injects zero-head-initialized quantum residual adapters.
- **Error Mitigation & Digital Twin** (`python/burgq/mitigation/`, `python/burgq/backends/hardware_twin.py`): `ZeroNoiseExtrapolator` (Richardson/linear), `ReadoutErrorMitigator`, `CompositeMitigator`, and `CalibratedHardwareTwinBackend`.

## Intermediate Representation (BHIR & MLIR)

BURG Q defines a hybrid IR (`BhirModule`) serialized as JSON alongside a textual MLIR dialect (`burgq.qalloc`, `burgq.gate`, `burgq.measure_expval`). For quantum hardware portability, circuits lower to:

- **QIR LLVM IR** (`TargetProfile.Base` / `Adaptive_RI`) compiled via Microsoft's Q# compiler (`qsharp.compile`).
- **OpenQASM 3.0** (`OPENQASM 3.0; include "stdgates.inc";`) validated with Qiskit 2.x `qasm3.loads`.
