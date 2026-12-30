# Changelog

All notable changes to **BURG Q** are documented in this file. Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and [Semantic Versioning](https://semver.org/).

## [0.2.0] — 2026-12-30

### Added
- **Rust Memory Arena (`burgq-memory`, 10th crate):** Global hard memory budget enforcement, thread-local reusable `Complex64` `ScratchArena` (`MAX_POOLED_QUBITS = 18`), collision-free IEEE-754 bit-exact FIFO `ExpectationCache`, and atomic telemetry exposed via `burgq.memory` and `burgq memory`.
- **Long-Context Quantum Memory:**
  - `LongContextQuantumTransformer` with streaming multiscale horizon + sinusoidal positional features (`_multiscale_pos_features`), `LayerNorm`-balanced embeddings, O(1)-state cross-window causal depthwise `short_conv`, value-decoupled multi-head online log-sum-exp streaming salience pooling (`horizon_slopes`), residual skip readout (`head_skip + head`), activation checkpointing, and optional CPU-resident `EpisodicContextStore`.
  - `QuantumLinearAttention` (`O(T·d)` associative positive-kernel attention with `O(1)` quantum context modulation per segment).
  - `QuantumMemoryCell` dual-input recurrent quantum memory compressor (backed by `RunQuantumMemoryCell` in Q#).
  - Verified `1.000` test recall accuracy on `T=128` (`window=16`, 8 segments, CPU only) vs `0.550` for truncated classical baseline, with linear forward latency scaling (`T=128: 64.7 ms`, `T=256: 121.3 ms`, `T=512: 253.1 ms`).
- **Quantum Natural Gradient (QNG):** Exact forward-tangent Fubini-Study Quantum Geometric Tensor engine in `burgq-runtime` (`compute_fubini_study_metric`) and `QuantumNaturalGradientOptimizer` (`optimizer="qng"`).
- **Error Mitigation & Hardware Twin:**
  - Rust global unitary folding (`fold_circuit_unitary`) for odd noise scale factors.
  - `ZeroNoiseExtrapolator` (Richardson/linear), `ReadoutErrorMitigator`, and `CompositeMitigator`.
  - `CalibratedHardwareTwinBackend` (`hardware_twin`, explicitly marked `is_hardware=False`) for offline topology-aware Kraus simulation.
- **Parameter-Efficient Adaptation (`QuantumLoRA`):** `QuantumLoRALayer`, `inject_quantum_lora`, `adapter_summary`, and `adapter_state_dict`.
- **Training & Ergonomics:** `init_strategy="identity_block"`, `trainable_scaling`, `trainable_output_scale`, `micro_batch_size`, `mitigator`, `grad_accum_steps`, `amp_dtype`, `lr_scheduler="cosine"`, `memory_budget_mb`, and pure-NumPy dataset/metric fallbacks.
- **Fast Tiered Installation:** Optional dependency extras (`ml`, `qsharp`, `qiskit`, `azure`, `all`, `dev`) and filesystem-aware bootstrap scripts (`scripts/bootstrap.ps1`, `scripts/bootstrap.sh`).
- **Example 5 & 8-Category Benchmarks:** Added `examples/long_context_memory/run_long_context_demo.py` and expanded `benchmarks/run_benchmarks.py` with memory arena, long-context recall, QNG, error mitigation, and `QuantumLoRA`.
- **Documentation & Governance:** Added visual hero banner, `docs/index.md`, `docs/quickstart.md`, `docs/api_reference.md`, `docs/cli.md`, `CITATION.cff`, `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `SECURITY.md`, GitHub Actions CI, and issue/PR templates.

### Fixed
- Fixed `CRx` decomposition in Q# (`Operations.qs`, `src/Operations.qs`) and Rust lowering (`compiler/lowering/mod.rs`) to `H(t); CRz(t); H(t)` (3-way backend equivalence now `<= 7.772e-16`).
- Fixed `torch.utils.checkpoint` double-unpack error inside `_QuantumAutogradFunction.backward`.
- Fixed `QuantumLinearAttention.forward` to accept `attn_mask=None`.
- Fixed Q# `QSharpBackend` to reuse one top-level register per `n_q` via `ApplyGateTape`, eliminating per-sample project reloads.
- Fixed `burgq info` to report dynamic `burgq.__version__` (`0.2.0`).
- Hardened `.gitignore` to exclude native debug symbols (`*.pdb`, `*.lib`, `*.exp`), OS/IDE files, and `.env` secrets.

## [0.1.0] — 2026-12-29

### Added
- Initial 9-crate Rust workspace (`burgq-core`, `tensors`, `graph`, `compiler`, `backends`, `scheduler`, `serialization`, `runtime`, `bindings`), Q# library with authentic Base-Profile QIR v1.7 compilation, PyTorch `QuantumLayer` / `HybridModel` / `HybridQuantumTransformer`, Adjoint & 2/4-term Parameter-Shift VJP engines, IBM Quantum & Azure Quantum adapters, SHA-256 `BQCKPT01` checkpoints, CLI, 4 examples, 7-category benchmark suite, and full unit/integration tests.
