# Changelog

All notable changes to **BURG Q** are documented in this file. Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and [Semantic Versioning](https://semver.org/).

## [1.0.0] — 2026-12-30

### Added
- **Native GPU & CPU Differentiable Training (`torch_backend.py`):**
  - Added `TorchStatevectorBackend` (`torch_simulator`, `gpu_simulator`, `auto_device`), `TorchNoisyBackend` (`torch_noisy_simulator`), and `TorchMPSBackend` (`torch_mps`) executing natively on `cuda`, Apple `mps`, or `cpu` via device-inherited out-of-place PyTorch tensor ops (`fp32`/`fp64`, `create_graph=True` higher-order derivatives, `torch.compile(backend="aot_eager", fullgraph=True)` with **0 Dynamo graph breaks**).
  - Registered eager `torch.library.custom_op` (`burgq::quantum_layer_exec` + `burgq::quantum_layer_bwd` with `register_fake` & `register_autograd`) so even `rust_simulator` layers compile with **0 Dynamo graph breaks**.
  - Updated `Trainer(device="auto")`, `torch.amp.GradScaler` for CUDA `fp16`, `restore_best_weights=True`, `resume_from`, and DDP rank-0 checkpoint gating.
  - Added `burgq.compiler.export_torch_graph` (`torch.fx.symbolic_trace`).
- **11th Rust Crate — Matrix Product State (`burgq-mps`):**
  - Pure-Rust MPS simulator supporting `1..=128` qubits (`mps_simulator`), one-sided complex Jacobi SVD truncation, SWAP-routed 2Q gates, left-to-right transfer-matrix Pauli expectations, and Rayon batched forward/VJP (`64q` variational forward in **`0.23 ms`** on CPU; `<= 1e-10` exact parity on `5q`).
  - Raised `CircuitSpec::validate()` ceiling to `MAX_MPS_QUBITS = 128`, `MAX_SIMULATOR_QUBITS = 26`, and `MAX_DENSITY_MATRIX_QUBITS = 12`.
- **Zero-Pickle Verified Checkpoints (`BQCKPT02`):**
  - Raw 64-byte aligned tensor serialization in `burgq-serialization` & `burgq.training.checkpoints` with streaming 64 KB header-only `inspect_checkpoint`, 0-D optimizer tensor handling, atomic rename, and legacy `BQCKPT01` gated behind `allow_unsafe_pickle=False`.
  - Added `save_state_dict_v2` / `load_state_dict_v2`, regex `target_modules` matching, and `save_lora_adapter` / `load_lora_adapter` in `burgq.adapters.qlora`.
- **Zero-Copy FFI & Hardened Memory Arena:**
  - Added `run_batch_forward_bytes` / `run_batch_vjp_bytes` flat little-endian fast-path with `py.allow_threads` in `burgq-py`, eliminating `.tolist()` marshaling in `QuantumLayer`.
  - Replaced `burgq-memory` with atomic CAS RAII `BudgetGuard` (panic-safe), `ARENA_EPOCH` lazy Rayon TLS reclamation, and a 64-shard `RwLock<ExactCache>` with stack-only `CacheKey`.
- **Compiler Upgrades:**
  - Per-wire DAG cancellation (`[H(0), H(1), H(0)] -> [H(1)]`), `SU(2)` Euler `ZYZ` fusion on constant 1Q runs (`>= 4` gates), native Rust `CircuitSpec::route_sabre`, symbolic OpenQASM 3.0 (`to_openqasm3_symbolic`), and parametric LLVM QIR (`to_parametric_qir` -> `@BurgQParametricEntry`).
- **Production Cloud QPU Ledger & Mitigation:**
  - Added SQLite WAL `JobLedger`, `CostBudget` circuit breakers, `retry_with_backoff`, and `burgq jobs` / `/jobs` CLI & Studio commands.
  - Added symbolic `ParameterVector` ISA caching and single-PUB batched `execute_batch_forward` / `execute_batch_vjp` in `IBMQuantumBackend`.
  - Added `MitigatedBackendWrapper` so ZNE + Readout mitigation wraps both forward AND backward passes consistently.
  - Updated `CalibratedHardwareTwinBackend` to default to native Rust `route_sabre`.
- **Long-Context Gated Delta-Rule & Causal LM:**
  - Added `QuantumRecurrentCache`, cross-channel GLU `short_conv`, residual-key Gated Delta-Rule `(B, D, D)` associative matrix memory (`delta_decay_logit=8.5`, `delta_write_gate.bias=-3.0`, `delta_head`), `task="classification" | "causal_lm"`, `forward_step`, and `make_associative_recall_dataset(seq_len=512)` (verified **`>= 0.95`** recall at `T=512`).
  - Vectorized `EpisodicContextStore` `topk` eviction and CPU top-`k` gather so only `(B, k, D)` crosses PCIe to GPU.
- **Interactive Studio CLI:**
  - Zero-dependency 24-bit ANSI/ASCII Studio TUI (`python/burgq/tui.py`) with 6 color schemes (`nebula`, `republic`, `cryo`, `amber_lab`, `phosphor`, `plasma`), `gemini` & `network` halftone banners, `--ascii` 7-bit fallback, color-coded circuit diagrams, expectation bars, sparklines, and `/jobs` ledger command.
- **Block-Diagonal QNG & CI Matrix:**
  - Added `compute_fubini_study_block_metric` (`run_fubini_study_block_metric`) supporting QNG up to `18q` with explicit `RuntimeWarning` fallback above `18q`. QNG Moons accuracy improved to **`0.950`** (vs Adam `0.925`).
  - Upgraded `.github/workflows/ci.yml` to Ubuntu/Windows/macOS × Python `3.11–3.13` test + `PyO3/maturin-action` wheel build matrix.

### Fixed
- Fixed `AzureQuantumBackend` missing `self._name` and added `parse_azure_histogram` skipping zero-prob bins and handling Q# tuple strings & compact provider bitstrings.
- Fixed `NoisySimulatorBackend` explicit `shots=None` override via `_UNSET` sentinel.
- Fixed `T_1` `amplitude_damping` Quantum-Jump trajectory simulation (`9q` `|1>` with `gamma=0.2` now gives exact **`-0.6000`** vs `-1.0000` in v0.2.0) and uniform 2Q depolarizing Pauli twirl.
- In-place zero-clone `DensityMatrix` reduced `8q` (`n_layers=2`) noisy DM forward from `406.59 ms` to **`37.60 ms`** (`10.8×` faster).
- Vectorized Q# `_state_dump_to_vector` bit-reversal, restored simulation profile after `compile_qir`, and removed duplicate root `qsharp/{Operations,Circuits,Measurements}.qs`.
- Fixed parallel test race in `burgq-memory` tests using `TEST_MUTEX`.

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
