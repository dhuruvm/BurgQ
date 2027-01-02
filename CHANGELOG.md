# Changelog

All notable changes to **BURG Q** are documented in this file. Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and [Semantic Versioning](https://semver.org/).

## [3.1.0] — 2027-01-02 (Long-Term Support — Red-Team Hardened LTS)

See [Red-Team Diagnostic & LTS Remediation Report](docs/BURG_Q_RED_TEAM_DIAGNOSTIC_AND_LTS_REPORT.md) and [LTS Support Policy](docs/LTS_SUPPORT_POLICY.md) for the complete 79-finding security, mathematical, numerical, ML, Q#, backend, packaging, and CI remediation audit.

### Security & Integrity Fixes
- **Eliminated `sympy.sympify` RCE (`SEC-01`):** Replaced `sympy.sympify()` in `burgq.verifiers.MathVerifier` with a bounded recursive AST + LaTeX arithmetic evaluator and balanced `\boxed{...}` extractor.
- **Hardened `SandboxedPythonVerifier` (`SEC-02`):** Isolated temp-directory execution, `__future__`-safe wrapper, `sys.meta_path` import blocklist, `os.*` process-exec blockers, 64 KiB output cap, full process-tree kill on timeout, and POSIX `RLIMIT_AS`/`RLIMIT_CPU`.
- **Hardened `ObscuraBrowserEnv` (`SEC-03`):** Blocked private/loopback/link-local SSRF targets, enforced `http`/`https` schemes, blocked leading-`-` flag injection, bounded action history, and validated viewport bounds.
- **Hardened OpenAI Server (`burgq.serve`):** Enforced socket timeouts (`408`), bounded concurrency (`503`), LRU rate limiting before auth on `GET` & `POST`, rejected empty `api_key`, gated `/metrics` behind Bearer auth, validated JSON/messages/temperature/`max_tokens`, and removed traceback leakage on `500`.
- **Authenticated `BQCKPT03` Prefix & Safe Streaming Load (`RS-01`, `RS-02`):** Added `FLAG_PREFIX_AUTH` authenticating `prefix[0..24]`, forced full-payload SHA-256 verification whenever `expected_pubkey_hex` or `FLAG_ED25519_SIGNED` is present, replaced `unsafe memmap2::Mmap` double-open with single-FD streaming reads, rejected `BQCKPT01` when a pubkey is supplied, and enforced tensor bounds/shape checks on both model and optimizer state dicts.
- **Safe CLI Benchmark & Export:** Removed untrusted CWD script auto-execution in `burgq benchmark`, added bounds-checked non-overlapping `load_safetensors` with 100 MiB header cap + BF16 support, and atomic `NamedTemporaryFile` writes.

### Mathematical, Quantum & Rust Core Fixes (All 13 Crates)
- **Exact `SU(2)` Euler ZYZ Decomposition (`RS-03`):** Fixed `decompose_zyz` angle/phase formula (`compiler/passes/mod.rs`) to exact unit fidelity on arbitrary single-qubit unitaries and bounded SABRE/folding against DoS/overflow.
- **Exact Bivariate Bicycle qLDPC Logical Operators (`RS-04`):** Replaced heuristic logical rows in `rust/clifford` with an exact GF(2) CSS nullspace + symplectic Gram-Schmidt solver yielding all 24 orthogonal logical observables (`12 X + 12 Z`, `H_X L_Z^T = 0`, `H_Z L_X^T = 0`, `L_X L_Z^T = I_12`) for `[[72, 12, 6]]` and `[[144, 12, 12]]`, and fixed the depolarizing channel (`p/3` per Pauli).
- **Exact 2-Pass Thin MGS QR (`RS-05`):** Rewrote `thin_qr_mgs` in `rust/mps` as pure left-looking 2-pass MGS and validated circuits/methods/grad outputs across `rust/mps`, `rust/gpu`, `rust/runtime`, `rust/memory`, `rust/core`, `rust/graph`, and `rust/bindings`.
- **IEEE-754 `f16` Overflow & GGML Quantizer Hardening (`RS-06`):** Fixed `f32_to_f16_bits` overflow to `±Inf` (`0x7C00`), rejected non-finite weights, and prevented `f16` scale underflow in `Q4_K`/`Q5_K`/`Q6_K`.
- **Compiler Parser & IR Escaping (`RS-07`):** Fixed left-associative `AngleParser` (rejecting division by zero), OpenQASM 3 `;` statement splitting and array parameters, duplicate-qubit Pauli term validation, and MLIR/QIR string/comment escaping.
- **Exact 16-Element CNOT Pauli Twirling Group (`ML-01`):** Completed the exact 16-pair CNOT Pauli conjugation table in `burgq.mitigation` (fixing `("Y", "Y", "X", "Z")`).

### ML, Models, Backends, Packaging & CI Fixes
- **Eliminated `site-packages/qsharp/` Namespace Shadowing (`PKG-01`):** Moved packaged Q# sources inside `burgq/_qsharp/`, removed top-level `qsharp/**/*` from wheel includes, hardened `QSharpBackend._import_qsharp()`, and guarded Q# `Circuits.qs` / `Measurements.qs`.
- **100% Bare Torch-Free CLI & `RustMPSBackend` (`CLI-01`):** Moved `RustMPSBackend` into `burgq.backends.simulator` and lazy-loaded PyTorch symbols in `burgq.memory` and `burgq.training` so `burgq doctor`, `info`, `memory`, `simulate --backend mps_simulator`, `inspect-checkpoint`, and `export --format mlir|openqasm3` run with zero PyTorch installed.
- **IBM `EstimatorV2` `(B, 1, P)` Broadcasting & Shared-Param VJP (`HW-01`), Structural `HardwareTwin` Cache (`HW-02`), and Leak-Free SQLite WAL `JobLedger`:** Fixed `(B, 1, P)` PUB broadcasting, signed `delta / scale` & shared-parameter fallback, `blake2b(BHIR)` route cache key, and `contextmanager`-closed SQLite connections.
- **ML & Long-Context Correctness:** Fixed `QuantumLayer` WeakValueDictionary leak + empty-batch + mitigator `backprop` guard, `AMPOrchestrator` fp16 master promotion, `LongContextQuantumTransformer` causal mask + residual routing + fp32 triangular solve, `FastQuantumModel` KV-cache multi-token offset causal mask + `doc_ids` into `gdn2`, `BurgQOmniVLM` image-pad label masking + `generate()`, `DPO`/`ORPO`/`GRPO`/`GSPO` visual-prefix alignment & numerical stability, `upcycle` `gdn2`/QK-norm/tied-head parity, `export_llama_gguf` real mixed-precision `Q4_K_M`/`Q5_K_M`, and JAX/Keras dtype & weight registration.
- **CI & Release Hardening:** Added `bare-wheel-smoke` jobs (Linux + Windows, Torch-free) verifying wheel layout and CLI before GitHub Release & PyPI publication, least-privilege per-job permissions, `Swatinem/rust-cache@v2`, and SLSA provenance attestations on both wheels and sdist.

## [3.0.2] — 2027-01-01

### Fixed
- **Critical `f16_bits_to_f32` Subnormal Bug in Rust GGML Quantizer (`burgq-serialization`):**
  - Fixed an off-by-one exponent initialization (`let mut e = -1i32;`) that decoded every IEEE-754 binary16 subnormal value (`< 6.1e-5`) at **0.5x** its true value.
  - For 4B+ Transformer matrices (`std ~ 0.01`), `Q4_K_M`/`Q5_K_M`/`Q6_K`/`Q8_0` super-block scales fell into the subnormal range, doubling quantized scales while leaving `dmin` at `1x` and injecting a large positive weight bias that collapsed Ollama/llama.cpp output.
  - Replaced with exact IEEE-754 binary16 subnormal decoding (`mant * 2^-24`) and added unit tests verifying exact subnormal roundtrips and `> 0.99` `Q4_K_M` correlation on `std = 0.01` weights.

## [3.0.1] — 2027-01-01

### Fixed & Improved
- **Zero-Torch Base CLI & `pip install burgq` Out-of-the-Box:**
  - Removed eager top-level `import torch` from `burgq.config`, `burgq.backends.__init__`, and `burgq.cli` so `burgq --version`, `burgq doctor`, `burgq info`, `burgq banner`, `burgq icon`, `burgq themes`, `burgq simulate`, and `burgq memory` work cleanly in bare `pip install burgq` environments without `torch`.
  - Added `@click.version_option` to `burgq` CLI and graceful `OPTIONAL` status rows in `burgq doctor` for `pytorch` and `qsharp`/`qir_compiler`.
- **Modern Studio Welcome & PyPI Page Visuals:**
  - Upgraded the `burgq` Studio welcome panel with live Rust/PyTorch environment pills and quickstart actions.
  - Updated `README.md` banner, icon, and documentation links to absolute GitHub URLs + live PyPI badges so `https://pypi.org/project/burgq/` renders cleanly.

## [3.0.0] — 2027-01-01

### Added
- **13th Rust Crate (`burgq-gpu`) & Zero-GIL PyO3 Bindings:**
  - Added `rust/gpu` (`burgq-gpu`) providing cache-tiled `f32`/`f64` contiguous statevector forward/VJP (`MAX_GPU_QUBITS = 28`), verified to `<= 1e-10` parity against CPU `burgq-runtime`.
  - Upgraded `burgq-py` to `#[pymodule(gil_used = false)]` and pinned `rust-toolchain.toml` (`1.85.0`) + `deny.toml` (`cargo-deny`).
  - Fixed root cause of CI failures across all 8 matrix jobs (`cargo clippy --workspace --exclude burgq-py --all-targets -- -D warnings` clean with `0` warnings; `cargo test --workspace --exclude burgq-py --release` passes `30/30`).
- **Quantum Error Correction (FTQC / `burgq.qec`) & Scaling:**
  - Raised ceilings to **`MAX_MPS_QUBITS = 256`** and **`MAX_CLIFFORD_QUBITS = 4096`**.
  - Added strict **mixed-canonical orthogonality center** MPS engine (thin MGS QR/LQ shifts + true global Schmidt truncation & `fidelity_lower_bound`) and all 4 `GradientMethod` arms.
  - Added projective `measure_z`/`reset_z`/`rowsum` and parallel Rayon Pauli-frame **`sample_qec_syndromes`** (`rotated_surface` & `bivariate_bicycle_qldpc` `[[72, 12, 6]]` / `[[144, 12, 12]]`) wired to `burgq.qec.NeuralSyndromeDecoder` and `train_qec_decoder`.
- **Compiler, Error Mitigation & Exact Gate Cutting:**
  - Added bidirectional **`parse_openqasm3`** (`CircuitSpec.from_openqasm3`), signed/scientific-notation `parse_observable`, Li-Ding-Xie two-pass lookahead **SABRE**, ZYZ `>= 3` fusion, and **`fold_circuit_fractional`**.
  - Added `burgq.cutting` (exact quasi-probability `CNOT`/`CZ` gate cutting, `<= 1e-12` parity) and expanded `burgq.mitigation` (`QuantumMitigator` protocol, direct `ZeroNoiseExtrapolator` fractional folding, `PauliTwirlingMitigator`, `ProbabilisticErrorCancellation`, `CliffordDataRegression`, `CompositeMitigator`).
- **Cryptographic `BQCKPT03` & Streaming GGUF v3 K-Quants:**
  - Upgraded `burgq-serialization` & `burgq.training.checkpoints` to **`BQCKPT03`** (`BQCKPT02` read compat) with `checked_add`, PID+counter temp file, `sync_all()`, 5-attempt Windows rename retry, `memmap2`, and **Ed25519** signing/verification (`generate_ed25519_keypair`, `save_checkpoint_v3`, `load_checkpoint_v3`).
  - Added pure-Rust GGML super-block encoders (`F32`, `F16`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`) and rewrote `burgq.export` into a **two-pass streaming disk writer** with `os.fsync()`, `export_mmproj_gguf`, and bounds-checked `mmap` `load_safetensors`.
- **Hybrid `GatedDeltaNet-2`, `AMPOrchestrator`, Upcycling, VLM, Agents & RLVR:**
  - Added `burgq.amp.AMPOrchestrator` permanently eliminating `ValueError: Attempting to unscale FP16 gradients.` on Colab Tesla T4 (`sm_75`).
  - Added `burgq.llm.gdn2.GatedDeltaNet2Block`, `hybrid_3_1` causal LM with `qk_norm` & `doc_ids` packed masks, device-aware activation-space chunked `DoRA`/`RSLoRA`, `disable_adapters()`, `burgq.llm.triton_kernels`, `burgq.upcycle` (`HyperClone` width & `LlamaPro` depth), `burgq.vlm` (`fwht_1d`, `MirageVisionTower`, `PixelUnshuffleProjector`, `BurgQOmniVLM`), `burgq.agents` (`MCPToolServer`/`MCPClient`, `SKILL.md` `SkillRegistry`, `ObscuraBrowserEnv`), and `burgq.verifiers`.
  - Upgraded `burgq.posttrain` with zero-VRAM adapter-bypassed reference passes, **`GSPOTrainer`**, DAPO asymmetric clipping, zero-std reward guards, `k3` KL, and multimodal `pixel_values`.
  - Hardened `burgq.serve` (`4 MiB` `HTTP 413`, Bearer `HTTP 401`, rate limit `HTTP 429`, GPU mutex, SSE `stream: true`, `/healthz`, `/metrics`, `vllm.general_plugins` entry point) and added OTel `gen_ai.*` / `burgq.quantum.*` spans in `burgq.observability`.
  - Enforced real JSONL/HF dataset streaming in `burgq.recipes` (no silent dummy strings).
- **2027–2032 Researcher Vision & PyPI Release Pipeline:**
  - Authored `docs/BURG_Q_2027_2032_Quantum_AI_Vision.md` and upgraded `.github/workflows/{ci.yml,release.yml}` to non-colliding `manylinux_2_28` `x86_64`/`aarch64` + Windows + macOS `arm64`/`x86_64` wheels, `sdist`, `twine check --strict`, `SHA256SUMS.txt`, SLSA provenance attestation, GitHub Release, and PyPI OIDC Trusted Publishing.

## [2.0.0] — 2026-12-30

### Added
- **Universal Packaging & PyPI Launch Infrastructure:**
  - PEP 562 lazy attribute loading in `python/burgq/__init__.py` so bare `import burgq`, `burgq._burgq_core`, `burgq.compiler`, and `CliffordSimulatorBackend` work even in PyTorch-free environments (`VG-2`).
  - Full `pyproject.toml` optional extras matrix (`torch`, `llm`, `hf`, `quant`, `kernels`, `dist`, `jax`, `keras`, `vision`, `export`, `serve`, `eval`, `obs`, `qsharp`, `qiskit`, `azure`, `ml`, `all`, `dev`) and tag-triggered `.github/workflows/release.yml` (9-target `abi3-py311` wheels + `sdist` + SHA-256 + PyPI OIDC Trusted Publishing).
- **12th Rust Crate — Stabilizer Clifford Simulator (`burgq-clifford`):**
  - Bit-packed Aaronson–Gottesman symplectic stabilizer tableau (`1..=2048` qubits, `clifford_simulator`) with exact Pauli expectation values (`H`, `S`, `Sdg`, `X`, `Y`, `Z`, `CNOT`, `CZ`, `SWAP`). Verified `<= 1e-12` parity vs `rust_simulator` on `6q` and **`8.83 ms`** on a **`1,024`-qubit** GHZ circuit.
  - Raised `CircuitSpec` validation ceiling to `MAX_CLIFFORD_QUBITS = 2048` (`26q` SV, `12q` DM, `128q` MPS).
- **Faster Rust `DensityMatrix` & GIL-Free Top-K Cosine Search:**
  - Cache-friendly row-major `DensityMatrix::apply_1q_matrix` + Rayon parallelism threshold (`dim >= 1024`) lowered `8q` (`n_layers=2`) noisy DM forward from `37.60 ms` to **`31.29 ms`** (`13.0×` faster vs `v0.2.0`).
  - Added parallel GIL-free `topk_cosine_f32` (`topk_cosine_bytes`) in `burgq-memory`, automatically used by `EpisodicContextStore.retrieve()` when `count >= 256`.
- **Universal Zero-Pickle Export Suite (`burgq.export`):**
  - Zero-dependency spec-compliant Hugging Face `SafeTensors` v1 (`F16`, `BF16`, `F32`, `F64`, `I64`, etc.), `PEFT` adapter bundles (`adapter_model.safetensors`, `adapter_config.json`, `burgq_quantum_adapters.json`), `GGUF v3` writer/inspector (`f32`, `f16`, block-32 `q8_0`) including native `llama.cpp` / Ollama `export_llama_gguf` (embedded GPT-2 Byte-Level BPE `tokenizer.ggml.*` arrays + NeoX-to-Llama RoPE permutation), `ONNX` hook, and unified `export_model()`.
- **Unsloth-Class LLM Suite (`burgq.llm`):**
  - `RMSNorm`, `RotaryEmbedding` / `apply_rotary_pos_emb`, `SwiGLUMLP`, `chunked_cross_entropy` (exact `<= 1e-5` parity vs eager `F.cross_entropy` without full `(B, T, V)` fp32 logits).
  - Pure-PyTorch packed **4-bit NF4** (`Linear4Bit`, `>= 3×` compression) and **8-bit INT8** (`Linear8Bit`) quantization running on CUDA, Apple MPS, and CPU.
  - `LoRALinear` (`LoRA` & `DoRA`), `QuantizedQuantumLoRALayer` (`qlora_quantum`), built-in `BurgQCausalLM` (RoPE + GQA + SwiGLU + SDPA + KV-cache `generate()`), and `FastQuantumModel` (`from_config`, `from_pretrained`, `get_peft_model`, `save_pretrained_peft`, `save_pretrained_gguf`).
- **NeMo-Class Data Pipeline, Post-Training, Recipes, Distributed & Eval:**
  - `burgq.data_pipeline`: `SimpleByteTokenizer`, custom from-scratch `BurgQBPETokenizer`, `format_chat_messages`, `PackedSequenceDataset`, and shard-resumable `StreamingShardLoader` (0 duplicate/dropped rows on mid-shard resume).
  - `burgq.posttrain`: `SFTTrainer`, `DPOTrainer` (`dpo`, `simpo`, `orpo`), `GRPOTrainer` (verifiable rewards + KL regularization), and `KTOTrainer`.
  - `burgq.recipes`: Strict Pydantic v2 `RecipeConfig`, `load_recipe`, `run_recipe`, and 4 ready-to-run YAML presets in `recipes/`.
  - `burgq.distributed`: `DDP`, `FSDP2` (`fully_shard`), `DeepSpeed` hooks, `shard_quantum_batch`, and `AsyncCheckpointManager`.
  - `burgq.eval`: `evaluate_perplexity`, `evaluate_quantum_diagnostics`, `evaluate_lm_harness`, and `compare_with_classical_baseline`.
- **Long-Context v2 & Multimodal Hybrids:**
  - Exact chunkwise parallel **WY block-matrix Gated DeltaNet** scan inside `LongContextQuantumTransformer._update_delta_memory(..., use_chunkwise=True)` (`<= 1e-4` forward AND backward parity vs sequential scan).
  - Added `VisionQuantumHybrid` and `TimeSeriesQuantumHybrid` (`burgq.models.vision`).
- **Multi-Framework Bridges, OpenAI Server, Observability & CLI v2:**
  - `burgq.jax` (`JaxQuantumLayer` via `jax.custom_vjp`), `burgq.keras` (`KerasQuantumLayer` for Keras 3), `burgq.serve` (stdlib OpenAI-compatible HTTP server `/health`, `/v1/models`, `/v1/chat/completions` + `vLLM` launcher), `burgq.observability` (`MetricsRegistry` Prometheus + JSONL).
  - Added CLI v2 commands: `burgq train --recipe <yaml> --set k=v`, `burgq dist-doctor` (`/dist-doctor`), `burgq export`, `burgq eval`, and `burgq serve`.
- **Real From-Scratch Model Showcase & Empirical Benchmark (`Burg Mantis 46.15M`):**
  - End-to-end training, live GPU monitoring, web-research agent, and Ollama evaluation suite under `projects/burgq_omni/` with verified training & Ollama benchmark artifacts in `results/burg_mantis_real_test/`, `benchmarks/results/burg_mantis_real_training/`, and `docs/BURG_MANTIS_REAL_TRAINING_REPORT.md` (published to Hugging Face Hub as `ObscuroStudio/Burg-Mantis-46M-GGUF`).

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
