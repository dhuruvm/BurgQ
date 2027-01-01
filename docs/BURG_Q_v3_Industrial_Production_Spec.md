# BURG Q `v3.0.0` — Industrial Readiness, Forensic Audit & Production Architecture Specification

- **Document Status:** Official `v3.0.0` Industrial & Production Engineering Blueprint
- **Baseline Audited:** `BURG Q v2.0.0` (`main @ 49dd031`, 169 repository files across 12 Rust crates, 55 Python modules, and Q# runtime)
- **Empirical Field Evidence:** Live GitHub Actions runs (`CI #52782915693`, `Release #52782915402`), `v1.0.0` verified benchmark artifacts ([latest_report.md](../benchmarks/results/latest_report.md)), `Burg Mantis 46M` local RTX 5050 training & Ollama GGUF deployment, and `Burg Mantis 4B Omni` (`4.13B` = `BurgQCausalLM` + `Mirage` vision tower + `Obscura` stealth browser) Colab Tesla T4 training post-mortems
- **Supersedes:** [BURG_Q_v1_Production_Build_Spec.md](BURG_Q_v1_Production_Build_Spec.md) and [BURG_Q_v2_Universal_Library_Spec.md](BURG_Q_v2_Universal_Library_Spec.md)
- **Date:** 2027-01-01

> [!IMPORTANT]
> **Scientific & Engineering Honesty Policy:** Every failure, bug, latency number, and parity score marked *verified* in this specification comes directly from inspected source lines in `HEAD @ 49dd031`, live GitHub Actions logs, empirical benchmark reports, or real GPU training runs. All `v3.0.0` architectures, performance targets, and release gates (`VG-301`–`VG-325`) are forward-looking engineering requirements that MUST pass automated CI verification before tagging `v3.0.0` or publishing to PyPI. BURG Q never fabricates GPU, TPU, or physical QPU execution results; cloud QPU adapters fail closed (`HardwareAuthenticationError`) without user credentials, and offline digital twins always declare `is_hardware=False`.

---

## 1. Executive Forensic Assessment & `v2.0.0` Maturity Scorecard

**BURG Q `v2.0.0`** successfully established an ambitious three-language hybrid AI/quantum foundation and trained a real 46.15M-parameter language model from scratch (`Burg Mantis 46M`, `loss 9.77 → 2.67`, zero NaNs, deployed to Ollama via GGUF). However, a line-by-line forensic audit combined with real-world `46M → 4.13B Omni` scaling reveals a sharp gap between **`v2.0.0` spec claims** and **actual industrial readiness**:

- **GitHub Actions CI is currently RED across every OS/Python matrix job (8/8 failed).**
- **`burgq` is NOT published on PyPI** (`0` releases; `Release` workflow skipped publishing).
- **Several core LLM, quantization, post-training, MPS, and mitigation paths contain P0 runtime crashes or silent mathematical corruption** that AI engineers hit immediately when moving beyond toy demos to 4B+ models, consumer Turing GPUs (T4), or truncated tensor-network circuits.

### 1.1 Verified Strengths to Preserve in `v3.0.0`

These subsystems are mathematically sound, verified, and form the industrial bedrock of `v3.0.0`:

| Verified Capability | Evidence / Metric | Source |
| --- | --- | --- |
| **12-Crate Modular Rust Workspace** | Clean separation across `core`, `memory`, `tensors`, `mps`, `clifford`, `graph`, `compiler`, `backends`, `scheduler`, `serialization`, `runtime`, `bindings` | [Cargo.toml](../Cargo.toml) |
| **Cross-Backend Numerical Equivalence** | Rust vs Q# **`7.772e-16`**; Rust vs Qiskit **`1.110e-16`**; Q# vs Qiskit **`7.772e-16`**; `torch_simulator` `fp64` parity `<= 1e-12` | [latest_report.md](../benchmarks/results/latest_report.md) |
| **Exact Reverse-Mode Adjoint & Parameter-Shift** | Weight max error **`3.800e-10`**, input max error **`2.763e-10`** vs finite differences; exact 2-term & 4-term Parameter-Shift | [rust/runtime/src/lib.rs](../rust/runtime/src/lib.rs) |
| **Exact Fubini-Study Metric Tensor (`QNG`)** | Verified single-qubit `F_00 = 0.25` (`< 1e-12`) & multi-qubit exact analytical match vs finite-difference statevector (`< 1e-7`) | [rust/runtime/src/lib.rs](../rust/runtime/src/lib.rs) |
| **Differentiable PyTorch Statevector Engine** | Zero `.cpu()` copies, 100% out-of-place ops, `create_graph=True` higher-order derivatives, `0` Dynamo breaks under `torch.compile` | [torch_backend.py](../python/burgq/backends/torch_backend.py) |
| **Kraus Density Matrix & `T_1` Physics** | `8q` (`n_layers=2`) in **`31.29–37.60 ms`**; `9q` `T_1` (`gamma=0.2`) on `|1⟩` = **`-0.6000`** (exact theory) | [rust/tensors/src/lib.rs](../rust/tensors/src/lib.rs) |
| **Fast Unitary Stabilizer Engine** | `1024q` GHZ forward circuit evaluated in **`8.83 ms`** (bit-packed Pauli tableau in pure Rust) | [rust/clifford/src/lib.rs](../rust/clifford/src/lib.rs) |
| **Authentic Q# & QIR v1.7 Lowering** | Real Microsoft QDK `TargetProfile.Base` / `Adaptive_RI` LLVM IR emission (`4,820 bytes`, `430.6 ms`) | [qsharp_backend.py](../python/burgq/backends/qsharp_backend.py) |
| **IBM Single-PUB Batching & Durable Ledger** | Symbolic `ParameterVector` transpilation cached once; single-PUB `EstimatorV2` batching; SQLite WAL `JobLedger` + `CostBudget` | [ibm_hardware.py](../python/burgq/backends/ibm_hardware.py), [ledger.py](../python/burgq/backends/ledger.py) |
| **Exact Chunkwise WY Gated Delta-Rule** | Triangular-solve WY block-matrix formulation in `LongContextQuantumTransformer` (`T=128` recall `1.000`, `T=512` `>= 0.95`) | [long_context.py](../python/burgq/models/long_context.py) |
| **Zero-Pickle `BQCKPT02` Checkpointing** | Rejects pickle-based `BQCKPT01` by default; SHA-256 integrity header + 64-byte aligned tensor slices | [checkpoints.py](../python/burgq/training/checkpoints.py) |
| **Zero-Dependency Studio TUI CLI** | 6 TrueColor palettes, `--ascii` fallback, circuit wire renderer, expectation bars, training sparklines | [cli.py](../python/burgq/cli.py), `python/burgq/tui.py` |
| **Real From-Scratch LLM Training Proof** | `Burg Mantis 46M` trained end-to-end (`loss 9.77 → 2.67`, `0 NaNs`, Ollama GGUF running) | `docs/BURG_MANTIS_REAL_TRAINING_REPORT.md` |

### 1.2 Subsystem-by-Subsystem Industrial Readiness Scorecard (`HEAD @ 49dd031`)

| # | Subsystem | Primary Paths | `v2.0` Spec Claim | Actual Reality in `HEAD @ 49dd031` | Grade (0–10) | Primary Blockers |
| :-: | --- | --- | --- | --- | :-: | --- |
| 1 | **CI/CD & PyPI Packaging** | `.github/workflows/{ci,release}.yml`, `pyproject.toml`, `rust/bindings/Cargo.toml` | Prebuilt `abi3-py311` wheels on PyPI via OIDC | **`CI #52782915693` failed on 8/8 OS/Py jobs** at `cargo test --workspace`; **`Release #52782915402` skipped PyPI publish**; `0` PyPI releases; non-`manylinux` Linux wheel breaks Colab Ubuntu 22.04 (`glibc 2.35`); no `rust-toolchain.toml` | **2.0** | `BUG-01`, `BUG-02`, `BUG-03`, `BUG-36` |
| 2 | **Rust Dense SV & Kraus DM** | `rust/tensors/src/lib.rs`, `rust/runtime/src/lib.rs` | SIMD SV `<=26q`, Kraus DM `<=12q` | Mathematically exact and well-tested (`bell`, `density_matrix`, `adjoint_vs_ps_vs_fd`, `fubini_study`), lacks explicit AVX2/AVX-512/NEON intrinsics & free-threaded `3.13t` audit | **8.5** | `BUG-35` |
| 3 | **Rust MPS Tensor Network** | `rust/mps/src/lib.rs` | `<=128q` MPS simulation & VJP | **Symmetric `sqrt(S)` split without mixed-canonical orthogonality center** + local norm division corrupts truncated states; ignores `GradientMethod`; debug-mode `< 500 ms` test flaky | **4.0** | `BUG-02`, `BUG-05` |
| 4 | **Rust Clifford / QEC Engine** | `rust/clifford/src/lib.rs` | `1000+q` stabilizer + QEC decoding | Fast unitary tableau, but **zero projective `measure_z`, `reset`, Pauli-frame tracking, or QEC syndrome extraction**; debug-mode `< 50 ms` test flaky | **5.0** | `BUG-02`, `BUG-15` |
| 5 | **Compiler, Router & IR** | `compiler/{frontend,ir,passes,lowering}/mod.rs` | Wire-DAG, ZYZ, SABRE, QASM3/QIR | Export-only OpenQASM3/QIR (no importer or feedforward); `parse_observable` fails on `-` subtraction; greedy 1-step router misnamed SABRE; `>=4` vs `>=3` ZYZ mismatch; rejects `adjoint` on `torch_simulator`/`gpu_simulator` | **6.5** | `BUG-16`, `BUG-17`, `BUG-18` |
| 6 | **Memory Arena & Episodic Store** | `rust/memory/src/lib.rs`, `python/burgq/memory/` | Bounded arena + Rust HNSW `100K+` | `BudgetGuard` drops immediately, leaving up to **`384 MiB` unreported** in TLS `THREAD_ARENA`; `EpisodicContextStore` runs `O(Q·N·D)` flat scan instead of HNSW | **6.5** | `BUG-19` |
| 7 | **Native GPU Quantum Crate** | `rust/gpu/` (missing) | 12th crate with CUDA/`cuStateVec`/`wgpu` | **Directory does not exist** — only Python `TorchStatevectorBackend` exists; no native CUDA/wgpu crate or zero-copy DLPack bridge | **3.0** | `BUG-21` |
| 8 | **Checkpointing & Export** | `rust/serialization/src/lib.rs`, `python/burgq/export/__init__.py` | `BQCKPT02`, `SafeTensors`, `GGUF Q4_K_M`, `ONNX` | Missing `sync_all()` (`fsync`), racy fixed `.bqckpt.tmp`, missing Windows `WinError 5` retry, heap-loads entire multi-GB blob (no `memmap2`), missing `checked_add` overflow guards; `export_llama_gguf` buffers >2.5× RAM (OOM on 4B+) and **rejects `q4_k_m`** | **6.5** | `BUG-12`, `BUG-13` |
| 9 | **Error Mitigation** | `python/burgq/mitigation/__init__.py`, `python/burgq/layers/quantum.py` | ZNE, Readout, `CompositeMitigator` | **Immediate `AttributeError` crash** when passing `ZeroNoiseExtrapolator` or `ReadoutErrorMitigator` directly to `QuantumLayer`, `MitigatedBackendWrapper`, or `CalibratedHardwareTwinBackend`; lacks fractional folding, PEC, CDR, Pauli Twirling | **5.0** | `BUG-04`, `BUG-31` |
| 10 | **Cloud QPU Hardware** | `python/burgq/backends/{ibm,azure,hardware_twin}.py` | IBM & Azure hardware adapters + twin | IBM is solid (`JobLedger`, `CostBudget`, single-PUB). **Azure lacks `JobLedger`, `CostBudget`, retries, and batching** (`B·G` blocking jobs). `hardware_twin` re-runs routing `2·P` times in unmitigated VJP. No circuit cutting | **6.5** | `BUG-22` |
| 11 | **LLM Core, Kernels & Quantization** | `python/burgq/llm/{fast_model,kernels,quantization,adapters}.py` | Unsloth-class Triton kernels, `bnb` NF4, FP8, DoRA | **Dead `import triton`** (0 Triton kernels); `.item()` GPU stalls in `chunked_cross_entropy`; Dynamo-breaking RoPE cache resize; **`bitsandbytes` never imported**; `Linear4Bit` spikes `16×` transient VRAM (`int64` unpack); `adapters.py` spawns CPU `fp32` params on GPU models and materializes dense `(out, in)` DoRA | **4.5** | `BUG-06`, `BUG-07`, `BUG-09`, `BUG-10`, `BUG-11`, `BUG-25` |
| 12 | **Post-Training & RL** | `python/burgq/posttrain/__init__.py`, `python/burgq/training/trainer.py` | Native `SFT`/`DPO`/`SimPO`/`ORPO`/`GRPO`/`KTO` | **`DPOTrainer` & `GRPOTrainer` run `copy.deepcopy(model)` on GPU** (2× VRAM OOM); **no `FP16`/`BF16` AMP + FP32 master-weight `GradScaler`** (T4 crash); `GRPO` lacks token-level ratio clip/KL/verifiers; `Trainer` steps cosine LR per epoch and clones full `state_dict()` in RAM | **4.0** | `BUG-06`, `BUG-08`, `BUG-26`, `BUG-27` |
| 13 | **Long-Context & Hybrid Models** | `python/burgq/models/long_context.py` | `O(1)`-state chunkwise Gated DeltaNet | Exact WY chunkwise math verified, **but trapped inside a tiny toy encoder (`d_model=24`)** — `BurgQCausalLM` still uses only dense quadratic `O(T²)` `_GQAAttention` with no KV cache | **6.0** | `BUG-25` |
| 14 | **Multimodal VLM** | `python/burgq/models/vision.py` | Vision / Multimodal VLM adapters | Only a tiny patch classifier (`image_size=16`). **No native `MirageVisionTower`, `PixelUnshuffle` projector, `<|image_pad|>` fusion, UI `[0..1000]` grounding, or `mmproj` GGUF** (all had to be hand-built in Colab notebook for `4B Omni`) | **2.5** | `BUG-28`, `BUG-29` |
| 15 | **Agentic, MCP, Skills & Browser** | *(missing)* | *(not in v2.0)* | **Zero native `burgq.agents` package** for `MCP` client/server, `SKILL.md` progressive disclosure, `Obscura` stealth headless browser, or multi-turn agentic RLVR rollouts | **1.0** | `BUG-30` |
| 16 | **Distributed, Multi-Framework, Serving & Obs** | `distributed/`, `jax/`, `keras/`, `serve/`, `recipes/`, `observability/` | `FSDP2`/ZeRO/TP/CP, JAX, Keras 3, vLLM, YAML recipes, OTel | DeepSpeed is a silent no-op; TP/CP fields dead; JAX uses CPU-copy `pure_callback`; Keras 3 omits TF & fails to register JAX weights; **`serve` has unbounded `Content-Length` DoS, no SSE, no auth, GPU race**, broken `vLLM` launch; `recipes` runs **8 dummy strings**; no OTel `gen_ai.*` | **3.5** | `BUG-14`, `BUG-20`, `BUG-21`, `BUG-23`, `BUG-34` |

> **Overall `v2.0.0` Verdict:** **Strong R&D quantum-math core (`8.5/10`), NOT yet industrial-grade for mainstream AI engineers (`4.8/10` composite weighted score).** `v3.0.0` closes every P0/P1 defect and delivers the unified Classical + Hybrid + Multimodal + Agentic + Quantum-FTQC platform in one coherent, green-CI, PyPI-published package.

---

## 2. Complete Forensic Catalogue of Discovered Bugs, Failures & Security Hazards (`36` Findings)

Every finding below is grounded in verified source code, live CI telemetry, or reproducible GPU/CPU execution failures.

### 2.1 P0 — Critical Release, Crash & Mathematical Corruption Blockers (`BUG-01` – `BUG-08`)

| ID | Exact `file:line` | Symptom / Evidence | Root Cause | Target Fix |
| --- | --- | --- | --- | --- |
| **`BUG-01`** | [.github/workflows/ci.yml:51](../.github/workflows/ci.yml#L51)<br>[rust/bindings/Cargo.toml:9-13](../rust/bindings/Cargo.toml#L9-L13) | GitHub Actions `CI` run **`52782915693`** failed on **all 8 completed OS/Python matrix jobs** (`ubuntu-latest`, `windows-latest`, `macos-latest` × Python `3.11/3.12/3.13`) specifically at step `Rust workspace unit tests`, skipping `Build Wheel` | `burgq-py` declares `crate-type = ["cdylib", "rlib"]` with `default = []` (so `pyo3/extension-module` is inactive during `cargo test --workspace`). Compiling the `burgq-py` test harness links dynamically against `libpython3.xx`, which is absent from runtime search paths on `actions/setup-python` runners | [§4.1](#41-packaging-build-toolchain-cicd--supply-chain-hardening) |
| **`BUG-02`** | [rust/clifford/src/lib.rs:378-394](../rust/clifford/src/lib.rs#L378-L394)<br>[rust/mps/src/lib.rs:666-692](../rust/mps/src/lib.rs#L666-L692) | Wall-clock timing assertions (`assert!(ms < 50.0)` on 1,024-qubit Clifford GHZ; `assert!(ms < 500.0)` on 64-qubit Jacobi-SVD MPS) flake/fail in CI | `cargo test --workspace` executes unoptimized `-O0` debug builds on shared 2-vCPU CI VMs; `3.1M` bit ops and Jacobi SVDs regularly exceed 50/500 ms in debug mode | [§4.1](#41-packaging-build-toolchain-cicd--supply-chain-hardening) |
| **`BUG-03`** | [.github/workflows/release.yml:15-75](../.github/workflows/release.yml#L15-L75)<br>[pyproject.toml:1-13](../pyproject.toml#L1-L13) | `Release Wheels & PyPI` run **`52782915402`** cancelled/failed on macOS `3.11` & `3.13` and **skipped `Publish to PyPI`** (`0` releases on PyPI/GitHub). Colab Cell 1 `maturin build` exited with code `1` | (a) Matrix builds `3×3=9` duplicate `cp311-abi3` wheels that collide on filename under `merge-multiple: true`; (b) no `manylinux_2_28` container (Ubuntu 24.04 `glibc 2.39` wheel won't load on Colab Ubuntu 22.04 `glibc 2.35`); (c) no `rust-toolchain.toml` (`>= 1.85` needed for `Cargo.lock` v4 & `thiserror 2.0`; Colab `apt` shipped `rustc 1.75.0`) | [§4.1](#41-packaging-build-toolchain-cicd--supply-chain-hardening) |
| **`BUG-04`** | [mitigation/__init__.py:117,181,244](../python/burgq/mitigation/__init__.py#L244)<br>[hardware_twin.py:164,228](../python/burgq/backends/hardware_twin.py#L164)<br>[layers/quantum.py:89](../python/burgq/layers/quantum.py#L89) | Empirical crash: `QuantumLayer(..., mitigator=ZeroNoiseExtrapolator(...))` raises **`AttributeError: 'ZeroNoiseExtrapolator' object has no attribute 'execute_forward'`** | `MitigatedBackendWrapper` and `CalibratedHardwareTwinBackend` unconditionally invoke `self.mitigator.execute_forward(...)`, which exists **only** on `CompositeMitigator` (`line 181`), NOT on `ZeroNoiseExtrapolator` (`mitigate_batch`, `line 117`) or `ReadoutErrorMitigator` (`apply`) despite docstrings promising direct support | [§4.3](#43-bidirectional-compiler-true-lookahead-sabre-openqasm-31-feedforward--unified-mitigation) |
| **`BUG-05`** | [rust/mps/src/lib.rs:119-135,445-453,541](../rust/mps/src/lib.rs#L119-L135) | Silent mathematical corruption on truncated 2-site MPS circuits; `max_bond_dim` discards wrong Schmidt subspace; `execute_mps_batch_vjp` always runs slow `O(P)` Parameter-Shift | (a) `apply_adjacent_2q_unitary` splits `U·sqrt(S)` and `sqrt(S)·V†` symmetrically **without maintaining a mixed-canonical orthogonality center** (`A†A = S ≠ I`); (b) `svd_tall_jacobi` (`line 446`) normalizes local singular values by `1 / ‖Θ‖_F` where `‖Θ‖_F ≠ ‖ψ‖`; (c) `line 541` executes `let _ = (method, seed);`, discarding `Adjoint`/`Spsa`/`FiniteDiff` | [§4.2](#42-rust-quantum-engine-v3-canonical-mps-projective-clifford--qec-simdgputensor-core--transparent-arena) |
| **`BUG-06`** | [trainer.py:244-290](../python/burgq/training/trainer.py#L244-L290)<br>[posttrain/__init__.py:82-112](../python/burgq/posttrain/__init__.py#L82-L112)<br>[fast_model.py:73-85](../python/burgq/llm/fast_model.py#L73-L85) | Proven live on Colab **Tesla T4 (`sm_75`)**: **`ValueError: Attempting to unscale FP16 gradients.`** and SDPA mixed-dtype `RuntimeError` (`q,k` in `fp32`, `v` in `fp16`) | `Trainer`/`SFTTrainer`/`DPOTrainer`/`GRPOTrainer` lack automatic FP32 master-weight promotion & architecture-aware `AMPOrchestrator` (`fp16`+`GradScaler` on `sm_75` vs `bf16` on `sm_80+`). `_GQAAttention.forward` multiplies `q,k` by uncast `cos,sin` (`fp32`) without aligning to `v.dtype` | [§4.4](#44-burgqllm-v3-hybrid-31-gated-deltanet-2-backbone-real-triton-kernels-mxfp8nvfp4--adapters), [§4.7](#47-native-agentic-runtime-burgqagents--zero-copy-multimodal-rlvr-burgqposttrain-v3) |
| **`BUG-07`** | [llm/adapters.py:46-55,119-143](../python/burgq/llm/adapters.py#L46-L55) | Calling `FastQuantumModel.get_peft_model(model_on_cuda, ...)` immediately crashes with **`RuntimeError: Expected all tensors to be on the same device (cuda:0 and cpu)`** | `LoRALinear` (`lora_a`, `lora_b`, `dora_m`) and `QuantizedQuantumLoRALayer` (`lora_a`, `quantum`, `lora_b`) allocate new parameters on default CPU `fp32` instead of inheriting `base_layer`'s `device` and compute dtype | [§4.4](#44-burgqllm-v3-hybrid-31-gated-deltanet-2-backbone-real-triton-kernels-mxfp8nvfp4--adapters) |
| **`BUG-08`** | [posttrain/__init__.py:139,231](../python/burgq/posttrain/__init__.py#L139) | `DPOTrainer` & `GRPOTrainer` immediately **2× GPU VRAM** and OOM on 4B–8B models even under 4-bit QLoRA | Both trainers call `self.ref_model = copy.deepcopy(self.model)` instead of running the reference logprob pass on the same frozen base weights with adapters temporarily disabled (`with model.disable_adapters():`, `0 MB` extra VRAM) | [§4.7](#47-native-agentic-runtime-burgqagents--zero-copy-multimodal-rlvr-burgqposttrain-v3) |

### 2.2 P1 — High-Severity Bugs, Memory/VRAM Hazards & Security Gaps (`BUG-09` – `BUG-22`)

| ID | Exact `file:line` | Symptom / Evidence | Root Cause | Target Fix |
| --- | --- | --- | --- | --- |
| **`BUG-09`** | [llm/kernels.py:9-19,49-60,112,121](../python/burgq/llm/kernels.py#L9-L19) | Zero Triton acceleration despite `has_triton() == True`; CUDA sync stalls every CE chunk; `torch.compile(fullgraph=True)` breaks when `seq_len` grows | `import triton` is dead code (0 `@triton.jit` kernels); `chunked_cross_entropy` runs two `.item()` host syncs per chunk (`lines 113, 121`); `RotaryEmbedding._build_cache` mutates `_buffers` mid-forward | [§4.4](#44-burgqllm-v3-hybrid-31-gated-deltanet-2-backbone-real-triton-kernels-mxfp8nvfp4--adapters) |
| **`BUG-10`** | [llm/quantization.py:3-5,81-95](../python/burgq/llm/quantization.py#L3-L5) | `Linear4Bit` forward causes **`16×` transient VRAM spike** (`~302 MB` scratch for an `18.8 MB` 4-bit weight matrix), destroying QLoRA memory savings on 4B–8B models | Docstring claims delegation to `bitsandbytes` `bnb.nn.Linear4bit`, but `bitsandbytes` is never imported anywhere in the file. Fallback `dequantize()` casts nibble indices to `int64` (`8 B/weight`) and reconstructs full `fp32` weights every forward/recompute | [§4.4](#44-burgqllm-v3-hybrid-31-gated-deltanet-2-backbone-real-triton-kernels-mxfp8nvfp4--adapters) |
| **`BUG-11`** | [llm/adapters.py:63-71](../python/burgq/llm/adapters.py#L63-L71) | `LoRALinear(use_dora=True)` consumes massive VRAM and runs `3–5×` slower than LoRA on large hidden dims (`4096×14336`) | Forward computes dense `delta = lora_b @ lora_a`, `w_eff = w_base + delta`, and `w_dora` in autograd on every step instead of low-rank activation-space factoring | [§4.4](#44-burgqllm-v3-hybrid-31-gated-deltanet-2-backbone-real-triton-kernels-mxfp8nvfp4--adapters) |
| **`BUG-12`** | [rust/serialization/src/lib.rs:91-92,156,167,170,264-265,281](../rust/serialization/src/lib.rs#L156) | Power-loss checkpoint corruption risk; concurrent writer race; Windows `WinError 5` rename crash (hit at Step 50 during `Burg Mantis 46M` training); multi-GB RAM spike on load; integer overflow risk on crafted headers | `file.flush()` (`line 167`) is a no-op without `sync_all()` (`fsync`); fixed `.bqckpt.tmp` suffix (`line 156`); no Windows retry backoff on `fs::rename` (`line 170`); `load_checkpoint_v2` (`line 265`) reads entire file into heap `Vec<u8>` instead of `memmap2`; `52 + payload_len` (`line 92`) and `*cur + len` (`line 281`) lack `checked_add` | [§4.8](#48-zero-copy-storage-bqckpt03-streaming-k-quant--mmproj-gguf-fsdp2dcp--production-serving) |
| **`BUG-13`** | [export/__init__.py:81-143,389,496-547](../python/burgq/export/__init__.py#L389) | Exporting `4B+` GGUF OOMs Colab 12 GB host RAM; `save_pretrained_gguf(..., quantization="q4_k_m")` (shown in `v2.0` spec!) raises `ValueError` | `export_llama_gguf` & `save_safetensors` buffer `state_dict()` + `data_chunks` + `bytearray` simultaneously (`>2.5×` model bytes in RAM); only `f32`/`f16`/`q8_0` are implemented (no `Q4_K_M`/`Q5_K_M`/`Q6_K`/`mmproj`); `load_safetensors` reads whole file via `read_bytes()` without `mmap` or offset overflow validation | [§4.8](#48-zero-copy-storage-bqckpt03-streaming-k-quant--mmproj-gguf-fsdp2dcp--production-serving) |
| **`BUG-14`** | [serve/__init__.py:49-107](../python/burgq/serve/__init__.py#L49-L107) | Unauthenticated DoS vulnerability (arbitrary `Content-Length` RAM exhaustion); GPU race under concurrent HTTP threads; broken chat template; no SSE streaming; `vLLM` crashes on unregistered `burgq_lm` | Raw `ThreadingHTTPServer` reads `self.rfile.read(int(Content-Length))` with zero cap, no try/except, no API-key auth, no lock/batching queue around `model.generate()`, ignores ChatML/tool/vision tokens, and provides no `vllm.ModelRegistry` entrypoint | [§4.8](#48-zero-copy-storage-bqckpt03-streaming-k-quant--mmproj-gguf-fsdp2dcp--production-serving) |
| **`BUG-15`** | [rust/clifford/src/lib.rs:1-280](../rust/clifford/src/lib.rs#L1) | Cannot run dynamic circuits, mid-circuit resets, or QEC syndrome sampling despite docstring claiming QEC decoding support | `StabilizerTableau` implements only unitary Clifford gates (`H`, `S`, `CNOT`, `CZ`, `SWAP`) — missing projective `measure_z` with random anticommuter collapse, `reset_z`, Pauli-frame propagation, and stabilizer-code syndrome extraction | [§4.2](#42-rust-quantum-engine-v3-canonical-mps-projective-clifford--qec-simdgputensor-core--transparent-arena) |
| **`BUG-16`** | [compiler/frontend/mod.rs:244](../compiler/frontend/mod.rs#L244) | `parse_observable("Z0 - 0.5*Z1")` and `"-X0 + Z1"` fail or silently misparse | Tokenizer splits strictly on `'+'` without normalizing binary/unary `'-'` terms or scientific notation (`-1.25e-3*Z0`) | [§4.3](#43-bidirectional-compiler-true-lookahead-sabre-openqasm-31-feedforward--unified-mitigation) |
| **`BUG-17`** | [compiler/passes/mod.rs:67,132,342,383-514](../compiler/passes/mod.rs#L67) | Compiler rejects `adjoint` on `torch_simulator`/`gpu_simulator`; ZYZ fusion skips 3-gate runs; routing deadlocks on cyclic heavy-hex graphs | `validate_compatibility` (`line 67`) only allows `rust_simulator`/`auto`; `line 342` checks `>= 4` vs docstring `>= 3` (`line 132`); `route_circuit_sabre` (`lines 383–514`) is greedy 1-step nearest-neighbor lookahead without SABRE extended set `E`, decay heuristic `H`, or reverse-pass initial layout (`guard > n_p * 8` bailout) | [§4.3](#43-bidirectional-compiler-true-lookahead-sabre-openqasm-31-feedforward--unified-mitigation) |
| **`BUG-18`** | [compiler/lowering/mod.rs:1-510](../compiler/lowering/mod.rs#L1) | Cannot import existing Qiskit/PennyLane/OpenQASM 3.0 circuits or represent mid-circuit dynamic feedforward (`if (c)`) | Compiler is strictly export-only (`to_openqasm3`, `to_qsharp_qir_source`, `lower_to_parametric_qir`); no OpenQASM 3.0/3.1 parser or classical-branch IR node | [§4.3](#43-bidirectional-compiler-true-lookahead-sabre-openqasm-31-feedforward--unified-mitigation) |
| **`BUG-19`** | [rust/memory/src/lib.rs:286,317,456-515](../rust/memory/src/lib.rs#L286) | `get_memory_stats()` reports `active_bytes = 0` while up to **`384 MiB`** stays allocated across Rayon TLS pools; episodic retrieval scales linearly `O(Q·N·D)` | `BudgetGuard` drops as `with_scratch_buffers` returns, hiding resident buffers in `THREAD_ARENA` (`24 threads × 4 bufs × 4 MiB`); no Rust HNSW index exists for `EpisodicContextStore` | [§4.2](#42-rust-quantum-engine-v3-canonical-mps-projective-clifford--qec-simdgputensor-core--transparent-arena) |
| **`BUG-20`** | [distributed/__init__.py:18-19,51-65](../python/burgq/distributed/__init__.py#L51-L65) | `strategy="deepspeed_zero2"` / `"deepspeed_zero3"` silently returns the unwrapped model; `tensor_parallel_size` and `context_parallel_size` have zero effect | DeepSpeed branch checks `import deepspeed` and executes `return model` without calling `deepspeed.initialize`; TP/CP fields are unused; `AsyncCheckpointManager` lacks `BQCKPT02`/`DCP` sharded optimizer support | [§4.8](#48-zero-copy-storage-bqckpt03-streaming-k-quant--mmproj-gguf-fsdp2dcp--production-serving) |
| **`BUG-21`** | [jax/__init__.py:29-66](../python/burgq/jax/__init__.py#L29-L66)<br>[keras/__init__.py:47-60](../python/burgq/keras/__init__.py#L47-L60) | JAX layer cannot execute inside GPU XLA fusion or `jax.vmap`; Keras 3 JAX backend cannot train quantum weights; TensorFlow backend unsupported | `JaxQuantumLayer` funnels through CPU `bytes` `jax.pure_callback` (no DLPack/FFI); `_JaxBackedKerasQuantum` omits `self.add_weight(...)`; `KERAS_BACKEND=tensorflow` raises `BackendUnavailableError` | [§4.2](#42-rust-quantum-engine-v3-canonical-mps-projective-clifford--qec-simdgputensor-core--transparent-arena) |
| **`BUG-22`** | [azure_hardware.py:83-98,224-253](../python/burgq/backends/azure_hardware.py#L224-L253)<br>[torch_backend.py:671,693](../python/burgq/backends/torch_backend.py#L671)<br>[hardware_twin.py:296](../python/burgq/backends/hardware_twin.py#L296) | Azure submits `B·G` sequential blocking HTTP jobs with no ledger/budget/retry protection; `TorchNoisyBackend` drops `shots` silently; unmitigated `hardware_twin` VJP re-routes `2·P` times | Missing `JobLedger`, `CostBudget`, and `retry_with_backoff` wiring in `AzureQuantumBackend`; `TorchNoisyBackend.forward_tensor` rebuilds Pauli masks every step and `execute_batch_forward` discards `shots` (`del shots, seed`); missing routed-spec cache in `hardware_twin.execute_batch_vjp` | [§4.3](#43-bidirectional-compiler-true-lookahead-sabre-openqasm-31-feedforward--unified-mitigation) |

### 2.3 P2 — Functional Gaps, Missing Frontier Subsystems & API Traps (`BUG-23` – `BUG-31`)

| ID | Exact `file:line` | Finding | Target Fix |
| --- | --- | --- | --- |
| **`BUG-23`** | [recipes/__init__.py:145-186](../python/burgq/recipes/__init__.py#L145-L186) | `run_recipe` hardcodes **8 duplicate dummy sentences** for `sft`/`causal_lm`, raises `ValueError` for `dpo`/`grpo`/`kto`/`vision_hybrid`, and `burgq train --recipe` is not wired in `cli.py` | [§4.7](#47-native-agentic-runtime-burgqagents--zero-copy-multimodal-rlvr-burgqposttrain-v3) |
| **`BUG-24`** | [data_pipeline/__init__.py:81](../python/burgq/data_pipeline/__init__.py#L81) | Live RTX 5050 crash (`ImportError: cannot import name 'trainers' from 'tokenizers'`); no lossless BPE vocab-expansion API preserving IDs `0..V_old-1` or multimodal/agentic special tokens | [§4.5](#45-function-preserving-model-upcycling-burgqupcycle) |
| **`BUG-25`** | [llm/fast_model.py:1-393](../python/burgq/llm/fast_model.py#L1) | `BurgQCausalLM` has **no KV cache (`past_key_values`)**, no `YaRN`/NTK RoPE scaling, no `GatedDeltaNet-2` 3:1 hybrid layers, no `FlexAttention` varlen document packing, and `from_pretrained` cannot map HF `Qwen2.5/3`/`Llama-3` shards into `BurgQCausalLM` | [§4.4](#44-burgqllm-v3-hybrid-31-gated-deltanet-2-backbone-real-triton-kernels-mxfp8nvfp4--adapters) |
| **`BUG-26`** | [posttrain/__init__.py:210-320](../python/burgq/posttrain/__init__.py#L210) | `GRPOTrainer` lacks token-level PPO/DAPO asymmetric clipping (`eps_low=0.2, eps_high=0.28`), unbiased `k3` KL penalty, zero-std group guard, `<|think|>` reasoning budget penalties, and deterministic RLVR verifier hooks | [§4.7](#47-native-agentic-runtime-burgqagents--zero-copy-multimodal-rlvr-burgqposttrain-v3) |
| **`BUG-27`** | [training/trainer.py:227,375](../python/burgq/training/trainer.py#L227) | `Trainer` steps `CosineAnnealingLR` once per epoch instead of per optimizer step, lacks warmup/WSD schedules, and keeps a full CPU `state_dict()` clone in RAM on every validation improvement | [§4.7](#47-native-agentic-runtime-burgqagents--zero-copy-multimodal-rlvr-burgqposttrain-v3) |
| **`BUG-28`** | *(missing `burgq/upcycle/`)* | No function-preserving model upcycling API (`HyperClone` width + `LlamaPro` zero-residual depth + vocab expansion) — forced custom notebook code to grow `46.15M → 4.06B` | [§4.5](#45-function-preserving-model-upcycling-burgqupcycle) |
| **`BUG-29`** | [models/vision.py:1-124](../python/burgq/models/vision.py#L1) | No native Multimodal VLM (`MirageVisionTower`, `FWHT` `HConvGLU`, `2x2` `PixelUnshuffle` projector, `[0..1000]` UI/OCR `DenseHead`, `<|image_pad|>` fusion). Note: naive `fp16` `MirageSelfAttention` also overflows `c10::Half` on `-1e9` masks without `-1e4` / `fp32` softmax | [§4.6](#46-unified-multimodal-vision-language-engine-burgqvlm) |
| **`BUG-30`** | *(missing `burgq/agents/`)* | No native `MCP` JSON-RPC 2.0 client/server, `agentskills.io` `SKILL.md` progressive disclosure registry, or `h4ckf0r0day/obscura` stealth headless browser environment | [§4.7](#47-native-agentic-runtime-burgqagents--zero-copy-multimodal-rlvr-burgqposttrain-v3) |
| **`BUG-31`** | [mitigation/__init__.py:40-130](../python/burgq/mitigation/__init__.py#L40) | `ZeroNoiseExtrapolator` rejects even/fractional scale factors (`2.0`) with no partial-angle folding, rejects `extrapolation=` alias (only `method=`), and `"hardware_efficient"` template alias fails silently/cryptically | [§4.3](#43-bidirectional-compiler-true-lookahead-sabre-openqasm-31-feedforward--unified-mitigation) |

### 2.4 P3 — Repository Hygiene, Drift, Observability & Supply Chain (`BUG-32` – `BUG-36`)

| ID | Exact `file:line` | Finding | Target Fix |
| --- | --- | --- | --- |
| **`BUG-32`** | `python/burgq/_burgq_core.{pyd,pdb}` | Platform-specific Windows CPython 3.13 binary artifacts (`1.55 MB` `.pyd`, `2.09 MB` `.pdb`) linger inside source tree | [§4.1](#41-packaging-build-toolchain-cicd--supply-chain-hardening) |
| **`BUG-33`** | [compiler/lowering/mod.rs:359](../compiler/lowering/mod.rs#L359), [cli.py:71](../python/burgq/cli.py#L71), [latest_report.md:5](../benchmarks/results/latest_report.md#L5), [README.md:194,215,280,295](../README.md#L194) | Stale version strings scattered across repo (`v1.0` in QIR header, `0.2.0` fallback in CLI, `v1.0.0` benchmark report, `11-crate` / `57 tests` / `BQCKPT01` in README) | [§4.1](#41-packaging-build-toolchain-cicd--supply-chain-hardening) |
| **`BUG-34`** | `python/burgq/observability/__init__.py:1-53` | Lacks OpenTelemetry `gen_ai.*` semantic conventions, `burgq.quantum.*` / `burgq.gdn2.*` spans, tokens/sec & VRAM metrics, and Prometheus `/metrics` | [§4.8](#48-zero-copy-storage-bqckpt03-streaming-k-quant--mmproj-gguf-fsdp2dcp--production-serving) |
| **`BUG-35`** | `rust/bindings/src/lib.rs:1081`, [qsharp_backend.py:16](../python/burgq/backends/qsharp_backend.py#L16) | Not certified for free-threaded Python `3.13t`/`3.14t` (`PEP 703` / `PEP 803` `abi3t`); missing `gil_used = false` audit across global locks & TLS arena | [§4.1](#41-packaging-build-toolchain-cicd--supply-chain-hardening) |
| **`BUG-36`** | *(repo root / CI)* | Missing `rust-toolchain.toml`, `cargo-deny` advisory/license gate, CycloneDX SBOM, and GitHub Artifact Attestation (`SLSA Level 3`) | [§4.1](#41-packaging-build-toolchain-cicd--supply-chain-hardening) |

---

## 3. Why AI Engineers & Enterprises Adopt BURG Q `v3.0`

### 3.1 The 2026–2027 Market Gap: Two Disconnected Ecosystems

Applied AI engineering in 2026–2027 is trapped between two fragmented worlds:

1. **Pure-Classical Fine-Tuning Stacks (`Unsloth`, `HF TRL`, `Axolotl`, `NVIDIA NeMo`):**
   - Excellent for dense Transformer LoRA fine-tuning, **but** they suffer from five structural gaps: (a) quadratic `O(T²)` KV-cache explosion on 128K–1M-token agentic trajectories without first-class `Gated DeltaNet-2` linear-attention blocks; (b) no built-in function-preserving model upcycling (`45M → 4B → 32B`); (c) no unified zero-dependency Vision UI-grounding (`Mirage`) + stealth headless browser (`Obscura`) + `MCP`/`SKILL.md` RLVR loop (engineers must glue together `TRL` + `PEFT` + `vLLM` + `llama.cpp` + `Playwright` + custom scripts); (d) heavy dependence on unsafe Python `pickle` checkpoints in parts of the ecosystem; and (e) **zero** path to hybrid `QuantumLoRA`, tensor-network compression, or QEC neural syndrome decoding.
2. **Pure-Quantum Frameworks (`PennyLane`, `IBM Qiskit`, `NVIDIA CUDA-Q`, `TFQ`):**
   - Strong for 4–30-qubit quantum physics circuits, **but** practically unusable for mainstream 1B–70B LLM/VLM/Agent workloads: no `NF4`/`MXFP8`/`NVFP4` quantization, no `Gated DeltaNet-2`, no `SFT`/`DPO`/`GRPO`/`RLVR` post-training, no streaming `GGUF`/`vLLM` serving, and painful CPU-GPU-QPU serialization walls.

### 3.2 Four Concrete Adoption Personas & ROI

| Persona | Exact Pain Today | What `pip install burgq` (`v3.0.0`) Delivers Out of the Box |
| --- | --- | --- |
| **A. Applied LLM / VLM Engineers** *(RTX 4060/5050, Colab T4/L4)* | OOMs on `DPO`/`GRPO`, T4 `FP16 GradScaler` crashes, quadratic KV-cache, RAM OOM during `4B` GGUF export, juggling 6 incompatible repos | Single `< 15 s` `manylinux_2_28` wheel; `3:1` `GatedDeltaNet-2` + `FlexAttention` `O(T)` memory; auto-T4-safe `AMPOrchestrator` + `NF4`/`MXFP8`/`NVFP4` + activation-space `DoRA`; `HyperClone + LlamaPro` upcycling (`46M → 4B`); zero-copy `GRPO`/`RLVR`; streaming `< 300 MB` RAM `Q4_K_M` + `mmproj` GGUF export for `Ollama`/`llama.cpp` |
| **B. Agentic & Multimodal Systems Teams** | Fragile Playwright DOM scraping, bloated 200-tool system prompts, no vision-grounded RLVR loop | Unified `BurgQOmniVLM` (`MirageVisionTower` zero-shot `[0..1000]` UI/OCR `DenseHead`) + `burgq.agents` (`MCP` client/server, `agentskills.io` `SKILL.md` 3-tier progressive disclosure, `Obscura` stealth Rust browser) + deterministic step-verified `Multimodal RLVR` (math, sandboxed Python, UI IoU, tool schema) |
| **C. Enterprise ML Platform & SecOps** | Unsafe `pickle` `.pt` weights, unverified supply chains, runaway cloud QPU/GPU spend, opaque inference servers | Zero-pickle **`BQCKPT03`** (`memmap2` zero-copy + `fsync` + Ed25519 signature) & `SafeTensors`; **`SLSA Level 3`** provenance + SBOM; OpenTelemetry `gen_ai.*` + Prometheus `/metrics`; SQLite WAL `JobLedger` + hard USD `CostBudget` circuit breakers; `FSDP2` + `DCP` + async SSE auth/rate-limited server + native `vLLM` plugin |
| **D. Quantum-AI & FTQC / QEC Researchers** | Slow Python simulators, non-canonical MPS errors, no fast `qLDPC` syndrome generator hooked into PyTorch/JAX | Native Rust + `wgpu`/CUDA engine (`SV <= 30q`, `Kraus DM <= 14q`, canonical `MPS <= 256q`, projective `Clifford <= 4096q`) embedded directly inside 4B+ models **plus** **`>= 100,000 shots/s` Bivariate Bicycle `qLDPC` & Surface-Code syndrome generation** to train GNN/Transformer **AI QEC decoders** — the #1 commercial intersection of AI and Quantum Computing through 2030 |

### 3.3 Competitive Capability Matrix (`2026–2027` Landscape)

| Capability | `BURG Q v2.0` | **`BURG Q v3.0`** | `Unsloth` | `NVIDIA NeMo` | `PennyLane` | `NVIDIA CUDA-Q` |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `< 15 s` `pip install` (`manylinux_2_28` + `abi3t`) | No (CI red) | **Yes** | Yes | Heavy Docker | Yes | Linux CUDA only |
| `3:1` Hybrid `GatedDeltaNet-2` + `FlexAttention` | Toy only | **Yes (Unified)** | Partial | Yes (Nemotron) | No | No |
| Real Triton Kernels + `MXFP8` / `NVFP4` | No (dead import) | **Yes** | Yes | Yes (TE) | No | No |
| Auto T4 `FP16` Master-Weight `AMPOrchestrator` | No (crashes) | **Yes** | Partial | Hopper+ focus | No | No |
| Zero-Copy `disable_adapters()` `DPO`/`GRPO`/`GSPO` | No (`deepcopy`) | **Yes** | Yes (via TRL) | Yes | No | No |
| Function-Preserving Upcycling (`46M → 4B+`) | No | **Yes (`burgq.upcycle`)** | No | Separate tool | No | No |
| Native VLM + `[0..1000]` UI Grounding (`Mirage`) | No | **Yes (`burgq.vlm`)** | VLM LoRA only | Yes | No | No |
| Built-in `MCP` + `SKILL.md` + `Obscura` Browser | No | **Yes (`burgq.agents`)** | No | NeMo Agent | No | No |
| Streaming `Q4_K_M` + `mmproj` GGUF (`< 300 MB` RAM) | No (`q8_0` RAM) | **Yes** | Yes (via `llama.cpp`) | No (TRT-LLM) | No | No |
| Async Auth/SSE Server + Native `vLLM` Plugin | No (DoS/sync) | **Yes** | No | NIM/TRT-LLM | No | No |
| Zero-Pickle `fsync` + `mmap` + Ed25519 Checkpoints | Partial (`BQCKPT02`) | **Yes (`BQCKPT03`)** | SafeTensors | DCP/SafeTensors | No | No |
| Mixed-Canonical MPS (`<= 256q`) + Adjoint VJP | Broken norm | **Yes** | No | No | Partial | `cuTensorNet` |
| Projective Clifford + `qLDPC` QEC Syndromes | No (unitary only) | **Yes (`100K+/s`)** | No | No | No | Stim external |
| Bidirectional OpenQASM 3.1 + QIR 2.0 Feedforward | Export only | **Yes** | No | No | Partial | Yes |
| Multi-Framework (`PyTorch`, `JAX FFI`, `Keras 3`, `DLPack`) | CPU copy | **Yes (Zero-Copy)** | PyTorch only | PyTorch only | Yes | C++/Python |
| Cloud QPU (`IBM` + `Azure` Ledger/Budget + Cutting) | IBM only | **Yes (All)** | No | No | Plugin | Limited |
| OpenTelemetry `gen_ai.*` + `SLSA Level 3` Wheels | No | **Yes** | No | Partial | No | No |
| Authentic Quantum-LoRA Inside 4B+ Models | Prototype | **Yes (Production)** | No | No | No | No |

---
## 4. `BURG Q v3.0.0` Industrial Architecture & Subsystem Specifications

```mermaid
flowchart TB
    subgraph L1["Layer 1 — Unified Multimodal, Agentic & Post-Training API"]
        LLM["burgq.llm v3 (3:1 GDN-2 + FlexAttn + YaRN)"]
        VLM["burgq.vlm (MirageVisionTower + PixelUnshuffle + DenseHead)"]
        UPC["burgq.upcycle (HyperClone + LlamaPro + Lossless BPE)"]
        AGT["burgq.agents (MCP Client/Server + SKILL.md + Obscura Browser)"]
        PT["burgq.posttrain v3 (AMPOrchestrator + Zero-Copy DPO/GRPO/GSPO + RLVR)"]
        REC["burgq.recipes v3 (Real HF Mixtures + WSD LR + CLI --recipe)"]
    end

    subgraph L2["Layer 2 — Kernels, Quantization & Distributed Scale"]
        TRI["Triton Kernels (RMSNorm, RoPE, SwiGLU, Liger CE, GDN-2 WY)"]
        QNT["Quantization (bnb NF4, torchao MXFP8/NVFP4, Fused LUT NF4)"]
        ADP["Adapters (Device-Aware LoRA, Act-Space DoRA, RSLoRA, QuantumLoRA)"]
        DIST["burgq.distributed v3 (FSDP2, DTensor TP/CP, DeepSpeed, DCP)"]
    end

    subgraph L3["Layer 3 — Zero-Copy Multi-Framework Bridges"]
        PTB["PyTorch CustomOps (torch.compile fullgraph=True)"]
        JAXB["burgq.jax v3 (XLA ffi_call + DLPack Zero-Copy)"]
        KERB["burgq.keras v3 (torch / jax / tf + add_weight)"]
        DLP["Zero-Copy DLPack C-ABI Capsule Protocol"]
    end

    subgraph L4["Layer 4 — 13-Crate Rust + GPU + Q# / FTQC Quantum Core"]
        MPS["burgq-mps v3 (Mixed-Canonical <= 256q + Adjoint/SPSA VJP)"]
        CLF["burgq-clifford v3 (Measure/Reset + qLDPC/Surface Syndromes)"]
        GPU["burgq-gpu (13th Crate: wgpu / CUDA cuStateVec <= 30q)"]
        MEM["burgq-memory v3 (Exact TLS Accounting + Rust HNSW 1M+)"]
        CMP["burgq-compiler v3 (Signed Pauli, OpenQASM 3.1 Parse, SABRE v3, QIR 2.0)"]
        SER["burgq-serialization v3 (BQCKPT03: memmap2 + fsync + Ed25519)"]
    end

    subgraph L5["Layer 5 — Mitigation, Cloud QPU, Export, Serving & Observability"]
        MIT["QuantumMitigator Protocol (ZNE Frac, Readout/M3, Twirl, PEC, CDR)"]
        QPU["Cloud QPU (IBM + Azure Ledger/Budget, Circuit Cutting, Twin Failover)"]
        EXP["burgq.export v3 (Streaming K-Quant Q4_K_M + mmproj GGUF, SafeTensors)"]
        SRV["burgq.serve v3 (Async SSE Auth/Rate-Limit + vLLM/SGLang Plugin)"]
        OBS["burgq.observability v3 (OTel gen_ai.* + quantum.* + Prometheus)"]
    end

    L1 --> L2
    L1 --> L3
    L2 --> L3
    L3 --> DLP
    DLP --> L4
    L4 --> MIT
    MIT --> QPU
    L1 --> EXP
    EXP --> SRV
    SER --> EXP
    L1 --> OBS
    L4 --> OBS
    SRV --> OBS
```

---

### 4.1 Packaging, Build Toolchain, CI/CD & Supply-Chain Hardening
**Fixes:** `BUG-01`, `BUG-02`, `BUG-03`, `BUG-32`, `BUG-33`, `BUG-35`, `BUG-36`

#### 4.1.1 Toolchain Pinning & Repository Hygiene
- Add **`rust-toolchain.toml`** at repository root pinning MSRV compatible with `Cargo.lock` v4, `thiserror 2.0`, and `pyo3 0.24`:
  ```toml
  [toolchain]
  channel = "1.85.0"
  components = ["rustfmt", "clippy"]
  profile = "minimal"
  ```
- Remove tracked/lingering Windows binary artifacts `python/burgq/_burgq_core.pyd` (`1.55 MB`) and `python/burgq/_burgq_core.pdb` (`2.09 MB`), and enforce `python/burgq/_burgq_core.*` in `.gitignore`.
- Establish a **single version source of truth (`3.0.0`)**: `[workspace.package].version = "3.0.0"` in `Cargo.toml`, `dynamic = ["version"]` or CI sync check against `pyproject.toml`, `compiler/lowering/mod.rs:359` emitting `env!("CARGO_PKG_VERSION")` (never hardcoded `v1.0`), `python/burgq/cli.py:71` using `importlib.metadata.version("burgq")`, and regenerated `benchmarks/results/latest_report.md` stamped with `v3.0.0`.

#### 4.1.2 Green Cross-Platform CI (`.github/workflows/ci.yml`)
1. **Pure-Rust Crate Verification (Fixes `BUG-01`):**
   ```bash
   cargo test --workspace --exclude burgq-py --release
   cargo clippy --workspace --all-targets -- -D warnings
   cargo deny check advisories bans licenses sources
   ```
   Excluding `burgq-py` from the standalone Rust test harness eliminates dynamic `libpython3.xx` linker failures on `actions/setup-python` runners. `burgq-py` is built and exhaustively exercised via `maturin develop --release && pytest tests/ -v` inside the Python environment where `libpython` is loaded properly.
2. **Eliminate Flaky Wall-Clock CI Tests (Fixes `BUG-02`):**
   Gate latency assertions behind `#[cfg(not(debug_assertions))]` and move strict throughput regressions into a dedicated `benchmarks` CI workflow on pinned runners. Unit tests verify **exact mathematical invariants** (fidelity, norm, Pauli signs, gradients), never wall-clock milliseconds under `-O0`.

#### 4.1.3 Production `manylinux_2_28` Wheel Matrix & `SLSA Level 3` PyPI Publishing (`.github/workflows/release.yml`)
Replace the broken 9-duplicate matrix with **`PyO3/maturin-action@v1`** producing **exactly one non-colliding wheel per OS/arch/ABI**:

| Target Runner | Architecture / Container | Wheel Tag | Compatibility Guarantee |
| --- | --- | --- | --- |
| `ubuntu-latest` | `x86_64` in `manylinux_2_28` | `cp311-abi3-manylinux_2_28_x86_64` | Installs in `< 15 s` on **Google Colab (Ubuntu 22.04, `glibc 2.35`)**, Debian 11+, RHEL 8+, Ubuntu 22.04/24.04 with Python `3.11–3.14` |
| `ubuntu-24.04-arm` | `aarch64` in `manylinux_2_28` | `cp311-abi3-manylinux_2_28_aarch64` | AWS Graviton, NVIDIA Grace-Hopper/GB200, ARM64 Linux |
| `ubuntu-latest` | `x86_64` `musllinux_1_2` | `cp311-abi3-musllinux_1_2_x86_64` | Alpine / minimal hardened container images |
| `windows-latest` | `x86_64` MSVC | `cp311-abi3-win_amd64` | Windows 10/11 & Server Python `3.11–3.14` |
| `macos-14` | `arm64` Apple Silicon | `cp311-abi3-macosx_11_0_arm64` | M1/M2/M3/M4 Macs |
| `macos-13` | `x86_64` Intel | `cp311-abi3-macosx_10_15_x86_64` | Legacy Intel Macs |
| `ubuntu-latest` + `macos-14` + `windows-latest` | **Free-Threaded (`PEP 703` / `PEP 803`)** | `cp313t` / `cp314t` *(no-GIL)* | True parallel Python multi-threading (`#[pymodule(gil_used = false)]`) |
| `ubuntu-latest` | Source distribution | `burgq-3.0.0.tar.gz` | Reproducible source builds |

Every release tag (`v3.*.*`) executes:
1. `twine check --strict dist/*`
2. Clean-container smoke install test (`docker run --rm ubuntu:22.04` for `manylinux_2_28` verification matching Colab!)
3. **CycloneDX SBOM** generation (`cyclonedx-py` + `cargo-cyclonedx`)
4. **SLSA Level 3 Build Provenance** (`actions/attest-build-provenance@v2`)
5. **TestPyPI → PyPI OIDC Trusted Publishing** (zero long-lived API tokens)

#### 4.1.4 Free-Threaded Python `3.13t`/`3.14t` Safety Audit (`BUG-35`)
- Migrate `#[pymodule] fn _burgq_core(...)` to **`#[pymodule(gil_used = false)]`**, replacing any non-thread-safe Python statics with `OnceLock`/`parking_lot::RwLock`, keeping `_QSHARP_LOCK` strictly scoped to Microsoft QDK's process-global runtime, and verifying concurrent 16-thread `run_batch_forward_bytes` + `run_batch_vjp_bytes` under `python3.13t` with zero data races.

---

### 4.2 Rust Quantum Engine `v3`: Canonical MPS, Projective Clifford + QEC, SIMD/GPU/Tensor Core & Transparent Arena
**Fixes:** `BUG-05`, `BUG-15`, `BUG-19`, `BUG-21`

#### 4.2.1 `burgq-mps` v3 — Mixed-Canonical Orthogonality-Center MPS & Adjoint VJP (`BUG-05`)
Replace the corrupted symmetric `sqrt(S)` split with a strict **Vidal / Mixed-Canonical MPS**:

- **Canonical Form Invariant:** Maintain `orthogonality_center: usize` ($c \in [0, n-1]$) and `log_norm_scale: f64` such that:
  $$\sum_{\sigma=0}^{1} A^{[i]\dagger}_\sigma A^{[i]}_\sigma = I \quad (\forall i < c), \qquad \sum_{\sigma=0}^{1} B^{[i]}_\sigma B^{[i]\dagger}_\sigma = I \quad (\forall i > c)$$
  Only tensor $M^{[c]}$ carries the global state norm ($\|M^{[c]}\|_F = 1$ in normalized units, true norm tracked via `exp(log_norm_scale)` to prevent underflow/overflow at `128–256` qubits).
- **Exact Gate Update:** Before applying a 2-qubit gate $U$ on adjacent sites $(q, q+1)$, shift `orthogonality_center` to $\{q, q+1\}$ using thin QR (moving right) or thin LQ (moving left). Form the two-site tensor $\Theta_{l,\sigma_q,\sigma_{q+1},r}$ (whose Frobenius norm equals the global state norm), apply $U$, compute exact SVD $\Theta = U_L \Sigma V_R^\dagger$, and truncate to the smallest $k \le \chi_{\max}$ such that the **global** squared truncation error satisfies:
  $$\epsilon_{\text{trunc}}^2 = \sum_{j > k} \sigma_j^2 \le \epsilon_{\text{cutoff}}^2 \cdot \sum_{j} \sigma_j^2$$
  Absorb $\Sigma V_R^\dagger$ into the right tensor (placing `c = q + 1`) or $U_L \Sigma$ into the left tensor (placing `c = q`). **Never** divide a local tensor by an uncanonicalized norm.
- **Full `GradientMethod` Support:** Remove `let _ = (method, seed);` at `rust/mps/src/lib.rs:541` and dispatch all four estimators:
  - `GradientMethod::Adjoint`: Reverse-mode MPS sweep applying $U^\dagger$ on cached two-site tensors (`O(P)` single reverse pass, exact at `cutoff = 0`, accurate when truncation error is small).
  - `GradientMethod::ParameterShift`: Exact 2-term/4-term shifts.
  - `GradientMethod::Spsa`: `2 × num_samples` simultaneous perturbation steps.
  - `GradientMethod::FiniteDiff { epsilon }`: Central finite differences.

#### 4.2.2 `burgq-clifford` v3 — Projective Measurement, Reset, Pauli Frame & `qLDPC` QEC Syndromes (`BUG-15`)
Upgrade `StabilizerTableau` to a full Aaronson–Gottesman CHP simulator with bit-packed `u64` rows (supporting up to `4,096` qubits):

```rust
pub struct StabilizerTableau {
    pub num_qubits: usize,
    // 2n rows (0..n destabilizers, n..2n stabilizers), each row packed into words = ceil(n / 64)
    x_bits: Vec<u64>,
    z_bits: Vec<u64>,
    signs: Vec<u64>,
}

impl StabilizerTableau {
    pub fn measure_z(&mut self, q: usize, rng: &mut SplitMix64) -> (u8, bool); // (outcome, is_random)
    pub fn reset_z(&mut self, q: usize, rng: &mut SplitMix64);
    pub fn apply_pauli_error(&mut self, q: usize, pauli: Pauli);
    pub fn sample_qec_syndromes(
        code: &StabilizerCodeSpec,   // RotatedSurfaceCode | BivariateBicycleQLDPC
        rounds: usize,
        noise: &CircuitPauliNoise,
        shots: usize,
        seed: u64,
    ) -> QecSyndromeBatch;         // packed detector events + logical observable flips
}
```
- **Supported QEC Code Families:** Built-in generators for **Rotated Surface Codes** (`d = 3, 5, 7, 9, 11`) and **Bivariate Bicycle `qLDPC` Codes** (`[[72, 12, 6]]`, `[[144, 12, 12]]`), sampling `>= 100,000` detector rounds/sec across Rayon threads directly into PyTorch/JAX tensors for training GNN & Transformer **AI QEC Decoders**.

#### 4.2.3 `burgq-gpu` (13th Workspace Crate) & Zero-Copy DLPack Multi-Framework Bridge (`BUG-21`)
Deliver the missing native GPU crate (`rust/gpu/`):
- **Portable GPU Backend (`wgpu` feature):** WGSL compute shaders running natively on Vulkan (Linux/Windows/AMD/Intel/NVIDIA), Metal (Apple Silicon M1–M4), and DirectX 12 — zero CUDA toolkit required.
- **High-Throughput CUDA Backend (`cuda` feature):** Optional `cudarc` + `cuStateVec` / custom butterfly-kernel FFI supporting up to **`30q` dense statevector** (fp32/fp64) and **`14q` Kraus density matrix** (batched trajectory + exact DM).
- **Zero-Copy DLPack C-ABI (`PyCapsule("dltensor")`):**
  - **`burgq.jax` v3:** Replace CPU-copy `jax.pure_callback` with **`jax.ffi.ffi_call`** + DLPack zero-copy buffers supporting `jax.jit`, `jax.vmap`, and `jax.grad` directly on GPU/CPU.
  - **`burgq.keras` v3:** Fix `_JaxBackedKerasQuantum` to register trainable parameters via `self.add_weight(...)` inside `build()`, and add **`KERAS_BACKEND=tensorflow`** support via `@tf.custom_gradient` + `tf.experimental.dlpack.from_dlpack`.

#### 4.2.4 `burgq-memory` v3 — Accurate TLS Resident Accounting & Pure-Rust HNSW Index (`BUG-19`)
- Split `MemoryStats` into two non-overlapping metrics so zero RAM hides inside Rayon TLS pools:
  - `in_flight_bytes`: Bytes actively loaned to running operations.
  - `arena_resident_bytes`: Total capacity currently retained across all Rayon `THREAD_ARENA` pools (updated atomically on every buffer push/pop/drop/trim).
  - Add automatic high-watermark eviction (`trim_arena_to_budget()`), emitting a `MemoryPressureEvent` before rejecting allocations.
- Implement a pure-Rust **HNSW Approximate Nearest-Neighbor Index** (`rust/memory/src/hnsw.rs`: `M = 16`, `ef_construction = 128`, `ef_search = 64`, AVX2/NEON SIMD cosine dot product, zero external C++ deps) backing `EpisodicContextStore` — scaling long-term episodic retrieval to **`1,000,000+` vectors at `< 0.5 ms` p95 query latency**.

---

### 4.3 Bidirectional Compiler, True Lookahead SABRE, OpenQASM 3.1 Feedforward & Unified Mitigation
**Fixes:** `BUG-04`, `BUG-16`, `BUG-17`, `BUG-18`, `BUG-22`, `BUG-31`

#### 4.3.1 Signed Pauli Observable Tokenizer (`BUG-16`)
Replace naive `split('+')` at `compiler/frontend/mod.rs:244` with a single-pass lexer supporting unary/binary `+`/`-`, optional `*` multiplication, scientific notation (`-1.25e-3*X0 Z2 + 0.5*Y1 - Z3`), implicit coefficient `±1.0`, and whitespace normalization.

#### 4.3.2 Bidirectional OpenQASM 3.1 Parser & Dynamic Feedforward IR (`BUG-18`)
Extend `CircuitSpec` / `GateOp` IR with classical registers and dynamic branching:
- New IR variants: `MeasureZ { qubit, cbit }`, `Reset { qubit }`, `IfClassic { cbit, expected: u8, body: Vec<GateOp> }`.
- Implement recursive-descent **`CircuitSpec::from_openqasm3(src: &str) -> Result<Self, BurgQCoreError>`** supporting `OPENQASM 3.0; / 3.1;`, `qubit[n]`, `bit[n]`, `input float[64]`, standard gates, `measure`, `reset`, and `if (c[i] == 1) { ... }`.
- Lower dynamic circuits cleanly to **QIR 2.0 Adaptive Profile (`Adaptive_RIF`)** and Microsoft Q# `if MResetZ(qs[q]) == One { ... }`.

#### 4.3.3 True Two-Pass SABRE Router & Compiler Pass Fixes (`BUG-17`)
1. **`route_circuit_sabre_v3`** (Li, Ding, Xie, ASPLOS):
   - Precompute all-pairs shortest-path distance matrix $D[u][v]$ via Floyd–Warshall over the coupling graph (supporting IBM Heavy-Hex, Rigetti square-octagon, and Google Sycamore grids).
   - Maintain **front layer** $F$ and **lookahead extended set** $E$ ($|E| = 20$, weight $W = 0.5$) with per-qubit decay penalty $\text{decay}(q)$ (`+0.001` on SWAP, reset on layer advance):
     $$H(\text{SWAP}) = \max_{q \in \text{SWAP}} \text{decay}(q) \cdot \left(\frac{1}{|F|}\sum_{(u,v)\in F} D[\pi'(u)][\pi'(v)] + \frac{W}{|E|}\sum_{(u,v)\in E} D[\pi'(u)][\pi'(v)]\right)$$
   - Execute **4 forward/reverse traversal iterations** seeded deterministically to optimize initial layout before emitting the final routed `CircuitSpec`.
2. Fix ZYZ single-qubit fusion threshold from `runs[q].len() >= 4` (`line 342`) to **`>= 3`** matching documented spec (`line 132`).
3. Update `validate_compatibility` (`line 67`) to permit `adjoint`/`backprop` on `torch_simulator`, `gpu_simulator`, `rust_simulator`, and `auto`.

#### 4.3.4 Unified `QuantumMitigator` Protocol & Fractional Gate Folding (`BUG-04`, `BUG-31`)
```python
@runtime_checkable
class QuantumMitigator(Protocol):
    def execute_forward(
        self, backend: QuantumBackend, circuit: CircuitSpec,
        batch_inputs: list[list[float]], weights: list[float],
        shots: int | None = None, seed: int = 42,
    ) -> tuple[list[list[float]], int, int]: ...

    def execute_vjp(
        self, backend: QuantumBackend, circuit: CircuitSpec,
        batch_inputs: list[list[float]], weights: list[float],
        grad_outputs: list[list[float]], **kwargs: Any,
    ) -> VJPResult: ...
```
- **Implement `QuantumMitigator` on EVERY mitigator class:** `ZeroNoiseExtrapolator`, `ReadoutErrorMitigator` (upgraded with **M3 sparse matrix-free readout mitigation**), `PauliTwirlingMitigator` (randomized compiling converting coherent errors to stochastic Pauli noise), `ProbabilisticErrorCancellation` (`PEC` quasi-probability sampling), `CliffordDataRegression` (`CDR` learning-based mitigation), and `CompositeMitigator`.
- **Fractional Gate Folding in `ZeroNoiseExtrapolator`:** Accept any float scale factors `>= 1.0` (e.g., `(1.0, 1.5, 2.0, 3.0)`), folding `k` full layers plus a fractional subset of 2Q gates (`round((s - (2k + 1)) / 2 * n_2q)`). Keep `extrapolation=` as a deprecation-safe alias for `method=`, and add `"hardware_efficient"` as a canonical circuit template alias.

#### 4.3.5 Enterprise Cloud QPU Parity, Circuit Cutting & Failover (`BUG-22`)
- Upgrade **`AzureQuantumBackend`** with durable SQLite WAL `JobLedger`, hard `CostBudget` circuit breakers (`max_shots_per_run`, `max_estimated_usd`), `retry_with_backoff`, and multi-circuit batch session submission.
- Fix **`TorchNoisyBackend`** to cache compiled Pauli masks per `(n_q, obs_key, dtype, device)` and apply exact finite-shot binomial/Gaussian sampling when `shots is not None`.
- Cache routed `CircuitSpec` inside **`CalibratedHardwareTwinBackend.execute_batch_vjp`** (routing **once**, not `2·P` times).
- Add **`burgq.cutting`** (wire & gate cutting with quasi-probability reconstruction) to execute `30–60q` logical circuits across smaller `10–20q` QPUs, plus explicit opt-in `fallback_backend="hardware_twin"` policy (always marking `is_hardware=False` on fallback results!).

---

### 4.4 `burgq.llm` `v3`: Hybrid `3:1` Gated DeltaNet-2 Backbone, Real Triton Kernels, `MXFP8`/`NVFP4` & Adapters
**Fixes:** `BUG-06`, `BUG-07`, `BUG-09`, `BUG-10`, `BUG-11`, `BUG-25`

#### 4.4.1 Unified `BurgQCausalLM v3` (`3:1` Hybrid `GatedDeltaNet-2` + `GQA/MLA` + Optional MoE)
Unify `fast_model.py` and `long_context.py` into one frontier foundation-model architecture (matching the 2026–2027 `Qwen3.5` / `Nemotron-3` linear-hybrid paradigm) capable of scaling cleanly from `45M` to `70B+` parameters and `1M+` token context:

- **Configurable Layer Schedule (`layer_types`):** Default `3:1` hybrid pattern `["gdn2", "gdn2", "gdn2", "full_attn"] * (L // 4)` (pure `"full_attn"` mode remains supported for exact HF `Llama-3`/`Qwen2.5`/`Mistral`/`Gemma`/`Phi` weight parity).
- **`GatedDeltaNet2Block` (Linear `O(T)` Memory):**
  - Causal depthwise short convolution (`Conv1d(k=4)` + SiLU) → L2-normalized queries/keys (`q, k`), channel-wise decoupled decay gate $\alpha_t = \sigma(W_\alpha x_t + b_\alpha) \in (0,1)^{H \times d_k}$, and write/erase gate $\beta_t = \sigma(W_\beta x_t) \in (0,1)^H$:
    $$S_t = \operatorname{Diag}(\alpha_t) S_{t-1} + \beta_t \bigl(v_t - \operatorname{Diag}(\alpha_t) S_{t-1} k_t\bigr) k_t^\top, \qquad y_t = S_t q_t$$
  - Training runs the **chunkwise WY parallel scan** (in Triton or batched `torch.linalg.solve_triangular`); inference maintains a **constant `O(H · d_k · d_v)` recurrent state per layer** (`~6×–16×` smaller KV/state RAM than dense attention at `128K–1M` context).
- **`FullAttentionBlock` (Sparse Exact Recall):**
  - Grouped-Query Attention (GQA) with `QK-Norm`, **`YaRN` / NTK-aware RoPE** (`32K–1M` extrapolation), **static pre-allocated KV cache (`past_key_values`)** safe under `torch.compile(fullgraph=True)` (eliminating `RotaryEmbedding._build_cache` mid-forward buffer mutation!), and **`FlexAttention` / `FlashAttention-3/4` `cu_seqlens` document-boundary masking** for zero-leakage sequence packing.
- **Optional `LatentMoEBlock` & `QuantumMemoryCell` Slots:** Sparse Top-`k` routed experts (`num_experts`, `num_experts_per_tok`) with router z-loss balancing, plus plug-in `QuantumLoRA` / `QuantumMemoryCell` hooks.
- **Real Hugging Face Shard Mapper (`FastQuantumModel.from_pretrained`):** Zero-copy `mmap` loader mapping `SafeTensors` shards for `Llama-3.x`, `Qwen2.5/3/3.5`, `Mistral`, `Gemma-2/3`, and `Phi-4` directly into `BurgQCausalLM v3` kernels.

#### 4.4.2 Authentic `@triton.jit` Kernels (`python/burgq/llm/triton_kernels.py`, Fixes `BUG-09`)
Every kernel provides a Triton CUDA path (`Linux` / `Windows` when `triton` + CUDA are present) and a verified numerical-parity pure-PyTorch / `torch.compile` fallback on CPU/MPS:

1. **`fused_rmsnorm_residual`:** Single HBM pass for `y = RMSNorm(x + res) * w` (eliminates 3 intermediate tensors).
2. **`fused_rope_qk`:** In-place rotary embedding **explicitly aligning `(q, k)` to `v.dtype`** (permanently eliminating the `BUG-06` SDPA mixed-dtype crash!).
3. **`fused_swiglu`:** Single-pass `down_proj_in = silu(gate) * up` with custom recomputed backward.
4. **`liger_linear_cross_entropy`:** Chunked fused `Linear + LogSumExp + CrossEntropy` kernel with **zero `.item()` CUDA-CPU sync stalls** and **zero materialized `(B·T, V)` logits** (`~75%` VRAM drop at `V = 128K–256K`!).
5. **`fused_gdn2_chunkwise_wy`:** Triton chunkwise WY forward/backward kernel for `GatedDeltaNet-2` (`chunk_size = 64`).

#### 4.4.3 Hardware-Native Quantization (`BUG-10`)
- **`bitsandbytes` NF4 (When Installed on CUDA):** Properly delegate `quantize_linear_layers(..., backend="bnb")` to `bnb.nn.Linear4bit(quant_type="nf4", compress_statistics=True, compute_dtype=...)`.
- **`torchao` `MXFP8` & `NVFP4` (Hopper / Ada / Blackwell):** Native `quant_mode="fp8"` (`Float8LinearConfig`, `E4M3` / `MXFP8` micro-scaling) and `quant_mode="nvfp4"` (`Blackwell tcgen05` `4-bit` floating point) with automatic capability detection (`sm_89`/`sm_90`/`sm_100`/`sm_120`).
- **Fixed Pure-PyTorch Fallback `Linear4Bit` (CPU / MPS / Minimal):** Replace `int64` (`8 B/weight`) unpacking with a **fused `uint8` LUT chunked dequantizer** directly in target `compute_dtype` (`fp16`/`bf16`), dropping transient scratch VRAM from **`16×` down to `<= 2×`**!

#### 4.4.4 Device-Aware, Activation-Space Adapters & Zero-Copy Toggle (`BUG-07`, `BUG-11`)
- Every adapter (`LoRALinear`, `DoRALinear`, `RSLoRA`, `QuantizedQuantumLoRALayer`) **inherits `device` from `base_layer`** and initializes trainable adapter weights in **`fp32` master precision** when AMP `fp16` is active (preventing `BUG-06` & `BUG-07` simultaneously).
- **Memory-Efficient Activation-Space `DoRA`:** Never materialize dense `(out, in)` `delta = B @ A` inside autograd. Compute `y_base = base_layer(x)` + `y_lora = B(A(x)) * scaling`, and apply the detached-norm scaling formulation (Liu et al., ICML 2024):
  $$\|W_0 + s B A\|_{\text{row}} = \operatorname{sg}\!\left(\sqrt{\|W_0\|_{\text{row}}^2 + 2 s \langle W_0, B A \rangle_{\text{row}} + s^2 \|B A\|_{\text{row}}^2}\right), \qquad y = \frac{m}{\|\cdot\|_{\text{row}}} \odot (y_{\text{base}} + y_{\text{lora}})$$
  computed per output chunk (`row_chunk = 512`), cutting DoRA VRAM by **`~5×`**!
- **Zero-Copy Adapter Toggle:** Add `model.disable_adapters()` context manager (and `set_adapter_enabled(bool)`) so `DPOTrainer`/`GRPOTrainer`/`GSPOTrainer` compute exact reference-policy logprobs with **`0 MB` extra GPU memory**.

---

### 4.5 Function-Preserving Model Upcycling (`burgq.upcycle`)
**Fixes:** `BUG-24`, `BUG-28`

Promote the battle-tested `46.15M → 4.06B` growth workflow from `Burg Mantis 4B Omni` into a first-class, unit-tested API:

```python
from burgq.upcycle import (
    expand_tokenizer_and_embeddings,
    upcycle_depth_llamapro,
    upcycle_width_hyperclone,
)

# 1. Exact function-preserving width growth (e.g. 512 -> 3072 hidden)
model = upcycle_width_hyperclone(model, target_hidden=3072, target_heads=24, target_kv_heads=8, snr_db=40.0)

# 2. Interleaved zero-residual depth expansion (e.g. 12 -> 28 layers, 3:1 GDN-2 ratio)
model = upcycle_depth_llamapro(model, target_layers=28, gdn2_ratio=3)

# 3. Lossless BPE vocabulary expansion preserving IDs 0..V_old-1
tokenizer, model = expand_tokenizer_and_embeddings(
    tokenizer, model, target_vocab_size=32768,
    corpora=multilingual_iter,
    special_tokens=["<|think|>", "</think|>", "<|tool_call|>", "</tool_call|>",
                    "<|vision_start|>", "<|image_pad|>", "<|vision_end|>", "<|browser_state|>"],
)
```
- **Mathematical Guarantee:** At `snr_db = float("inf")`, `HyperClone` block-tiling with `1/k` column scaling + `LlamaPro` zero-initialized residual output projections (`o_proj`, `down_proj`, `gdn2.out_proj = 0`) preserves exact step-0 logits (**`max_abs_diff < 1e-5`**).
- **Safe Tokenizer Training (`BUG-24`):** Pin explicit `tokenizers>=0.20` capability check with actionable diagnostics when a stub/broken `tokenizers` package is detected; copy existing vocab/merges verbatim so old checkpoint tokens retain identical IDs.

---

### 4.6 Unified Multimodal Vision-Language Engine (`burgq.vlm`)
**Fixes:** `BUG-29`

Promote the proven `Cactus-Compute/mirage` + `BurgQCausalLM` fusion into a native `burgq.vlm` subpackage:

- **`MirageVisionTower`:**
  - Native Fast Walsh–Hadamard Transform (`FWHT` butterfly computed in `fp32` / Triton kernel) inside `HConvGLU` stem blocks.
  - 18-block 2D-RoPE ViT with **`fp16`-safe attention masking** (`scores.float().masked_fill(~mask, -1e9)` or `-1e4` fallback, permanently fixing `c10::Half` overflow on Colab Tesla T4!).
  - Built-in **zero-shot `[0..1000]` normalized bounding-box/OCR/UI `DenseHead`** exposing `detect_ui_elements(image, prompts=..., threshold=0.35)` for visual grounding in `ScreenSpot`, `DocVQA`, and live browser viewports.
  - Native `SafeTensors` weight loader mapping all 439 pretrained `Cactus-Compute/mirage` tensors cleanly.
- **`DynamicHighResTiler` & `PixelUnshuffleProjector`:**
  - Aspect-ratio-preserving dynamic tiling (`up to 1344×1344` + global thumbnail) with `2×2` `PixelUnshuffle` token compression (`4×` fewer visual tokens) and 2-layer GELU MLP projecting visual features + structured `[0..1000]` detection embeddings directly into `<|vision_start|><|image_pad|>…<|vision_end|>` slots.
- **`BurgQOmniVLM`:**
  - Unified `forward(input_ids, pixel_values=None, image_grid_thw=None, attention_mask=None, labels=None, past_key_values=None)` and multimodal `generate(...)`.
  - Optional `QuantumCrossModalGate` fusing pooled vision/text latents through a compact `4–8q` `QuantumLayer` (cleanly off by default for pure-classical parity).

---

### 4.7 Native Agentic Runtime (`burgq.agents`) & Zero-Copy Multimodal `RLVR` (`burgq.posttrain` `v3`)
**Fixes:** `BUG-06`, `BUG-08`, `BUG-23`, `BUG-26`, `BUG-27`, `BUG-30`

#### 4.7.1 `burgq.agents` — Standardized `MCP`, `SKILL.md` & `Obscura` Stealth Browser
- **`MCPClient` & `MCPToolServer`:** Native JSON-RPC 2.0 **Model Context Protocol** client/server supporting `stdio` and Streamable HTTP transports; converts MCP JSON schemas automatically into `<|tool_call|>` definitions and routes structured model tool invocations to sandboxed executors.
- **`SkillRegistry` (`agentskills.io` `SKILL.md` Standard):** 3-tier progressive disclosure preventing context exhaustion across 100+ skills:
  - *Tier 1 (Always-on):* YAML frontmatter `name` + `description` (`~80` tokens/skill).
  - *Tier 2 (On-demand):* Full `SKILL.md` body injected only when the model emits `<skill_read name="..."/>`.
  - *Tier 3 (Execution):* Bundled scripts/references read on demand inside sandboxed cwd.
- **`ObscuraBrowserEnv`:** Managed subprocess/IPC adapter wrapping **`h4ckf0r0day/obscura`** (`stealth` TLS/JA3 fingerprint + V8 + headless `render` PNG viewport):
  1. Navigate URL → capture rendered PNG + compact accessibility/DOM summary.
  2. Run `MirageVisionTower.detect_ui_elements(png)` to map visual widgets to `[0..1000]` coordinates.
  3. Expose deterministic Gymnasium-style step actions: `goto(url)`, `click_xy(x, y)`, `type_text(text)`, `scroll(dy)`, `extract_markdown()`, `screenshot()`.

#### 4.7.2 `AMPOrchestrator` — Universal Automatic Mixed Precision (`BUG-06`)
Every trainer (`Trainer`, `SFTTrainer`, `DPOTrainer`, `GRPOTrainer`, `GSPOTrainer`, `KTOTrainer`) delegates precision setup to one centralized `AMPOrchestrator`:

| Detected Hardware | Default Compute Dtype | Trainable Weight Master Dtype | `GradScaler` | Safe Guardrails |
| --- | :---: | :---: | :---: | --- |
| CUDA `sm_70` / `sm_75` *(Volta/Turing, e.g., **Colab T4**)* | `fp16` | **Auto-promoted `fp32`** | **Enabled** | Clears stale `.grad`, guarantees `param.grad.dtype == fp32` before `unscale_()`, forces `fp32` softmax in ViT masks |
| CUDA `sm_80` / `sm_86` / `sm_89` *(Ampere/Ada, e.g., RTX 30/40, A100, L4)* | `bf16` | `bf16` / `fp32` | Disabled | Optional `torchao` `E4M3` FP8 linear layers (`sm_89+`) |
| CUDA `sm_90` / `sm_100` / `sm_120` *(Hopper/Blackwell, e.g., H100, B200, RTX 5050)* | `bf16` / `mxfp8` | `fp32` master / `bf16` | Disabled | Optional `NVFP4` (`sm_100+`) |
| Apple Silicon `MPS` | `bf16` / `fp32` | `fp32` | Disabled | Avoids `fp64`/`complex128` ops automatically |
| CPU | `fp32` / `bf16` | `fp32` | Disabled | AVX-512 / AMX BF16 dispatch when available |

#### 4.7.3 Zero-Copy `DPO`/`GRPO`/`GSPO` & Deterministic `RLVR` Verifiers (`BUG-08`, `BUG-26`, `BUG-27`)
- **Zero-Copy Reference Policy:** `with self.model.disable_adapters(): ref_logps = ...` eliminates `copy.deepcopy(self.model)` completely (`0 MB` extra GPU VRAM). For full-parameter RL without adapters, optionally offload reference weights to pinned CPU RAM or precompute `ref_logps` once offline.
- **Token-Level `GRPO` / `GSPO` Objective:**
  - Group-relative normalized advantage with **zero-std guard**: $\hat{A}_{i} = (r_i - \mu_G) / (\sigma_G + 10^{-6})$ (skipping all-equal groups where $\sigma_G < 10^{-8}$).
  - **Asymmetric Clip-Higher (DAPO/GSPO)** preventing entropy collapse: $\epsilon_{\text{low}} = 0.20, \epsilon_{\text{high}} = 0.28$, masking loss strictly to assistant/tool response tokens (never prompt or image pads).
  - **Unbiased `k3` KL Estimator:** $D_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}}) = \exp(\log \pi_{\text{ref}} - \log \pi_\theta) - (\log \pi_{\text{ref}} - \log \pi_\theta) - 1$.
  - Built-in **`burgq.verifiers`**: `MathSympyVerifier`, `SandboxedPythonSubprocessVerifier` (timeout + memory rlimit + network disabled), `JsonToolSchemaVerifier`, `UIBoundingBoxIoUVerifier` (`ScreenSpot`/browser grounding), and `QuantumCircuitFidelityVerifier`.
- **Fixed `Trainer` Loop (`BUG-27`):** Step LR schedulers per **optimizer step** (adding `warmup` + **WSD** Warmup–Stable–Decay schedule) and persist `best.bqckpt` directly to disk instead of holding a duplicate CPU `state_dict()` clone in RAM.

#### 4.7.4 Real Dataset YAML Recipes (`burgq.recipes` `schema_version: 3`, `BUG-23`)
Replace the 8 hardcoded dummy strings with real Hugging Face streaming dataset mixtures (`datasets` weights, chat template formatting, sequence packing, `sft`/`dpo`/`grpo`/`gspo`/`kto`/`vlm_sft`/`rlvr_agent`) and wire **`burgq train --recipe <file.yaml> --override key=val`** directly in `cli.py`.

---

### 4.8 Zero-Copy Storage (`BQCKPT03`), Streaming K-Quant + `mmproj` GGUF, `FSDP2`/`DCP` & Production Serving
**Fixes:** `BUG-12`, `BUG-13`, `BUG-14`, `BUG-20`, `BUG-34`

#### 4.8.1 Hardened `BQCKPT03` Format (`rust/serialization/src/lib.rs`, `BUG-12`)
Upgrade `BQCKPT02` → **`BQCKPT03`** (keeping full read compatibility for `BQCKPT02`!):
1. **Crash-Safe Atomic Persistence:** Unique temp file `.bqckpt.<pid>.<uuid>.tmp` → write → **`file.sync_all()` (`fsync`)** → atomic rename with **Windows `ERROR_ACCESS_DENIED` (`WinError 5`) exponential retry loop** (`5` attempts, `10 → 20 → 40 → 80 → 160 ms`) → parent-directory sync on POSIX.
2. **Zero-Copy `memmap2::Mmap` Loader:** Load 30 GB+ checkpoints in `< 20 ms` with `< 50 MB` resident heap RAM overhead; validate SHA-256 lazily or streaming in `4 MiB` chunks.
3. **Integer-Overflow & Bounds Validation:** Replace every raw `+` (`52 + payload_len`, `*cur + len`, `start + nbytes`) with **`checked_add`**, enforcing `header_len <= 64 MiB` and `data_offset + nbytes <= file_len`.
4. **Optional Ed25519 Supply-Chain Signing (`ed25519-dalek`):** Embed detached `signature_ed25519` + `signer_pubkey_id` so enterprise pipelines reject tampered model weights cryptographically before loading a single tensor.

#### 4.8.2 Two-Pass Streaming GGUF v3 + Rust K-Quants + Multimodal `mmproj` (`BUG-13`)
- **Two-Pass Streaming Writer (`export_llama_gguf_v3`):**
  - *Pass 1:* Compute tensor shapes, types, and 32-byte-aligned byte offsets without holding tensor payloads in memory; write GGUF v3 header + metadata + tensor directory directly to disk.
  - *Pass 2:* Stream one tensor at a time from model / `mmap` SafeTensors → quantize in Rust (`_burgq_core.quantize_ggml_tensor`) → write directly to buffered file → `os.fsync()`. **Peak RAM stays `< 300 MB` even when exporting 70B models!**
- **Supported GGML Types (in Rust):** `F32`, `F16`, `Q8_0`, **`Q6_K`**, **`Q5_K_M`**, **`Q4_K_M`**, and **`IQ4_NL`** (matching `llama.cpp` / `Ollama` super-block layouts bit-for-bit, verified against `llama-cli`).
- **Companion Vision Exporter (`export_mmproj_gguf`):** Exports `MirageVisionTower` + `PixelUnshuffleProjector` into **`mmproj-model-f16.gguf`** so multimodal `BurgQOmniVLM` runs directly inside `llama.cpp` and `Ollama`.
- **Hardened `load_safetensors`:** Switch from `Path.read_bytes()` to `mmap.mmap` with `checked_add` offset & header-size checks.

#### 4.8.3 Real Distributed Scale (`burgq.distributed` `v3`, `BUG-20`)
- **`FSDP2` (`fully_shard`):** Full support for `MixedPrecisionPolicy(param_dtype=bf16, reduce_dtype=fp32)` and optional `CPUOffloadPolicy`.
- **`DTensor` Tensor & Context Parallelism:** Real `ColwiseParallel`/`RowwiseParallel` TP plan for `BurgQCausalLM` MLP/Attention + **Ring Attention / `ContextParallel`** across `32K–1M` tokens.
- **Working `DeepSpeed ZeRO-2/3`:** Call `deepspeed.initialize(...)` properly instead of silent `return model`.
- **Async Distributed Checkpointing (`DCP`):** Wire `torch.distributed.checkpoint.async_save` so multi-node `FSDP2` runs save sharded model + optimizer states with zero blocking pause.
- **Multi-GPU Distributed Statevector (`30–34q`):** NCCL/MPI amplitude bit-slicing across 8×H100/B200 GPUs inside `burgq-gpu`.

#### 4.8.4 Production Async Multimodal Server & Native `vLLM` / `SGLang` Plugin (`BUG-14`)
Replace `ThreadingHTTPServer` with a hardened async server (`uvicorn` + `FastAPI`/`Starlette` extra, or zero-dep `asyncio` HTTP/1.1 fallback):
- **Security Hardening:** Strict `max_request_bytes = 4 MiB` (`HTTP 413` before buffering), Bearer API-key verification (`HTTP 401`, constant-time `hmac.compare_digest`), per-key token-bucket rate limiting (`HTTP 429`), request timeout (`60 s`), structured JSON error responses (zero stack-trace leaks), and `/healthz` + `/readyz` probes.
- **Inference Capabilities:** True **SSE token streaming (`stream: true`)**, dynamic micro-batching queue serializing GPU access safely (zero race conditions), full **ChatML + `<|think|>` + `<|tool_call|>`** Jinja template rendering, and **base64/URL `image_url` multimodal input** routed through `MirageVisionTower`.
- **Native `vLLM` & `SGLang` Plugin:** Register `[project.entry-points."vllm.general_plugins"]` exposing `BurgQCausalLM` (including `GatedDeltaNet-2` hybrid cache management) to `vllm.ModelRegistry`.

#### 4.8.5 OpenTelemetry `gen_ai.*` + Quantum Observability (`BUG-34`)
Emit vendor-neutral OTel spans and Prometheus `/metrics` following **OpenTelemetry GenAI Semantic Conventions**:
- `gen_ai.operation.name`, `gen_ai.request.model`, `gen_ai.usage.input_tokens`, `gen_ai.usage.output_tokens`, `gen_ai.client.operation.duration`
- `burgq.gdn2.state_mb`, `burgq.vram.allocated_mb`, `burgq.vram.peak_mb`
- `burgq.quantum.backend`, `burgq.quantum.shots`, `burgq.quantum.qpu_job_id`, `burgq.quantum.mitigation_overhead`, `burgq.quantum.cost_usd_est`, `burgq.memory.arena_resident_mb`

---

## 5. Phased Roadmap, Migration Guide & Release Verification Gates

### 5.1 Six-Phase Dependency-Sorted Execution Roadmap

| Phase | Focus Area | Bugs Closed | Primary Deliverables | Exit Gate |
| :-: | --- | --- | --- | --- |
| **1** | **CI, Packaging & Storage Foundation** | `BUG-01..03`, `BUG-12`, `BUG-32..33`, `BUG-36` | `rust-toolchain.toml`, green 3-OS CI, `manylinux_2_28` `abi3` + `3.13t` wheels, `BQCKPT03` (`memmap2` + `fsync` + `checked_add` + Ed25519), clean tree & version sync | `VG-301` – `VG-303` |
| **2** | **Quantum Math, Compiler, Mitigation & GPU** | `BUG-04..05`, `BUG-15..19`, `BUG-21..22`, `BUG-31` | Mixed-canonical `burgq-mps` + Adjoint VJP, projective `burgq-clifford` + `qLDPC` syndromes, `burgq-gpu` (`wgpu`/CUDA) + DLPack, Rust HNSW, OpenQASM 3.1 parser + SABRE v3, `QuantumMitigator` protocol, Azure ledger/budget, circuit cutting | `VG-304` – `VG-309` |
| **3** | **LLM Core, Triton Kernels, `3:1` GDN-2 & Upcycling** | `BUG-06..07`, `BUG-09..11`, `BUG-24..25`, `BUG-28` | Unified `BurgQCausalLM v3` (`3:1` GDN-2 + `FlexAttention` + `YaRN` + KV cache + HF mapper), 5 `@triton.jit` kernels, `bnb` NF4 + `torchao` `MXFP8`/`NVFP4` + LUT NF4, device-aware activation-space `DoRA` + `disable_adapters()`, `burgq.upcycle` | `VG-310` – `VG-312`, `VG-316` |
| **4** | **Unified Multimodal VLM & Streaming K-Quant GGUF** | `BUG-13`, `BUG-29` | `burgq.vlm` (`MirageVisionTower`, `FWHT`, `fp16`-safe ViT, `[0..1000]` `DenseHead`, `PixelUnshuffleProjector`, `BurgQOmniVLM`), two-pass streaming `Q4_K_M`/`Q5_K_M`/`Q6_K`/`mmproj` GGUF | `VG-317`, `VG-321` |
| **5** | **Agentic Runtime & Zero-Copy Multimodal `RLVR`** | `BUG-08`, `BUG-23`, `BUG-26..27`, `BUG-30` | `burgq.agents` (`MCP`, `SKILL.md`, `ObscuraBrowserEnv`), `AMPOrchestrator`, zero-copy `DPO`/`GRPO`/`GSPO` + 5 deterministic `RLVR` verifiers, real HF `recipes v3` + `burgq train --recipe` | `VG-313` – `VG-315`, `VG-318` – `VG-320` |
| **6** | **Distributed Scale, Async Serving, OTel & PyPI Launch** | `BUG-14`, `BUG-20`, `BUG-34..35` | Real `FSDP2` + `DTensor` TP/CP + `DeepSpeed` + `DCP`, async auth/SSE multimodal server + `vLLM` plugin, OTel `gen_ai.*`, `python3.13t` race audit, **TestPyPI → PyPI `v3.0.0` launch** | `VG-322` – `VG-325` |

### 5.2 Backwards-Compatible Migration Guide (`v2.0.0` → `v3.0.0`)

| `v2.0.0` Pattern | `v3.0.0` Behavior | Action Needed |
| --- | --- | --- |
| `QuantumLayer(..., mitigator=ZeroNoiseExtrapolator(...))` | **Works directly** (implements `QuantumMitigator` protocol; no `AttributeError`) | None (bug fixed) |
| `ZeroNoiseExtrapolator(extrapolation="richardson")` | Accepted as alias for `method="richardson"` | Optional rename |
| Loading legacy `BQCKPT02` checkpoints | Automatically verified & loaded via `BQCKPT03` `memmap2` reader | Re-save to gain `Ed25519` + `fsync` metadata |
| `FastQuantumModel.from_pretrained(...)` | Maps HF `SafeTensors` directly into `BurgQCausalLM v3` kernels; defaults to `layer_types="auto"` | None (backward compatible) |
| `export_llama_gguf(..., quantization="q4_k_m")` | **Now supported** via two-pass streaming Rust K-Quant writer | None (bug fixed) |
| `DPOTrainer` / `GRPOTrainer` | Drops `deepcopy` automatically via `disable_adapters()` (`0 MB` ref VRAM) | Pass `reference_strategy="offload"` only if full-param RL |
| `Trainer(..., lr_scheduler="cosine")` | Steps per optimizer step (with optional `warmup_ratio=0.05`) | Pass `lr_scheduler="cosine_epoch"` only to reproduce legacy v2 curves |
| `create_openai_server(..., api_key=...)` | Defaults to loopback `127.0.0.1` + `4 MiB` body limit; enforces Bearer auth when `api_key` or non-loopback host is set | Set `api_key` for remote binding |
| `get_memory_stats()` | Adds `in_flight_bytes` and `arena_resident_bytes` alongside existing keys | Update dashboards to monitor `arena_resident_bytes` |

### 5.3 Mandatory Release Verification Gates (`VG-301` – `VG-325`)

No `v3.0.0` git tag or PyPI upload may proceed until **all 25 gates pass automatically** in CI/hardware verification:

| Gate | Subsystem | Automated Verification Check / Command | Mandatory Pass Threshold |
| :-: | --- | --- | --- |
| **`VG-301`** | **CI Matrix** | GitHub Actions `ci.yml` (`ubuntu`, `windows`, `macos` × Rust + Py) | **100% green** (`0` skipped wheel jobs, `0` clippy warnings, `0` `cargo-deny` advisories) |
| **`VG-302`** | **Colab `manylinux` Install** | `docker run --rm ubuntu:22.04` clean `pip install burgq-3.0.0-cp311-abi3-manylinux_2_28_x86_64.whl` | Installs & imports `_burgq_core` in **`< 15 s`** (`glibc 2.35` compatible, no Rust compiler needed) |
| **`VG-303`** | **`BQCKPT03` Integrity & `mmap`** | Corrupt header/overflow fuzz + concurrent 8-writer test + 4 GB load RSS check | `0` panics/overflows, `0` Windows rename races, load RSS delta **`< 64 MB`**, Ed25519 invalid sig rejected |
| **`VG-304`** | **Mixed-Canonical MPS** | 20q random circuit vs exact dense SV (lossless `chi`) + 100-layer 64q (`chi=32`) | Fidelity **`> 0.999999`** (lossless); norm drift **`< 1e-11`**; `Adjoint` VJP vs PS error **`< 1e-7`** |
| **`VG-305`** | **Clifford + `qLDPC` QEC** | `measure_z`/`reset_z` Born-rule chi-square + `[[144, 12, 12]]` syndrome bench | Born-rule `p > 0.01`; throughput **`>= 100,000` syndrome shots/s** (multi-core CPU) |
| **`VG-306`** | **`burgq-gpu` & DLPack** | `wgpu` (or CUDA) 16q SV vs Rust `fp64` + `JAX jit/vmap/grad` + Keras 3 `torch/jax/tf` | Parity **`<= 1e-5` (`fp32`) / `<= 1e-12` (`fp64`)**; `0` host CPU copies on GPU DLPack path |
| **`VG-307`** | **OpenQASM 3.1 + SABRE v3** | Round-trip QASM 3.1 + signed Pauli `parse_observable` + IBM Heavy-Hex 127q route | `0` deadlocks on Heavy-Hex; exact `Z0 - 0.5*Z1` parse; dynamic `if (c)` lowers to QIR `Adaptive_RIF` |
| **`VG-308`** | **Mitigation Protocol** | Direct `ZNE(1.0, 1.5, 2.0, 3.0)`, `Readout/M3`, `Twirl`, `PEC`, `CDR` on `QuantumLayer` & `twin` | **`0` `AttributeError`s**; 3q Kraus ZNE+Readout RMSE **`<= 0.002`** |
| **`VG-309`** | **Memory Arena & HNSW** | `24`-thread Rayon pool stress + `100K`-vector HNSW recall@10 latency | `arena_resident_bytes` matches RSS within `5%`; recall@10 **`>= 0.95`**, p95 **`< 0.5 ms`** |
| **`VG-310`** | **T4 `FP16` AMP & Adapters** | `4B` NF4 + DoRA on `sm_75` (`amp_dtype="fp16"`, `cuda:0`) for 10 steps | **`0` `GradScaler` / dtype / device errors**; peak VRAM **`< 6.5 GB`** |
| **`VG-311`** | **Triton Kernels & `Linear4Bit`** | Parity vs PyTorch eager + `chunked_cross_entropy` Nsight/sync check + `Linear4Bit` alloc | Max rel error **`<= 1e-3` (`bf16`) / `<= 1e-5` (`fp32`)**; `0` `.item()` sync stalls; LUT VRAM **`<= 2×`** |
| **`VG-312`** | **`3:1` GDN-2 + `FlexAttn`** | Chunkwise WY vs sequential GDN-2 + `T=4096` packed `cu_seqlens` leakage test + KV cache | WY parity **`< 1e-5`**; **`0.0`** cross-doc attention leakage; `0` Dynamo breaks (`fullgraph=True`) |
| **`VG-313`** | **Zero-Copy `DPO`/`GRPO`/`GSPO`** | 1B/4B LoRA `DPO` & `GRPO` peak VRAM vs single-model `SFT` | Reference pass adds **`<= 2%` VRAM** (no `deepcopy`); exact logprob match vs copied ref **`< 1e-5`** |
| **`VG-314`** | **Deterministic `RLVR` Verifiers** | Math (`SymPy`), sandboxed Python (timeout/OOM/net blocked), JSON schema, UI IoU | Sandbox blocks network/fork-bomb; `GRPO` `k3` KL >= 0; zero-std groups safely skipped |
| **`VG-315`** | **Real `recipes v3` CLI** | `burgq train --recipe recipes/sft_tiny_hf.yaml --override train.epochs=1` | Streams real HF shard (no dummy strings), logs valid loss decrease, exits `0` |
| **`VG-316`** | **Function-Preserving Upcycle** | `46M → 1B+` `HyperClone` + `LlamaPro(snr_db=inf)` + BPE vocab expansion | Step-0 max logit diff **`< 1e-5`**; existing token IDs `0..V_old-1` **100% preserved** |
| **`VG-317`** | **`BurgQOmniVLM` (`Mirage`)** | Load pretrained `Mirage` (`439` tensors), `fp16` forward/bwd, `[0..1000]` UI box detect | **`0` `fp16` `-1e9` overflows**; valid UI bboxes returned; multimodal loss decreases |
| **`VG-318`** | **`burgq.agents` End-to-End** | `MCPClient` loopback tool call + 3-tier `SKILL.md` disclosure + `Obscura` mock HTML render | Tool call round-trips JSON schema; Tier 2 loaded only on demand; `Mirage` grounds `[0..1000]` button |
| **`VG-319`** | **Azure Ledger & Circuit Cutting** | Mock Azure HTTP retries + `CostBudget` trip + `10q` cut into two `6q` subcircuits | Budget hard-stops before overspend; cut reconstruction error **`< 1e-12`** (noiseless) |
| **`VG-320`** | **No-PyTorch Core Install** | `pip install burgq` (no `torch`) → CLI `doctor`, `compile`, `qir`, `clifford`, `BQCKPT03` | `import torch` never triggered; all CLI core commands pass |
| **`VG-321`** | **Streaming `Q4_K_M` + `mmproj`** | Export `4B` `BurgQOmniVLM` to `Q4_K_M` + `mmproj-model-f16.gguf` & run `llama-cli` | Host RAM delta **`< 300 MB`**; `llama-cli` loads & generates valid coherent text + image tokens |
| **`VG-322`** | **`FSDP2` + `DeepSpeed` + `DCP`** | 2-process `gloo`/`nccl` `FSDP2` + `DCP` async save/resume + `DeepSpeed` init test | Exact loss/step resume; `DeepSpeed` actually wraps engine (no silent no-op) |
| **`VG-323`** | **Free-Threaded `3.13t` Race Test** | 16-thread concurrent `run_batch_forward_bytes` + `run_batch_vjp_bytes` on `cp313t` | `0` panics, `0` TSAN/race anomalies, **`>= 4×`** wall-clock scaling vs 1 thread |
| **`VG-324`** | **Async Server & `vLLM` Plugin** | `4 MiB` `413` DoS, bad key `401`, 16-client SSE `stream:true`, `vLLM` registry check | All security codes enforced, `0` GPU races, SSE TTFT streamed token-by-token, `vLLM` resolves `BurgQCausalLM` |
| **`VG-325`** | **OTel GenAI + PyPI Provenance** | Inspect OTel spans + Prometheus `/metrics` + TestPyPI `pip install` + `gh attestation verify` | `gen_ai.*` & `burgq.quantum.*` attributes present; **SLSA Level 3 attestation verified** |

---

## Appendix A — Planned `v3.0.0` Repository Additions

```text
BurgQ/
|-- rust-toolchain.toml                 # Pins Rust 1.85.0 (Cargo.lock v4 + thiserror 2.0 + PyO3 0.24)
|-- deny.toml                           # cargo-deny security advisory & license gate
|-- .github/workflows/
|   |-- ci.yml                          # cargo test --exclude burgq-py --release + maturin + pytest
|   `-- release.yml                     # manylinux_2_28 abi3 + cp313t + SBOM + SLSA L3 + PyPI OIDC
|-- rust/
|   |-- gpu/                            # 13th crate: wgpu compute shaders + optional CUDA/cuStateVec + DLPack
|   |-- memory/src/hnsw.rs              # Pure-Rust SIMD HNSW index (1M+ episodic vectors)
|   |-- mps/src/canonical.rs            # Mixed-canonical orthogonality-center MPS + Adjoint VJP
|   |-- clifford/src/qec.rs             # measure_z, reset_z, Rotated Surface & Bivariate Bicycle qLDPC
|   `-- serialization/src/bqckpt3.rs    # memmap2, fsync, WinError 5 retry, checked_add, Ed25519
|-- compiler/
|   |-- frontend/pauli_lexer.rs         # Signed Pauli & scientific-notation parser
|   |-- frontend/qasm3_parser.rs        # Bidirectional OpenQASM 3.0/3.1 importer + feedforward
|   `-- passes/sabre_v3.rs              # Two-pass Li-Ding-Xie SABRE with extended set & decay
`-- python/burgq/
    |-- amp.py                          # AMPOrchestrator (auto T4 fp16+fp32 master vs bf16/fp8)
    |-- cutting/                        # Wire & gate circuit cutting + quasi-prob reconstruction
    |-- upcycle/                        # HyperClone width, LlamaPro depth, lossless BPE expansion
    |-- vlm/                            # MirageVisionTower (FWHT, fp16-safe, DenseHead) + BurgQOmniVLM
    |-- agents/                         # MCPClient/Server, SKILL.md 3-tier registry, ObscuraBrowserEnv
    |-- verifiers/                      # MathSympy, SandboxedPython, JsonSchema, UIBoxIoU, QuantumFidelity
    `-- llm/
        |-- gdn2.py                     # Unified 3:1 GatedDeltaNet-2 + FlexAttention + YaRN + static KV cache
        `-- triton_kernels.py           # 5 real @triton.jit kernels (+ torch.compile fallback)
```

---

*End of BURG Q `v3.0.0` Industrial Readiness & Production Architecture Specification.*
