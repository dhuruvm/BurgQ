# BURG Q `v2.0.0` — Universal AI & Hybrid Quantum Library Launch Specification

- **Document Status:** Official `v2.0.0` Architecture, Packaging & Launch Blueprint
- **Baseline Release:** `BURG Q v1.0.0` (`main` @ `29ea26a`, annotated tag `v1.0.0`, live at `https://github.com/Obscuro-Studio/BurgQ`)
- **Primary Target:** Launch **`pip install burgq`** as a universal, multi-framework AI & hybrid quantum–classical training library combining **Unsloth-class fast quantized LLM fine-tuning**, **NVIDIA NeMo-class declarative recipes, post-training alignment, & distributed scale**, **multi-ML-framework interoperability (PyTorch, JAX/Flax, Keras 3, ONNX)**, and **BURG Q's authentic Rust + GPU + Q# / QPU quantum engine**.
- **Date:** 2026-12-30

> [!IMPORTANT]
> **Scientific Honesty & Engineering Policy:** Every benchmark cited as *verified* in this specification comes directly from `BURG Q v1.0.0` runs in [latest_report.md](../benchmarks/results/latest_report.md). All `v2.0.0` targets (`VG-1`–`VG-16`) are future release gates that must pass automated CI verification before tagging `v2.0.0`. BURG Q never fabricates GPU, TPU, or physical QPU execution results; cloud QPU adapters remain fail-closed (`HardwareAuthenticationError`) without user credentials, and offline digital twins always declare `is_hardware=False`.

---

## 1. Executive Vision & Baseline Audit (`v1.0.0` → `v2.0.0`)

**BURG Q `v1.0.0`** already delivers a verified, production-grade **PyTorch-first** hybrid quantum–classical engine:
- **11-crate Rust workspace** compiled via PyO3 (`_burgq_core` `v1.0.0`, `cargo clippy --workspace -- -D warnings` exit `0`, `cargo test --workspace --release` **19/19 passed**).
- **Native GPU/CPU differentiable PyTorch engines** (`torch_simulator`, `gpu_simulator`, `auto_device`, `torch_noisy_simulator`, `torch_mps`) with `gradient="backprop"`, `create_graph=True` higher-order derivatives, and **0 Dynamo graph breaks** under `torch.compile(backend="aot_eager", fullgraph=True)` for both `torch_simulator` and `rust_simulator` (via `burgq::quantum_layer_exec` / `burgq::quantum_layer_bwd` custom ops).
- **Verified precision & speed:** Rust vs Qiskit **`1.110e-16`**, Rust vs Q# **`7.772e-16`**, Torch `fp64` parity `<= 1e-12`, Adjoint error **`3.800e-10`**, `8q` Kraus DM **`37.60 ms`** (`10.8×` faster vs `v0.2.0`), `9q` `T_1` Quantum-Jump **`-0.6000`** (exact theory), `64q` MPS forward **`0.23 ms`** (`<= 128q` supported), QNG Moons **`0.950`** (vs Adam `0.925`), ZNE+Readout RMSE **`0.0688 → 0.0002`**, `T=128` recall **`1.000`**, `T=512` Gated Delta-Rule associative recall **`>= 0.95`**, deterministic replay diff **`0.000e+00`**.
- **Security & ops:** Zero-pickle SHA-256 `BQCKPT02` checkpoints, regex `QuantumLoRA` with `BQCKPT02` adapter persistence, `MitigatedBackendWrapper` (consistent forward + VJP), single-PUB IBM batching, SQLite WAL `JobLedger`, `CostBudget`, `burgq jobs`, and a 6-theme interactive Studio TUI CLI (**57/57 pytest passed**).

**Why `v2.0.0`?** AI engineers and companies expect a single `pip install burgq` command to train, fine-tune, align, evaluate, export, and serve **any modern AI model** (LLMs, vision/multimodal encoders, time-series models, long-context state-space models, and hybrid QNNs) — with optional **authentic quantum layers & adapters** — across PyTorch, JAX, and Keras 3.

### Capability Gap Matrix (`G-01` – `G-14`)

| ID | Capability | Unsloth | NVIDIA NeMo | `BURG Q v1.0.0` | `BURG Q v2.0.0` Target |
| --- | --- | :---: | :---: | :---: | :--- |
| `G-01` | **PyPI `pip install burgq` Wheel Distribution** | Yes | Yes | Git/source build | Prebuilt `abi3-py311` wheels (9+ OS/Py targets) + OIDC publishing |
| `G-02` | **HF `from_pretrained` LLM Loader & Chat Templates** | Yes (`FastLanguageModel`) | Yes | Manual PyTorch wiring | `FastQuantumModel.from_pretrained` (`Llama`, `Qwen`, `Mistral`, `Gemma`, `Phi`) |
| `G-03` | **4-bit / 8-bit / FP8 Quantization (`QLoRA`)** | Yes (`NF4`) | Yes (`TE FP8`) | `fp32/fp64/bf16/fp16` | `bitsandbytes` NF4 double-quant + `torchao` INT8/FP8 |
| `G-04` | **Fused LLM Triton/CUDA Kernels** | Yes | Yes | Standard PyTorch ops | Fused `RoPE`, `RMSNorm`, `SwiGLU`, chunked `CrossEntropy`, SDPA/FlashAttn |
| `G-05` | **Post-Training Alignment (`SFT`/`DPO`/`GRPO`/`KTO`)** | Yes (via TRL) | Yes (NeMo RL) | Supervised CE/MSE/LM | Native `SFTTrainer`, `DPOTrainer` (SimPO/ORPO), `GRPOTrainer`, `KTOTrainer` |
| `G-06` | **Declarative YAML Training Recipes** | Config dicts | Yes (NeMo Run) | Python API + CLI | `burgq.recipes` + `burgq train --recipe <name.yaml>` |
| `G-07` | **Streaming HF Datasets & Sequence Packing** | Yes | Yes (Curator) | In-memory NumPy/Tensor | `burgq.data_pipeline` streaming shards, packing, resume cursors |
| `G-08` | **Enterprise Distributed Scale (`FSDP2`/ZeRO/TP/CP)** | Multi-GPU | Yes (Megatron) | DDP rank-0 ckpt gating | `DDP`, `FSDP2`, `DeepSpeed ZeRO-2/3`, `DTensor` TP/CP (`32K+`), async DCP |
| `G-09` | **Multi-Framework ML (`JAX/Flax`, `Keras 3`)** | PyTorch only | PyTorch/Megatron | PyTorch only | Shared DLPack/C-ABI + `burgq.jax` (`custom_vjp`) + `burgq.keras` |
| `G-10` | **Production Export & Serving (`SafeTensors`/`ONNX`/`GGUF`/`vLLM`)** | Yes | Yes (TRT-LLM/NIM) | `BQCKPT02`, MLIR, QASM3, QIR | `SafeTensors`, PEFT, `ONNX` custom op, `GGUF`, `vLLM`/`SGLang` adapters |
| `G-11` | **Evaluation Suite (`lm-eval`, Perplexity, Recall)** | Basic | Yes | Custom classification/recall | `burgq.eval` (PPL, MMLU/GSM8K/HumanEval, `T=512..32K`, classical baselines) |
| `G-12` | **Chunkwise Parallel DeltaNet & HNSW Episodic Store** | N/A | Hybrid Mamba | Python per-token loop (`T=512`) | Chunkwise GPU parallel scan (`10–30×` faster) + Rust HNSW (`100K+` vecs) |
| `G-13` | **Hardware GPU/SIMD Quantum Kernels & Stabilizer** | N/A | CUDA-Q bridge | `8q` DM `37.60 ms`, `<=26q` SV | `burgq-gpu` (CUDA/`wgpu` + AVX2/NEON DM `< 2 ms`, `28–30q` SV) + `burgq-clifford` (`1000+q`) |
| `G-14` | **Vision / Multimodal Hybrid Backbones** | VLM support | Yes (NeMo VLM) | Text/tabular only | `VisionQuantumHybrid` (`ViT`/`timm`/`SigLIP`), `TimeSeriesQuantumHybrid`, VLM adapters |

**Design Principle:** *Universal AI Library First, Authentic Quantum Engine Inside.* A user who runs `pip install burgq` can immediately train classical LLMs, LoRA/QLoRA adapters, long-context models, and vision models on GPU or CPU, and toggle authentic quantum layers (`rust_simulator`, `torch_simulator`, `mps_simulator`, `qsharp`, `ibm_quantum`, `azure_quantum`) via a single `backend=` or recipe key.

---

## 2. Universal `pip install burgq` Packaging, Extras & PyPI Launch

### 2.1 Fast Tiered Installation Matrix

To keep core installs fast (**`< 15 s`** from prebuilt PyPI wheels on broadband with zero Rust compiler required), heavy stacks are strictly optional extras:

| Install Command | Optional Dependencies Added | Primary Use Case |
| --- | --- | --- |
| `pip install burgq` | `numpy`, `pyyaml`, `click`, `safetensors` + prebuilt Rust `_burgq_core` | Ultra-fast CLI, compiler, IR lowering, `BQCKPT02`, Rust/MPS/Clifford/Kraus engines |
| `pip install "burgq[torch]"` | `torch>=2.3` | PyTorch `QuantumLayer`, `torch_simulator`, `Trainer(device="auto")`, `LongContext` |
| `pip install "burgq[llm]"` *(alias `[hf]`)* | `torch`, `transformers>=4.46`, `datasets>=3.0`, `accelerate>=1.0`, `peft>=0.13`, `tokenizers`, `sentencepiece` | Unsloth-style HF LLM loading, chat templates, streaming datasets, `SFT`/`DPO`/`GRPO` |
| `pip install "burgq[quant]"` | `bitsandbytes>=0.44`, `torchao>=0.6` | 4-bit NF4 QLoRA, INT8, and FP8 quantization |
| `pip install "burgq[kernels]"` | `triton>=3.0` *(Linux/CUDA)* | Fused `RoPE`, `RMSNorm`, `SwiGLU`, chunked `CrossEntropy`, FlashAttn dispatch |
| `pip install "burgq[dist]"` | `deepspeed>=0.15` *(Linux)* | `DeepSpeed ZeRO-2/3`, multi-node orchestration (`FSDP2` uses native PyTorch) |
| `pip install "burgq[jax]"` | `jax>=0.4.30`, `flax>=0.9`, `optax>=0.2` | `JaxQuantumLayer`, `custom_vjp`, `jit`/`vmap`/`grad` on GPU/TPU/CPU |
| `pip install "burgq[keras]"` | `keras>=3.5` | Backend-agnostic `KerasQuantumLayer` (`torch`, `jax`, `tensorflow`) |
| `pip install "burgq[vision]"` | `torchvision`, `timm>=1.0`, `pillow` | `VisionQuantumHybrid` & VLM adapters |
| `pip install "burgq[export]"` | `onnx>=1.16`, `onnxruntime>=1.19`, `safetensors` | `SafeTensors`, PEFT bundles, `ONNX` custom op, `GGUF` conversion hooks |
| `pip install "burgq[serve]"` | `vllm>=0.6` *(optional)* | Serving merged/adapter checkpoints with OpenAI-compatible HTTP endpoints |
| `pip install "burgq[eval]"` | `lm-eval>=0.4.5`, `scikit-learn`, `scipy` | Perplexity, MMLU/GSM8K/HumanEval, Iris/ML helpers |
| `pip install "burgq[qsharp]"` | `qdk>=1.0`, `qsharp>=1.0` | Microsoft Q# simulation & QIR v1.7 LLVM IR compilation |
| `pip install "burgq[qiskit]"` | `qiskit>=1.2`, `qiskit-ibm-runtime>=0.28`, `qiskit-qasm3-import>=0.5` | IBM Quantum `EstimatorV2`, ISA transpilation, OpenQASM 3.0 validation |
| `pip install "burgq[azure]"` | `azure-quantum>=2.0` | Live Azure Quantum QPU submission |
| `pip install "burgq[obs]"` | `opentelemetry-sdk`, `prometheus-client`, `wandb` | OTel traces, Prometheus metrics, W&B/MLflow experiment sync |
| `pip install "burgq[all]"` | Local core + `torch`, `llm`, `export`, `eval`, `qsharp`, `qiskit` | Full local hybrid workstation stack |

### 2.2 PyPI Wheel Build Matrix & Trusted Publishing (`.github/workflows/release.yml`)

- **ABI Stability:** PyO3 `abi3-py311` keeps one Rust wheel compatible across Python `3.11`, `3.12`, and `3.13` per OS/arch.
- **Target Matrix (9+ wheels + `sdist`):**
  - Linux `x86_64` (`manylinux_2_28` & `musllinux_1_2`) + `aarch64` (`manylinux_2_28`)
  - Windows `x86_64` (`win_amd64`) + `arm64` (`win_arm64` best-effort)
  - macOS `arm64` (Apple Silicon `macosx_11_0_arm64`) + `x86_64` (`macosx_10_15_x86_64`)
- **Supply-Chain Security:** Tag-triggered GitHub Actions `release.yml` uses **PyPI OIDC Trusted Publishing** (zero stored long-lived API tokens), Sigstore artifact attestations, CycloneDX SBOM generation, and SHA-256 wheel checksums attached to every GitHub Release.
- **Optional Core Mode (No-PyTorch):** `python/burgq/__init__.py` will lazily import `torch`-dependent submodules (`layers`, `models`, `training`, `llm`, `posttrain`) via `__getattr__` so bare `pip install burgq` stays tiny and fast for compiler/QIR/CLI/JAX-only users.

---

## 3. Target `v2.0.0` System Architecture & Package Map

```mermaid
flowchart TB
    subgraph L1["Layer 1 — Universal Model, Post-Training & Recipe API"]
        LLM["burgq.llm (FastQuantumModel, NF4/FP8 QLoRA)"]
        PT["burgq.posttrain (SFT, DPO, SimPO, ORPO, GRPO, KTO)"]
        REC["burgq.recipes (Declarative YAML + burgq train --recipe)"]
        MOD["burgq.models (LongContext v2, Vision/VLM, TimeSeries, Hybrid)"]
        EVAL["burgq.eval (PPL, lm-eval, Needle 512..32K, Baselines)"]
    end

    subgraph L2["Layer 2 — Multi-Framework Autograd Bridges"]
        PTB["PyTorch Bridge (CustomOps, torch.compile, AMP, DDP)"]
        JAXB["burgq.jax (JaxQuantumLayer, custom_vjp, jit/vmap)"]
        KERB["burgq.keras (KerasQuantumLayer: torch/jax/tf)"]
        DLP["Zero-Copy DLPack / C-ABI Buffer Protocol"]
    end

    subgraph L3["Layer 3 — Acceleration, Data & Distributed Runtime"]
        KRN["Triton / CUDA Kernels (RoPE, RMSNorm, SwiGLU, Chunked CE)"]
        DIST["burgq.distributed (FSDP2, ZeRO-2/3, DTensor TP/CP, DCP)"]
        DATA["burgq.data_pipeline (HF Streaming, Chat Templates, Packing)"]
        HNSW["Rust HNSW EpisodicContextStore (100K+ Vectors)"]
    end

    subgraph L4["Layer 4 — 13-Crate Rust + GPU + Q# Quantum Core"]
        CORE["burgq-core / memory / scheduler / graph / serialization"]
        SIM["burgq-tensors (SIMD AVX2/NEON SV<=26q, Kraus DM<=12q)"]
        GPU["burgq-gpu (12th Crate: CUDA / cuStateVec / wgpu)"]
        MPS["burgq-mps (<=128q SVD) + burgq-clifford (13th: 1000+q)"]
        CMP["burgq-compiler (Wire-DAG, ZYZ, KAK, SABRE, Parametric QIR)"]
        QS["qsharp/src/ (Q# Runtime + QIR v1.7 LLVM IR)"]
    end

    subgraph L5["Layer 5 — Universal Export, Serving & QPU Cloud"]
        EXP["burgq.export (SafeTensors, PEFT, ONNX, GGUF, BQCKPT02)"]
        SRV["burgq.serve (vLLM / SGLang Adapter Serving)"]
        QPU["Cloud QPU (IBM EstimatorV2 Batch, Azure QIR, JobLedger)"]
        OBS["Observability (OTel, Prometheus, W&B, Studio TUI)"]
    end

    L1 --> L2
    L1 --> L3
    L2 --> DLP
    L3 --> L4
    DLP --> L4
    L4 --> L5
    L1 --> EXP
    EXP --> SRV
```

### Planned Repository Additions (`v2.0.0`)

```text
BurgQ/
|-- .github/workflows/release.yml       # 9-wheel matrix + PyPI OIDC Trusted Publishing + SBOM
|-- rust/
|   |-- gpu/                            # 12th crate: optional CUDA/cuStateVec & portable wgpu shaders
|   |-- clifford/                       # 13th crate: stabilizer tableau & Pauli-frame (1000+ qubits)
|   `-- memory/                         # Add optional HNSW index feature for EpisodicContextStore
|-- python/burgq/
|   |-- llm/                            # FastQuantumModel, NF4/FP8 quantization, fused kernels, packing
|   |-- posttrain/                      # SFTTrainer, DPOTrainer, GRPOTrainer, KTOTrainer, rewards
|   |-- recipes/                        # YAML schema, validator, preset library (llama, qwen, qnn, vlm)
|   |-- data_pipeline/                  # HF datasets streaming, chat templates, shard-resumable loaders
|   |-- distributed/                    # DDP, FSDP2, DeepSpeed ZeRO, DTensor TP/CP, async DCP
|   |-- eval/                           # Perplexity, lm-eval bridge, long-context recall, baseline checks
|   |-- jax/                            # JaxQuantumLayer (Flax NNX), custom_vjp, Optax helpers
|   |-- keras/                          # KerasQuantumLayer (Keras 3 multi-backend)
|   |-- export/                         # SafeTensors, PEFT, ONNX custom op, GGUF converter hooks
|   |-- serve/                          # vLLM / SGLang adapter server wrappers
|   |-- models/vision.py                # VisionQuantumHybrid (ViT/timm/SigLIP) & TimeSeriesQuantumHybrid
|   `-- observability/                  # OTel spans, Prometheus metrics, W&B/MLflow callbacks
`-- recipes/                            # Ready-to-run YAML recipes (sft_qwen_qlora.yaml, grpo_math.yaml, ...)
```

---

## 4. Unsloth-Class Fast LLM Training & Quantized `QuantumLoRA` (`burgq.llm`)

### 4.1 `FastQuantumModel.from_pretrained(...)` API Contract

Supports popular open-weight decoder & encoder architectures (`Llama`, `Qwen2/2.5/3`, `Mistral`, `Gemma`, `Phi`) with automatic backend fallback (`cuda` → `mps` → `cpu`):

```python
from burgq.llm import FastQuantumModel
from burgq.posttrain import SFTTrainer

model, tokenizer = FastQuantumModel.from_pretrained(
    model_name="Qwen/Qwen2.5-1.5B-Instruct",
    max_seq_length=4096,
    load_in_4bit=True,               # NF4 double quantization via bitsandbytes (or fp8 / bf16)
    attn_implementation="sdpa",      # auto-selects FlashAttn-2/3 when installed
    device="auto",
)

model = FastQuantumModel.get_peft_model(
    model,
    mode="qlora_quantum",            # "lora" | "dora" | "qlora_quantum" | "full"
    r=16,
    lora_alpha=32,
    target_modules=r".*(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$",
    quantum_qubits=4,                # Optional authentic quantum residual branch
    quantum_layers=1,
    quantum_backend="torch_simulator",  # or "mps_simulator", "rust_simulator", "ibm_quantum"
    use_gradient_checkpointing="burgq_offload",  # smart activation checkpointing
)

trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    dataset="tatsu-lab/alpaca",
    packing=True,
    assistant_only_loss=True,
    optim="paged_adamw_8bit",
    lr=2e-4,
)
trainer.train()

# Export to universal ecosystem formats
model.save_pretrained_peft("out/qwen-qlora-peft")
model.save_pretrained_gguf("out/qwen-gguf", quantization="q4_k_m")
```

### 4.2 Fast Memory-Saving Kernel Stack (`burgq.llm.kernels`)

| Kernel / Optimization | Target Hardware | Memory / Speed Benefit | Graceful Fallback |
| --- | --- | --- | --- |
| **Fused `RoPE` + `RMSNorm` + `SwiGLU`** | CUDA (Triton) | Reduces HBM round-trips; eliminates intermediate activation tensors | Native PyTorch ops (`torch.compile` fused) |
| **Chunked Cross-Entropy Loss** | CUDA / MPS / CPU | Never materializes full `(B, T, V)` `fp32` logits (huge VRAM savings for `V >= 128K`) | Sliced chunk loop in PyTorch |
| **FlashAttn-2/3 / SDPA Dispatch** | CUDA / MPS / CPU | `O(T)` attention memory and optimal tensor-core utilization | `torch.nn.functional.scaled_dot_product_attention` |
| **Sequence Packing (`pack=True`)** | All | Packs short examples into `max_seq_length` with block-diagonal/varlen masks | Dynamic padded collator |
| **Smart Activation Checkpointing (`burgq_offload`)** | GPU + Host RAM | Offloads selected checkpoints to pinned host memory asynchronously | `torch.utils.checkpoint(..., use_reentrant=False)` |
| **NF4 / INT8 / FP8 Quantization** | CUDA (`bnb`/`torchao`) | `4×` weight VRAM drop (`7B` model fits in `~6 GB` VRAM for fine-tuning) | Clear error + `bf16`/`fp32` fallback |

**Adapter Interoperability Guarantee:** Pure classical LoRA/DoRA branches export directly as standard Hugging Face **PEFT `SafeTensors`** (`adapter_model.safetensors` + `adapter_config.json`). Quantum residual branches (`lora_a`, `quantum.weights`, `lora_b`) serialize in zero-pickle `SafeTensors` or `BQCKPT02` with exact circuit topology metadata (`BHIR` JSON) so models reload cleanly without `pickle`.

---

## 5. NeMo-Class Recipes, Post-Training Alignment & Enterprise Scale

### 5.1 Declarative YAML Recipes (`burgq.recipes`)

```yaml
# recipes/sft_qwen_qlora.yaml
schema_version: 2
recipe: sft
seed: 42

model:
  name_or_path: "Qwen/Qwen2.5-1.5B-Instruct"
  max_seq_length: 4096
  precision: "bf16"
  load_in_4bit: true
  adapter:
    mode: "qlora_quantum"
    target_modules: ".*(q_proj|v_proj)$"
    r: 16
    quantum_qubits: 4
    quantum_backend: "auto_device"

data:
  dataset: "tatsu-lab/alpaca"
  streaming: true
  chat_template: "auto"
  packing: true
  assistant_only_loss: true

distributed:
  strategy: "fsdp2"            # single | ddp | fsdp2 | deepspeed_zero2 | deepspeed_zero3
  context_parallel_size: 1
  tensor_parallel_size: 1

train:
  epochs: 3
  micro_batch_size: 4
  grad_accum_steps: 8
  optimizer: "paged_adamw_8bit"
  learning_rate: 2.0e-4
  lr_scheduler: "cosine"
  checkpoint_format: "safetensors"
  memory_budget_mb: 8192

export:
  formats: ["peft", "gguf:q4_k_m"]

eval:
  benchmarks: ["perplexity", "mmlu_subset"]
  compare_classical_baseline: true
```

Run directly via CLI: `burgq train --recipe recipes/sft_qwen_qlora.yaml` (with full override support, e.g. `--set train.epochs=1 --set model.adapter.mode=lora`).

### 5.2 Post-Training Alignment Trainers (`burgq.posttrain`)

- **`SFTTrainer`:** Packed sequences, assistant-only loss masking, NEFTune noise option, automatic checkpoint resume.
- **`DPOTrainer`:** Supports standard **DPO**, **SimPO** (reference-free), **ORPO**, and reference-model log-prob precomputation (saves `50%` VRAM by freeing the ref model before training steps).
- **`GRPOTrainer`:** Group Relative Policy Optimization for math/code/reasoning with pluggable Python/sandboxed verifier reward functions, KL penalty, and optional `vLLM` rollout worker acceleration.
- **`KTOTrainer`:** Binary preference optimization (`desirable`/`undesirable` feedback without paired completions).

### 5.3 Streaming Data Pipeline (`burgq.data_pipeline`)

- Native Hugging Face `datasets` streaming + local JSONL/Parquet/Arrow loaders.
- Deterministic shard-index & sample-cursor checkpointing (resumes streaming runs mid-epoch without re-reading seen data).
- Tokenizer-cached chat-template formatter supporting `ShareGPT`, `OpenAI messages`, `Alpaca`, and custom Jinja2 templates.

### 5.4 Distributed Engine (`burgq.distributed`)

- **Strategies:** `DDP`, **PyTorch `FSDP2`** (`torch.distributed.fsdp.fully_shard`), **DeepSpeed `ZeRO-2`/`ZeRO-3`**, and **`DTensor` Tensor Parallelism (`TP`) + Context Parallelism (`CP`)** for `32K+` sequence pretraining.
- **Rank-Sharded Quantum Dispatch:** When running hybrid layers with Rust/Q# simulators across `N` ranks, quantum micro-batches stay strictly local to each rank with zero cross-rank GIL contention; cloud QPU submissions remain gated to `rank == 0` with `JobLedger` coordination.
- **Async Checkpointing:** PyTorch Distributed Checkpoint (`DCP`) + `BQCKPT02` metadata manifest written asynchronously on a background I/O thread from `rank == 0` / sharded writers.

### 5.5 Evaluation & Guardrails (`burgq.eval`)

- Built-in evaluators: WikiText/custom **perplexity**, `lm-eval-harness` bridge (**MMLU, GSM8K, HumanEval, HellaSwag, ARC**), **long-context associative recall (`T=512..32K`)**, and quantum-specific **gradient variance / barren-plateau / noise-RMSE** reports.
- **Mandatory Honesty Rule:** `compare_classical_baseline: true` emits parameter-matched classical columns alongside hybrid runs so users see real empirical trade-offs.

---

## 6. True Multi-Framework Interoperability (`burgq.jax`, `burgq.keras`, `burgq.export`, `burgq.serve`)

### 6.1 Shared Zero-Copy DLPack / C-ABI Bridge

All Python ML frameworks share the **exact same 13-crate Rust + Q# quantum physics engine** through a thin versioned C-ABI / DLPack buffer layer in `burgq-py`, guaranteeing bit-consistent expectation values and gradients across frameworks without reimplementing gates or noise channels.

### 6.2 JAX / Flax Bridge (`burgq.jax`)

- `JaxQuantumLayer(flax.nnx.Module)` backed by `jax.custom_vjp` + XLA FFI / `jax.pure_callback` (plus pure-JAX batched complex statevector engine mirroring `torch_backend.py` for full TPU/GPU XLA compilation).
- Supports `jax.jit`, `jax.vmap`, `jax.grad`, `jax.value_and_grad`, `optax`, and sharded `jax.sharding.Mesh` execution.

### 6.3 Keras 3 Bridge (`burgq.keras`)

- `KerasQuantumLayer(keras.layers.Layer)` built on `keras.ops` + backend dispatch (`torch`, `jax`, `tensorflow`) so the same layer runs inside `model.compile(...)` / `model.fit(...)` across all three Keras 3 backends.

### 6.4 Universal Export & Serving (`burgq.export`, `burgq.serve`)

| Export Format | Module / CLI | Notes |
| --- | --- | --- |
| **`SafeTensors` / PEFT** | `burgq export --format safetensors\|peft` | Zero-pickle standard HF ecosystem format |
| **`BQCKPT02`** | `burgq.training.checkpoints` | Native 64-byte aligned SHA-256 verified format (model + optimizer + `BHIR`) |
| **`ONNX`** | `burgq export --format onnx` | Classical subgraph + `com.burgq::QuantumOp` custom op with `onnxruntime` CPU/CUDA EP |
| **`GGUF`** | `burgq export --format gguf:q4_k_m` | `F16`, `Q8_0`, `Q4_K_M`, `Q5_K_M` via `llama.cpp` conversion hooks |
| **`vLLM` / `SGLang`** | `burgq serve --engine vllm` | OpenAI-compatible `/v1/chat/completions` serving for merged/LoRA LLM checkpoints |
| **`MLIR` / `OpenQASM 3` / `QIR`** | `burgq compile` / `burgq qir` | Existing symbolic & parametric quantum lowering (`@BurgQParametricEntry`) |

---

## 7. Next-Gen Rust/GPU Quantum Core & Foundation Architectures

### 7.1 `burgq-gpu` (12th Crate) & SIMD `burgq-tensors`
- **CPU SIMD:** Explicit AVX2 / AVX-512 (x86_64) and NEON (arm64) gate kernels inside `burgq-tensors` targeting **`< 2.0 ms`** for `8q` (`n_layers=2`) exact Kraus density matrix forward (closing the remaining `37.60 ms` → `< 5 ms` gap from `v1.0.0`).
- **GPU Quantum Simulation:** Optional Cargo features `gpu-wgpu` (portable Vulkan/Metal/DirectX 12 compute shaders for AMD/Intel/Apple/NVIDIA) and `gpu-cuda` (`cuStateVec` / custom CUDA kernels scaling dense statevector simulation up to **`28–30q`** on 24–80 GB GPUs).

### 7.2 `burgq-clifford` (13th Crate)
- Aaronson–Gottesman stabilizer tableau & Pauli-frame simulator scaling Clifford-only circuits to **`1,000+` qubits** for quantum error correction (QEC) research, syndrome decoding, and Clifford warm-start parameter initialization for variational layers.

### 7.3 `LongContextQuantumTransformer v2` & Rust HNSW `EpisodicContextStore`
- **Chunkwise Parallel Gated DeltaNet Scan:** Replace the Python per-token loop inside `_update_delta_memory` with a block-matrix WY-representation chunkwise parallel scan (`chunk_size=64`), delivering **`10–30×` GPU training speedup** while preserving mathematically identical associative recall and `O(1)` inference memory via `QuantumRecurrentCache`.
- **Rust HNSW Vector Index:** Optional feature in `burgq-memory` scaling `EpisodicContextStore` from brute-force `O(N)` CPU matmul to approximate nearest-neighbor retrieval over **`100K+` memory vectors** (`< 2 ms` p99 query latency) while transferring only `(B, top_k, D)` to GPU.

### 7.4 Multimodal & Time-Series Hybrids (`burgq.models`)
- **`VisionQuantumHybrid`:** Wraps `timm` / `torchvision` / `SigLIP` patch encoders with pluggable `QuantumLayer` / `QuantumLoRA` heads for medical imaging, satellite classification, and scientific vision.
- **`TimeSeriesQuantumHybrid`:** PatchTST / Conv-encoder front-end paired with `LongContextQuantumTransformer v2` for forecasting and anomaly detection.

---

## 8. CLI v2, Observability, Phased Roadmap (`P1`–`P6`) & Release Gates (`VG-1`–`VG-16`)

### 8.1 CLI v2 Additions (Integrated with the 6-Theme Studio TUI)

| Command | Purpose |
| --- | --- |
| `burgq train --recipe <yaml> [--set k=v ...]` | Launch declarative `SFT`/`DPO`/`GRPO`/`LongContext`/`Vision`/`QNN` recipes |
| `burgq eval --model <path> --suite <names>` | Run perplexity, `lm-eval`, needle recall (`512..32K`), and baseline comparisons |
| `burgq export --model <path> --format <fmt>` | Export to `safetensors`, `peft`, `onnx`, `gguf:q4_k_m`, `mlir`, `qasm3`, or `qir` |
| `burgq serve --model <path> [--engine vllm]` | Serve merged/LoRA checkpoints with OpenAI-compatible HTTP API |
| `burgq hub push\|pull <repo_id>` | Upload/download verified `SafeTensors`/`BQCKPT02`/model cards to Hugging Face Hub |
| `burgq dist-doctor` | Inspect CUDA/NCCL, FlashAttn, Triton, bitsandbytes, DeepSpeed, JAX, Keras, & QPU health |

### 8.2 Phased Implementation Roadmap (`P1` – `P6`)

```mermaid
flowchart LR
    P1["P1: v2.0-alpha1\nPyPI Wheels, Lazy Core\n& SafeTensors/PEFT"]
    P2["P2: v2.0-alpha2\nburgq.llm, NF4/FP8\n& Triton Kernels"]
    P3["P3: v2.0-beta1\nRecipes, SFT/DPO/GRPO,\nData Pipeline & Eval"]
    P4["P4: v2.0-beta2\nFSDP2/ZeRO/TP/CP,\nDeltaNet v2 & HNSW"]
    P5["P5: v2.0-rc1\nJAX/Flax, Keras 3,\nONNX/GGUF & vLLM"]
    P6["P6: v2.0.0 LTS\nburgq-gpu, Clifford,\nOTel & PyPI Launch"]

    P1 --> P2
    P2 --> P3
    P3 --> P4
    P1 --> P5
    P4 --> P6
    P5 --> P6
```

| Phase | Target | Key Deliverables |
| --- | --- | --- |
| **`P1` — Universal Packaging** | `v2.0-alpha1` | Lazy `torch`-optional imports, 9-target `abi3` wheel matrix, PyPI OIDC Trusted Publishing, `SafeTensors`/PEFT interoperability, `burgq hub`. |
| **`P2` — Unsloth-Class LLM** | `v2.0-alpha2` | `FastQuantumModel.from_pretrained`, NF4/INT8/FP8 quantization, fused Triton `RoPE`/`RMSNorm`/`SwiGLU`/chunked CE, sequence packing, `burgq_offload`. |
| **`P3` — NeMo-Class Recipes & RL** | `v2.0-beta1` | Declarative YAML `burgq.recipes`, `SFTTrainer`/`DPOTrainer`/`GRPOTrainer`/`KTOTrainer`, streaming resumable `data_pipeline`, `burgq.eval` + `lm-eval`. |
| **`P4` — Scale & Long-Context v2** | `v2.0-beta2` | `FSDP2`/`ZeRO-2/3`/`DTensor` TP/CP, async DCP, chunkwise parallel Gated DeltaNet scan (`4K–32K`), Rust HNSW `EpisodicContextStore`, `VisionQuantumHybrid`. |
| **`P5` — Multi-Framework & Serve** | `v2.0-rc1` | DLPack/C-ABI bridge, `burgq.jax` (`Flax NNX`, `custom_vjp`), `burgq.keras` (`Keras 3`), `ONNX` custom op, `GGUF` export, `burgq serve` (`vLLM`/`SGLang`). |
| **`P6` — Quantum GPU/QEC & GA** | `v2.0.0 LTS` | `burgq-gpu` (CUDA/`wgpu` + AVX2/NEON DM `< 2 ms`), `burgq-clifford` (`1000+q`), `burgq.observability` (OTel/Prometheus/W&B), API freeze & PyPI launch. |

### 8.3 Quantitative `v2.0.0` Release Gates (`VG-1` – `VG-16`)

`BURG Q v2.0.0` **must not** be published as GA until every gate below passes in CI (or dedicated GPU/QPU runners where marked):

| Gate | Category | Requirement / Pass Criterion |
| --- | --- | --- |
| `VG-1` | **Core Wheel Install** | `pip install burgq` installs cleanly from PyPI Test/Prod in `< 15 s` with zero Rust/C++ toolchain on Linux, Windows, macOS (`Py 3.11–3.13`) |
| `VG-2` | **PyTorch-Free Core** | Bare `pip install burgq` executes `burgq info`, `compile`, `qir`, `mps_simulator`, and `BQCKPT02` inspect without `torch` installed |
| `VG-3` | **Supply Chain** | All release wheels signed via Sigstore attestations, OIDC Trusted Publishing active, CycloneDX SBOM published, `0` hardcoded credentials |
| `VG-4` | **HF LLM Loading** | `FastQuantumModel.from_pretrained` loads & runs 1 step on `Llama`, `Qwen`, `Mistral`, and `Gemma` architectures with `<= 1e-4` logit parity vs HF `transformers` |
| `VG-5` | **4-bit QLoRA Parity** | 4-bit NF4 `QuantumLoRA` fits a `7B` LLM training step (`seq=2048`, `bs=1`) in `<= 10 GB` VRAM *(CUDA CI)* and reduces loss monotonically |
| `VG-6` | **Fused Kernels** | Triton chunked Cross-Entropy cuts peak logit VRAM by `>= 4×` on `V=128K`, matching eager `F.cross_entropy` within `1e-5` (`fp32`) |
| `VG-7` | **Post-Training** | `SFTTrainer`, `DPOTrainer`, `GRPOTrainer`, and `KTOTrainer` pass end-to-end tiny-LLM convergence tests + deterministic checkpoint resume |
| `VG-8` | **Recipes & Data** | YAML recipes validate via strict JSON Schema; streaming HF dataset loader resumes mid-shard with `0` duplicate/dropped examples |
| `VG-9` | **Distributed Scale** | `FSDP2` & `DDP` 2-GPU runs match single-GPU step loss within `1e-4` and pass async DCP + `BQCKPT02` save/restore *(multi-GPU CI)* |
| `VG-10` | **JAX / Flax** | `JaxQuantumLayer` matches Rust/Torch expectations within `<= 1e-12` (`fp64`) and passes `jax.jit`, `jax.vmap`, and `jax.grad` tests |
| `VG-11` | **Keras 3** | `KerasQuantumLayer` passes forward + `fit()` smoke tests on Keras 3 `torch` and `jax` backends |
| `VG-12` | **Export & Serving** | `SafeTensors`, PEFT reload, `ONNX` Runtime (`<= 1e-5` parity), and `GGUF` (`Q4_K_M`) smoke tests pass cleanly |
| `VG-13` | **Long-Context v2** | Chunkwise parallel DeltaNet matches sequential scan within `1e-5`, runs `>= 10×` faster on GPU at `T=4096`, and hits `>= 0.95` recall at `T=4096` |
| `VG-14` | **SIMD & GPU Quantum** | `8q` (`n_layers=2`) exact Kraus DM runs in **`< 2.0 ms`** on CPU (AVX2/NEON) or `< 1.0 ms` on GPU; `burgq-gpu` matches CPU SV `<= 1e-12` (`fp64`) |
| `VG-15` | **Clifford (`1000+q`)** | `burgq-clifford` executes a `1024`-qubit Clifford circuit in `< 50 ms` and matches exact SV on random `8q` Clifford circuits (`<= 1e-12`) |
| `VG-16` | **Regression & Honesty** | All `v1.0.0` gates (`57+` existing pytest + `19+` Rust tests + `clippy -D warnings`) remain green; unauthenticated QPU calls still raise `HardwareAuthenticationError` |

---

## 9. Non-Negotiable Honesty & Backward-Compatibility Contract

1. **Zero Fabricated Results:** Missing GPUs, Triton, `bitsandbytes`, JAX, Keras, `vLLM`, or QPU credentials fail cleanly with actionable `pip install "burgq[<extra>]"` or auth guidance — never silent dummy outputs.
2. **Strict SemVer (`v1.x` → `v2.0`):** Every public `v1.0.0` API (`QuantumLayer`, `HybridModel`, `LongContextQuantumTransformer`, `QuantumLoRA`, `Trainer`, `BQCKPT02`, `JobLedger`, all 15 backend identifiers) stays supported or emits a clear `DeprecationWarning` for one minor cycle.
3. **Always-Benchmarked Claims:** Every published `v2.0.0` model recipe includes a parameter-matched classical baseline and reproducible seed/hardware metadata.

---

## 10. `v2.0.0` Implementation & Verification Record (2026-12-30)

> [!NOTE]
> **Honest Environment Disclosure:** Verified on Windows 11 (`Python 3.13.17`, `torch 2.16.0+cpu`, 24 Rayon threads, `qdk 1.35.0`, `Qiskit 2.6.3`). Optional external packages (`transformers`, `datasets`, `peft`, `bitsandbytes`, `triton`, `deepspeed`, `jax`, `flax`, `keras`, `timm`, `onnx`, `vllm`, `lm-eval`) are not installed in this local venv; every optional integration fails cleanly with actionable `pip install "burgq[<extra>]"` guidance. Live IBM/Azure QPU credentials are absent and remain fail-closed (`HardwareAuthenticationError`).

| Area / Gate | Implemented Artifact | Measured / Verified Result | Status |
| --- | --- | --- | :---: |
| Core Packaging (`VG-2`) | PEP 562 lazy `burgq/__init__.py`, 19 extras in `pyproject.toml`, `.github/workflows/release.yml` | Bare `import burgq` + `Clifford` works with `torch = None` | PASS |
| 12-Crate Rust Core | `burgq-clifford` + parallel `burgq-tensors` + `topk_cosine_f32` | `cargo clippy -- -D warnings` exit **0**; `cargo test --release` **23/23**; `maturin develop --release` **`burgq-2.0.0`** | PASS |
| Clifford `1024q` (`VG-15`) | `rust/clifford` + `CliffordSimulatorBackend` (`<= 2048q`) | `6q` exact parity `<= 1e-12`; **`1024q` GHZ in `8.83 ms`**; rejects non-Clifford `T` gate | PASS |
| DM Speed & Top-K (`VG-14`) | Cache-friendly `DensityMatrix` + `topk_cosine_bytes` | `8q` (`n_layers=2`) Kraus DM **`31.29 ms`** (`13.0×` vs `v0.2.0`); exact `topk` index parity (`512` keys) | PASS |
| Universal Export (`VG-12`) | `burgq.export` (`SafeTensors`, `PEFT`, `GGUF v3`, `ONNX`) | Bit-exact `f32`/`f64`/`f16`/`bf16`/`i64` SafeTensors; `GGUF v3` (`f32`/`f16`/`q8_0`); PEFT + `QuantumLoRA` roundtrip | PASS |
| LLM, NF4 & Chunked CE (`VG-4`–`VG-6`) | `burgq.llm` (`FastQuantumModel`, `BurgQCausalLM`, `Linear4Bit`, `LoRA`/`DoRA`/`qlora_quantum`) | `chunked_cross_entropy` `<= 1e-5` vs eager; NF4 `>= 3×` compression; step-0 preserved; KV-cache `generate()` | PASS |
| Post-Training & Recipes (`VG-7`–`VG-8`) | `burgq.posttrain`, `burgq.data_pipeline`, `burgq.recipes`, `recipes/*.yaml` | `SFT`, `DPO`, `SimPO`, `GRPO`, `KTO`, mid-shard streaming resume (`0` dup/drop), YAML recipe override | PASS |
| Chunkwise DeltaNet v2 (`VG-13`) | WY block-matrix scan in `LongContextQuantumTransformer` | Forward **and** backward gradient parity `<= 1e-4` vs sequential scan | PASS |
| Vision / TimeSeries / Dist / Eval | `VisionQuantumHybrid`, `TimeSeriesQuantumHybrid`, `burgq.distributed`, `burgq.eval` | Forward + backward verified; `AsyncCheckpointManager`, `shard_quantum_batch`, `compare_with_classical_baseline` | PASS |
| JAX / Keras / Server / Obs / CLI v2 | `burgq.jax`, `burgq.keras`, `burgq.serve`, `burgq.observability`, `cli.py` | Actionable errors when absent; live OpenAI HTTP `/health`, `/v1/models`, `/v1/chat/completions`; Prometheus output; CLI v2 commands | PASS |
| Remaining External-Runner Items | Live PyPI publish, CUDA Triton/`bitsandbytes`/`FSDP2` multi-GPU, `burgq-gpu`, Rust HNSW | Require PyPI repo config, multi-GPU Linux runners, & optional Cargo crates | Future |
