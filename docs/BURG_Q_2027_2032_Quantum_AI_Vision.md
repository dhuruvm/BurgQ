# BURG Q 2027–2032 Vision: From Hybrid Simulators to Fault-Tolerant Quantum-AI Infrastructure

> **Document Class:** Strategic Research & Engineering Roadmap  
> **Baseline Release:** BURG Q `v3.0.0` (13 Rust crates, Q# / QIR v1.7+, PyTorch / JAX / Keras 3, CUDA / MPS / CPU)  
> **Policy:** Grounded in published physics and systems benchmarks. Zero quantum-wash. Every claimed advantage must pass matched classical ablation controls.

---

## Executive Summary

The quantum computing industry is crossing an architectural phase transition between **2026 and 2032**:

1. **NISQ Era ends as a training target (2025–2027):** Variational circuits on un-error-corrected qubits hit physical noise floors, barren plateaus, and exponential sampling costs (`O(1/ε²)`). Pure "drop-in quantum layer inside an MLP" demos do not beat matched classical layers at scale.
2. **Early Fault-Tolerant / Megaquop Era begins (2027–2030):** High-rate quantum LDPC (`qLDPC`) codes (e.g., Bivariate Bicycle `[[144, 12, 12]]`, `[[288, 12, 18]]`), neutral-atom dynamic reconfigurable arrays, and tight GPU-to-QPU interconnects (sub-microsecond classical feedforward like NVQLink / QIR 2.0 Adaptive Profiles) shift the bottleneck from **physical gate fidelity** to **real-time classical AI control & decoding**.
3. **Hybrid Quantum-Classical Supercomputing matures (2030–2032):** Logical qubits execute subroutines where quantum mechanics provides proven asymptotic or structural advantages — quantum chemistry/materials ground states, PDE/fluid dynamics block-encodings, Hamiltonian simulation, structured sampling, and physics-native world models — tightly orchestrated alongside frontier classical foundation models.

**Where BURG Q `v3.0.0` stands today:** We have built the **systems spine** required for all three eras — a 13-crate zero-GIL Rust runtime (`SV ≤ 26q`, `GPU SV ≤ 28q`, `DM ≤ 12q`, mixed-canonical `MPS ≤ 256q`, stabilizer `Clifford ≤ 4096q` with Pauli-frame QEC syndrome sampling), cryptographic zero-pickle `BQCKPT03` (SHA-256 + Ed25519), bidirectional OpenQASM 3.0 & QIR v1.7 lowering, exact gate cutting, fractional ZNE/PEC/CDR mitigation, `GatedDeltaNet-2` long-context models, multimodal `Mirage` VLM, `MCP`/`SKILL.md` agent runtimes, and deterministic RLVR verifiers.

---

## 1. Where the Field Is Moving (2027–2032 Timeline)

```mermaid
flowchart LR
    E1["2027–2028\nMegaquop & AI-for-QEC\n(Surface + qLDPC Decoders)"]
    E2["2028–2030\nSub-μs GPU–QPU Co-Design\n(QIR 2.0 + Feedforward + Cutting)"]
    E3["2030–2032\nFTQC Hybrid Foundation Systems\n(QSVT, World Models, SciML)"]
    E1 --> E2 --> E3
```

### Phase I — 2027–2028: AI **for** Quantum First (Neural QEC & Logical Twins)

* **Dominant Problem:** Real-time decoding of rotated surface codes (`d=5..11`) and bivariate bicycle `qLDPC` codes within superconducting cycle times (~`1 µs`) and neutral-atom/trapped-ion cycle times (`10 µs – 1 ms`).
* **Why BURG Q Wins Here:** Classical ML frameworks (PyTorch/JAX) lack native Pauli-frame syndrome samplers; quantum SDKs (Qiskit/Cirq) lack production RL/LLM training loops and mixed-precision trainers. BURG Q `v3.0.0` already ships **both** in one process (`burgq.qec` backed by parallel Rust `sample_qec_syndromes` + CUDA/AMP neural decoders).
* **Scientific Truth:** The highest-ROI near-term commercial win of Quantum-AI is **AI making quantum hardware fault-tolerant**, not replacing matrix multiplications inside LLMs with RY gates.

### Phase II — 2028–2030: Heterogeneous GPU–QPU Supercomputing (`QIR 2.0` & Real-Time Feedforward)

* **Dominant Problem:** Tightly coupled classical-quantum control loops where mid-circuit measurement outcomes dynamically condition subsequent quantum operations and classical policy updates inside a single coherent shot.
* **Key Standards:**
  * **QIR 2.0 Adaptive Profiles** (dynamic branching, integer arithmetic, classical registers).
  * **OpenQASM 3.x** real-time `if`/`while`/`extern` kernel hooks.
  * **Distributed QPU Virtualization** via automated circuit/gate cutting across modular QPUs connected over optical links or classical communication (`burgq.cutting`).
* **Architectural Shift:** The boundary between `burgq-compiler`, `burgq-gpu`, and `burgq-backends` must evolve from *batch job submission* (HTTP REST queues with minutes of latency) to *streaming RPC / shared-memory kernel dispatch* with deterministic latency budgets.

### Phase III — 2030–2032: Fault-Tolerant Quantum Linear Algebra & Physics-Native World Models

* **Dominant Problem:** Embedding structured quantum subroutines (Quantum Singular Value Transformation / `QSVT`, linear-combination-of-unitaries `LCU`, quantum phase estimation `QPE`, trotterized time evolution) as **differentiable scientific oracles** inside frontier foundation models and agentic research loops.
* **Realistic Target Workloads:**
  * Molecular binding energy, catalysis, battery electrolyte discovery (`VQE` → `QPE` + neural ansatz warm-starts).
  * Materials phase transitions and quantum many-body dynamics (`MPS` + `qLDPC` logical simulation).
  * Combinatorial optimization and structured sampling (verified via classical solvers & quantum annealing/QAOA ablations).
  * Agentic scientific discovery: LLM/VLM agents (`burgq.agents`, `burgq.verifiers`) autonomously proposing Hamiltonians, compiling QIR, checking fidelity, and updating episodic knowledge graphs.

---

## 2. Why Engineers & Companies Adopt BURG Q (vs. Fragmented Stacks)

| Pain Point in Fragmented AI + Quantum Stacks | How BURG Q `v3.0.0` Solves It |
| --- | --- |
| Stitching 6+ incompatible SDKs (PyTorch + PEFT + TRL + llama.cpp + Qiskit + Stim) | One unified framework (`pip install burgq`), PyTorch-free core import, strict optional extras |
| Silent simulation bugs & unverified "quantum advantage" hype | Built-in `compare_with_classical_baseline`, `barren_plateau_warning`, explicit `is_hardware=False` flags |
| `pickle` RCE supply-chain vulnerabilities in model checkpoints | Zero-pickle **`BQCKPT03`** with streaming SHA-256 + **Ed25519** cryptographic signatures |
| Cloud QPU bill blowouts & lost jobs on crash | Durable SQLite WAL **`JobLedger`** + **`CostBudget`** circuit breakers + fallback backends |
| Colab T4 `fp16` crashes & OOMs on `DoRA`/`DPO`/`GRPO` | Automatic **`AMPOrchestrator`**, activation-space chunked `DoRA`, zero-VRAM adapter-bypassed ref passes |
| Multi-GB RAM spikes exporting `GGUF` | Two-pass streaming disk writer with Rust GGML `Q4_K_M`/`Q5_K_M`/`Q6_K`/`Q8_0` encoders |

---

## 3. Concrete Loopholes Closed in `v3.0.0` vs. Remaining Real-World Gaps

### Closed in `v3.0.0`
* `BUG-01`–`BUG-36` remediated across Rust (`13` crates, `30/30` release unit tests, `0` clippy warnings), Python, Q#, and CI/Release matrices.
* Native Rust GPU buffer crate (`burgq-gpu`), mixed-canonical `MPS` (`≤ 256q`), stabilizer `Clifford` + QEC syndrome sampling (`≤ 4096q`), `HnswIndex` episodic retrieval, `Ed25519` `BQCKPT03`, `GatedDeltaNet-2`, `Mirage` VLM, `MCP`/`SKILL.md` agent runtime, deterministic RLVR verifiers, and hardened OpenAI HTTP server (`401`/`413`/`429`/SSE/`/metrics`).

### Honest Open Gaps (What We Do **Not** Fake)
1. **Live QPU Execution:** Requires user-provided IBM Quantum / Azure Quantum API credentials. Without credentials, `burgq` raises `HardwareAuthenticationError` rather than simulating a fake cloud response.
2. **Native CUDA/HIP/Metal Shader Kernels inside `burgq-gpu`:** Crate #13 currently ships exact CPU cache-tiled contiguous `f32`/`f64` forward/VJP reference kernels (`MAX_GPU_QUBITS = 28`) and shares PyTorch CUDA execution via `TorchStatevectorBackend`. True zero-PyTorch **cuQuantum / CUDA C++ / Vulkan / Metal** kernel compilation inside `burgq-gpu` is the top `v3.1`–`v4.0` performance priority.
3. **Sub-Microsecond QEC Decoder Deployment:** Neural decoders train cleanly in PyTorch, but deploying them onto **FPGA / ASIC / TensorRT INT4** for `< 1 µs` superconducting cycle times requires an automated quantization-to-ONNX/TensorRT/HLS export pipeline (`v4.0`).
4. **Full Multi-Node Automated RLVR Orchestration:** `v3.0.0` supports `DDP`/`FSDP2`/`DeepSpeed` hooks and single-node `GRPO`/`GSPO`. Scaling to disaggregated actor-rollout-verifier clusters (`100k+` trajectories/hour) requires a dedicated async rollout worker pool (`v4.0`).

---

## 4. What We Must Prepare For (Engineering Roadmap: `v3.1` → `v5.0`)

### `v3.1`–`v3.5` (Q1–Q3 2027) — Hardware Kernel Velocity & Trust
1. **Native GPU Backends in `burgq-gpu`:** Optional `cuda` (cuQuantum / PTX fused gate kernels), `metal` (Apple Silicon unified memory), and `rocm` feature flags, benchmarking `28q–34q` multi-GPU distributed statevector simulation with NCCL/NVLink.
2. **Zero-Trust Supply Chain:** Enforce `cargo-deny`, `pip-audit`, SLSA Level 3 provenance attestations, and signed `BQCKPT03` model registry verification in CI/CD.
3. **Automated Scientific Ablation Harness (`burgq bench --ablate`):** Every quantum layer, ansatz, or QEC decoder run automatically trains a parameter-matched AND FLOP-matched classical baseline and prints confidence intervals (`p`-values, seed variance, wall-clock cost, cloud dollar cost).

### `v4.0` (2028) — Fault-Tolerant Co-Design & Real-Time Control
1. **QIR 2.0 Adaptive Profile & Mid-Circuit Feedforward Compiler:** Full SSA control-flow lowering in `burgq-compiler` supporting conditional gates, classical integer/bit math, and dynamic ancilla reset.
2. **Logical Resource Estimator (`burgq estimate`):** Compile any high-level Hamiltonian or `QSVT` block-encoding to physical qubit counts, T-state factory overhead, code distance `d`, and estimated wall-clock runtime across superconducting, trapped-ion, and neutral-atom hardware models.
3. **FPGA/TensorRT Low-Latency Decoder Export:** One-command export of trained `NeuralSyndromeDecoder` weights to INT8/INT4 TensorRT engines and quantized C/VHDL/HLS artifacts targeting `< 1 µs` superconducting decoding.
4. **Automated Multi-QPU Circuit Cutting Scheduler:** Graph-partitioning (`METIS`-style) compiler pass minimizing cut overhead `γ^{2k}` across heterogeneous networked QPUs.

### `v5.0` (2029–2032) — Differentiable FTQC Oracles & Agentic Scientific Discovery
1. **Differentiable `QSVT` / `LCU` / `QPE` Primitives:** High-level operators bridging exact Hamiltonian chemistry (`OpenFermion`/PySCF interop) with foundation model representations.
2. **Distributed Quantum-AI Cluster Runtime:** Disaggregated scheduler orchestrating frontier LLM/VLM reasoning agents, sandboxed code/math/circuit verifiers, GPU training fleets, and live fault-tolerant QPUs under a single OpenTelemetry trace tree (`gen_ai.*` + `burgq.quantum.*` + `burgq.qec.*`).
3. **Post-Quantum Cryptographic Checkpoint Hardening:** Upgrade `BQCKPT` signing alongside `Ed25519` to hybrid **ML-DSA (FIPS 204)** post-quantum signatures so long-lived scientific models remain tamper-evident in the Q-Day era.

---

## 5. Non-Negotiable Anti-Quantum-Wash Principles

To earn lasting trust from AI engineers, physicists, and enterprises, every future BURG Q release must satisfy five rules:

1. **No Unmatched Claims:** Never report a hybrid quantum accuracy number without a matched classical baseline under identical data, optimizer, seed budget, and parameter/compute accounting.
2. **Explicit Hardware Honesty:** Offline twins, stabilizer simulators, and MPS approximations must always expose `is_hardware=False` and exact fidelity/truncation error bounds (`fidelity_lower_bound`).
3. **Reproducibility by Default:** Every checkpoint carries deterministic seeds, package provenance, SHA-256 digests, and optional cryptographic signatures (`BQCKPT03`).
4. **Resource Accounting:** Every quantum execution tracks shots, circuit depth, 2Q gate counts, wall time, and estimated cloud currency cost inside a durable WAL ledger.
5. **Kill Dead Ends Quickly:** If a variational ansatz exhibits barren plateau variance decay (`Var[∂L/∂θ] ~ O(2^{-n})`) or loses to classical baselines at scale, BURG Q surfaces the diagnostic warning loudly instead of hiding it.

---

*Prepared for BURG Q `v3.0.0` (January 2027).*
