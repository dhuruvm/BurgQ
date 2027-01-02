# BURG Q Long-Term Support (LTS) Policy — v3.1.x LTS

**Publisher:** Obscuro Studio  
**Repository:** https://github.com/Obscuro-Studio/BurgQ  
**PyPI Package:** `burgq` (`pip install burgq==3.1.0`)  
**LTS Release Line:** `v3.1.x LTS`  
**Support Window:** 24 Months from `v3.1.0` release  

---

## 1. Support & Maintenance Guarantees

BURG Q `v3.1.x LTS` is the first Long-Term Support release of the Obscuro Studio Hybrid Quantum-Classical AI Training Framework. It hardens every layer of the stack — 13 Rust crates, Python ML/Quantum runtime, Q# / QIR / OpenQASM 3.1 tooling, cloud hardware adapters, HTTP serving, GGUF/Safetensors export, and Ed25519-signed checkpoints — based on a full red-team diagnostic audit.

| Support Tier | Scope | Guarantee |
|---|---|---|
| **Security & Integrity Patches** | CVEs, sandbox escapes, SSRF/DoS, checkpoint signature/digest bypasses, FFI OOB panics | Patch releases (`3.1.z`) shipped without breaking APIs |
| **Numerical & Physics Correctness** | SU(2)/MPS/Clifford/QEC/ZNE/PEC/AMP/GGUF quantization regressions | Mandatory regression test added for every patch |
| **API & ABI Stability** | Public `burgq.*` Python APIs, CLI commands, `BQCKPT02`/`BQCKPT03` binary checkpoint readers, OpenQASM 3 / BHIR / MLIR emitters | Backward-compatible across all `3.1.z` releases |
| **Bare Torch-Free Installation** | `pip install burgq` without PyTorch or GPU drivers | Every release gated in CI by an isolated bare-wheel smoke test from `/tmp` |
| **Supply-Chain Provenance** | Prebuilt manylinux/Windows/macOS wheels + sdist via PyPI Trusted Publishing (OIDC) | GitHub Build Provenance Attestations generated for both `*.whl` and `*.tar.gz` |

---

## 2. Supported Platforms & Runtime Matrix

| Platform | Architectures | Python Versions | Build / Runtime Mode |
|---|---|---|---|
| **Linux** (manylinux 2_28 / glibc) | `x86_64`, `aarch64` | 3.10, 3.11, 3.12, 3.13 | Native Rust SIMD (`burgq._burgq_core`) + optional PyTorch CUDA/ROCm/CPU |
| **Windows** | `x86_64` | 3.10, 3.11, 3.12, 3.13 | Native Rust SIMD (`burgq._burgq_core`) + optional PyTorch CUDA/CPU |
| **macOS** | `arm64` (Apple Silicon), `x86_64` | 3.10, 3.11, 3.12, 3.13 | Native Rust SIMD (`burgq._burgq_core`) + optional PyTorch MPS/CPU |

---

## 3. Security & Checkpoint Integrity Contract

1. **Zero-Pickle Default (`BQCKPT03`):** All new checkpoints saved via `burgq.save_checkpoint` / `save_checkpoint_v3` emit the binary `BQCKPT03` format with SHA-256 integrity over the full prefix (`magic`, `version`, `flags`, `header_len`), header, and payload, plus optional Ed25519 signature verification.
2. **Signed Load Enforcement:** Passing `expected_pubkey_hex` to `load_checkpoint` or `inspect_checkpoint` **strictly rejects** unsigned legacy `BQCKPT01` pickle checkpoints and enforces full payload SHA-256 verification before Ed25519 signature acceptance.
3. **No `eval()` / `sympify()` on Untrusted Text:** `MathVerifier` uses a strictly bounded AST arithmetic evaluator; `SandboxedPythonVerifier` runs in an isolated temporary directory with output caps, process-tree termination, and restricted imports (production multi-tenant workloads should additionally wrap execution inside OS containers/gVisor/Firecracker).
4. **Network & Server Hardening:** `ObscuraBrowserEnv` blocks non-HTTP(S) schemes, CLI flag injection, and loopback/private/link-local SSRF targets by default; `BurgQInferenceServer` enforces socket timeouts (`408`), bounded concurrency, pre-auth rate limiting, optional Bearer auth across inference and `/metrics`, and strict request validation.

---

## 4. Release Gate Criteria for Every `3.1.z` Patch

No `v3.1.z` tag is published to PyPI unless **all** of the following gates pass:
1. `cargo fmt --check`, `cargo clippy --workspace --exclude burgq-py --all-targets -- -D warnings`, and `cargo test --workspace --exclude burgq-py --release` pass on Linux, Windows, and macOS.
2. `pytest tests/python` (including `tests/python/test_red_team_lts_hardening.py`) passes with zero skipped critical security/numerical assertions.
3. `bare-wheel-smoke` passes in a clean, Torch-free virtual environment outside the repository checkout (`burgq --version`, `doctor`, `info`, `memory`, `simulate --backend mps_simulator`, `circuit`, `jobs`, `inspect-checkpoint`).
4. No top-level third-party namespace pollution (e.g., `site-packages/qsharp/` is never created by a `burgq` wheel).
5. All branding, metadata, and provenance point exclusively to **Obscuro Studio** (`https://github.com/Obscuro-Studio/BurgQ`).
