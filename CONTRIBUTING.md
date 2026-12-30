# Contributing to BURG Q

Thank you for your interest in contributing to **BURG Q**!

## Core Principles

1. **Scientific Honesty:** Never fake quantum execution, benchmark numbers, or live hardware support. Document limitations honestly and compare hybrid/quantum models against parameter-matched classical controls.
2. **Three-Language Consistency:** Any gate, observable, or convention change must preserve little-endian equivalence across **Rust**, **Q#** (both `qsharp/*.qs` and `qsharp/src/*.qs`), and **Qiskit** within `1e-10`.
3. **Zero-Warning Quality:** Rust code must pass `cargo clippy --workspace -- -D warnings` and `cargo test --workspace`. Python changes must pass `pytest tests/ -v`.

## Development Setup

```powershell
# Windows (PowerShell)
.\scripts\bootstrap.ps1
```

```bash
# Linux / macOS
./scripts/bootstrap.sh all
```

### Verification Commands

```bash
cargo clippy --workspace -- -D warnings
cargo test --workspace
maturin develop --release
pytest tests/ -v
burgq doctor
burgq verify-gradients
```

## Pull Request Checklist

- [ ] Changes are minimal, focused, and follow existing module boundaries.
- [ ] New quantum gates/templates update Rust, Q# (`qsharp/` + `qsharp/src/`), and cross-backend tests.
- [ ] `cargo clippy --workspace -- -D warnings` and `cargo test --workspace` pass.
- [ ] `pytest tests/ -v` passes with zero failures.
- [ ] No credentials, `.env` files, build artifacts (`target/`, `*.pyd`, `*.pdb`), or temporary checkpoints (`*.bqckpt`) are committed.
- [ ] Documentation (`README.md`, `docs/`) and `CHANGELOG.md` are updated where appropriate.

## Reporting Bugs & Proposing Features

Please use the GitHub issue templates under [`.github/ISSUE_TEMPLATE/`](.github/ISSUE_TEMPLATE/) and include the output of `burgq info` when filing bug reports.
