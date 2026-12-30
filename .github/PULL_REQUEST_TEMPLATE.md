## Summary
Briefly describe the changes and why they are needed.

## Verification Checklist
- [ ] `cargo clippy --workspace -- -D warnings` passes with 0 warnings
- [ ] `cargo test --workspace` passes
- [ ] `pytest tests/ -v` passes
- [ ] No credentials, build artifacts (`target/`, `*.pyd`, `*.pdb`), or temporary checkpoints (`*.bqckpt`) committed
- [ ] Documentation updated (`README.md`, `docs/`, `CHANGELOG.md`) if public APIs or behavior changed
- [ ] Empirical claims include exact measured numbers and honest limitations (no fabricated quantum advantage or hardware outputs)
