# CLI Reference

BURG Q exposes the `burgq` console entry point (`python/burgq/cli.py`) with 10 subcommands covering diagnostics, compilation, memory profiling, simulation, QIR lowering, gradient verification, training, benchmarking, and checkpoint auditing.

## Command Summary

| Command | Purpose |
| --- | --- |
| `burgq info` | Print framework, Python, Rust core, package, and backend provenance |
| `burgq doctor` | Run health checks across Rust, Q#, QIR, and cloud QPU credentials |
| `burgq memory` | Display Rust memory arena budget, pool/cache telemetry, and qubit sizing table |
| `burgq compile` | Compile and optimize a circuit template to MLIR, BHIR JSON, or OpenQASM 3.0 |
| `burgq simulate` | Run a circuit simulation and print expectation values and metadata JSON |
| `burgq qir` | Compile a circuit through Q# to authentic QIR LLVM IR |
| `burgq verify-gradients` | Compare analytical quantum gradients against central finite differences |
| `burgq train` | Train a hybrid classifier on `moons`, `iris`, or `parity` |
| `burgq benchmark` | Execute the reproducible 8-category benchmark suite |
| `burgq inspect-checkpoint` | Cryptographically verify and inspect a `BQCKPT01` checkpoint file |

---

### `burgq info`

- `--json-out` — Emit provenance record as JSON.

Verified output:
```text
BURG Q v0.2.0
Python: 3.13.17 | Platform: Windows-11-10.0.26300-SP0
Rust Core: v0.2.0 | Rayon threads: 24 | Max qubits: 24
Backends: azure_quantum, hardware_twin, ibm_quantum, noisy_simulator, noisy_superconducting, noisy_trapped_ion, qsharp, rust_simulator, simulator
```

### `burgq doctor`

- `--json-out` — Emit check results as JSON. Exits `1` if any local subsystem check fails. Cloud credential checks (`ibm_credentials`, `azure_credentials`) report `authenticated: false` honestly without failing local health.

### `burgq memory`

- `--json-out` — Emit arena stats and qubit sizing table as JSON.

Verified output:
```text
BURG Q Memory Budget: 2048.0 MB | Peak: 0.000 MB | Pool reuses: 0 | Cache: 0/4096 (hits=0)
Qubits | Statevector (MB) | Adjoint 4x (MB) | Density Matrix (MB)
--------------------------------------------------------------------
     4 |           0.0002 |          0.0010 |              0.0039
     8 |           0.0039 |          0.0156 |              1.0000
    12 |           0.0625 |          0.2500 |            256.0000
    16 |           1.0000 |          4.0000 |          trajectory
    20 |          16.0000 |         64.0000 |          trajectory
    24 |         256.0000 |       1024.0000 |          trajectory
```

### `burgq compile`

- `--circuit TEXT` (default: `variational`)
- `--qubits INT` (default: `4`)
- `--layers INT` (default: `2`)
- `--backend TEXT` (default: `rust_simulator`)
- `--gradient TEXT` (default: `auto`)
- `--format [mlir|bhir|openqasm3]` (default: `mlir`)

### `burgq simulate`

- `--circuit TEXT` (default: `variational`)
- `--qubits INT` (default: `4`)
- `--layers INT` (default: `1`)
- `--backend TEXT` (default: `rust_simulator`)
- `--shots INT` (default: exact statevector `None`)
- `--seed INT` (default: `42`)

### `burgq qir`

- `--circuit TEXT` (default: `variational`)
- `--qubits INT` (default: `4`)
- `--layers INT` (default: `1`)
- `--profile [base|adaptive_ri|adaptive_rif]` (default: `base`)

Emits authentic QIR v1.7 LLVM IR containing `@__quantum__qis__*` declarations and `required_num_qubits` module attributes.

### `burgq verify-gradients`

- `--qubits INT` (default: `3`)
- `--circuit TEXT` (default: `strongly_entangling`)
- `--layers INT` (default: `1`)
- `--gradient TEXT` (default: `adjoint`)
- `--backend TEXT` (default: `rust_simulator`)
- `--tol FLOAT` (default: `1e-5`)

Verified output:
```json
{
  "gradient_method": "adjoint",
  "backend": "rust_simulator",
  "max_weight_error": 3.8003689084575853e-10,
  "max_input_error": 2.762937517664099e-10,
  "passed": true,
  "tolerance": 1e-05,
  "epsilon": 1e-06
}
```

### `burgq train`

- `--dataset [moons|iris|parity]` (default: `moons`)
- `--epochs INT` (default: `15`)
- `--qubits INT` (default: `4`)
- `--backend TEXT` (default: `rust_simulator`)
- `--seed INT` (default: `42`)
- `--checkpoint-dir TEXT` (default: `None`)

### `burgq benchmark`

- `--output-dir TEXT` (default: `benchmarks/results`)
- `--quick` — Run reduced benchmark configuration for fast smoke validation.

Writes both `latest_results.json` and `latest_report.md` and prints the JSON summary block.

### `burgq inspect-checkpoint <path>`

Verifies the `BQCKPT01` binary envelope and SHA-256 checksum of `<path>` and prints stored metadata, epoch, metrics, and tensor inventory.
