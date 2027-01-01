# CLI Reference

**Obscuro Studio** ships the interactive multi-theme **`burgq` Studio CLI** (`python/burgq/cli.py` + `python/burgq/tui.py` + `python/burgq/brand.py`) featuring the official pixel-art **BurgQ bug icon and framed wordmark banner** (Unicode half-blocks & pure 7-bit ASCII), 24-bit TrueColor RGB gradients, 6 harmonized color schemes, color-coded multi-wire quantum circuit diagrams, and 18+ subcommands.

## Global Visual Options

| Flag | Default | Description |
| --- | --- | --- |
| `--theme` | `nebula` (or `$BURG_Q_THEME`) | Color scheme: `nebula`, `republic` (signature white-on-black), `cryo`, `amber_lab`, `phosphor`, `plasma` |
| `--art` | `auto` | Banner style: `auto`, `burgq` (official bug + framed wordmark), `icon`, `wordmark`, `gemini`, `network` |
| `--ascii` | `False` | Use pure 7-bit ASCII icons, borders, and banners (auto-enabled if terminal encoding cannot display Unicode) |
| `--no-color` | `False` | Disable ANSI 24-bit color escapes (also honors `NO_COLOR` and `TERM=dumb`) |

Use `burgq icon` (`--mini` for the compact 14-column emblem) or `/icon [full|mini]` inside the Studio REPL to render the standalone pixel-art bug icon.

## Interactive Studio REPL (`burgq` / `burgq shell`)

Running `burgq` with no subcommand (or `burgq shell`) opens the interactive Studio prompt with:
- A 3D drop-shadow gradient wordmark (`> BURG Q`) or editorial halftone Bloch poster (`HYBRID / QUANTUM / STATES`)
- A framed command box with placeholder text, live cursor, `Up`/`Down` history, `Tab` slash-command completion, and **`Ctrl+T`** to cycle color schemes live
- A 3-column status bar displaying workspace path, active backend/shots, and active qubit/circuit/RAM budget

### Interactive Slash Commands

| Slash Command | Action |
| --- | --- |
| `/help` | Show categorized Studio command guide |
| `/theme [name]` | Show gradient swatches or switch palette live |
| `/art [gemini\|network\|both]` | Switch or preview banner ASCII artwork |
| `/ascii [on\|off]` | Toggle pure 7-bit ASCII vs Unicode icons & borders |
| `/use key=val ...` | Update `qubits`, `layers`, `circuit`, `backend`, `gradient`, or `shots` |
| `/circuit [tpl] [q] [L]` | Draw color-coded multi-wire quantum circuit diagram |
| `/simulate [shots]` | Run active circuit and display signed `[-1, +1]` expectation bars |
| `/verify-gradients` | Compare analytical gradients vs central finite differences |
| `/compile [mlir\|bhir\|openqasm3]` | Compile active circuit inside a framed IR panel |
| `/qir [base\|adaptive_ri]` | Compile through Q# to QIR v1.7 LLVM IR preview panel |
| `/train [moons\|iris\|parity] [ep]` | Train a hybrid model with loss/accuracy sparklines |
| `/info \| /doctor \| /memory` | Show themed runtime, health, and RAM arena cards |
| `/clear \| /quit` | Redraw welcome banner or exit cleanly |

## Command Summary

| Command | Purpose |
| --- | --- |
| `burgq` / `burgq shell` | Launch the interactive BURG Q Studio REPL |
| `burgq themes` | Preview all 6 color schemes with live gradient swatch bars |
| `burgq banner [--style ...]` | Render `gemini`, `network`, or `both` pixel/dither banners |
| `burgq circuit [--circuit] [--qubits] [--layers]` | Render a color-coded multi-wire quantum circuit diagram |
| `burgq info` | Print framework, Python, Rust core, package, and backend provenance |
| `burgq doctor` | Run health checks across Rust, Q#, QIR, and cloud QPU credentials |
| `burgq memory` | Display Rust memory arena budget, pool/cache telemetry, and qubit sizing table |
| `burgq compile` | Compile and optimize a circuit template to MLIR, BHIR JSON, or OpenQASM 3.0 |
| `burgq simulate [--pretty]` | Run a circuit simulation (raw JSON default, or `--pretty` expectation bars) |
| `burgq qir` | Compile a circuit through Q# to authentic QIR LLVM IR |
| `burgq verify-gradients [--pretty]` | Compare analytical quantum gradients against central finite differences |
| `burgq train [--json-out]` | Train a hybrid classifier with sparkline summary (or raw `--json-out`) |
| `burgq benchmark` | Execute the reproducible 8-category benchmark suite |
| `burgq inspect-checkpoint [--pretty]` | Cryptographically verify and inspect a `BQCKPT01` checkpoint file |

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
