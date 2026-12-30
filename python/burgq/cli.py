"""BURG Q command-line interface."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import click

from burgq.backends import AzureQuantumBackend, IBMQuantumBackend, get_backend, list_backends
from burgq.compiler import build_circuit_spec, compile_circuit
from burgq.config import ProvenanceRecord
from burgq.training.checkpoints import inspect_checkpoint
from burgq.training.gradients import verify_layer_gradients


@click.group()
def main() -> None:
    """BURG Q — Hybrid Quantum-Classical AI Training Framework CLI."""


@main.command()
@click.option("--json-out", is_flag=True, help="Emit output as JSON.")
def info(json_out: bool) -> None:
    """Show BURG Q runtime, Rust core, and Python package provenance."""
    prov = ProvenanceRecord.capture()
    from burgq import __version__

    data = {
        "framework": "BURG Q",
        "version": __version__,
        "backends": list_backends(),
        "provenance": prov.to_dict(),
    }
    if json_out:
        click.echo(json.dumps(data, indent=2))
    else:
        click.echo(f"BURG Q v{data['version']}")
        click.echo(f"Python: {prov.python_version} | Platform: {prov.platform}")
        click.echo(f"Rust Core: v{prov.rust_core.get('crate_version')} | Rayon threads: {prov.rust_core.get('rayon_threads')} | Max qubits: {prov.rust_core.get('max_simulator_qubits')}")
        click.echo(f"Backends: {', '.join(data['backends'])}")
        for k, v in prov.packages.items():
            click.echo(f"  {k}: {v}")


@main.command()
@click.option("--json-out", is_flag=True, help="Emit output as JSON.")
def doctor(json_out: bool) -> None:
    """Run health checks across Rust core, Q# runtime, Qiskit, and hardware credentials."""
    checks: dict[str, dict[str, object]] = {}

    try:
        from burgq import _burgq_core

        ri = _burgq_core.rust_core_info()
        checks["rust_core"] = {"ok": True, "details": dict(ri)}
    except Exception as exc:
        checks["rust_core"] = {"ok": False, "error": str(exc)}

    try:
        c = build_circuit_spec("variational", qubits=2, n_layers=1)
        res = get_backend("rust_simulator").execute_batch_forward(c, [[0.2, -0.3]], [0.1] * c.num_weights)
        checks["rust_simulator"] = {"ok": True, "sample_output": res.expectations[0]}
    except Exception as exc:
        checks["rust_simulator"] = {"ok": False, "error": str(exc)}

    try:
        c = build_circuit_spec("variational", qubits=2, n_layers=1)
        q_res = get_backend("qsharp").execute_batch_forward(c, [[0.2, -0.3]], [0.1] * c.num_weights, shots=None)
        checks["qsharp_simulator"] = {"ok": True, "sample_output": q_res.expectations[0]}
    except Exception as exc:
        checks["qsharp_simulator"] = {"ok": False, "error": str(exc)}

    try:
        from burgq.backends.qsharp_backend import QSharpBackend

        c = build_circuit_spec("variational", qubits=2, n_layers=1)
        ir = QSharpBackend().compile_qir(c, [0.2, -0.3], [0.1] * c.num_weights, target_profile="base")
        checks["qir_compiler"] = {"ok": "__quantum__qis__" in ir, "ir_bytes": len(ir.encode("utf-8"))}
    except Exception as exc:
        checks["qir_compiler"] = {"ok": False, "error": str(exc)}

    ibm_auth = IBMQuantumBackend().check_credentials()
    azure_auth = AzureQuantumBackend().check_credentials()
    checks["ibm_credentials"] = {"ok": True, **ibm_auth.to_dict()}
    checks["azure_credentials"] = {"ok": True, **azure_auth.to_dict()}

    all_ok = all(bool(v["ok"]) for k, v in checks.items() if k not in ("ibm_credentials", "azure_credentials"))
    if json_out:
        click.echo(json.dumps({"healthy": all_ok, "checks": checks}, indent=2))
    else:
        for name, detail in checks.items():
            status = "PASS" if detail["ok"] else "FAIL"
            click.echo(f"[{status}] {name}: {detail}")
    if not all_ok:
        sys.exit(1)


@main.command("compile")
@click.option("--circuit", default="variational", show_default=True)
@click.option("--qubits", default=4, type=int, show_default=True)
@click.option("--layers", default=2, type=int, show_default=True)
@click.option("--backend", default="rust_simulator", show_default=True)
@click.option("--gradient", default="auto", show_default=True)
@click.option("--format", "fmt", default="mlir", type=click.Choice(["mlir", "bhir", "openqasm3"]), show_default=True)
def compile_cmd(circuit: str, qubits: int, layers: int, backend: str, gradient: str, fmt: str) -> None:
    """Compile and optimize a parameterized circuit template to MLIR, BHIR JSON, or OpenQASM 3.0."""
    spec = build_circuit_spec(circuit, qubits=qubits, n_layers=layers)
    art = compile_circuit(spec, gradient_method=gradient, backend_name=backend)
    if fmt == "mlir":
        click.echo(art.mlir_text)
    elif fmt == "bhir":
        click.echo(art.bhir_json)
    else:
        click.echo(art.to_openqasm3([0.1] * spec.num_inputs, [0.2] * spec.num_weights))


@main.command()
@click.option("--circuit", default="variational", show_default=True)
@click.option("--qubits", default=4, type=int, show_default=True)
@click.option("--layers", default=1, type=int, show_default=True)
@click.option("--backend", default="rust_simulator", show_default=True)
@click.option("--shots", default=None, type=int)
@click.option("--seed", default=42, type=int, show_default=True)
def simulate(circuit: str, qubits: int, layers: int, backend: str, shots: int | None, seed: int) -> None:
    """Execute a circuit simulation and print expectation values & telemetry."""
    spec = build_circuit_spec(circuit, qubits=qubits, n_layers=layers)
    bk = get_backend(backend)
    inputs = [[0.25 * (i + 1) for i in range(spec.num_inputs)]]
    weights = [0.15 * (i + 1) for i in range(spec.num_weights)]
    res = bk.execute_batch_forward(spec, inputs, weights, shots=shots, seed=seed)
    click.echo(json.dumps(res.to_dict(), indent=2))


@main.command()
@click.option("--circuit", default="variational", show_default=True)
@click.option("--qubits", default=4, type=int, show_default=True)
@click.option("--layers", default=1, type=int, show_default=True)
@click.option("--profile", default="base", type=click.Choice(["base", "adaptive_ri", "adaptive_rif"]), show_default=True)
def qir(circuit: str, qubits: int, layers: int, profile: str) -> None:
    """Compile a BURG Q circuit through Q# to authentic QIR LLVM IR."""
    from burgq.backends.qsharp_backend import QSharpBackend

    spec = build_circuit_spec(circuit, qubits=qubits, n_layers=layers)
    inputs = [0.2 * (i + 1) for i in range(spec.num_inputs)]
    weights = [0.1 * (i + 1) for i in range(spec.num_weights)]
    ir = QSharpBackend().compile_qir(spec, inputs, weights, target_profile=profile)
    click.echo(ir)


@main.command("verify-gradients")
@click.option("--qubits", default=3, type=int, show_default=True)
@click.option("--circuit", default="strongly_entangling", show_default=True)
@click.option("--layers", default=1, type=int, show_default=True)
@click.option("--gradient", default="adjoint", show_default=True)
@click.option("--backend", default="rust_simulator", show_default=True)
@click.option("--tol", default=1e-5, type=float, show_default=True)
def verify_gradients_cmd(qubits: int, circuit: str, layers: int, gradient: str, backend: str, tol: float) -> None:
    """Compare analytical quantum gradients against central finite differences."""
    from burgq.layers import QuantumLayer

    layer = QuantumLayer(
        qubits=qubits,
        circuit=circuit,
        n_layers=layers,
        gradient=gradient,
        backend=backend,
        auto_project_inputs=False,
    )
    report = verify_layer_gradients(layer, atol=tol)
    click.echo(json.dumps(report, indent=2))
    if not report["passed"]:
        sys.exit(1)


@main.command()
@click.option("--dataset", default="moons", type=click.Choice(["moons", "iris", "parity"]), show_default=True)
@click.option("--epochs", default=15, type=int, show_default=True)
@click.option("--qubits", default=4, type=int, show_default=True)
@click.option("--backend", default="rust_simulator", show_default=True)
@click.option("--seed", default=42, type=int, show_default=True)
@click.option("--checkpoint-dir", default=None, type=str)
def train(dataset: str, epochs: int, qubits: int, backend: str, seed: int, checkpoint_dir: str | None) -> None:
    """Train a hybrid classifier on a benchmark dataset."""
    from burgq import HybridModel, Trainer, data, layers

    if dataset == "moons":
        tr, te = data.make_quantum_moons(seed=seed)
        n_classes = 2
    elif dataset == "iris":
        tr, te = data.load_iris_dataset(seed=seed)
        n_classes = 3
    else:
        tr, te = data.make_parity_dataset(n_bits=qubits, seed=seed)
        n_classes = 2

    model = HybridModel(
        classical=layers.Dense(qubits, activation="tanh"),
        quantum=layers.QuantumLayer(qubits=qubits, circuit="variational", n_layers=2, backend=backend, seed=seed),
        output=layers.Dense(n_classes),
    )
    trainer = Trainer(model=model, optimizer="adam", learning_rate=0.05, seed=seed)
    trainer.fit(tr, val_data=te, epochs=epochs, batch_size=32, checkpoint_dir=checkpoint_dir)
    final = trainer.evaluate(te)
    click.echo(json.dumps(final, indent=2))


@main.command()
@click.option("--output-dir", default="benchmarks/results", show_default=True)
@click.option("--quick", is_flag=True, help="Run reduced benchmark configuration.")
def benchmark(output_dir: str, quick: bool) -> None:
    """Run the reproducible BURG Q benchmark suite and write JSON + Markdown reports."""
    import importlib.util

    script_path = Path(__file__).resolve().parents[2] / "benchmarks" / "run_benchmarks.py"
    if not script_path.is_file():
        script_path = Path.cwd() / "benchmarks" / "run_benchmarks.py"
    if not script_path.is_file():
        raise click.ClickException(f"Benchmark script not found at {script_path}")
    spec = importlib.util.spec_from_file_location("burgq_benchmarks", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    report = mod.run_all_benchmarks(output_dir=Path(output_dir), quick=quick)
    click.echo(f"Benchmark report written to {Path(output_dir) / 'latest_report.md'}")
    click.echo(json.dumps(report["summary"], indent=2))


@main.command("inspect-checkpoint")
@click.argument("path", type=click.Path(exists=True))
def inspect_ckpt_cmd(path: str) -> None:
    """Cryptographically verify and inspect a BURG Q checkpoint file."""
    click.echo(json.dumps(inspect_checkpoint(path), indent=2))


@main.command("memory")
@click.option("--json-out", is_flag=True, help="Emit output as JSON.")
def memory_cmd(json_out: bool) -> None:
    """Display Rust memory arena statistics and qubit statevector / density-matrix sizing."""
    from burgq.memory import estimate_circuit_memory_mb, get_memory_stats

    stats = get_memory_stats()
    sizing = [
        {
            "qubits": n,
            "statevector_mb": round(estimate_circuit_memory_mb(n, density_matrix=False), 6),
            "adjoint_4buf_mb": round(estimate_circuit_memory_mb(n, density_matrix=False) * 4.0, 6),
            "density_matrix_mb": round(estimate_circuit_memory_mb(n, density_matrix=True), 6) if n <= 12 else None,
        }
        for n in (4, 8, 12, 16, 20, 24)
    ]
    if json_out:
        click.echo(json.dumps({"stats": stats, "sizing": sizing}, indent=2))
    else:
        click.echo(
            f"BURG Q Memory Budget: {stats['max_budget_mb']:.1f} MB | "
            f"Peak: {stats['peak_mb']:.3f} MB | "
            f"Pool reuses: {stats['pooled_reuses']} | "
            f"Cache: {stats['cache_entries']}/{stats['cache_capacity']} (hits={stats['cache_hits']})"
        )
        click.echo("Qubits | Statevector (MB) | Adjoint 4x (MB) | Density Matrix (MB)")
        click.echo("-" * 68)
        for r in sizing:
            dm_s = f"{r['density_matrix_mb']:.4f}" if r["density_matrix_mb"] is not None else "trajectory"
            click.echo(f"{r['qubits']:>6} | {r['statevector_mb']:>16.4f} | {r['adjoint_4buf_mb']:>15.4f} | {dm_s:>19}")


if __name__ == "__main__":
    main()
