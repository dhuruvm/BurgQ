"""BURG Q interactive multi-theme Studio & command-line interface."""

from __future__ import annotations

import json
import shlex
import sys
from pathlib import Path
from typing import Any

import click

from burgq import __version__ as _BURGQ_VERSION
from burgq.brand import GITHUB_REPO_URL, PUBLISHER
from burgq.tui import (
    THEME_ORDER,
    THEMES,
    StudioSession,
    attach_mini_icon,
    enable_windows_ansi,
    fg,
    fg_bold,
    get_icons,
    get_theme,
    gradient_text,
    read_framed_input,
    render_banner,
    render_burgq_icon,
    render_circuit_ascii,
    render_expval_bars,
    render_panel,
    render_sparkline,
    render_table,
    supports_color,
    supports_unicode,
    theme_swatch,
)


def _build_session(
    theme: str | None = None,
    art: str = "auto",
    ascii_only: bool = False,
    no_color: bool = False,
) -> StudioSession:
    enable_windows_ansi()
    use_ascii = bool(ascii_only or not supports_unicode())
    use_color = supports_color(no_color=no_color)
    th = get_theme(theme)
    return StudioSession(
        theme_name=th.name,
        art=art,
        ascii_only=use_ascii,
        color=use_color,
    )


def _get_session(ctx: click.Context) -> StudioSession:
    if isinstance(ctx.obj, StudioSession):
        return ctx.obj
    return _build_session()


def _require_torch(cmd_name: str) -> None:
    """Fail with a clean user-facing message when a PyTorch command runs in a bare install."""
    try:
        import torch  # noqa: F401
    except ImportError as exc:
        raise click.ClickException(
            f"'burgq {cmd_name}' requires PyTorch. Install with: pip install \"burgq[torch]\""
        ) from exc


def _rust_info_safe() -> dict[str, Any]:
    try:
        from burgq import _burgq_core

        return dict(_burgq_core.rust_core_info())
    except Exception:
        try:
            from burgq import __version__ as ver
        except Exception:
            ver = "3.1.0"
        return {
            "crate_version": ver,
            "crate_count": 13,
            "rayon_threads": "?",
            "max_simulator_qubits": 26,
            "max_mps_qubits": 256,
            "max_clifford_qubits": 4096,
        }


def _memory_budget_safe() -> float:
    try:
        from burgq.memory import get_memory_stats

        return float(get_memory_stats()["max_budget_mb"])
    except Exception:
        return 2048.0


def _env_pills(session: StudioSession) -> str:
    th = session.theme
    ic = session.icons
    c = session.color
    ri = _rust_info_safe()
    from burgq import __version__ as _bq_ver

    rust_pill = fg_bold(
        th.success_rgb,
        f"{ic.ok} Rust {ri.get('crate_count', 13)} crates (v{ri.get('crate_version', _bq_ver)})",
        c,
    )
    try:
        import torch

        dev = f"CUDA {torch.cuda.get_device_name(0)}" if torch.cuda.is_available() else "CPU"
        torch_pill = fg_bold(th.success_rgb, f"{ic.ok} PyTorch {torch.__version__.split('+')[0]} ({dev})", c)
    except ImportError:
        torch_pill = fg(th.muted_rgb, f"{ic.bullet} PyTorch optional (pip install \"burgq[torch]\")", c)
    return f"{rust_pill}   {ic.bullet}   {torch_pill}"


def _render_tips(session: StudioSession) -> str:
    th = session.theme
    ic = session.icons
    c = session.color
    lines = [
        _env_pills(session),
        "",
        fg_bold(th.primary_rgb, "Quickstart & Studio Commands:", c),
        f"  1. {fg(th.accent_rgb, 'burgq doctor', c)} / {fg(th.accent_rgb, 'burgq info', c)}     Verify Rust core, GPU/PyTorch, Q#, & credentials.",
        f"  2. {fg(th.accent_rgb, 'burgq simulate --pretty', c)}     Run a live Rust quantum circuit & expectation bar chart.",
        f"  3. {fg(th.accent_rgb, '/help', c)} or {fg(th.secondary_rgb, 'Tab', c)} inside Studio    {ic.bullet} {fg(th.accent_rgb, '/theme', c)} ({fg(th.secondary_rgb, 'Ctrl+T', c)}) {ic.bullet} {fg(th.accent_rgb, '/icon', c)} {ic.bullet} {fg(th.accent_rgb, '/art wordmark', c)}",
    ]
    return render_panel(f"{ic.spark} {PUBLISHER} {ic.bullet} BURG Q Studio", lines, th, ascii_only=session.ascii_only, color=c)


def _render_welcome(session: StudioSession) -> None:
    click.echo(render_banner(session.theme, art=session.art, ascii_only=session.ascii_only, color=session.color))
    click.echo("")
    click.echo(_render_tips(session))
    click.echo("")


def _render_themes_gallery(session: StudioSession) -> str:
    th = session.theme
    ic = session.icons
    c = session.color
    rows = []
    for name in THEME_ORDER:
        t = THEMES[name]
        active = f"{ic.ok} " if name == session.theme_name else "  "
        swatch = theme_swatch(t, ascii_only=session.ascii_only, color=c, width=20)
        rows.append(
            [
                f"{active}{fg_bold(t.primary_rgb, name, c)}",
                swatch,
                t.default_art,
                t.description,
            ]
        )
    lines = render_table(["Theme", "Gradient Swatch", "Default Art", "Description"], rows, th, ascii_only=session.ascii_only, color=c)
    lines.append("")
    lines.append(fg(th.muted_rgb, f"Switch with: burgq --theme <name>   or inside studio: /theme <name>   {ic.bullet}   --ascii for pure 7-bit ASCII", c))
    return render_panel(f"{ic.theme} {PUBLISHER} {ic.bullet} BurgQ Color Schemes", lines, th, ascii_only=session.ascii_only, color=c)


def _render_info_card(session: StudioSession, data: dict[str, Any]) -> str:
    th = session.theme
    ic = session.icons
    c = session.color
    prov = data["provenance"]
    ri = prov["rust_core"]
    meta_lines = [
        f"{ic.quantum} {fg_bold(th.primary_rgb, 'Framework', c)}:   BURG Q v{data['version']}",
        f"{ic.lock} {fg_bold(th.primary_rgb, 'Publisher', c)}:   {PUBLISHER}",
        f"{ic.spark} {fg_bold(th.primary_rgb, 'Repository', c)}:  {GITHUB_REPO_URL}",
        f"{ic.spark} {fg_bold(th.primary_rgb, 'Python', c)}:      {prov['python_version']} ({prov['platform']})",
        f"{ic.circuit} {fg_bold(th.primary_rgb, 'Rust Core', c)}:   v{ri.get('crate_version')} | {ri.get('crate_count', 13)} crates | {ri.get('rayon_threads')} threads",
        f"{ic.circuit} {fg_bold(th.primary_rgb, 'Sim Limits', c)}:  SV {ri.get('max_simulator_qubits')}q / MPS {ri.get('max_mps_qubits', 256)}q / Cliff {ri.get('max_clifford_qubits', 4096)}q",
        f"{ic.backend} {fg_bold(th.primary_rgb, 'Backends', c)}:    {len(data['backends'])} registered",
    ]
    lines = attach_mini_icon(meta_lines, th, ascii_only=session.ascii_only, color=c)
    lines.extend(["", fg_bold(th.secondary_rgb, "Installed Packages:", c)])
    pkg_rows = [[k, str(v)] for k, v in prov["packages"].items()]
    lines.extend(render_table(["Package", "Version"], pkg_rows, th, ascii_only=session.ascii_only, color=c))
    return render_panel(f"{ic.quantum} BURG Q Runtime Info", lines, th, ascii_only=session.ascii_only, color=c)


def _collect_doctor_checks() -> tuple[bool, dict[str, dict[str, object]]]:
    from burgq.backends import AzureQuantumBackend, IBMQuantumBackend, get_backend
    from burgq.compiler import build_circuit_spec
    from burgq.errors import BackendUnavailableError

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
        import torch

        dev = f"CUDA ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else "CPU"
        checks["pytorch"] = {"ok": True, "optional": True, "detail": f"v{torch.__version__.split('+')[0]} | {dev}"}
    except ImportError:
        checks["pytorch"] = {
            "ok": True,
            "optional": True,
            "installed": False,
            "detail": 'Not installed (optional: pip install "burgq[torch]")',
        }

    try:
        c = build_circuit_spec("variational", qubits=2, n_layers=1)
        q_res = get_backend("qsharp").execute_batch_forward(c, [[0.2, -0.3]], [0.1] * c.num_weights, shots=None)
        checks["qsharp_simulator"] = {"ok": True, "optional": True, "sample_output": q_res.expectations[0]}
    except BackendUnavailableError as exc:
        checks["qsharp_simulator"] = {
            "ok": True,
            "optional": True,
            "installed": False,
            "detail": 'Not installed (optional: pip install "burgq[qsharp]")',
            "error": str(exc),
        }
    except Exception as exc:
        is_missing = "not installed" in str(exc).lower()
        checks["qsharp_simulator"] = {
            "ok": is_missing,
            "optional": True,
            "installed": not is_missing,
            "detail": 'Not installed (optional: pip install "burgq[qsharp]")' if is_missing else str(exc),
            "error": str(exc),
        }

    try:
        from burgq.backends.qsharp_backend import QSharpBackend

        c = build_circuit_spec("variational", qubits=2, n_layers=1)
        ir = QSharpBackend().compile_qir(c, [0.2, -0.3], [0.1] * c.num_weights, target_profile="base")
        checks["qir_compiler"] = {"ok": "__quantum__qis__" in ir, "optional": True, "ir_bytes": len(ir.encode("utf-8"))}
    except BackendUnavailableError as exc:
        checks["qir_compiler"] = {
            "ok": True,
            "optional": True,
            "installed": False,
            "detail": 'Not installed (optional: pip install "burgq[qsharp]")',
            "error": str(exc),
        }
    except Exception as exc:
        is_missing = "not installed" in str(exc).lower()
        checks["qir_compiler"] = {
            "ok": is_missing,
            "optional": True,
            "installed": not is_missing,
            "detail": 'Not installed (optional: pip install "burgq[qsharp]")' if is_missing else str(exc),
            "error": str(exc),
        }

    ibm_auth = IBMQuantumBackend().check_credentials()
    azure_auth = AzureQuantumBackend().check_credentials()
    checks["ibm_credentials"] = {"ok": True, **ibm_auth.to_dict()}
    checks["azure_credentials"] = {"ok": True, **azure_auth.to_dict()}

    all_ok = bool(checks["rust_core"]["ok"]) and bool(checks["rust_simulator"]["ok"])
    return all_ok, checks


def _render_doctor_card(session: StudioSession, all_ok: bool, checks: dict[str, dict[str, object]]) -> str:
    th = session.theme
    ic = session.icons
    c = session.color
    rows: list[list[str]] = []
    for name, detail in checks.items():
        if name in ("ibm_credentials", "azure_credentials"):
            auth = bool(detail.get("authenticated"))
            status = fg_bold(th.success_rgb, f"{ic.ok} AUTH", c) if auth else fg_bold(th.warning_rgb, f"{ic.warn} OFFLINE", c)
            summary = "Authenticated" if auth else "No credentials (honestly blocked for live QPU)"
        elif detail.get("optional") and detail.get("installed") is False:
            status = fg(th.muted_rgb, f"{ic.bullet} OPTIONAL", c)
            summary = str(detail.get("detail", "Optional extra not installed"))
        elif detail["ok"]:
            status = fg_bold(th.success_rgb, f"{ic.ok} PASS", c)
            if name == "rust_core":
                d = detail["details"]
                summary = f"v{d['crate_version']} | {d.get('crate_count', 13)} crates | {d['rayon_threads']} threads | SV {d['max_simulator_qubits']}q"  # type: ignore[index]
            elif name == "pytorch":
                summary = str(detail.get("detail", "Installed"))
            elif name == "qir_compiler":
                summary = f"Base Profile LLVM IR ({detail['ir_bytes']} bytes)"
            else:
                outs = detail.get("sample_output", [])
                summary = f"sample={[round(float(x), 4) for x in outs]}"  # type: ignore[union-attr]
        else:
            status = fg_bold(th.error_rgb, f"{ic.err} FAIL", c)
            summary = str(detail.get("error", "error"))
        rows.append([status, name, summary])

    verdict = (
        fg_bold(th.success_rgb, f"{ic.ok} Local runtime healthy and ready.", c)
        if all_ok
        else fg_bold(th.error_rgb, f"{ic.err} One or more local checks failed.", c)
    )
    lines = attach_mini_icon(
        [
            fg_bold(th.primary_rgb, f"{PUBLISHER} // Runtime Health Check", c),
            fg(th.muted_rgb, GITHUB_REPO_URL, c),
            "",
            verdict,
        ],
        th,
        ascii_only=session.ascii_only,
        color=c,
    )
    lines.append("")
    lines.extend(render_table(["Status", "Subsystem", "Details"], rows, th, ascii_only=session.ascii_only, color=c))
    return render_panel(f"{ic.spark} BURG Q Doctor", lines, th, ascii_only=session.ascii_only, color=c)


def _render_memory_card(session: StudioSession, stats: dict[str, Any], sizing: list[dict[str, Any]]) -> str:
    th = session.theme
    ic = session.icons
    c = session.color
    max_mb = stats["max_budget_mb"]
    peak_mb = stats["peak_mb"]
    rows = [
        [
            f"{r['qubits']}q",
            f"{r['statevector_mb']:.4f} MB",
            f"{r['adjoint_4buf_mb']:.4f} MB",
            f"{r['density_matrix_mb']:.4f} MB" if r["density_matrix_mb"] is not None else "trajectory",
        ]
        for r in sizing
    ]
    lines = attach_mini_icon(
        [
            fg_bold(th.primary_rgb, f"{PUBLISHER} // Memory Arena", c),
            f"Budget: {fg_bold(th.primary_rgb, f'{max_mb:.1f} MB', c)}",
            f"Peak:   {fg(th.accent_rgb, f'{peak_mb:.3f} MB', c)}",
            f"Pool reuses: {stats['pooled_reuses']}",
            f"Cache: {stats['cache_entries']}/{stats['cache_capacity']} (hits={stats['cache_hits']})",
        ],
        th,
        ascii_only=session.ascii_only,
        color=c,
    )
    lines.append("")
    lines.extend(render_table(["Qubits", "Statevector", "Adjoint 4x", "Density Matrix"], rows, th, ascii_only=session.ascii_only, color=c))
    return render_panel(f"{ic.memory} BURG Q Memory Arena", lines, th, ascii_only=session.ascii_only, color=c)


def _render_circuit_card(session: StudioSession, circuit: str, qubits: int, layers: int) -> str:
    from burgq.compiler import build_circuit_spec, compile_circuit

    th = session.theme
    ic = session.icons
    c = session.color
    spec = build_circuit_spec(circuit, qubits=qubits, n_layers=layers)
    art = compile_circuit(spec, optimize=False)
    lines = [
        f"Template: {fg_bold(th.primary_rgb, circuit, c)}  {ic.bullet}  "
        f"Qubits: {qubits}  {ic.bullet}  Layers: {layers}  {ic.bullet}  "
        f"Inputs: {spec.num_inputs}  {ic.bullet}  Weights: {spec.num_weights}  {ic.bullet}  "
        f"Depth: {art.circuit.depth}",
        "",
    ]
    lines.extend(render_circuit_ascii(spec, th, ascii_only=session.ascii_only, color=c))
    return render_panel(f"{ic.circuit} Quantum Circuit Diagram", lines, th, ascii_only=session.ascii_only, color=c)


def _render_simulate_card(session: StudioSession, res: Any, spec: Any) -> str:
    th = session.theme
    ic = session.icons
    c = session.color
    obs_names = [o["name"] for o in spec.observables_as_dicts()]
    vals = res.expectations[0]
    lines = [
        f"Backend: {fg_bold(th.secondary_rgb, res.backend_name, c)}  {ic.bullet}  "
        f"Depth: {res.circuit_depth}  {ic.bullet}  "
        f"2Q Gates: {res.two_qubit_gates}  {ic.bullet}  "
        f"Shots: {res.total_shots if res.total_shots else 'exact'}  {ic.bullet}  "
        f"Time: {res.execution_time_us / 1000.0:.2f} ms",
        "",
    ]
    lines.extend(render_expval_bars(obs_names, vals, th, ascii_only=session.ascii_only, color=c))
    return render_panel(f"{ic.quantum} Simulation Output", lines, th, ascii_only=session.ascii_only, color=c)


def _render_grad_card(session: StudioSession, report: dict[str, Any]) -> str:
    th = session.theme
    ic = session.icons
    c = session.color
    badge = fg_bold(th.success_rgb, f"{ic.ok} PASSED", c) if report["passed"] else fg_bold(th.error_rgb, f"{ic.err} FAILED", c)
    w_err = report["max_weight_error"]
    i_err = report["max_input_error"]
    lines = [
        f"Status: {badge}   {ic.bullet}   Method: {report['gradient_method']}   {ic.bullet}   Backend: {report['backend']}",
        f"Max Weight Error: {fg(th.primary_rgb, f'{w_err:.3e}', c)}   (tol={report['tolerance']:.1e})",
        f"Max Input Error:  {fg(th.primary_rgb, f'{i_err:.3e}', c)}   (eps={report['epsilon']:.1e})",
    ]
    return render_panel(f"{ic.grad} Gradient Verification", lines, th, ascii_only=session.ascii_only, color=c)


def _render_ckpt_card(session: StudioSession, info: dict[str, Any]) -> str:
    th = session.theme
    ic = session.icons
    c = session.color
    meta = info.get("metadata", {})
    lines = [
        f"{ic.lock} {fg_bold(th.success_rgb, 'SHA-256 VERIFIED', c)}: {info['sha256']}",
        f"Format: {info.get('format', 'BQCKPT02')}  {ic.bullet}  Epoch: {meta.get('epoch')}  {ic.bullet}  Tensors: {info.get('num_tensors', len(info.get('buffers', {})))}",
        f"Metrics: {json.dumps(meta.get('metrics', {}))}",
    ]
    return render_panel(f"{ic.lock} Checkpoint Inspection", lines, th, ascii_only=session.ascii_only, color=c)


def _render_jobs_card(session: StudioSession, jobs: list[dict[str, Any]], db_path: str) -> str:
    th = session.theme
    ic = session.icons
    c = session.color
    if not jobs:
        lines = [
            fg(th.muted_rgb, f"No cloud QPU jobs recorded in ledger: {db_path}", c),
            fg(th.muted_rgb, "Jobs submitted via IBMQuantumBackend / AzureQuantumBackend appear here.", c),
        ]
        return render_panel(f"{ic.backend} BURG Q Job Ledger", lines, th, ascii_only=session.ascii_only, color=c)
    rows = [
        [
            str(j.get("job_id", ""))[:18],
            str(j.get("provider", "")),
            str(j.get("target", "")),
            str(j.get("shots", "")),
            str(j.get("status", "")),
        ]
        for j in jobs
    ]
    lines = render_table(["Job ID", "Provider", "Target", "Shots", "Status"], rows, th, ascii_only=session.ascii_only, color=c)
    lines.append("")
    lines.append(fg(th.muted_rgb, f"Ledger DB: {db_path}", c))
    return render_panel(f"{ic.backend} BURG Q Job Ledger", lines, th, ascii_only=session.ascii_only, color=c)


def _run_train_with_ui(
    session: StudioSession,
    *,
    dataset: str = "moons",
    epochs: int = 12,
    qubits: int | None = None,
    backend: str | None = None,
    seed: int = 42,
    checkpoint_dir: str | None = None,
) -> dict[str, float]:
    from burgq import HybridModel, Trainer, data, layers

    nq = qubits if qubits is not None else session.qubits
    bk = backend if backend is not None else session.backend
    if dataset == "moons":
        tr, te = data.make_quantum_moons(seed=seed)
        n_classes = 2
    elif dataset == "iris":
        tr, te = data.load_iris_dataset(seed=seed)
        n_classes = 3
    else:
        tr, te = data.make_parity_dataset(n_bits=nq, seed=seed)
        n_classes = 2

    th = session.theme
    ic = session.icons
    c = session.color
    model = HybridModel(
        classical=layers.Dense(nq, activation="tanh"),
        quantum=layers.QuantumLayer(qubits=nq, circuit=session.circuit, n_layers=session.layers, backend=bk, seed=seed),
        output=layers.Dense(n_classes),
    )
    trainer = Trainer(model=model, optimizer="adam", learning_rate=0.05, seed=seed, verbose=False)
    history = trainer.fit(tr, val_data=te, epochs=epochs, batch_size=32, checkpoint_dir=checkpoint_dir)
    final = trainer.evaluate(te)

    losses = [h.train_loss for h in history]
    val_accs = [float(h.val_acc) for h in history if h.val_acc is not None]
    total_circs = sum(h.forward_circuits + h.backward_circuits for h in history)
    total_s = sum(h.wall_time_s for h in history)

    final_loss = float(final["loss"])
    final_acc = float(final.get("accuracy", 0.0))
    lines = [
        f"Dataset: {fg_bold(th.primary_rgb, dataset, c)}  {ic.bullet}  Qubits: {nq}  {ic.bullet}  Backend: {bk}  {ic.bullet}  Epochs: {epochs}",
        f"Loss Curve: {fg(th.accent_rgb, render_sparkline(losses, ascii_only=session.ascii_only), c)}  ({losses[0]:.4f} {ic.arrow} {losses[-1]:.4f})",
    ]
    if val_accs:
        lines.append(
            f"Val Acc:    {fg(th.success_rgb, render_sparkline(val_accs, ascii_only=session.ascii_only), c)}  ({val_accs[0]:.3f} {ic.arrow} {val_accs[-1]:.3f})"
        )
    lines.extend(
        [
            "",
            f"Final Test Loss: {fg_bold(th.primary_rgb, f'{final_loss:.4f}', c)}  {ic.bullet}  "
            f"Accuracy: {fg_bold(th.success_rgb, f'{final_acc:.3f}', c)}  {ic.bullet}  "
            f"Macro F1: {final.get('macro_f1', 0.0):.3f}",
            f"Circuits: {total_circs}  {ic.bullet}  Wall Time: {total_s:.2f} s",
        ]
    )
    click.echo(render_panel(f"{ic.spark} Hybrid Training Summary", lines, th, ascii_only=session.ascii_only, color=c))
    return final


def _render_studio_help(session: StudioSession) -> str:
    th = session.theme
    ic = session.icons
    c = session.color
    rows = [
        [fg(th.accent_rgb, "/help", c), "Show this command guide"],
        [fg(th.accent_rgb, "/theme [name]", c), f"Show swatches or switch palette ({', '.join(THEME_ORDER)})"],
        [fg(th.accent_rgb, "/art [burgq|icon|wordmark|gemini|network|both]", c), "Switch or preview banner ASCII artwork"],
        [fg(th.accent_rgb, "/icon [full|mini]", c), "Render the official Obscuro Studio BurgQ pixel bug icon"],
        [fg(th.accent_rgb, "/ascii [on|off]", c), "Toggle pure 7-bit ASCII vs Unicode icons & borders"],
        [fg(th.accent_rgb, "/use key=val ...", c), "Set qubits, layers, circuit, backend, gradient, or shots"],
        [fg(th.accent_rgb, "/circuit [tpl] [q] [L]", c), "Draw color-coded ASCII quantum circuit diagram"],
        [fg(th.accent_rgb, "/simulate [shots]", c), "Run active circuit & render signed expectation bars"],
        [fg(th.accent_rgb, "/verify-gradients", c), "Verify analytical gradients vs finite differences"],
        [fg(th.accent_rgb, "/compile [mlir|bhir|openqasm3]", c), "Emit BHIR, MLIR dialect, or OpenQASM 3.0"],
        [fg(th.accent_rgb, "/qir [base|adaptive_ri]", c), "Compile active circuit through Q# to QIR LLVM IR"],
        [fg(th.accent_rgb, "/train [moons|iris|parity] [ep]", c), "Train a hybrid model with sparkline telemetry"],
        [fg(th.accent_rgb, "/info | /doctor | /memory | /jobs", c), "Inspect runtime, health, RAM arena, and QPU jobs"],
        [fg(th.accent_rgb, "/clear | /quit", c), "Redraw welcome screen or exit BURG Q Studio"],
    ]
    lines = render_table(["Command", "Description"], rows, th, ascii_only=session.ascii_only, color=c)
    lines.append("")
    lines.append(fg(th.muted_rgb, f"Tip: Press Ctrl+T at any prompt to cycle color schemes live {ic.bullet} Tab completes /commands.", c))
    return render_panel(f"{ic.quantum} BURG Q Studio Commands", lines, th, ascii_only=session.ascii_only, color=c)


def _handle_slash_command(session: StudioSession, raw: str) -> bool:
    """Execute one slash command inside BURG Q Studio. Returns False to exit."""
    th = session.theme
    ic = session.icons
    c = session.color
    text = raw.strip()
    if not text:
        return True
    try:
        parts = shlex.split(text)
    except ValueError as exc:
        click.echo(fg(th.error_rgb, f"{ic.err} Parse error: {exc}", c))
        return True
    cmd = parts[0].lower()
    if not cmd.startswith("/"):
        cmd = "/" + cmd
    args = parts[1:]

    try:
        if cmd in ("/quit", "/exit", "/q"):
            click.echo(fg(th.muted_rgb, f"{ic.quantum} Exiting BURG Q Studio.", c))
            return False
        if cmd == "/help":
            click.echo(_render_studio_help(session))
        elif cmd == "/clear":
            if sys.stdout.isatty():
                click.clear()
            _render_welcome(session)
        elif cmd == "/theme":
            if not args:
                click.echo(_render_themes_gallery(session))
            else:
                new_th = get_theme(args[0])
                session.theme_name = new_th.name
                click.echo(
                    f"{fg_bold(new_th.success_rgb, get_icons(session.ascii_only).ok, c)} "
                    f"Switched theme to {gradient_text(new_th.label, new_th.gradient_stops, c, is_bold=True)} "
                    f"{theme_swatch(new_th, ascii_only=session.ascii_only, color=c, width=16)}"
                )
        elif cmd == "/art":
            mode = args[0].lower() if args else "auto"
            if mode not in ("auto", "burgq", "icon", "wordmark", "gemini", "network", "both"):
                raise ValueError("Use: /art auto|burgq|icon|wordmark|gemini|network|both")
            if mode != "both":
                session.art = mode
            click.echo(render_banner(session.theme, art=mode, ascii_only=session.ascii_only, color=c))
        elif cmd == "/icon":
            mini = bool(args and args[0].lower() == "mini")
            click.echo(render_burgq_icon(session.theme, mini=mini, ascii_only=session.ascii_only, color=c))
        elif cmd == "/ascii":
            if args and args[0].lower() in ("on", "true", "1"):
                session.ascii_only = True
            elif args and args[0].lower() in ("off", "false", "0"):
                session.ascii_only = False
            else:
                session.ascii_only = not session.ascii_only
            new_ic = session.icons
            state = "ASCII-only" if session.ascii_only else "Unicode"
            click.echo(fg(th.primary_rgb, f"{new_ic.ok} Icon & border mode set to {state}.", c))
        elif cmd == "/use":
            if not args:
                click.echo(
                    f"Active: qubits={session.qubits} layers={session.layers} circuit={session.circuit} "
                    f"backend={session.backend} gradient={session.gradient} shots={session.shots}"
                )
            else:
                for kv in args:
                    if "=" not in kv:
                        raise ValueError(f"Expected key=value, got '{kv}'")
                    k, v = kv.split("=", 1)
                    k = k.lower().strip()
                    if k == "qubits":
                        session.qubits = max(1, int(v))
                    elif k == "layers":
                        session.layers = max(1, int(v))
                    elif k == "circuit":
                        session.circuit = v
                    elif k == "backend":
                        session.backend = v
                    elif k == "gradient":
                        session.gradient = v
                    elif k == "shots":
                        session.shots = None if v.lower() in ("none", "exact", "0") else int(v)
                    else:
                        raise ValueError(f"Unknown setting '{k}'. Valid: qubits, layers, circuit, backend, gradient, shots.")
                click.echo(fg(th.success_rgb, f"{ic.ok} Updated: qubits={session.qubits}, layers={session.layers}, circuit={session.circuit}, backend={session.backend}, shots={session.shots}", c))
        elif cmd == "/info":
            from burgq import __version__
            from burgq.backends import list_backends
            from burgq.config import ProvenanceRecord

            prov = ProvenanceRecord.capture()
            data = {"framework": "BURG Q", "version": __version__, "backends": list_backends(), "provenance": prov.to_dict()}
            click.echo(_render_info_card(session, data))
        elif cmd == "/doctor":
            all_ok, checks = _collect_doctor_checks()
            click.echo(_render_doctor_card(session, all_ok, checks))
        elif cmd == "/dist-doctor":
            info = _collect_dist_doctor()
            click.echo(json.dumps(info, indent=2))
        elif cmd == "/memory":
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
            click.echo(_render_memory_card(session, stats, sizing))
        elif cmd == "/jobs":
            from burgq.backends.ledger import JobLedger

            limit = int(args[0]) if args else 10
            ledger = JobLedger()
            click.echo(_render_jobs_card(session, ledger.list_jobs(limit=limit), str(ledger.db_path)))
        elif cmd == "/circuit":
            tpl = args[0] if len(args) >= 1 else session.circuit
            nq = int(args[1]) if len(args) >= 2 else session.qubits
            nl = int(args[2]) if len(args) >= 3 else session.layers
            click.echo(_render_circuit_card(session, tpl, nq, nl))
        elif cmd == "/simulate":
            from burgq.backends import get_backend
            from burgq.compiler import build_circuit_spec

            shots = int(args[0]) if args else session.shots
            spec = build_circuit_spec(session.circuit, qubits=session.qubits, n_layers=session.layers)
            bk = get_backend(session.backend)
            inputs = [[0.25 * (i + 1) for i in range(spec.num_inputs)]]
            weights = [0.15 * (i + 1) for i in range(spec.num_weights)]
            res = bk.execute_batch_forward(spec, inputs, weights, shots=shots, seed=42)
            click.echo(_render_simulate_card(session, res, spec))
        elif cmd == "/verify-gradients":
            from burgq.layers import QuantumLayer
            from burgq.training.gradients import verify_layer_gradients

            grad_m = "adjoint" if session.gradient == "auto" else session.gradient
            layer = QuantumLayer(
                qubits=min(session.qubits, 4),
                circuit=session.circuit,
                n_layers=session.layers,
                gradient=grad_m,
                backend=session.backend,
                auto_project_inputs=False,
            )
            rep = verify_layer_gradients(layer, atol=1e-5)
            click.echo(_render_grad_card(session, rep))
        elif cmd == "/compile":
            from burgq.compiler import build_circuit_spec, compile_circuit

            fmt = args[0].lower() if args else "mlir"
            spec = build_circuit_spec(session.circuit, qubits=session.qubits, n_layers=session.layers)
            art = compile_circuit(spec, gradient_method=session.gradient, backend_name=session.backend)
            raw_ir = art.mlir_text if fmt == "mlir" else art.bhir_json if fmt == "bhir" else art.to_openqasm3([0.1] * spec.num_inputs, [0.2] * spec.num_weights)
            click.echo(render_panel(f"{ic.circuit} Compiled {fmt.upper()}", raw_ir.splitlines()[:32], th, ascii_only=session.ascii_only, color=c))
        elif cmd == "/qir":
            from burgq.backends.qsharp_backend import QSharpBackend
            from burgq.compiler import build_circuit_spec

            profile = args[0].lower() if args else "base"
            spec = build_circuit_spec(session.circuit, qubits=session.qubits, n_layers=session.layers)
            ir = QSharpBackend().compile_qir(spec, [0.2 * (i + 1) for i in range(spec.num_inputs)], [0.1 * (i + 1) for i in range(spec.num_weights)], target_profile=profile)
            ir_lines = ir.splitlines()
            preview = ir_lines[:24] + ([fg(th.muted_rgb, f"... ({len(ir_lines) - 24} more lines)", c)] if len(ir_lines) > 24 else [])
            click.echo(render_panel(f"{ic.quantum} QIR LLVM IR ({profile}, {len(ir.encode('utf-8'))} bytes)", preview, th, ascii_only=session.ascii_only, color=c))
        elif cmd == "/train":
            ds = args[0].lower() if len(args) >= 1 else "moons"
            ep = int(args[1]) if len(args) >= 2 else 10
            _run_train_with_ui(session, dataset=ds, epochs=ep)
        else:
            click.echo(fg(th.warning_rgb, f"{ic.warn} Unknown command '{cmd}'. Type /help for available commands.", c))
    except Exception as exc:
        click.echo(fg(th.error_rgb, f"{ic.err} {exc}", c))
    return True


def run_interactive_shell(session: StudioSession) -> None:
    """Launch the interactive BURG Q Studio REPL."""
    _render_welcome(session)
    rust_info = _rust_info_safe()
    while True:
        budget_mb = _memory_budget_safe()
        raw = read_framed_input(session, rust_info, budget_mb)
        if raw is None:
            break
        if not _handle_slash_command(session, raw):
            break


@click.group(invoke_without_command=True)
@click.version_option(version=_BURGQ_VERSION, prog_name="BURG Q (Obscuro Studio)")
@click.option("--theme", type=click.Choice(THEME_ORDER, case_sensitive=False), default=None, help="Color scheme for banners, icons, and panels.")
@click.option("--art", type=click.Choice(["auto", "burgq", "icon", "wordmark", "gemini", "network"], case_sensitive=False), default="auto", help="Banner artwork style.")
@click.option("--ascii", "ascii_only", is_flag=True, help="Use pure 7-bit ASCII icons, borders, and banners.")
@click.option("--no-color", is_flag=True, help="Disable ANSI color escapes.")
@click.pass_context
def main(ctx: click.Context, theme: str | None, art: str, ascii_only: bool, no_color: bool) -> None:
    """Obscuro Studio BurgQ — Interactive Hybrid Quantum-Classical AI Studio CLI."""
    session = _build_session(theme=theme, art=art.lower(), ascii_only=ascii_only, no_color=no_color)
    ctx.obj = session
    if ctx.invoked_subcommand is None:
        if sys.stdin.isatty() and sys.stdout.isatty():
            run_interactive_shell(session)
        else:
            _render_welcome(session)
            click.echo(_render_studio_help(session))


@main.command()
@click.pass_context
def shell(ctx: click.Context) -> None:
    """Launch the interactive BURG Q Studio REPL."""
    run_interactive_shell(_get_session(ctx))


@main.command()
@click.pass_context
def themes(ctx: click.Context) -> None:
    """Preview all 6 BURG Q color schemes with gradient swatches."""
    click.echo(_render_themes_gallery(_get_session(ctx)))


@main.command()
@click.option("--style", type=click.Choice(["auto", "burgq", "icon", "wordmark", "gemini", "network", "both"], case_sensitive=False), default="auto", show_default=True)
@click.pass_context
def banner(ctx: click.Context, style: str) -> None:
    """Render the official Obscuro Studio BurgQ ASCII/Unicode banner or poster."""
    session = _get_session(ctx)
    art_mode = session.art if style.lower() == "auto" else style.lower()
    click.echo(render_banner(session.theme, art=art_mode, ascii_only=session.ascii_only, color=session.color))


@main.command()
@click.option("--mini", is_flag=True, help="Render the compact 14-column bug icon.")
@click.pass_context
def icon(ctx: click.Context, mini: bool) -> None:
    """Render the official Obscuro Studio pixel-art BurgQ bug icon."""
    session = _get_session(ctx)
    click.echo(render_burgq_icon(session.theme, mini=mini, ascii_only=session.ascii_only, color=session.color))


@main.command("circuit")
@click.option("--circuit", "circuit_name", default="variational", show_default=True)
@click.option("--qubits", default=4, type=click.IntRange(1, 256), show_default=True)
@click.option("--layers", default=1, type=click.IntRange(1, 256), show_default=True)
@click.pass_context
def circuit_cmd(ctx: click.Context, circuit_name: str, qubits: int, layers: int) -> None:
    """Draw a color-coded multi-wire ASCII/Unicode quantum circuit diagram."""
    click.echo(_render_circuit_card(_get_session(ctx), circuit_name, qubits, layers))


@main.command()
@click.option("--json-out", is_flag=True, help="Emit output as JSON.")
@click.pass_context
def info(ctx: click.Context, json_out: bool) -> None:
    """Show BURG Q runtime, Rust core, and Python package provenance."""
    from burgq import __version__
    from burgq.backends import list_backends
    from burgq.config import ProvenanceRecord

    prov = ProvenanceRecord.capture()

    data = {
        "framework": "BURG Q",
        "version": __version__,
        "backends": list_backends(),
        "provenance": prov.to_dict(),
    }
    if json_out:
        click.echo(json.dumps(data, indent=2))
    else:
        click.echo(_render_info_card(_get_session(ctx), data))


@main.command()
@click.option("--json-out", is_flag=True, help="Emit output as JSON.")
@click.pass_context
def doctor(ctx: click.Context, json_out: bool) -> None:
    """Run health checks across Rust core, Q# runtime, Qiskit, and hardware credentials."""
    all_ok, checks = _collect_doctor_checks()
    if json_out:
        click.echo(json.dumps({"healthy": all_ok, "checks": checks}, indent=2))
    else:
        click.echo(_render_doctor_card(_get_session(ctx), all_ok, checks))
    if not all_ok:
        sys.exit(1)


@main.command("compile")
@click.option("--circuit", default="variational", show_default=True)
@click.option("--qubits", default=4, type=click.IntRange(1, 256), show_default=True)
@click.option("--layers", default=2, type=click.IntRange(1, 256), show_default=True)
@click.option("--backend", default="rust_simulator", show_default=True)
@click.option("--gradient", default="auto", show_default=True)
@click.option("--format", "fmt", default="mlir", type=click.Choice(["mlir", "bhir", "openqasm3"]), show_default=True)
def compile_cmd(circuit: str, qubits: int, layers: int, backend: str, gradient: str, fmt: str) -> None:
    """Compile and optimize a parameterized circuit template to MLIR, BHIR JSON, or OpenQASM 3.0."""
    from burgq.compiler import build_circuit_spec, compile_circuit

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
@click.option("--qubits", default=4, type=click.IntRange(1, 256), show_default=True)
@click.option("--layers", default=1, type=click.IntRange(1, 256), show_default=True)
@click.option("--backend", default="rust_simulator", show_default=True)
@click.option("--shots", default=None, type=click.IntRange(1))
@click.option("--seed", default=42, type=int, show_default=True)
@click.option("--pretty", is_flag=True, help="Render themed panel with signed expectation bars.")
@click.pass_context
def simulate(ctx: click.Context, circuit: str, qubits: int, layers: int, backend: str, shots: int | None, seed: int, pretty: bool) -> None:
    """Execute a circuit simulation and print expectation values & telemetry."""
    from burgq.backends import get_backend
    from burgq.compiler import build_circuit_spec

    spec = build_circuit_spec(circuit, qubits=qubits, n_layers=layers)
    bk = get_backend(backend)
    inputs = [[0.25 * (i + 1) for i in range(spec.num_inputs)]]
    weights = [0.15 * (i + 1) for i in range(spec.num_weights)]
    res = bk.execute_batch_forward(spec, inputs, weights, shots=shots, seed=seed)
    if pretty:
        click.echo(_render_simulate_card(_get_session(ctx), res, spec))
    else:
        click.echo(json.dumps(res.to_dict(), indent=2))


@main.command()
@click.option("--circuit", default="variational", show_default=True)
@click.option("--qubits", default=4, type=click.IntRange(1, 20), show_default=True)
@click.option("--layers", default=1, type=click.IntRange(1, 256), show_default=True)
@click.option("--profile", default="base", type=click.Choice(["base", "adaptive_ri", "adaptive_rif"]), show_default=True)
def qir(circuit: str, qubits: int, layers: int, profile: str) -> None:
    """Compile a BURG Q circuit through Q# to authentic QIR LLVM IR."""
    from burgq.backends.qsharp_backend import QSharpBackend
    from burgq.compiler import build_circuit_spec

    spec = build_circuit_spec(circuit, qubits=qubits, n_layers=layers)
    inputs = [0.2 * (i + 1) for i in range(spec.num_inputs)]
    weights = [0.1 * (i + 1) for i in range(spec.num_weights)]
    ir = QSharpBackend().compile_qir(spec, inputs, weights, target_profile=profile)
    click.echo(ir)


@main.command("verify-gradients")
@click.option("--qubits", default=3, type=click.IntRange(1, 26), show_default=True)
@click.option("--circuit", default="strongly_entangling", show_default=True)
@click.option("--layers", default=1, type=click.IntRange(1, 64), show_default=True)
@click.option("--gradient", default="adjoint", show_default=True)
@click.option("--backend", default="rust_simulator", show_default=True)
@click.option("--tol", default=1e-5, type=click.FloatRange(min=1e-12), show_default=True)
@click.option("--pretty", is_flag=True, help="Render themed gradient verification card.")
@click.pass_context
def verify_gradients_cmd(
    ctx: click.Context, qubits: int, circuit: str, layers: int, gradient: str, backend: str, tol: float, pretty: bool
) -> None:
    """Compare analytical quantum gradients against central finite differences."""
    _require_torch("verify-gradients")
    from burgq.layers import QuantumLayer
    from burgq.training.gradients import verify_layer_gradients

    layer = QuantumLayer(
        qubits=qubits,
        circuit=circuit,
        n_layers=layers,
        gradient=gradient,
        backend=backend,
        auto_project_inputs=False,
    )
    report = verify_layer_gradients(layer, atol=tol)
    if pretty:
        click.echo(_render_grad_card(_get_session(ctx), report))
    else:
        click.echo(json.dumps(report, indent=2))
    if not report["passed"]:
        sys.exit(1)


@main.command()
@click.option("--recipe", default=None, type=click.Path(exists=True), help="Run a declarative YAML recipe.")
@click.option("--set", "overrides", multiple=True, help="Override recipe key=value (repeatable).")
@click.option("--dataset", default="moons", type=click.Choice(["moons", "iris", "parity"]), show_default=True)
@click.option("--epochs", default=15, type=click.IntRange(1), show_default=True)
@click.option("--qubits", default=4, type=click.IntRange(1, 26), show_default=True)
@click.option("--backend", default="rust_simulator", show_default=True)
@click.option("--seed", default=42, type=int, show_default=True)
@click.option("--checkpoint-dir", default=None, type=str)
@click.option("--json-out", is_flag=True, help="Emit final metrics as JSON.")
@click.pass_context
def train(
    ctx: click.Context,
    recipe: str | None,
    overrides: tuple[str, ...],
    dataset: str,
    epochs: int,
    qubits: int,
    backend: str,
    seed: int,
    checkpoint_dir: str | None,
    json_out: bool,
) -> None:
    """Train a hybrid classifier or execute a declarative YAML v3 recipe."""
    _require_torch("train")
    if recipe is not None:
        from burgq.recipes import run_recipe

        result = run_recipe(recipe, overrides=overrides)
        click.echo(json.dumps(result, indent=2))
        return
    if json_out:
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
        click.echo(json.dumps(trainer.evaluate(te), indent=2))
    else:
        _run_train_with_ui(
            _get_session(ctx),
            dataset=dataset,
            epochs=epochs,
            qubits=qubits,
            backend=backend,
            seed=seed,
            checkpoint_dir=checkpoint_dir,
        )


@main.command()
@click.option("--output-dir", default="benchmarks/results", show_default=True)
@click.option("--quick", is_flag=True, help="Run reduced benchmark configuration.")
@click.option("--script", "script_override", default=None, type=click.Path(exists=True, dir_okay=False), help="Explicit path to a trusted benchmark script.")
def benchmark(output_dir: str, quick: bool, script_override: str | None) -> None:
    """Run the reproducible BURG Q benchmark suite and write JSON + Markdown reports."""
    import importlib.util

    _require_torch("benchmark")
    if script_override is not None:
        script_path = Path(script_override).resolve()
    else:
        script_path = Path(__file__).resolve().parents[2] / "benchmarks" / "run_benchmarks.py"
    if not script_path.is_file():
        raise click.ClickException(
            f"Benchmark script not found at {script_path}. Pass --script /path/to/run_benchmarks.py explicitly."
        )
    spec = importlib.util.spec_from_file_location("burgq_benchmarks", script_path)
    if spec is None or spec.loader is None:
        raise click.ClickException(f"Unable to load benchmark module from {script_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    report = mod.run_all_benchmarks(output_dir=Path(output_dir), quick=quick)
    click.echo(f"Benchmark report written to {Path(output_dir) / 'latest_report.md'}")
    click.echo(json.dumps(report["summary"], indent=2))


@main.command("inspect-checkpoint")
@click.argument("path", type=click.Path(exists=True))
@click.option("--pubkey-hex", default=None, type=str, help="Expected 64-hex Ed25519 verifying key for BQCKPT03.")
@click.option("--pretty", is_flag=True, help="Render themed checkpoint verification card.")
@click.pass_context
def inspect_ckpt_cmd(ctx: click.Context, path: str, pubkey_hex: str | None, pretty: bool) -> None:
    """Cryptographically verify and inspect a BURG Q checkpoint file."""
    from burgq.training.checkpoints import inspect_checkpoint

    info = inspect_checkpoint(path, expected_pubkey_hex=pubkey_hex)
    if pretty:
        click.echo(_render_ckpt_card(_get_session(ctx), info))
    else:
        click.echo(json.dumps(info, indent=2))


@main.command("memory")
@click.option("--json-out", is_flag=True, help="Emit output as JSON.")
@click.pass_context
def memory_cmd(ctx: click.Context, json_out: bool) -> None:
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
        click.echo(_render_memory_card(_get_session(ctx), stats, sizing))


@main.command("jobs")
@click.option("--db-path", default=None, type=str, help="Custom SQLite JobLedger path.")
@click.option("--limit", default=20, type=click.IntRange(0), show_default=True, help="Maximum jobs to display.")
@click.option("--cancel", "cancel_id", default=None, type=str, help="Mark a recorded job ID as CANCELLED.")
@click.option("--json-out", is_flag=True, help="Emit output as JSON.")
@click.pass_context
def jobs_cmd(ctx: click.Context, db_path: str | None, limit: int, cancel_id: str | None, json_out: bool) -> None:
    """Inspect or cancel durable cloud QPU jobs in the SQLite WAL JobLedger."""
    from burgq.backends.ledger import JobLedger

    ledger = JobLedger(db_path=db_path)
    if cancel_id:
        ok = ledger.mark_cancelled(cancel_id)
        if json_out:
            click.echo(json.dumps({"job_id": cancel_id, "cancelled": ok}, indent=2))
            return
        if ok:
            click.echo(f"Marked job '{cancel_id}' as CANCELLED.")
        else:
            click.echo(f"Job '{cancel_id}' not found or not in SUBMITTED state.")
        return

    jobs = ledger.list_jobs(limit=limit)
    if json_out:
        click.echo(json.dumps({"db_path": str(ledger.db_path), "jobs": jobs}, indent=2))
    else:
        click.echo(_render_jobs_card(_get_session(ctx), jobs, str(ledger.db_path)))


def _collect_dist_doctor() -> dict[str, Any]:
    import importlib.util

    def _has(mod: str, *, require_origin: bool = False) -> bool:
        spec = importlib.util.find_spec(mod)
        if spec is None:
            return False
        if require_origin:
            return spec.origin is not None
        return spec.origin is not None or spec.submodule_search_locations is not None

    torch_info: dict[str, Any] = {"installed": _has("torch"), "cuda": False, "mps": False}
    if torch_info["installed"]:
        import torch

        torch_info["version"] = torch.__version__
        torch_info["cuda"] = bool(torch.cuda.is_available())
        torch_info["mps"] = bool(hasattr(torch.backends, "mps") and torch.backends.mps.is_available())
        torch_info["nccl"] = bool(torch.distributed.is_available() and torch.distributed.is_nccl_available())
    from burgq import _burgq_core

    return {
        "rust_core": dict(_burgq_core.rust_core_info()),
        "torch": torch_info,
        "extras": {
            "transformers": _has("transformers"),
            "datasets": _has("datasets"),
            "peft": _has("peft"),
            "bitsandbytes": _has("bitsandbytes"),
            "torchao": _has("torchao"),
            "triton": _has("triton"),
            "deepspeed": _has("deepspeed"),
            "jax": _has("jax"),
            "flax": _has("flax"),
            "keras": _has("keras"),
            "timm": _has("timm"),
            "onnx": _has("onnx"),
            "vllm": _has("vllm"),
            "lm_eval": _has("lm_eval"),
            "qdk": _has("qdk", require_origin=True),
            "qsharp": _has("qsharp", require_origin=True),
            "qiskit": _has("qiskit"),
        },
    }


@main.command("dist-doctor")
@click.option("--json-out", is_flag=True, help="Emit diagnostics as JSON.")
def dist_doctor_cmd(json_out: bool) -> None:
    """Inspect GPU, distributed, multi-framework, LLM, and quantum optional extras."""
    del json_out
    click.echo(json.dumps(_collect_dist_doctor(), indent=2))


@main.command("export")
@click.option("--format", "fmt", default="safetensors", show_default=True)
@click.option("--output", "output_path", required=True, type=click.Path())
@click.option("--qubits", default=2, type=click.IntRange(1, 256), show_default=True)
@click.option("--layers", default=1, type=click.IntRange(1, 256), show_default=True)
def export_cmd(fmt: str, output_path: str, qubits: int, layers: int) -> None:
    """Export a demo/checkpoint model or quantum circuit to SafeTensors, PEFT, GGUF, MLIR, OpenQASM 3, or QIR."""
    fmt_l = fmt.lower()
    if fmt_l in ("mlir", "bhir", "openqasm3", "qasm", "qir"):
        from burgq.compiler import build_circuit_spec, compile_circuit

        spec = build_circuit_spec("variational", qubits=qubits, n_layers=layers)
        art = compile_circuit(spec, backend_name="rust_simulator")
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        if fmt_l == "mlir":
            out.write_text(art.mlir_text, encoding="utf-8")
        elif fmt_l == "bhir":
            out.write_text(art.bhir_json, encoding="utf-8")
        elif fmt_l in ("openqasm3", "qasm"):
            out.write_text(art.to_openqasm3([0.0] * spec.num_inputs, [0.0] * spec.num_weights), encoding="utf-8")
        else:
            from burgq.backends.qsharp_backend import QSharpBackend

            ir = QSharpBackend().compile_qir(spec, [0.0] * spec.num_inputs, [0.0] * spec.num_weights, target_profile="base")
            out.write_text(ir, encoding="utf-8")
        click.echo(json.dumps({"format": fmt, "output": str(out), "exists": out.exists()}, indent=2))
        return

    _require_torch("export")
    from burgq.export import export_model
    from burgq.layers import QuantumLayer

    ql = QuantumLayer(qubits=qubits, circuit="variational", n_layers=layers, backend="rust_simulator")
    out = export_model(ql, output_path, format=fmt)
    click.echo(json.dumps({"format": fmt, "output": str(out), "exists": out.exists()}, indent=2))


@main.command("eval")
@click.option("--suite", default="quantum_diagnostics", show_default=True)
@click.option("--qubits", default=4, type=click.IntRange(1, 26), show_default=True)
def eval_cmd(suite: str, qubits: int) -> None:
    """Run quick BURG Q v3 evaluation diagnostics (quantum_diagnostics, perplexity)."""
    _require_torch("eval")
    from burgq import HybridModel, layers
    from burgq.eval import evaluate_quantum_diagnostics

    if suite == "quantum_diagnostics":
        model = HybridModel(
            classical=layers.Dense(qubits, in_features=2, activation="tanh"),
            quantum=layers.QuantumLayer(qubits=qubits, circuit="variational", n_layers=2, backend="rust_simulator"),
            output=layers.Dense(2, in_features=qubits),
        )
        click.echo(json.dumps(evaluate_quantum_diagnostics(model), indent=2))
        return
    if suite == "perplexity":
        from burgq.data_pipeline import PackedSequenceDataset, SimpleByteTokenizer
        from burgq.eval import evaluate_perplexity
        from burgq.llm import BurgQLMConfig, FastQuantumModel
        from torch.utils.data import DataLoader

        tok = SimpleByteTokenizer()
        lm = FastQuantumModel.from_config(BurgQLMConfig(vocab_size=tok.vocab_size, hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1), device="cpu")
        ds = PackedSequenceDataset([{"prompt": "hi", "response": "hello world"}] * 4, tok, max_seq_length=32)
        click.echo(json.dumps(evaluate_perplexity(lm, DataLoader(ds, batch_size=2)), indent=2))
        return
    raise click.ClickException(f"Unknown suite '{suite}'. Supported: quantum_diagnostics, perplexity.")


@main.command("serve")
@click.option("--host", default="127.0.0.1", show_default=True)
@click.option("--port", default=8000, type=click.IntRange(1, 65535), show_default=True)
@click.option("--model-dir", default=None, type=click.Path(exists=True))
@click.option("--api-key", default=None, type=str, help="Require Bearer API key on all API and /metrics requests.")
def serve_cmd(host: str, port: int, model_dir: str | None, api_key: str | None) -> None:
    """Start an OpenAI-compatible local HTTP server (`/health`, `/v1/models`, `/v1/chat/completions`)."""
    _require_torch("serve")
    from burgq.data_pipeline import SimpleByteTokenizer
    from burgq.llm import BurgQLMConfig, FastQuantumModel
    from burgq.serve import create_openai_server

    if model_dir:
        model, tok = FastQuantumModel.from_pretrained(model_dir, device="auto")
    else:
        tok = SimpleByteTokenizer()
        model = FastQuantumModel.from_config(
            BurgQLMConfig(vocab_size=tok.vocab_size, hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1),
            device="auto",
        )
    server, url = create_openai_server(model, tok, host=host, port=port, api_key=api_key)
    click.echo(f"BURG Q OpenAI-compatible server listening at {url}")
    server.serve_forever()


if __name__ == "__main__":
    main()
