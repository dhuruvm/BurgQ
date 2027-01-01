"""Tests for the BURG Q multi-theme TUI engine and interactive Studio CLI."""

from __future__ import annotations

from click.testing import CliRunner

from burgq import _burgq_core
from burgq.cli import main
from burgq.compiler import build_circuit_spec
from burgq.tui import (
    THEME_ORDER,
    get_theme,
    render_banner,
    render_circuit_ascii,
    render_expval_bars,
    render_sparkline,
    theme_swatch,
)


def test_all_themes_render_banners_and_swatches() -> None:
    assert len(THEME_ORDER) == 6
    for name in THEME_ORDER:
        th = get_theme(name)
        o_banner = render_banner(th, art="auto", ascii_only=False, color=True)
        i_banner = render_banner(th, art="icon", ascii_only=False, color=True)
        w_banner = render_banner(th, art="wordmark", ascii_only=False, color=True)
        g_banner = render_banner(th, art="gemini", ascii_only=False, color=True)
        n_banner = render_banner(th, art="network", ascii_only=False, color=True)
        sw = theme_swatch(th, ascii_only=False, color=True, width=16)
        assert len(o_banner.splitlines()) >= 18
        assert "Obscuro Studio" in o_banner
        assert len(i_banner.splitlines()) >= 14
        assert len(w_banner.splitlines()) >= 6
        assert len(g_banner.splitlines()) >= 6
        assert len(n_banner.splitlines()) >= 12
        assert "\x1b[38;2;" in sw


def test_ascii_no_color_strict_7bit_output() -> None:
    runner = CliRunner()
    for args in (
        ["--ascii", "--no-color", "themes"],
        ["--ascii", "--no-color", "banner", "--style", "both"],
        ["--ascii", "--no-color", "banner", "--style", "burgq"],
        ["--ascii", "--no-color", "banner", "--style", "wordmark"],
        ["--ascii", "--no-color", "icon"],
        ["--ascii", "--no-color", "icon", "--mini"],
        ["--ascii", "--no-color", "circuit", "--qubits", "4", "--layers", "1"],
        ["--ascii", "--no-color", "info"],
        ["--ascii", "--no-color", "doctor"],
        ["--ascii", "--no-color", "memory"],
        ["--ascii", "--no-color", "simulate", "--pretty"],
        ["--ascii", "--no-color", "verify-gradients", "--pretty"],
    ):
        res = runner.invoke(main, args)
        assert res.exit_code == 0, f"{args} failed:\n{res.output}"
        assert res.output.isascii(), f"Non-ASCII found in output of {args}"
        assert "\x1b" not in res.output, f"ANSI escape found in --no-color output of {args}"
        if "info" in args or "doctor" in args or "memory" in args or "burgq" in args:
            assert "Obscuro Studio" in res.output


def test_render_circuit_ascii_covers_single_and_two_qubit_gates() -> None:
    spec = _burgq_core.CircuitSpec("ui_test", 3, 2, 2)
    spec.add_gate("Ry", [0], "input", param_index=0)
    spec.add_gate("Rx", [1], "input", param_index=1)
    spec.add_gate("CNOT", [0, 1])
    spec.add_gate("Rzz", [1, 2], "weight", param_index=0)
    spec.add_gate("CRx", [0, 2], "weight", param_index=1)
    spec.add_observable("Z0")
    spec.add_observable("Z2")

    th = get_theme("cryo")
    lines = render_circuit_ascii(spec, th, ascii_only=True, color=False)
    joined = "\n".join(lines)
    assert "Ry(x0)" in joined
    assert "Rzz(w0)" in joined
    assert "CRx(w1)" in joined
    assert "<Z0>" in joined
    assert joined.isascii()

    # Also test template circuit helper + bars + sparkline
    v_lines = render_circuit_ascii(build_circuit_spec("variational", qubits=4, n_layers=1), th, ascii_only=False, color=True)
    assert len(v_lines) >= 4
    bars = render_expval_bars(["Z0", "Z1"], [0.95, -0.42], th, ascii_only=True, color=False)
    assert "+0.9500" in bars[0] and "-0.4200" in bars[1]
    assert len(render_sparkline([0.9, 0.6, 0.3, 0.1], ascii_only=True)) == 4


def test_interactive_studio_shell_scripted_session() -> None:
    runner = CliRunner()
    script = "\n".join(
        [
            "/help",
            "/theme republic",
            "/art network",
            "/use qubits=3 circuit=variational layers=1",
            "/circuit",
            "/simulate",
            "/verify-gradients",
            "/memory",
            "/ascii on",
            "/info",
            "/quit",
        ]
    ) + "\n"
    res = runner.invoke(main, ["--no-color", "shell"], input=script)
    assert res.exit_code == 0, res.output
    for marker in (
        "BURG Q Studio Commands",
        "Switched theme to Republic",
        "Quantum Circuit Diagram",
        "Simulation Output",
        "Gradient Verification",
        "PASSED",
        "BURG Q Memory Arena",
        "ASCII-only",
        "BURG Q Runtime Info",
        "Exiting BURG Q Studio",
    ):
        assert marker in res.output, f"Missing '{marker}' in shell output:\n{res.output}"
