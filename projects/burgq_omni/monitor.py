"""Continuous live terminal monitor for Burg Mantis training on RTX 5050 CUDA."""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

DEFAULT_RUN_DIR = Path(r"F:\BurgMantis")
SPARK_CHARS = "▁▂▃▄▅▆▇█"


def _pid_alive(pid: int | None) -> bool:
    if not pid or pid <= 0:
        return False
    try:
        kernel32 = ctypes.windll.kernel32
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        if not handle:
            return False
        exit_code = ctypes.c_ulong()
        ok = kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code))
        kernel32.CloseHandle(handle)
        return bool(ok and exit_code.value == 259)  # STILL_ACTIVE
    except Exception:
        return False


def _safe_num(val: str, as_int: bool = False) -> float | int | str:
    v = val.strip()
    if not v or "N/A" in v.upper():
        return "N/A"
    try:
        f = float(v)
        return int(f) if as_int else round(f, 1)
    except ValueError:
        return "N/A"


def _query_gpu() -> dict[str, Any]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,temperature.gpu,power.draw,power.limit,memory.used,memory.total,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=4,
            stderr=subprocess.DEVNULL,
        ).strip()
        if not out:
            return {}
        p = [x.strip() for x in out.splitlines()[0].split(",")]
        return {
            "name": p[0],
            "temp_c": _safe_num(p[1]),
            "power_w": _safe_num(p[2]),
            "power_limit_w": _safe_num(p[3]),
            "vram_used_mib": _safe_num(p[4], as_int=True),
            "vram_total_mib": _safe_num(p[5], as_int=True),
            "util_pct": _safe_num(p[6], as_int=True),
        }
    except Exception:
        return {}


def _sparkline(values: list[float], width: int = 40) -> str:
    if not values:
        return "(waiting for loss telemetry)"
    vals = values[-width:]
    lo, hi = min(vals), max(vals)
    span = hi - lo
    if span < 1e-9:
        return SPARK_CHARS[3] * len(vals)
    chars = []
    for v in vals:
        idx = int(round((v - lo) / span * (len(SPARK_CHARS) - 1)))
        idx = max(0, min(len(SPARK_CHARS) - 1, idx))
        chars.append(SPARK_CHARS[idx])
    return "".join(chars)


def _read_recent_losses(metrics_path: Path, limit: int = 80) -> list[float]:
    if not metrics_path.is_file():
        return []
    losses: list[float] = []
    try:
        with open(metrics_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    if rec.get("metric") in ("train_loss", "sft_loss"):
                        v = float(rec["value"])
                        if math.isfinite(v):
                            losses.append(v)
                except Exception:
                    continue
    except Exception:
        return []
    return losses[-limit:]


def _read_last_sample(samples_path: Path) -> dict[str, Any]:
    if not samples_path.is_file():
        return {}
    last = ""
    try:
        with open(samples_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    last = line.strip()
        return json.loads(last) if last else {}
    except Exception:
        return {}


def _fmt_eta(sec: float | None) -> str:
    if sec is None or not math.isfinite(sec) or sec < 0:
        return "--:--"
    s = int(sec)
    h, rem = divmod(s, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def collect_snapshot(run_dir: Path) -> dict[str, Any]:
    status_path = run_dir / "status.json"
    status: dict[str, Any] = {}
    if status_path.is_file():
        try:
            status = json.loads(status_path.read_text(encoding="utf-8"))
        except Exception:
            status = {}
    manifest_path = run_dir / "data" / "dataset_manifest.json"
    manifest: dict[str, Any] = {}
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            manifest = {}

    pid = status.get("pid")
    alive = _pid_alive(pid)
    updated_at = float(status.get("updated_at") or 0.0)
    age_s = (time.time() - updated_at) if updated_at > 0 else 99999.0
    raw_state = str(status.get("state", "WAITING"))
    if raw_state == "COMPLETED":
        badge = "COMPLETED"
    elif alive and age_s > 180 and raw_state == "RUNNING":
        badge = "STALLED"
    elif alive:
        badge = raw_state
    else:
        badge = "STOPPED" if status else "WAITING"

    gpu = _query_gpu() or status.get("gpu") or {}
    drive_label = str(run_dir.drive or "F:")
    disk_usage = shutil.disk_usage(str(run_dir.anchor or "F:\\"))
    free_gb = disk_usage.free / (1024**3)
    losses = _read_recent_losses(run_dir / "metrics.jsonl")
    sample = _read_last_sample(run_dir / "samples.jsonl")

    alerts: list[str] = []
    tc = gpu.get("temp_c")
    if isinstance(tc, (int, float)) and tc > 87:
        alerts.append(f"HIGH GPU TEMP: {tc:.0f} C")
    if free_gb < 2.0:
        alerts.append(f"LOW DISK FREE on {drive_label}: {free_gb:.2f} GB")
    if badge == "STALLED":
        alerts.append(f"NO STATUS UPDATE for {int(age_s)}s")
    if losses and not math.isfinite(losses[-1]):
        alerts.append("NaN/Inf LOSS DETECTED")

    return {
        "badge": badge,
        "alive": alive,
        "age_s": age_s,
        "status": status,
        "gpu": gpu,
        "drive_label": drive_label,
        "disk_free_gb": free_gb,
        "losses": losses,
        "manifest": manifest,
        "sample": sample,
        "alerts": alerts,
    }


def render_plain(snap: dict[str, Any]) -> str:
    st = snap["status"]
    g = snap["gpu"]
    lines = [
        f"=== BURG Q — Burg Mantis Monitor [{snap['badge']}] (Save: {DEFAULT_RUN_DIR}) ===",
        f"PID: {st.get('pid', '-')} | Stage: {st.get('stage', '-')} | Step: {st.get('step', 0)}/{st.get('total_steps', 0)} | ETA: {_fmt_eta(st.get('eta_seconds'))}",
        f"Loss: {st.get('loss', '-')} | Val: {st.get('val_loss', '-')} | Best: {st.get('best_val_loss', '-')} | PPL: {st.get('ppl', '-')} | TPS: {st.get('tokens_per_sec', 0)}",
        f"GPU: {g.get('name', 'N/A')} | {g.get('temp_c', '?')} C | {g.get('power_w', '?')}/{g.get('power_limit_w', '?')} W | VRAM {g.get('vram_used_mib', '?')}/{g.get('vram_total_mib', '?')} MiB | Util {g.get('util_pct', '?')}%",
        f"Disk {snap.get('drive_label', 'F:')} free {snap['disk_free_gb']:.2f} GB | Trend: {_sparkline(snap['losses'])}",
    ]
    if snap["alerts"]:
        lines.append("ALERTS: " + " | ".join(snap["alerts"]))
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Live monitor dashboard for BurgQ-Omni-46M.")
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--interval", type=float, default=3.0)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()

    if args.once:
        print(render_plain(collect_snapshot(args.run_dir)))
        return

    try:
        from rich.console import Console, Group
        from rich.live import Live
        from rich.panel import Panel
        from rich.table import Table
        from rich.text import Text
    except ImportError:
        while True:
            print("\033[2J\033[H" + render_plain(collect_snapshot(args.run_dir)), flush=True)
            time.sleep(args.interval)

    console = Console()

    def _build_panel(snap: dict[str, Any]) -> Panel:
        st = snap["status"]
        g = snap["gpu"]
        badge = snap["badge"]
        color = {"RUNNING": "green", "COMPLETED": "cyan", "PREPARING_DATA": "yellow", "STALLED": "red", "STOPPED": "bright_red"}.get(badge, "white")
        step = int(st.get("step") or 0)
        tot = max(1, int(st.get("total_steps") or 1))
        pct = min(100.0, 100.0 * step / tot)
        bar_w = 28
        filled = int(round(bar_w * pct / 100.0))
        bar = "█" * filled + "░" * (bar_w - filled)

        top = Table.grid(expand=True, padding=(0, 2))
        top.add_column(ratio=1)
        top.add_column(ratio=1)
        top.add_row(
            f"[bold {color}]● {badge}[/]  PID: [bold]{st.get('pid', '-')}[/]  Stage: [bold]{st.get('stage', '-')}[/]",
            f"Progress: [{color}]{bar}[/] {pct:5.1f}% ({step}/{tot})  ETA: [bold]{_fmt_eta(st.get('eta_seconds'))}[/]",
        )

        metrics = Table(show_header=True, header_style="bold cyan", expand=True, box=None)
        for col in ("Loss", "Val Loss", "Best Val", "PPL", "LR", "Tokens", "Tok/s"):
            metrics.add_column(col, justify="right")
        tok_seen = float(st.get("tokens_seen") or 0)
        metrics.add_row(
            f"{st['loss']:.4f}" if isinstance(st.get("loss"), (int, float)) else "-",
            f"{st['val_loss']:.4f}" if isinstance(st.get("val_loss"), (int, float)) else "-",
            f"{st['best_val_loss']:.4f}" if isinstance(st.get("best_val_loss"), (int, float)) else "-",
            f"{st['ppl']:.1f}" if isinstance(st.get("ppl"), (int, float)) else "-",
            f"{st['lr']:.2e}" if isinstance(st.get("lr"), (int, float)) else "-",
            f"{tok_seen / 1e6:.2f}M",
            f"{float(st.get('tokens_per_sec') or 0):,.0f}",
        )

        gpu_line = Text(
            f"GPU: {g.get('name', 'N/A')} | Temp: {g.get('temp_c', '?')} C | "
            f"Power: {g.get('power_w', '?')}/{g.get('power_limit_w', '?')} W | "
            f"VRAM: {g.get('vram_used_mib', '?')}/{g.get('vram_total_mib', '?')} MiB | "
            f"Util: {g.get('util_pct', '?')}% | Save Dir: {args.run_dir} ({snap['disk_free_gb']:.2f} GB free)",
            style="magenta",
        )
        losses = snap["losses"]
        trend_line = Text(
            f"Loss Trend: {_sparkline(losses)}  "
            + (f"(min={min(losses):.3f}, last={losses[-1]:.3f})" if losses else ""),
            style="bright_green",
        )

        parts: list[Any] = [top, Text(""), metrics, Text(""), gpu_line, trend_line]

        man = snap["manifest"]
        if man.get("counts"):
            c = man["counts"]
            doms = man.get("sft_domains", {})
            dom_str = "  ".join(f"{k}:{v}" for k, v in sorted(doms.items()))
            parts.append(Text(f"Dataset: pretrain={c.get('pretrain', 0):,}  sft={c.get('sft', 0):,}  val={c.get('val', 0):,}  |  {dom_str}", style="dim"))

        samp = snap["sample"]
        if samp.get("samples"):
            stbl = Table(title=f"Latest Probes ({samp.get('stage')} @ step {samp.get('step')})", expand=True, box=None, title_style="bold yellow")
            stbl.add_column("Domain", width=11, style="cyan")
            stbl.add_column("Output Snippet")
            for k, v in list(samp["samples"].items())[:6]:
                stbl.add_row(k, v.replace("\n", " ")[:120])
            parts.append(Text(""))
            parts.append(stbl)

        if snap["alerts"]:
            parts.append(Text("ALERTS: " + " | ".join(snap["alerts"]), style="bold white on red"))

        return Panel(
            Group(*parts),
            title="[bold bright_cyan]BURG Q v2.0.0 — Burg Mantis Live Monitor (F:\\BurgMantis)[/]",
            subtitle="[dim]Ctrl+C to close monitor (training keeps running in separate CMD)[/]",
            border_style=color,
        )

    with Live(console=console, refresh_per_second=1, screen=False) as live:
        while True:
            live.update(_build_panel(collect_snapshot(args.run_dir)))
            time.sleep(args.interval)


if __name__ == "__main__":
    main()
