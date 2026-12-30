"""Observability: structured JSONL telemetry, Prometheus exposition, and optional OTel/W&B hooks."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any


class MetricsRegistry:
    """Thread-safe zero-dependency metric registry exporting Prometheus text format & JSONL."""

    def __init__(self, jsonl_path: str | Path | None = None) -> None:
        self._lock = threading.Lock()
        self._gauges: dict[str, float] = {}
        self._counters: dict[str, float] = {}
        self.jsonl_path = Path(jsonl_path) if jsonl_path is not None else None
        if self.jsonl_path is not None:
            self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)

    def set_gauge(self, name: str, value: float) -> None:
        with self._lock:
            self._gauges[name] = float(value)
        self._emit(name, float(value), "gauge")

    def inc_counter(self, name: str, delta: float = 1.0) -> None:
        with self._lock:
            self._counters[name] = self._counters.get(name, 0.0) + float(delta)
        self._emit(name, self._counters[name], "counter")

    def _emit(self, name: str, value: float, kind: str) -> None:
        if self.jsonl_path is None:
            return
        rec = {"ts": time.time(), "metric": name, "kind": kind, "value": value}
        with open(self.jsonl_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

    def render_prometheus(self) -> str:
        """Render all recorded metrics in Prometheus text exposition format 0.0.4."""
        lines: list[str] = []
        with self._lock:
            for k, v in sorted(self._gauges.items()):
                lines.append(f"# TYPE burgq_{k} gauge")
                lines.append(f"burgq_{k} {v}")
            for k, v in sorted(self._counters.items()):
                lines.append(f"# TYPE burgq_{k} counter")
                lines.append(f"burgq_{k} {v}")
        return "\n".join(lines) + ("\n" if lines else "")


__all__ = ["MetricsRegistry"]
