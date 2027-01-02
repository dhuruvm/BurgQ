"""Observability: structured JSONL telemetry, Prometheus exposition, and optional OpenTelemetry GenAI/Quantum spans."""

from __future__ import annotations

import contextlib
import json
import math
import re
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any


def _sanitize_prom_name(name: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_:]", "_", str(name))
    if not cleaned or cleaned[0].isdigit():
        cleaned = f"m_{cleaned}"
    return cleaned


def _format_prom_value(val: float) -> str:
    if math.isnan(val):
        return "NaN"
    if math.isinf(val):
        return "+Inf" if val > 0 else "-Inf"
    return repr(float(val))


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
        val = float(value)
        with self._lock:
            self._gauges[name] = val
            self._emit(name, val, "gauge")

    def inc_counter(self, name: str, delta: float = 1.0) -> None:
        with self._lock:
            val = self._counters.get(name, 0.0) + float(delta)
            self._counters[name] = val
            self._emit(name, val, "counter")

    def _emit(self, name: str, value: float, kind: str) -> None:
        if self.jsonl_path is None:
            return
        rec = {"ts": time.time(), "metric": name, "kind": kind, "value": value}
        with open(self.jsonl_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

    def render_prometheus(self) -> str:
        """Render all recorded metrics in Prometheus text exposition format 0.0.4."""
        lines: list[str] = []
        emitted: set[str] = set()
        with self._lock:
            for k, v in sorted(self._gauges.items()):
                metric_name = f"burgq_{_sanitize_prom_name(k)}"
                if metric_name in emitted:
                    continue
                emitted.add(metric_name)
                lines.append(f"# TYPE {metric_name} gauge")
                lines.append(f"{metric_name} {_format_prom_value(v)}")
            for k, v in sorted(self._counters.items()):
                metric_name = f"burgq_{_sanitize_prom_name(k)}"
                if metric_name in emitted:
                    metric_name = f"{metric_name}_counter"
                if metric_name in emitted:
                    continue
                emitted.add(metric_name)
                lines.append(f"# TYPE {metric_name} counter")
                lines.append(f"{metric_name} {_format_prom_value(v)}")
        return "\n".join(lines) + ("\n" if lines else "")


_DEFAULT_REGISTRY = MetricsRegistry()


def render_prometheus_metrics(registry: MetricsRegistry | None = None) -> str:
    """Render Prometheus text exposition 0.0.4 from `registry` (or process-wide default)."""
    return (registry or _DEFAULT_REGISTRY).render_prometheus()


class _SpanHandle:
    """Lightweight OTel-compatible span record storing `gen_ai.*` / `burgq.quantum.*` attributes."""

    def __init__(self, name: str, attributes: dict[str, Any], otel_span: Any | None = None) -> None:
        self.name = name
        self.attributes = dict(attributes)
        self.start_ns = time.time_ns()
        self.end_ns: int | None = None
        self._otel_span = otel_span

    def set_attribute(self, key: str, value: Any) -> None:
        self.attributes[key] = value
        if self._otel_span is not None:
            self._otel_span.set_attribute(key, value)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "attributes": dict(self.attributes),
            "start_ns": self.start_ns,
            "end_ns": self.end_ns,
            "duration_ms": ((self.end_ns or time.time_ns()) - self.start_ns) / 1e6,
        }


def _try_otel_tracer(service_name: str = "burgq") -> Any | None:
    try:
        from opentelemetry import trace  # type: ignore[import-not-found]

        return trace.get_tracer(service_name)
    except Exception:
        return None


@contextlib.contextmanager
def start_genai_span(
    operation: str,
    *,
    model: str = "burgq-lm",
    attributes: dict[str, Any] | None = None,
    sink: list[dict[str, Any]] | None = None,
) -> Iterator[_SpanHandle]:
    """Emit an OpenTelemetry GenAI semantic-convention span (`gen_ai.*`)."""
    attrs: dict[str, Any] = {
        "gen_ai.system": "burgq",
        "gen_ai.operation.name": operation,
        "gen_ai.request.model": model,
    }
    if attributes:
        attrs.update(attributes)
    tracer = _try_otel_tracer()
    if tracer is not None:
        with tracer.start_as_current_span(f"gen_ai.{operation}") as otel_span:
            for k, v in attrs.items():
                otel_span.set_attribute(k, v)
            handle = _SpanHandle(f"gen_ai.{operation}", attrs, otel_span)
            try:
                yield handle
            finally:
                handle.end_ns = time.time_ns()
                if sink is not None:
                    sink.append(handle.to_dict())
    else:
        handle = _SpanHandle(f"gen_ai.{operation}", attrs)
        try:
            yield handle
        finally:
            handle.end_ns = time.time_ns()
            if sink is not None:
                sink.append(handle.to_dict())


@contextlib.contextmanager
def start_quantum_span(
    operation: str,
    *,
    backend: str = "rust_simulator",
    qubits: int = 0,
    shots: int | None = None,
    attributes: dict[str, Any] | None = None,
    sink: list[dict[str, Any]] | None = None,
) -> Iterator[_SpanHandle]:
    """Emit a BURG Q quantum execution span (`burgq.quantum.*`)."""
    attrs: dict[str, Any] = {
        "burgq.quantum.operation": operation,
        "burgq.quantum.backend": backend,
        "burgq.quantum.qubits": int(qubits),
        "burgq.quantum.shots": int(shots) if shots is not None else 0,
    }
    if attributes:
        attrs.update(attributes)
    tracer = _try_otel_tracer()
    if tracer is not None:
        with tracer.start_as_current_span(f"burgq.quantum.{operation}") as otel_span:
            for k, v in attrs.items():
                otel_span.set_attribute(k, v)
            handle = _SpanHandle(f"burgq.quantum.{operation}", attrs, otel_span)
            try:
                yield handle
            finally:
                handle.end_ns = time.time_ns()
                if sink is not None:
                    sink.append(handle.to_dict())
    else:
        handle = _SpanHandle(f"burgq.quantum.{operation}", attrs)
        try:
            yield handle
        finally:
            handle.end_ns = time.time_ns()
            if sink is not None:
                sink.append(handle.to_dict())


__all__ = [
    "MetricsRegistry",
    "render_prometheus_metrics",
    "start_genai_span",
    "start_quantum_span",
]
