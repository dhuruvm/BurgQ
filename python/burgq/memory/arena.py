"""Memory budget enforcement, pooled arena telemetry, and execution planning."""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from typing import Any

from burgq import _burgq_core


def set_memory_budget_mb(mb: float) -> None:
    """Configure the hard memory ceiling for Rust quantum state allocations."""
    _burgq_core.set_memory_budget_mb(float(mb))


def get_memory_stats() -> dict[str, Any]:
    """Return Rust memory pool, peak allocation, budget rejection, and cache hit stats."""
    return dict(_burgq_core.get_memory_stats())


def clear_memory_pool() -> None:
    """Release thread-local scratch buffers and clear the exact expectation cache."""
    _burgq_core.clear_memory_pool()


def reset_memory_stats() -> None:
    """Reset peak memory and cache/pool telemetry counters."""
    _burgq_core.reset_memory_stats()


@contextlib.contextmanager
def memory_budget(mb: float) -> Iterator[None]:
    """Temporarily enforce a memory budget (in MB) and restore the previous limit on exit."""
    prev_mb = float(get_memory_stats()["max_budget_mb"])
    set_memory_budget_mb(mb)
    try:
        yield
    finally:
        set_memory_budget_mb(prev_mb)


def estimate_circuit_memory_mb(qubits: int, *, density_matrix: bool = False) -> float:
    """Estimate memory required (in MB) for one Complex64 statevector or density matrix."""
    shift = qubits * 2 if density_matrix else qubits
    return (16.0 * (2.0**shift)) / (1024.0 * 1024.0)


def recommend_execution_plan(
    qubits: int,
    seq_len: int,
    batch_size: int = 8,
    *,
    budget_mb: float = 1024.0,
) -> dict[str, Any]:
    """Suggest safe window size, micro-batch size, and activation checkpointing settings."""
    sv_mb = estimate_circuit_memory_mb(qubits, density_matrix=False)
    adj_mb = sv_mb * 4.0
    max_parallel_jobs = max(1, int((budget_mb * 0.5) // max(adj_mb, 1e-6)))
    micro_batch = max(1, min(batch_size * max(1, seq_len // 16), max_parallel_jobs, 256))
    window_size = 32 if seq_len >= 64 else max(8, seq_len)
    return {
        "qubits": qubits,
        "seq_len": seq_len,
        "statevector_mb": sv_mb,
        "adjoint_scratch_mb": adj_mb,
        "recommended_micro_batch_size": micro_batch,
        "recommended_window_size": window_size,
        "recommended_activation_checkpointing": seq_len >= 64,
        "recommended_use_linear_attention": seq_len >= 128,
        "gpu_required": False,
    }
