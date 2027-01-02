"""Memory management and long-term episodic context exports for BURG Q.

`EpisodicContextStore` (which requires PyTorch) is lazy-loaded via `__getattr__` so
pure-Rust memory arena inspection and `burgq memory` work cleanly without PyTorch.
"""

from __future__ import annotations

from typing import Any

from burgq.memory.arena import (
    clear_memory_pool,
    estimate_circuit_memory_mb,
    get_memory_stats,
    memory_budget,
    recommend_execution_plan,
    reset_memory_stats,
    set_memory_budget_mb,
)


def __getattr__(name: str) -> Any:
    if name == "EpisodicContextStore":
        from burgq.memory.episodic import EpisodicContextStore

        return EpisodicContextStore
    raise AttributeError(f"module 'burgq.memory' has no attribute {name!r}")


__all__ = [
    "EpisodicContextStore",
    "clear_memory_pool",
    "estimate_circuit_memory_mb",
    "get_memory_stats",
    "memory_budget",
    "recommend_execution_plan",
    "reset_memory_stats",
    "set_memory_budget_mb",
]
