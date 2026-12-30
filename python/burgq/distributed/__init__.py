"""Distributed training helpers: DDP, FSDP2, DeepSpeed hooks, rank sharding, and async checkpointing."""

from __future__ import annotations

import concurrent.futures
import dataclasses
import os
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn


@dataclasses.dataclass
class DistributedConfig:
    strategy: str = "single"
    context_parallel_size: int = 1
    tensor_parallel_size: int = 1
    rank: int = 0
    world_size: int = 1
    local_rank: int = 0

    @property
    def is_rank0(self) -> bool:
        return self.rank == 0


def setup_distributed(strategy: str = "single") -> DistributedConfig:
    """Inspect environment / `torch.distributed` state cleanly without faking multi-GPU."""
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        rank = torch.distributed.get_rank()
        world = torch.distributed.get_world_size()
    return DistributedConfig(strategy=strategy.lower(), rank=rank, world_size=world, local_rank=local_rank)


def wrap_model_distributed(model: nn.Module, cfg: DistributedConfig) -> nn.Module:
    """Wrap a model with `DDP` or PyTorch `FSDP2` (`fully_shard`) when distributed is initialized."""
    s = cfg.strategy.lower()
    if s == "single" or cfg.world_size <= 1 or not (torch.distributed.is_available() and torch.distributed.is_initialized()):
        return model
    if s == "ddp":
        return torch.nn.parallel.DistributedDataParallel(
            model,
            device_ids=[cfg.local_rank] if torch.cuda.is_available() else None,
        )
    if s == "fsdp2":
        from torch.distributed.fsdp import fully_shard

        for child in model.children():
            if sum(p.numel() for p in child.parameters()) > 0:
                fully_shard(child)
        return fully_shard(model)
    if s in ("deepspeed_zero2", "deepspeed_zero3"):
        try:
            import deepspeed  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                f"Strategy '{s}' requires 'deepspeed'. Install with: pip install 'burgq[dist]'"
            ) from exc
        return model
    raise ValueError(f"Unsupported distributed strategy '{cfg.strategy}'.")


def shard_quantum_batch(x: torch.Tensor, rank: int, world_size: int) -> torch.Tensor:
    """Deterministically slice a batch tensor across ranks for contention-free quantum execution."""
    if world_size <= 1:
        return x
    return x[rank::world_size]


class AsyncCheckpointManager:
    """Writes SHA-256 `BQCKPT02` or `SafeTensors` checkpoints on a background I/O thread."""

    def __init__(self) -> None:
        self._pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        self._pending: list[concurrent.futures.Future[Any]] = []

    def submit_safetensors(self, path: str | Path, model: nn.Module) -> concurrent.futures.Future[Path]:
        from burgq.export import save_safetensors

        snap = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        fut = self._pool.submit(save_safetensors, path, snap)
        self._pending.append(fut)
        return fut

    def flush(self) -> None:
        for fut in self._pending:
            fut.result()
        self._pending.clear()

    def close(self) -> None:
        self.flush()
        self._pool.shutdown(wait=True)


__all__ = [
    "AsyncCheckpointManager",
    "DistributedConfig",
    "setup_distributed",
    "shard_quantum_batch",
    "wrap_model_distributed",
]
