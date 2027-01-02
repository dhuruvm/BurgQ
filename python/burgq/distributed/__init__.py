"""Distributed training helpers: DDP, FSDP2 MixedPrecisionPolicy, DeepSpeed ZeRO-2/3, DTensor TP, and async BQCKPT."""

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
    mixed_precision: str | None = None
    deepspeed_config: dict[str, Any] | None = None

    @property
    def is_rank0(self) -> bool:
        return self.rank == 0


def setup_distributed(strategy: str = "single", **kwargs: Any) -> DistributedConfig:
    """Inspect environment / `torch.distributed` state cleanly without faking multi-GPU."""
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        rank = torch.distributed.get_rank()
        world = torch.distributed.get_world_size()
    return DistributedConfig(
        strategy=strategy.lower(),
        rank=rank,
        world_size=world,
        local_rank=local_rank,
        context_parallel_size=int(kwargs.get("context_parallel_size", 1)),
        tensor_parallel_size=int(kwargs.get("tensor_parallel_size", 1)),
        mixed_precision=kwargs.get("mixed_precision"),
        deepspeed_config=kwargs.get("deepspeed_config"),
    )


def build_deepspeed_config(
    strategy: str = "deepspeed_zero2",
    *,
    train_batch_size: int = 8,
    micro_batch_size: int = 1,
    bf16: bool = True,
    fp16: bool = False,
) -> dict[str, Any]:
    """Generate a valid DeepSpeed ZeRO-2 / ZeRO-3 JSON config."""
    stage = 3 if "zero3" in strategy.lower() else 2
    cfg: dict[str, Any] = {
        "train_batch_size": int(train_batch_size),
        "train_micro_batch_size_per_gpu": int(micro_batch_size),
        "gradient_clipping": 1.0,
        "zero_optimization": {
            "stage": stage,
            "overlap_comm": True,
            "contiguous_gradients": True,
            "reduce_bucket_size": 50_000_000,
        },
        "bf16": {"enabled": bool(bf16 and not fp16)},
        "fp16": {"enabled": bool(fp16)},
    }
    if stage == 3:
        cfg["zero_optimization"]["stage3_gather_16bit_weights_on_model_save"] = True
    return cfg


def apply_tensor_parallel(model: nn.Module, tp_mesh: Any = None, *, plan: dict[str, Any] | None = None) -> nn.Module:
    """Apply PyTorch `DTensor` `parallelize_module` tensor-parallelism when a `DeviceMesh` is active."""
    if tp_mesh is None:
        return model
    from torch.distributed.tensor.parallel import ColwiseParallel, RowwiseParallel, parallelize_module

    if plan is None:
        plan = {}
        for name, mod in model.named_modules():
            if not isinstance(mod, nn.Linear):
                continue
            leaf = name.rsplit(".", 1)[-1]
            if leaf in ("q_proj", "k_proj", "v_proj", "gate_proj", "up_proj"):
                plan[name] = ColwiseParallel()
            elif leaf in ("o_proj", "down_proj"):
                plan[name] = RowwiseParallel()
    return parallelize_module(model, tp_mesh, plan) if plan else model


def wrap_model_distributed(
    model: nn.Module,
    cfg: DistributedConfig,
    *,
    optimizer: torch.optim.Optimizer | None = None,
) -> nn.Module | tuple[nn.Module, Any]:
    """Wrap a model with `DDP`, `FSDP2` (`fully_shard` + `MixedPrecisionPolicy`), or `deepspeed.initialize`."""
    s = cfg.strategy.lower()
    if s == "single" or cfg.world_size <= 1 or not (torch.distributed.is_available() and torch.distributed.is_initialized()):
        return model
    if s == "ddp":
        is_cuda_model = any(p.is_cuda for p in model.parameters())
        return torch.nn.parallel.DistributedDataParallel(
            model,
            device_ids=[cfg.local_rank] if (torch.cuda.is_available() and is_cuda_model) else None,
        )
    if s == "fsdp2":
        from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

        mp_policy = None
        if cfg.mixed_precision == "bf16":
            mp_policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
        elif cfg.mixed_precision == "fp16":
            mp_policy = MixedPrecisionPolicy(param_dtype=torch.float16, reduce_dtype=torch.float32)

        for child in model.children():
            if sum(p.numel() for p in child.parameters()) > 0:
                if mp_policy is not None:
                    fully_shard(child, mp_policy=mp_policy)
                else:
                    fully_shard(child)
        return fully_shard(model, mp_policy=mp_policy) if mp_policy is not None else fully_shard(model)
    if s in ("deepspeed_zero2", "deepspeed_zero3"):
        try:
            import deepspeed  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                f"Strategy '{s}' requires 'deepspeed'. Install with: pip install 'burgq[dist]'"
            ) from exc
        ds_cfg = cfg.deepspeed_config or build_deepspeed_config(
            s,
            bf16=(cfg.mixed_precision != "fp16"),
            fp16=(cfg.mixed_precision == "fp16"),
        )
        engine, ds_opt, _, _ = deepspeed.initialize(
            model=model,
            optimizer=optimizer,
            model_parameters=[p for p in model.parameters() if p.requires_grad],
            config=ds_cfg,
        )
        return engine, ds_opt
    raise ValueError(f"Unsupported distributed strategy '{cfg.strategy}'.")


def shard_quantum_batch(x: torch.Tensor, rank: int, world_size: int) -> torch.Tensor:
    """Deterministically slice a batch tensor across ranks for contention-free quantum execution."""
    if world_size <= 1:
        return x
    return x[rank::world_size]


class AsyncCheckpointManager:
    """Writes SHA-256 `BQCKPT03`/`BQCKPT02` or `SafeTensors` checkpoints on a background I/O thread."""

    def __init__(self) -> None:
        self._pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        self._pending: list[concurrent.futures.Future[Any]] = []

    def submit_safetensors(self, path: str | Path, model: nn.Module) -> concurrent.futures.Future[Path]:
        from burgq.export import save_safetensors

        snap = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        fut = self._pool.submit(save_safetensors, path, snap)
        self._pending.append(fut)
        return fut

    def submit_bqckpt(
        self,
        path: str | Path,
        model: nn.Module,
        *,
        epoch: int = 0,
        metrics: dict[str, Any] | None = None,
        signing_key_hex: str | None = None,
    ) -> concurrent.futures.Future[str]:
        from burgq.training.checkpoints import save_checkpoint_v3

        snap = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        def _write() -> str:
            class _SnapModel(nn.Module):
                def state_dict(self_inner, *args: Any, **kwargs: Any) -> dict[str, Any]:  # noqa: N805
                    del args, kwargs
                    return snap

            return save_checkpoint_v3(
                path,
                _SnapModel(),
                epoch=epoch,
                metrics=metrics,
                signing_key_hex=signing_key_hex,
            )

        fut = self._pool.submit(_write)
        self._pending.append(fut)
        return fut

    def flush(self) -> None:
        pending = list(self._pending)
        self._pending.clear()
        first_exc: BaseException | None = None
        for fut in pending:
            try:
                fut.result()
            except BaseException as exc:
                if first_exc is None:
                    first_exc = exc
        if first_exc is not None:
            raise first_exc

    def close(self) -> None:
        try:
            self.flush()
        finally:
            self._pool.shutdown(wait=True)


__all__ = [
    "AsyncCheckpointManager",
    "DistributedConfig",
    "apply_tensor_parallel",
    "build_deepspeed_config",
    "setup_distributed",
    "shard_quantum_batch",
    "wrap_model_distributed",
]
