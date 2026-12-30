"""Rust-backed SHA-256 verified checkpointing for hybrid models and optimizers."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from burgq import _burgq_core
from burgq.config import ExperimentConfig, ProvenanceRecord
from burgq.errors import CheckpointIntegrityError


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    *,
    optimizer: Any | None = None,
    epoch: int = 0,
    metrics: dict[str, Any] | None = None,
    config: ExperimentConfig | None = None,
) -> str:
    """Persist model state, optimizer state, metadata, and provenance with SHA-256 digest."""
    model_buf = io.BytesIO()
    torch.save(model.state_dict(), model_buf)
    buffers: dict[str, bytes] = {"model_state_dict": model_buf.getvalue()}

    if optimizer is not None:
        opt_buf = io.BytesIO()
        torch.save(optimizer.state_dict(), opt_buf)
        buffers["optimizer_state_dict"] = opt_buf.getvalue()

    metadata = {
        "format": "burgq_checkpoint",
        "epoch": int(epoch),
        "metrics": metrics or {},
        "config": config.to_dict() if config is not None else {},
        "provenance": ProvenanceRecord.capture(seed=config.seed if config else 42).to_dict(),
        "parameter_summary": model.parameter_summary() if hasattr(model, "parameter_summary") else {},
    }
    try:
        return _burgq_core.save_verified_checkpoint(
            str(path),
            json.dumps(metadata, sort_keys=True),
            buffers,
        )
    except Exception as exc:
        raise CheckpointIntegrityError(f"Failed to save verified checkpoint: {exc}") from exc


def inspect_checkpoint(path: str | Path) -> dict[str, Any]:
    """Verify SHA-256 integrity and return checkpoint metadata without loading tensors."""
    try:
        meta_json, buffers, digest = _burgq_core.load_verified_checkpoint(str(path))
    except Exception as exc:
        raise CheckpointIntegrityError(str(exc)) from exc
    return {
        "sha256": digest,
        "metadata": json.loads(meta_json),
        "buffers": {k: len(v) for k, v in buffers.items()},
    }


def load_checkpoint(
    path: str | Path,
    model: nn.Module,
    *,
    optimizer: Any | None = None,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Verify SHA-256 integrity and restore model (and optional optimizer) state."""
    try:
        meta_json, buffers, digest = _burgq_core.load_verified_checkpoint(str(path))
    except Exception as exc:
        raise CheckpointIntegrityError(str(exc)) from exc

    model_bytes = buffers["model_state_dict"]
    state = torch.load(io.BytesIO(model_bytes), map_location=map_location, weights_only=False)
    model.load_state_dict(state)

    if optimizer is not None and "optimizer_state_dict" in buffers:
        opt_bytes = buffers["optimizer_state_dict"]
        opt_state = torch.load(io.BytesIO(opt_bytes), map_location=map_location, weights_only=False)
        optimizer.load_state_dict(opt_state)

    return {
        "sha256": digest,
        "metadata": json.loads(meta_json),
    }
