"""Rust-backed SHA-256 + Ed25519 verified zero-pickle checkpointing (`BQCKPT03` / `BQCKPT02`).

Note: `inspect_checkpoint` and `generate_ed25519_keypair` are completely PyTorch-free so bare
`pip install burgq` environments can audit signed checkpoints without installing Torch.
"""

from __future__ import annotations

import io
import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from burgq import _burgq_core
from burgq.config import ExperimentConfig, ProvenanceRecord
from burgq.errors import CheckpointIntegrityError

if TYPE_CHECKING:
    import torch
    import torch.nn as nn


def _dtype_maps() -> tuple[dict[Any, str], dict[str, Any]]:
    import torch

    d2n: dict[Any, str] = {
        torch.float16: "f16",
        torch.bfloat16: "bf16",
        torch.float32: "f32",
        torch.float64: "f64",
        torch.int8: "i8",
        torch.int16: "i16",
        torch.int32: "i32",
        torch.int64: "i64",
        torch.uint8: "u8",
        torch.bool: "bool",
        torch.complex64: "c64",
        torch.complex128: "c128",
    }
    return d2n, {v: k for k, v in d2n.items()}


def _encode_tensors(
    state_dict: dict[str, Any],
    prefix: str,
    manifest: dict[str, Any],
    chunks: list[bytes],
    offset: list[int],
) -> None:
    """Serialize tensors as raw 64-byte aligned little-endian byte slices (zero pickle)."""
    import torch

    d2n, _ = _dtype_maps()
    for name, val in state_dict.items():
        full_key = f"{prefix}{name}"
        if isinstance(val, torch.Tensor):
            t_cpu = val.detach().cpu().contiguous()
            dtype_name = d2n.get(t_cpu.dtype)
            if dtype_name is None:
                raise CheckpointIntegrityError(f"Unsupported tensor dtype '{t_cpu.dtype}' for key '{full_key}'")
            raw = bytes(t_cpu.reshape(-1).view(torch.uint8).numpy().tobytes())
            pad = (64 - (offset[0] % 64)) % 64
            if pad:
                chunks.append(b"\x00" * pad)
                offset[0] += pad
            start = offset[0]
            chunks.append(raw)
            offset[0] += len(raw)
            manifest[full_key] = {
                "dtype": dtype_name,
                "shape": list(t_cpu.shape),
                "offset": start,
                "nbytes": len(raw),
            }
        else:
            raise CheckpointIntegrityError(
                f"Non-tensor entry '{full_key}' ({type(val).__name__}) cannot be stored in zero-pickle BQCKPT"
            )


def _decode_single_tensor(
    entry: Any,
    mv: memoryview,
    full_key: str,
    map_location: Any,
    n2d: dict[str, Any],
) -> Any:
    import torch

    if not isinstance(entry, dict):
        raise CheckpointIntegrityError(f"Malformed manifest entry for '{full_key}'")
    dtype_name = entry.get("dtype")
    dtype = n2d.get(str(dtype_name))
    if dtype is None:
        raise CheckpointIntegrityError(f"Unknown tensor dtype '{dtype_name}' for '{full_key}'")
    raw_shape = entry.get("shape")
    if not isinstance(raw_shape, list):
        raise CheckpointIntegrityError(f"Invalid shape metadata for '{full_key}'")
    shape: list[int] = []
    for d in raw_shape:
        if isinstance(d, bool) or not isinstance(d, int) or d < 0:
            raise CheckpointIntegrityError(f"Invalid negative/non-int dimension {d!r} for '{full_key}'")
        shape.append(d)
    start = int(entry["offset"])
    nbytes = int(entry["nbytes"])
    expected_nbytes = math.prod(shape) * int(dtype.itemsize)
    if start < 0 or nbytes < 0 or start + nbytes > len(mv):
        raise CheckpointIntegrityError(f"Out-of-bounds tensor slice for '{full_key}'")
    if nbytes != expected_nbytes:
        raise CheckpointIntegrityError(
            f"Tensor byte length mismatch for '{full_key}': header declares {nbytes} bytes, "
            f"shape {shape} ({dtype_name}) requires {expected_nbytes} bytes"
        )
    if nbytes == 0:
        t = torch.empty(shape, dtype=dtype)
    else:
        arr = np.frombuffer(mv[start : start + nbytes], dtype=np.uint8).copy()
        t = torch.from_numpy(arr).view(dtype).reshape(shape)
    return t.to(device=map_location)


def _decode_tensors(
    manifest: dict[str, Any],
    data_bytes: bytes,
    prefix: str,
    map_location: Any,
) -> dict[str, Any]:
    _, n2d = _dtype_maps()
    out: dict[str, Any] = {}
    mv = memoryview(data_bytes)
    for full_key, entry in manifest.items():
        if not full_key.startswith(prefix):
            continue
        short_key = full_key[len(prefix) :]
        out[short_key] = _decode_single_tensor(entry, mv, full_key, map_location, n2d)
    return out


def _build_header_and_data(
    model: nn.Module,
    *,
    optimizer: Any | None = None,
    epoch: int = 0,
    metrics: dict[str, Any] | None = None,
    config: ExperimentConfig | None = None,
    fmt_tag: str = "burgq_checkpoint_v2",
) -> tuple[str, bytes]:
    import torch

    manifest: dict[str, Any] = {}
    chunks: list[bytes] = []
    offset = [0]
    _encode_tensors(model.state_dict(), "model.", manifest, chunks, offset)

    opt_json: dict[str, Any] | None = None
    if optimizer is not None:
        raw_opt = optimizer.state_dict()
        opt_state_meta: dict[str, Any] = {}
        for pid, pstate in raw_opt.get("state", {}).items():
            pid_str = str(pid)
            opt_state_meta[pid_str] = {}
            for sk, sv in pstate.items():
                if isinstance(sv, torch.Tensor):
                    _encode_tensors({sk: sv}, f"opt.{pid_str}.", manifest, chunks, offset)
                    opt_state_meta[pid_str][sk] = {"__tensor_key__": f"opt.{pid_str}.{sk}"}
                else:
                    opt_state_meta[pid_str][sk] = sv
        opt_json = {
            "param_groups": raw_opt.get("param_groups", []),
            "state": opt_state_meta,
        }

    metadata = {
        "format": fmt_tag,
        "epoch": int(epoch),
        "metrics": metrics or {},
        "config": config.to_dict() if config is not None else {},
        "provenance": ProvenanceRecord.capture(seed=config.seed if config else 42).to_dict(),
        "parameter_summary": model.parameter_summary() if hasattr(model, "parameter_summary") else {},
    }
    header = {"metadata": metadata, "tensors": manifest, "optimizer": opt_json}
    return json.dumps(header, sort_keys=True), b"".join(chunks)


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    *,
    optimizer: Any | None = None,
    epoch: int = 0,
    metrics: dict[str, Any] | None = None,
    config: ExperimentConfig | None = None,
) -> str:
    """Persist model state, optimizer state, and metadata using zero-pickle BQCKPT02 format."""
    header_json, data_region = _build_header_and_data(
        model, optimizer=optimizer, epoch=epoch, metrics=metrics, config=config, fmt_tag="burgq_checkpoint_v2"
    )
    try:
        return str(_burgq_core.save_verified_checkpoint_v2(str(path), header_json, data_region))
    except Exception as exc:
        raise CheckpointIntegrityError(f"Failed to save BQCKPT02 checkpoint: {exc}") from exc


def generate_ed25519_keypair() -> tuple[str, str]:
    """Generate `(signing_key_hex, verifying_key_hex)` using Rust `ed25519-dalek`."""
    sk, vk = _burgq_core.py_generate_ed25519_keypair()
    return str(sk), str(vk)


def save_checkpoint_v3(
    path: str | Path,
    model: nn.Module,
    *,
    optimizer: Any | None = None,
    epoch: int = 0,
    metrics: dict[str, Any] | None = None,
    config: ExperimentConfig | None = None,
    signing_key_hex: str | None = None,
) -> str:
    """Persist checkpoint in `BQCKPT03` format with SHA-256 + optional Ed25519 signature."""
    header_json, data_region = _build_header_and_data(
        model, optimizer=optimizer, epoch=epoch, metrics=metrics, config=config, fmt_tag="burgq_checkpoint_v3"
    )
    try:
        res = _burgq_core.save_verified_checkpoint_v3(str(path), header_json, data_region, signing_key_hex)
        return str(res[0]) if isinstance(res, tuple) else str(res)
    except Exception as exc:
        raise CheckpointIntegrityError(f"Failed to save BQCKPT03 checkpoint: {exc}") from exc


def _peek_magic(path: str | Path) -> bytes:
    with open(path, "rb") as f:
        return f.read(8)


def inspect_checkpoint(
    path: str | Path,
    *,
    verify_hash: bool = True,
    expected_pubkey_hex: str | None = None,
) -> dict[str, Any]:
    """Verify SHA-256 integrity (and Ed25519 signature) without loading tensors or importing PyTorch."""
    p = Path(path)
    try:
        magic = _peek_magic(p)
        if magic in (b"BQCKPT03", b"BQCKPT02"):
            if magic == b"BQCKPT03":
                magic_str, header_json, digest, total_bytes, pubkey_hex = _burgq_core.inspect_verified_checkpoint_v3(
                    str(p), bool(verify_hash), expected_pubkey_hex
                )
            else:
                if expected_pubkey_hex is not None:
                    raise CheckpointIntegrityError(
                        "BQCKPT02 checkpoint is unsigned; expected_pubkey_hex requires signed BQCKPT03."
                    )
                magic_str, header_json, digest, total_bytes = _burgq_core.inspect_verified_checkpoint_v2(
                    str(p), bool(verify_hash)
                )
                pubkey_hex = None
            header = json.loads(header_json)
            tensors = header.get("tensors", {})
            return {
                "format": magic_str,
                "sha256": digest,
                "signed": bool(pubkey_hex),
                "pubkey_hex": pubkey_hex,
                "metadata": header.get("metadata", {}),
                "num_tensors": len(tensors),
                "total_bytes": int(total_bytes),
                "buffers": {k: int(v["nbytes"]) for k, v in tensors.items()},
            }
        if expected_pubkey_hex is not None:
            raise CheckpointIntegrityError(
                "Legacy BQCKPT01 checkpoint is unsigned; expected_pubkey_hex requires signed BQCKPT03."
            )
        meta_json, buffers, digest = _burgq_core.load_verified_checkpoint(str(p))
        return {
            "format": "BQCKPT01",
            "sha256": digest,
            "signed": False,
            "pubkey_hex": None,
            "metadata": json.loads(meta_json),
            "buffers": {k: len(v) for k, v in buffers.items()},
        }
    except CheckpointIntegrityError:
        raise
    except Exception as exc:
        raise CheckpointIntegrityError(str(exc)) from exc


def _restore_from_header_and_data(
    model: nn.Module,
    header_json: str,
    data_bytes: bytes,
    optimizer: Any | None,
    map_location: Any,
) -> dict[str, Any]:
    header = json.loads(header_json)
    manifest = header.get("tensors", {})
    if not isinstance(manifest, dict):
        raise CheckpointIntegrityError("Malformed checkpoint tensor manifest")
    state = _decode_tensors(manifest, data_bytes, "model.", map_location)
    model.load_state_dict(state)

    opt_json = header.get("optimizer")
    if optimizer is not None and opt_json is not None:
        _, n2d = _dtype_maps()
        mv = memoryview(data_bytes)
        rebuilt_state: dict[int, dict[str, Any]] = {}
        for pid_str, pstate in opt_json.get("state", {}).items():
            pid = int(pid_str)
            rebuilt_state[pid] = {}
            for sk, sv in pstate.items():
                if isinstance(sv, dict) and "__tensor_key__" in sv:
                    t_key = str(sv["__tensor_key__"])
                    if t_key not in manifest:
                        raise CheckpointIntegrityError(f"Missing optimizer tensor '{t_key}' in manifest")
                    rebuilt_state[pid][sk] = _decode_single_tensor(
                        manifest[t_key], mv, t_key, map_location, n2d
                    )
                else:
                    rebuilt_state[pid][sk] = sv
        optimizer.load_state_dict({"param_groups": opt_json["param_groups"], "state": rebuilt_state})
    return header


def load_checkpoint_v3(
    path: str | Path,
    model: nn.Module,
    *,
    optimizer: Any | None = None,
    map_location: str | torch.device = "cpu",
    expected_pubkey_hex: str | None = None,
) -> dict[str, Any]:
    """Load and verify a `BQCKPT03` (or `BQCKPT02`) checkpoint with optional Ed25519 pubkey enforcement."""
    p = Path(path)
    try:
        header_json, data_bytes, digest, pubkey_hex = _burgq_core.load_verified_checkpoint_v3(
            str(p), expected_pubkey_hex
        )
    except Exception as exc:
        raise CheckpointIntegrityError(str(exc)) from exc
    header = _restore_from_header_and_data(model, header_json, data_bytes, optimizer, map_location)
    magic = _peek_magic(p).decode("ascii", errors="replace")
    return {
        "format": magic,
        "sha256": digest,
        "pubkey_hex": pubkey_hex,
        "metadata": header.get("metadata", {}),
    }


def load_checkpoint(
    path: str | Path,
    model: nn.Module,
    *,
    optimizer: Any | None = None,
    map_location: str | torch.device = "cpu",
    allow_unsafe_pickle: bool = False,
    expected_pubkey_hex: str | None = None,
) -> dict[str, Any]:
    """Verify SHA-256 (and optional Ed25519) integrity and restore `BQCKPT03`/`BQCKPT02` without pickle."""
    p = Path(path)
    try:
        magic = _peek_magic(p)
    except Exception as exc:
        raise CheckpointIntegrityError(str(exc)) from exc

    if magic == b"BQCKPT03":
        return load_checkpoint_v3(
            p, model, optimizer=optimizer, map_location=map_location, expected_pubkey_hex=expected_pubkey_hex
        )

    if magic == b"BQCKPT02":
        if expected_pubkey_hex is not None:
            raise CheckpointIntegrityError("BQCKPT02 checkpoint is unsigned; expected_pubkey_hex requires BQCKPT03.")
        try:
            header_json, data_bytes, digest = _burgq_core.load_verified_checkpoint_v2(str(p))
        except Exception as exc:
            raise CheckpointIntegrityError(str(exc)) from exc
        header = _restore_from_header_and_data(model, header_json, data_bytes, optimizer, map_location)
        return {"format": "BQCKPT02", "sha256": digest, "metadata": header.get("metadata", {})}

    if expected_pubkey_hex is not None:
        raise CheckpointIntegrityError(
            "Legacy BQCKPT01 checkpoint is unsigned; expected_pubkey_hex strictly requires a signed BQCKPT03 checkpoint."
        )
    if not allow_unsafe_pickle:
        raise CheckpointIntegrityError(
            "Refusing to load legacy pickle-based BQCKPT01 checkpoint without allow_unsafe_pickle=True. "
            "Re-save the checkpoint in zero-pickle BQCKPT03/BQCKPT02 format."
        )
    import torch

    try:
        meta_json, buffers, digest = _burgq_core.load_verified_checkpoint(str(p))
    except Exception as exc:
        raise CheckpointIntegrityError(str(exc)) from exc
    state = torch.load(io.BytesIO(buffers["model_state_dict"]), map_location=map_location, weights_only=False)
    model.load_state_dict(state)
    if optimizer is not None and "optimizer_state_dict" in buffers:
        opt_state = torch.load(io.BytesIO(buffers["optimizer_state_dict"]), map_location=map_location, weights_only=False)
        optimizer.load_state_dict(opt_state)
    return {"format": "BQCKPT01", "sha256": digest, "metadata": json.loads(meta_json)}


def save_state_dict_v2(
    path: str | Path,
    state_dict: dict[str, torch.Tensor],
    metadata: dict[str, Any] | None = None,
) -> str:
    """Save an arbitrary tensor dictionary (e.g. LoRA adapters) in zero-pickle BQCKPT02 format."""
    manifest: dict[str, Any] = {}
    chunks: list[bytes] = []
    offset = [0]
    _encode_tensors(state_dict, "adapter.", manifest, chunks, offset)
    header = {"metadata": metadata or {}, "tensors": manifest, "optimizer": None}
    try:
        return str(_burgq_core.save_verified_checkpoint_v2(
            str(path), json.dumps(header, sort_keys=True), b"".join(chunks)
        ))
    except Exception as exc:
        raise CheckpointIntegrityError(f"Failed to save BQCKPT02 tensor dict: {exc}") from exc


def load_state_dict_v2(
    path: str | Path,
    *,
    map_location: str | torch.device = "cpu",
) -> tuple[dict[str, torch.Tensor], dict[str, Any], str]:
    """Load an arbitrary tensor dictionary saved with `save_state_dict_v2`."""
    try:
        header_json, data_bytes, digest = _burgq_core.load_verified_checkpoint_v2(str(path))
    except Exception as exc:
        raise CheckpointIntegrityError(str(exc)) from exc
    header = json.loads(header_json)
    state = _decode_tensors(header.get("tensors", {}), data_bytes, "adapter.", map_location)
    return state, header.get("metadata", {}), digest


__all__ = [
    "generate_ed25519_keypair",
    "inspect_checkpoint",
    "load_checkpoint",
    "load_checkpoint_v3",
    "load_state_dict_v2",
    "save_checkpoint",
    "save_checkpoint_v3",
    "save_state_dict_v2",
]
