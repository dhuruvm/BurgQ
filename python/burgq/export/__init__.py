"""Zero-pickle universal export & interoperability suite (SafeTensors, PEFT, GGUF v3, ONNX).

Works cleanly with zero mandatory external dependencies for `SafeTensors`, `PEFT`, `GGUF v3`
(`F32`, `F16`, and block-32 `Q8_0`), and `BQCKPT02`. `ONNX` export checks `onnx` cleanly.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any

import numpy as np

# SafeTensors dtype <-> numpy dtype mapping
_ST_TO_NP: dict[str, tuple[np.dtype[Any], int]] = {
    "BOOL": (np.dtype(np.bool_), 1),
    "U8": (np.dtype(np.uint8), 1),
    "I8": (np.dtype(np.int8), 1),
    "I16": (np.dtype("<i2"), 2),
    "U16": (np.dtype("<u2"), 2),
    "I32": (np.dtype("<i4"), 4),
    "U32": (np.dtype("<u4"), 4),
    "I64": (np.dtype("<i8"), 8),
    "U64": (np.dtype("<u8"), 8),
    "F16": (np.dtype("<f2"), 2),
    "BF16": (np.dtype("<u2"), 2),  # raw 16-bit bfloat16 payload
    "F32": (np.dtype("<f4"), 4),
    "F64": (np.dtype("<f8"), 8),
}

_NP_TO_ST: dict[str, str] = {
    "bool": "BOOL",
    "uint8": "U8",
    "int8": "I8",
    "int16": "I16",
    "uint16": "U16",
    "int32": "I32",
    "uint32": "U32",
    "int64": "I64",
    "uint64": "U64",
    "float16": "F16",
    "float32": "F32",
    "float64": "F64",
}


def _to_numpy_entry(tensor: Any) -> tuple[str, list[int], bytes]:
    """Convert a PyTorch Tensor or NumPy ndarray into `(safetensors_dtype, shape, le_bytes)`."""
    if hasattr(tensor, "detach") and hasattr(tensor, "cpu"):
        import torch

        t = tensor.detach().cpu().contiguous()
        if t.dtype == torch.bfloat16:
            raw = t.view(torch.uint16).numpy().astype("<u2", copy=False).tobytes()
            return "BF16", list(t.shape), raw
        arr = t.numpy()
    else:
        arr = np.ascontiguousarray(tensor)
    st_dtype = _NP_TO_ST.get(arr.dtype.name)
    if st_dtype is None:
        raise ValueError(f"Unsupported tensor dtype '{arr.dtype}' for SafeTensors export.")
    le_arr = arr.astype(arr.dtype.newbyteorder("<"), copy=False)
    return st_dtype, list(arr.shape), le_arr.tobytes()


def save_safetensors(
    path: str | Path,
    tensors: dict[str, Any],
    *,
    metadata: dict[str, str] | None = None,
) -> Path:
    """Write a Hugging Face SafeTensors v1 binary file (zero pickle, zero external deps)."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}

    chunks: list[bytes] = []
    offset = 0
    for name in sorted(tensors.keys()):
        st_dtype, shape, raw = _to_numpy_entry(tensors[name])
        end = offset + len(raw)
        header[name] = {"dtype": st_dtype, "shape": shape, "data_offsets": [offset, end]}
        chunks.append(raw)
        offset = end

    header_bytes = json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")
    # Pad header to 8-byte alignment with spaces per SafeTensors spec
    pad = (8 - (len(header_bytes) % 8)) % 8
    if pad:
        header_bytes += b" " * pad

    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    with open(tmp_path, "wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for ch in chunks:
            f.write(ch)
    tmp_path.replace(out_path)
    return out_path


def load_safetensors(
    path: str | Path,
    *,
    as_torch: bool = False,
    device: str = "cpu",
) -> tuple[dict[str, Any], dict[str, str]]:
    """Read a SafeTensors v1 file into NumPy arrays or PyTorch tensors (zero pickle)."""
    raw = Path(path).read_bytes()
    if len(raw) < 8:
        raise ValueError("Invalid SafeTensors file: shorter than 8 bytes.")
    (header_len,) = struct.unpack("<Q", raw[:8])
    data_start = 8 + header_len
    if data_start > len(raw):
        raise ValueError("Invalid SafeTensors file: truncated header.")
    header = json.loads(raw[8:data_start].decode("utf-8"))
    metadata = dict(header.pop("__metadata__", {}))
    mv = memoryview(raw)[data_start:]

    out: dict[str, Any] = {}
    for name, entry in header.items():
        st_dtype = entry["dtype"]
        shape = [int(d) for d in entry["shape"]]
        start, end = int(entry["data_offsets"][0]), int(entry["data_offsets"][1])
        if st_dtype not in _ST_TO_NP:
            raise ValueError(f"Unsupported SafeTensors dtype '{st_dtype}' for tensor '{name}'.")
        np_dtype, _ = _ST_TO_NP[st_dtype]
        arr = np.frombuffer(mv[start:end], dtype=np_dtype).reshape(shape).copy()
        if as_torch:
            import torch

            if st_dtype == "BF16":
                t = torch.from_numpy(arr.view(np.uint16)).view(torch.bfloat16).reshape(shape)
            else:
                t = torch.from_numpy(arr)
            out[name] = t.to(device=device)
        else:
            out[name] = arr
    return out, metadata


def export_peft_adapter(
    model: Any,
    output_dir: str | Path,
    *,
    base_model_name: str = "",
    lora_r: int = 8,
    lora_alpha: float = 16.0,
    target_modules: list[str] | str | None = None,
) -> Path:
    """Export trainable LoRA/DoRA/QuantumLoRA adapter tensors in PEFT-compatible layout."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    trainable = {
        name: param.detach().cpu()
        for name, param in model.named_parameters()
        if param.requires_grad
    }
    if not trainable:
        raise ValueError("Model has no trainable adapter parameters to export.")

    save_safetensors(
        out_dir / "adapter_model.safetensors",
        trainable,
        metadata={"format": "burgq_peft_v2", "base_model": base_model_name},
    )
    peft_cfg = {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "base_model_name_or_path": base_model_name,
        "r": int(lora_r),
        "lora_alpha": float(lora_alpha),
        "target_modules": target_modules if isinstance(target_modules, list) else ([target_modules] if target_modules else []),
        "bias": "none",
        "burgq_adapter_version": "2.0.0",
    }
    (out_dir / "adapter_config.json").write_text(json.dumps(peft_cfg, indent=2), encoding="utf-8")

    quantum_meta: list[dict[str, Any]] = []
    for name, mod in model.named_modules():
        if hasattr(mod, "circuit") and hasattr(mod, "backend") and hasattr(mod, "num_qubits"):
            quantum_meta.append({
                "module": name,
                "qubits": int(mod.num_qubits),
                "layers": int(getattr(mod, "n_layers", 1)),
                "backend": str(mod.backend.name),
                "bhir": json.loads(mod.compiled_artifact.bhir_json) if hasattr(mod, "compiled_artifact") else {},
            })
    if quantum_meta:
        (out_dir / "burgq_quantum_adapters.json").write_text(
            json.dumps(quantum_meta, indent=2), encoding="utf-8"
        )
    return out_dir


def load_peft_adapter(
    adapter_dir: str | Path,
    model: Any,
    *,
    strict: bool = False,
) -> dict[str, Any]:
    """Load trainable adapter tensors from a directory produced by `export_peft_adapter`."""
    import torch

    d = Path(adapter_dir)
    tensors, meta = load_safetensors(d / "adapter_model.safetensors", as_torch=True)
    named = dict(model.named_parameters())
    loaded = 0
    missing: list[str] = []
    with torch.no_grad():
        for k, v in tensors.items():
            if k in named:
                named[k].copy_(v.to(device=named[k].device, dtype=named[k].dtype))
                loaded += 1
            else:
                missing.append(k)
    if strict and missing:
        raise KeyError(f"Missing PEFT adapter keys in model: {missing}")
    cfg = json.loads((d / "adapter_config.json").read_text(encoding="utf-8")) if (d / "adapter_config.json").is_file() else {}
    return {"loaded_tensors": loaded, "missing": missing, "metadata": meta, "config": cfg}


# ---------------------------------------------------------------------------
# GGUF v3 Binary Writer & Inspector (F32, F16, Q8_0)
# ---------------------------------------------------------------------------
_GGUF_MAGIC = b"GGUF"
_GGUF_VERSION = 3
_GGUF_TYPE_UINT32 = 4
_GGUF_TYPE_INT32 = 5
_GGUF_TYPE_FLOAT32 = 6
_GGUF_TYPE_BOOL = 7
_GGUF_TYPE_STRING = 8
_GGUF_TYPE_ARRAY = 9
_GGML_TYPE_F32 = 0
_GGML_TYPE_F16 = 1
_GGML_TYPE_Q8_0 = 8
_LLAMA_FTYPE_ALL_F32 = 0
_LLAMA_FTYPE_MOSTLY_F16 = 1
_LLAMA_FTYPE_MOSTLY_Q8_0 = 7


def _gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _gguf_array_str(items: list[str]) -> bytes:
    out = bytearray(struct.pack("<IQ", _GGUF_TYPE_STRING, len(items)))
    for s in items:
        out.extend(_gguf_str(s))
    return bytes(out)


def _gguf_array_i32(items: list[int]) -> bytes:
    arr = np.asarray(items, dtype="<i4")
    return struct.pack("<IQ", _GGUF_TYPE_INT32, len(arr)) + arr.tobytes()


def _gguf_array_f32(items: list[float]) -> bytes:
    arr = np.asarray(items, dtype="<f4")
    return struct.pack("<IQ", _GGUF_TYPE_FLOAT32, len(arr)) + arr.tobytes()


def _quantize_q8_0(arr: np.ndarray) -> bytes:
    """Block-32 symmetric Q8_0 encoding matching GGML layout (fp16 scale + 32 int8 quants)."""
    flat = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1)
    pad = (32 - (flat.size % 32)) % 32
    if pad:
        flat = np.concatenate([flat, np.zeros(pad, dtype=np.float32)])
    blocks = flat.reshape(-1, 32)
    amax = np.max(np.abs(blocks), axis=1)
    scales = np.where(amax > 0.0, amax / 127.0, 0.0).astype("<f2")
    inv = np.where(scales.astype(np.float32) > 0.0, 1.0 / scales.astype(np.float32), 0.0)[:, None]
    quants = np.clip(np.rint(blocks * inv), -127, 127).astype(np.int8)
    block_dtype = np.dtype([("d", "<f2"), ("qs", "i1", (32,))])
    packed = np.empty(blocks.shape[0], dtype=block_dtype)
    packed["d"] = scales
    packed["qs"] = quants
    return packed.tobytes()


def export_gguf(
    path: str | Path,
    tensors: dict[str, Any],
    *,
    architecture: str = "burgq_lm",
    quantization: str = "f16",
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Export tensors into a spec-compliant GGUF v3 binary file (`f32`, `f16`, or `q8_0`)."""
    q = quantization.lower()
    if q not in ("f32", "f16", "q8_0"):
        raise ValueError(f"Unsupported GGUF quantization '{quantization}'. Expected: f32, f16, q8_0.")

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    kvs: list[tuple[str, int, bytes]] = [
        ("general.architecture", _GGUF_TYPE_STRING, _gguf_str(architecture)),
        ("general.file_type", _GGUF_TYPE_UINT32, struct.pack("<I", _GGML_TYPE_Q8_0 if q == "q8_0" else (_GGML_TYPE_F16 if q == "f16" else _GGML_TYPE_F32))),
        ("burgq.version", _GGUF_TYPE_STRING, _gguf_str("2.0.0")),
    ]
    for k, v in (metadata or {}).items():
        if isinstance(v, bool):
            kvs.append((str(k), _GGUF_TYPE_UINT32, struct.pack("<I", int(v))))
        elif isinstance(v, int):
            kvs.append((str(k), _GGUF_TYPE_UINT32, struct.pack("<I", v)))
        elif isinstance(v, float):
            kvs.append((str(k), _GGUF_TYPE_FLOAT32, struct.pack("<f", v)))
        else:
            kvs.append((str(k), _GGUF_TYPE_STRING, _gguf_str(str(v))))

    tensor_entries: list[tuple[str, list[int], int, int]] = []
    data_chunks: list[bytes] = []
    offset = 0
    for name in sorted(tensors.keys()):
        t = tensors[name]
        if hasattr(t, "detach") and hasattr(t, "cpu"):
            arr = t.detach().cpu().float().numpy()
        else:
            arr = np.asarray(t, dtype=np.float32)
        if q == "q8_0" and arr.ndim >= 2 and arr.size >= 32:
            raw = _quantize_q8_0(arr)
            ggml_t = _GGML_TYPE_Q8_0
        elif q == "f16":
            raw = np.ascontiguousarray(arr, dtype="<f2").tobytes()
            ggml_t = _GGML_TYPE_F16
        else:
            raw = np.ascontiguousarray(arr, dtype="<f4").tobytes()
            ggml_t = _GGML_TYPE_F32

        pad = (32 - (offset % 32)) % 32
        if pad:
            data_chunks.append(b"\x00" * pad)
            offset += pad
        tensor_entries.append((name, list(arr.shape), ggml_t, offset))
        data_chunks.append(raw)
        offset += len(raw)

    buf = bytearray()
    buf.extend(_GGUF_MAGIC)
    buf.extend(struct.pack("<IQQ", _GGUF_VERSION, len(tensor_entries), len(kvs)))
    for k, ty, val_b in kvs:
        buf.extend(_gguf_str(k))
        buf.extend(struct.pack("<I", ty))
        buf.extend(val_b)
    for name, shape, ggml_t, off in tensor_entries:
        buf.extend(_gguf_str(name))
        buf.extend(struct.pack("<I", len(shape)))
        for d in reversed(shape):  # GGML stores innermost dim first
            buf.extend(struct.pack("<Q", int(d)))
        buf.extend(struct.pack("<IQ", ggml_t, off))

    # Align start of tensor data region to 32 bytes
    align_pad = (32 - (len(buf) % 32)) % 32
    if align_pad:
        buf.extend(b"\x00" * align_pad)
    for ch in data_chunks:
        buf.extend(ch)

    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp_path.write_bytes(bytes(buf))
    tmp_path.replace(out_path)
    return out_path


def _permute_rope_neox_to_llama(w: np.ndarray, n_heads: int) -> np.ndarray:
    """Permute Q/K projection rows from NeoX split-half RoPE to llama.cpp interleaved RoPE."""
    out_dim, in_dim = w.shape
    head_dim = out_dim // n_heads
    return np.ascontiguousarray(
        w.reshape(n_heads, 2, head_dim // 2, in_dim).transpose(0, 2, 1, 3).reshape(out_dim, in_dim)
    )


def export_llama_gguf(
    path: str | Path,
    model: Any,
    *,
    tokenizer_json_path: str | Path | None = None,
    quantization: str = "q8_0",
    model_name: str = "Burg Mantis",
) -> Path:
    """Export a `BurgQCausalLM` into a 100% Ollama / `llama.cpp`-runnable GGUF v3 file."""
    q = quantization.lower()
    if q not in ("f32", "f16", "q8_0"):
        raise ValueError(f"Unsupported GGUF quantization '{quantization}'. Expected: f32, f16, q8_0.")

    cfg = model.config
    sd = model.state_dict()
    n_heads = int(cfg.num_attention_heads)
    n_kv = int(cfg.num_key_value_heads)
    head_dim = int(cfg.hidden_size) // n_heads
    ftype = _LLAMA_FTYPE_MOSTLY_Q8_0 if q == "q8_0" else (_LLAMA_FTYPE_MOSTLY_F16 if q == "f16" else _LLAMA_FTYPE_ALL_F32)

    kvs: list[tuple[str, int, bytes]] = [
        ("general.architecture", _GGUF_TYPE_STRING, _gguf_str("llama")),
        ("general.name", _GGUF_TYPE_STRING, _gguf_str(model_name)),
        ("general.file_type", _GGUF_TYPE_UINT32, struct.pack("<I", ftype)),
        ("general.quantization_version", _GGUF_TYPE_UINT32, struct.pack("<I", 2)),
        ("burgq.version", _GGUF_TYPE_STRING, _gguf_str("2.0.0")),
        ("llama.vocab_size", _GGUF_TYPE_UINT32, struct.pack("<I", int(cfg.vocab_size))),
        ("llama.context_length", _GGUF_TYPE_UINT32, struct.pack("<I", int(cfg.max_position_embeddings))),
        ("llama.embedding_length", _GGUF_TYPE_UINT32, struct.pack("<I", int(cfg.hidden_size))),
        ("llama.block_count", _GGUF_TYPE_UINT32, struct.pack("<I", int(cfg.num_hidden_layers))),
        ("llama.feed_forward_length", _GGUF_TYPE_UINT32, struct.pack("<I", int(cfg.intermediate_size))),
        ("llama.attention.head_count", _GGUF_TYPE_UINT32, struct.pack("<I", n_heads)),
        ("llama.attention.head_count_kv", _GGUF_TYPE_UINT32, struct.pack("<I", n_kv)),
        ("llama.attention.layer_norm_rms_epsilon", _GGUF_TYPE_FLOAT32, struct.pack("<f", float(cfg.rms_norm_eps))),
        ("llama.rope.dimension_count", _GGUF_TYPE_UINT32, struct.pack("<I", head_dim)),
        ("llama.rope.freq_base", _GGUF_TYPE_FLOAT32, struct.pack("<f", float(cfg.rope_theta))),
    ]

    if tokenizer_json_path is not None and Path(tokenizer_json_path).is_file():
        tok_data = json.loads(Path(tokenizer_json_path).read_text(encoding="utf-8"))
        vocab_size = int(cfg.vocab_size)
        tokens = [""] * vocab_size
        for tok_str, tid in tok_data.get("model", {}).get("vocab", {}).items():
            idx = int(tid)
            if 0 <= idx < vocab_size:
                tokens[idx] = str(tok_str)
        special_ids: set[int] = set()
        bos_id, eos_id, eot_id, pad_id = 1, 2, 4, 0
        for added in tok_data.get("added_tokens", []):
            idx = int(added["id"])
            content = str(added["content"])
            if 0 <= idx < vocab_size:
                tokens[idx] = content
            if added.get("special"):
                special_ids.add(idx)
            if content == "<|bos|>":
                bos_id = idx
            elif content == "<|eos|>":
                eos_id = idx
            elif content == "<|im_end|>":
                eot_id = idx
            elif content == "<|pad|>":
                pad_id = idx
        for i in range(vocab_size):
            if not tokens[i]:
                tokens[i] = f"<|unk_{i}|>"
        token_types = [3 if i in special_ids else 1 for i in range(vocab_size)]
        scores = [0.0] * vocab_size
        raw_merges = tok_data.get("model", {}).get("merges", [])
        merges = [f"{m[0]} {m[1]}" if isinstance(m, list) else str(m) for m in raw_merges]
        chat_tpl = (
            "{% for message in messages %}"
            "<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n"
            "{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
        )
        kvs.extend([
            ("tokenizer.ggml.model", _GGUF_TYPE_STRING, _gguf_str("gpt2")),
            ("tokenizer.ggml.pre", _GGUF_TYPE_STRING, _gguf_str("gpt-2")),
            ("tokenizer.ggml.tokens", _GGUF_TYPE_ARRAY, _gguf_array_str(tokens)),
            ("tokenizer.ggml.scores", _GGUF_TYPE_ARRAY, _gguf_array_f32(scores)),
            ("tokenizer.ggml.token_type", _GGUF_TYPE_ARRAY, _gguf_array_i32(token_types)),
            ("tokenizer.ggml.merges", _GGUF_TYPE_ARRAY, _gguf_array_str(merges)),
            ("tokenizer.ggml.bos_token_id", _GGUF_TYPE_UINT32, struct.pack("<I", bos_id)),
            ("tokenizer.ggml.eos_token_id", _GGUF_TYPE_UINT32, struct.pack("<I", eot_id)),
            ("tokenizer.ggml.eot_token_id", _GGUF_TYPE_UINT32, struct.pack("<I", eot_id)),
            ("tokenizer.ggml.padding_token_id", _GGUF_TYPE_UINT32, struct.pack("<I", pad_id)),
            ("tokenizer.ggml.unknown_token_id", _GGUF_TYPE_UINT32, struct.pack("<I", pad_id)),
            ("tokenizer.ggml.add_bos_token", _GGUF_TYPE_BOOL, struct.pack("<?", True)),
            ("tokenizer.ggml.add_eos_token", _GGUF_TYPE_BOOL, struct.pack("<?", False)),
            ("tokenizer.chat_template", _GGUF_TYPE_STRING, _gguf_str(chat_tpl)),
        ])

    def _np_f32(key: str) -> np.ndarray:
        t = sd[key]
        if hasattr(t, "detach") and hasattr(t, "cpu"):
            return t.detach().cpu().float().numpy()
        return np.asarray(t, dtype=np.float32)

    mapped: list[tuple[str, np.ndarray]] = [
        ("token_embd.weight", _np_f32("embed_tokens.weight")),
        ("output_norm.weight", _np_f32("norm.weight")),
        ("output.weight", _np_f32("lm_head.weight" if "lm_head.weight" in sd else "embed_tokens.weight")),
    ]
    for i in range(int(cfg.num_hidden_layers)):
        p = f"layers.{i}"
        mapped.extend([
            (f"blk.{i}.attn_norm.weight", _np_f32(f"{p}.input_layernorm.weight")),
            (f"blk.{i}.attn_q.weight", _permute_rope_neox_to_llama(_np_f32(f"{p}.self_attn.q_proj.weight"), n_heads)),
            (f"blk.{i}.attn_k.weight", _permute_rope_neox_to_llama(_np_f32(f"{p}.self_attn.k_proj.weight"), n_kv)),
            (f"blk.{i}.attn_v.weight", _np_f32(f"{p}.self_attn.v_proj.weight")),
            (f"blk.{i}.attn_output.weight", _np_f32(f"{p}.self_attn.o_proj.weight")),
            (f"blk.{i}.ffn_norm.weight", _np_f32(f"{p}.post_attention_layernorm.weight")),
            (f"blk.{i}.ffn_gate.weight", _np_f32(f"{p}.mlp.gate_proj.weight")),
            (f"blk.{i}.ffn_up.weight", _np_f32(f"{p}.mlp.up_proj.weight")),
            (f"blk.{i}.ffn_down.weight", _np_f32(f"{p}.mlp.down_proj.weight")),
        ])

    tensor_entries: list[tuple[str, list[int], int, int]] = []
    data_chunks: list[bytes] = []
    offset = 0
    for name, arr in mapped:
        if arr.ndim == 1:
            # llama.cpp requires 1D RMSNorm tensors in F32
            raw = np.ascontiguousarray(arr, dtype="<f4").tobytes()
            ggml_t = _GGML_TYPE_F32
        elif q == "q8_0" and arr.size >= 32:
            raw = _quantize_q8_0(arr)
            ggml_t = _GGML_TYPE_Q8_0
        elif q == "f16":
            raw = np.ascontiguousarray(arr, dtype="<f2").tobytes()
            ggml_t = _GGML_TYPE_F16
        else:
            raw = np.ascontiguousarray(arr, dtype="<f4").tobytes()
            ggml_t = _GGML_TYPE_F32

        pad = (32 - (offset % 32)) % 32
        if pad:
            data_chunks.append(b"\x00" * pad)
            offset += pad
        tensor_entries.append((name, list(arr.shape), ggml_t, offset))
        data_chunks.append(raw)
        offset += len(raw)

    buf = bytearray()
    buf.extend(_GGUF_MAGIC)
    buf.extend(struct.pack("<IQQ", _GGUF_VERSION, len(tensor_entries), len(kvs)))
    for k, ty, val_b in kvs:
        buf.extend(_gguf_str(k))
        buf.extend(struct.pack("<I", ty))
        buf.extend(val_b)
    for name, shape, ggml_t, off in tensor_entries:
        buf.extend(_gguf_str(name))
        buf.extend(struct.pack("<I", len(shape)))
        for d in reversed(shape):
            buf.extend(struct.pack("<Q", int(d)))
        buf.extend(struct.pack("<IQ", ggml_t, off))

    align_pad = (32 - (len(buf) % 32)) % 32
    if align_pad:
        buf.extend(b"\x00" * align_pad)
    for ch in data_chunks:
        buf.extend(ch)

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp_path.write_bytes(bytes(buf))
    tmp_path.replace(out_path)
    return out_path


def inspect_gguf(path: str | Path) -> dict[str, Any]:
    """Validate and inspect header fields of a GGUF v3 binary file."""
    data = Path(path).read_bytes()
    if len(data) < 24 or data[:4] != _GGUF_MAGIC:
        raise ValueError("Not a valid GGUF file (bad magic header).")
    version, n_tensors, n_kv = struct.unpack("<IQQ", data[4:24])
    return {
        "magic": data[:4].decode("ascii"),
        "version": int(version),
        "tensor_count": int(n_tensors),
        "metadata_kv_count": int(n_kv),
        "total_bytes": len(data),
    }


def export_onnx(
    model: Any,
    example_inputs: Any,
    output_path: str | Path,
    *,
    opset_version: int = 17,
) -> Path:
    """Export a PyTorch model to ONNX (requires optional `burgq[export]`)."""
    try:
        import onnx  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "ONNX export requires the 'onnx' package. Install with: pip install 'burgq[export]'"
        ) from exc
    import torch

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(model, example_inputs, str(out), opset_version=opset_version)
    return out


def export_model(
    model: Any,
    output_path: str | Path,
    *,
    format: str = "safetensors",
    example_inputs: Any | None = None,
) -> Path:
    """Unified export dispatcher across `safetensors`, `peft`, `gguf[:q8_0|f16|f32]`, `bqckpt02`, `onnx`, `mlir`, `openqasm3`, `qir`."""
    fmt = format.strip().lower()
    out = Path(output_path)
    if fmt == "safetensors":
        return save_safetensors(out, model.state_dict(), metadata={"burgq_version": "2.0.0"})
    if fmt == "peft":
        return export_peft_adapter(model, out)
    if fmt == "gguf" or fmt.startswith("gguf:"):
        quant = fmt.split(":", 1)[1] if ":" in fmt else "f16"
        return export_gguf(out, model.state_dict(), quantization=quant)
    if fmt == "bqckpt02":
        from burgq.training.checkpoints import save_checkpoint

        save_checkpoint(out, model)
        return out
    if fmt == "onnx":
        if example_inputs is None:
            raise ValueError("ONNX export requires `example_inputs`.")
        return export_onnx(model, example_inputs, out)
    if fmt in ("mlir", "openqasm3", "qir"):
        q_layers = [m for m in model.modules() if hasattr(m, "export_mlir")] if hasattr(model, "modules") else [model]
        if not q_layers:
            raise ValueError(f"Model has no QuantumLayer to export as '{fmt}'.")
        ql = q_layers[0]
        text = ql.export_mlir() if fmt == "mlir" else (ql.export_openqasm3() if fmt == "openqasm3" else ql.export_qir())
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        return out
    raise ValueError(
        f"Unsupported export format '{format}'. Expected: safetensors, peft, gguf[:f32|f16|q8_0], bqckpt02, onnx, mlir, openqasm3, qir."
    )


__all__ = [
    "export_gguf",
    "export_llama_gguf",
    "export_model",
    "export_onnx",
    "export_peft_adapter",
    "inspect_gguf",
    "load_peft_adapter",
    "load_safetensors",
    "save_safetensors",
]
