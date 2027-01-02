"""Streaming data pipeline, chat templates, sequence packing, and deterministic byte tokenizer."""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset


class SimpleByteTokenizer:
    """Zero-dependency UTF-8 byte tokenizer (`vocab_size=261`) for instant offline LLM runs."""

    pad_token_id = 0
    bos_token_id = 1
    eos_token_id = 2
    im_start_id = 3
    im_end_id = 4
    byte_offset = 5
    vocab_size = 261

    def encode(self, text: str, *, add_bos: bool = True, add_eos: bool = False) -> list[int]:
        ids: list[int] = [self.bos_token_id] if add_bos else []
        ids.extend(b + self.byte_offset for b in text.encode("utf-8"))
        if add_eos:
            ids.append(self.eos_token_id)
        return ids

    def decode(self, ids: Sequence[int], *, skip_special_tokens: bool = True) -> str:
        raw = bytearray()
        for tid in ids:
            t = int(tid)
            if t < self.byte_offset:
                if not skip_special_tokens and t == self.eos_token_id:
                    raw.extend(b"<eos>")
                continue
            b = t - self.byte_offset
            if 0 <= b < 256:
                raw.append(b)
        return raw.decode("utf-8", errors="replace")


class BurgQBPETokenizer:
    """Custom Byte-Level BPE tokenizer trained from scratch with Hugging Face `tokenizers`."""

    SPECIAL_TOKENS = (
        "<|pad|>",
        "<|bos|>",
        "<|eos|>",
        "<|im_start|>",
        "<|im_end|>",
        "<tool_call>",
        "</tool_call>",
        "<tool_response>",
        "</tool_response>",
        "<think>",
        "</think>",
    )

    def __init__(self, tokenizer_obj: Any) -> None:
        self._tok = tokenizer_obj

        def _tid(tok_s: str, default: int) -> int:
            val = self._tok.token_to_id(tok_s)
            return int(val) if val is not None else default

        self.pad_token_id = _tid("<|pad|>", 0)
        self.bos_token_id = _tid("<|bos|>", 1)
        self.eos_token_id = _tid("<|eos|>", 2)
        self.im_start_id = _tid("<|im_start|>", 3)
        self.im_end_id = _tid("<|im_end|>", 4)
        self.vocab_size = int(self._tok.get_vocab_size())

    @classmethod
    def train_from_iterator(
        cls,
        texts: Iterable[str],
        *,
        vocab_size: int = 16384,
        min_frequency: int = 2,
    ) -> BurgQBPETokenizer:
        try:
            from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
        except ImportError as exc:
            raise ImportError(
                "Training a custom BPE tokenizer requires 'tokenizers'. Install with: pip install tokenizers"
            ) from exc

        tok = Tokenizer(models.BPE())
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=int(vocab_size),
            min_frequency=int(min_frequency),
            special_tokens=list(cls.SPECIAL_TOKENS),
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=True,
        )
        tok.train_from_iterator(texts, trainer=trainer)
        return cls(tok)

    @classmethod
    def from_file(cls, path: str | Path) -> BurgQBPETokenizer:
        try:
            from tokenizers import Tokenizer
        except ImportError as exc:
            raise ImportError(
                "Loading a custom BPE tokenizer requires 'tokenizers'. Install with: pip install tokenizers"
            ) from exc
        return cls(Tokenizer.from_file(str(path)))

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        self._tok.save(str(p))
        return p

    def token_to_id(self, token: str) -> int | None:
        return self._tok.token_to_id(token)

    def encode(self, text: str, *, add_bos: bool = True, add_eos: bool = False) -> list[int]:
        ids: list[int] = [self.bos_token_id] if add_bos else []
        ids.extend(self._tok.encode(text).ids)
        if add_eos:
            ids.append(self.eos_token_id)
        return ids

    def decode(self, ids: Sequence[int], *, skip_special_tokens: bool = True) -> str:
        clean_ids = [int(i) for i in ids]
        if skip_special_tokens:
            return self._tok.decode(clean_ids, skip_special_tokens=True)
        return self._tok.decode(clean_ids, skip_special_tokens=False)


def load_tokenizer(name_or_path: str = "byte") -> Any:
    """Return `SimpleByteTokenizer`, local `BurgQBPETokenizer`, or HF `AutoTokenizer`."""
    if name_or_path.lower() in ("byte", "simple_byte", "burgq_byte"):
        return SimpleByteTokenizer()
    p = Path(name_or_path)
    if p.is_file() and p.suffix == ".json":
        return BurgQBPETokenizer.from_file(p)
    if p.is_dir() and (p / "tokenizer.json").is_file():
        return BurgQBPETokenizer.from_file(p / "tokenizer.json")
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise ImportError(
            f"Loading tokenizer '{name_or_path}' requires 'transformers'. Install with: pip install 'burgq[llm]'"
        ) from exc
    return AutoTokenizer.from_pretrained(name_or_path)


def format_chat_messages(
    messages: Sequence[dict[str, str]],
    *,
    template: str = "chatml",
) -> str:
    """Format OpenAI-style `[{role, content}, ...]` messages into a standard chat prompt."""
    t = template.lower()
    parts: list[str] = []
    if t == "chatml":
        for m in messages:
            parts.append(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n")
    elif t == "llama3":
        for m in messages:
            parts.append(f"<|start_header_id|>{m['role']}<|end_header_id|>\n\n{m['content']}<|eot_id|>")
    elif t == "alpaca":
        sys_msg = ""
        user_msg = ""
        asst_msg = ""
        for m in messages:
            if m["role"] == "system":
                sys_msg = m["content"]
            elif m["role"] == "user":
                user_msg = m["content"]
            elif m["role"] == "assistant":
                asst_msg = m["content"]
        if sys_msg:
            parts.append(f"### System:\n{sys_msg}\n\n")
        parts.append(f"### Instruction:\n{user_msg}\n\n### Response:\n{asst_msg}")
    else:
        raise ValueError(f"Unsupported chat template '{template}'. Expected: chatml, llama3, alpaca.")
    return "".join(parts)


class PackedSequenceDataset(Dataset[Any]):
    """Packs multiple `(prompt, response)` or multi-turn conversations into fixed-length blocks.

    Preserves exact multi-turn dialogue order and optionally returns per-token `doc_ids` for
    block-diagonal causal attention & GDN-2 document-boundary resets.
    """

    def __init__(
        self,
        samples: Sequence[dict[str, Any]],
        tokenizer: Any,
        *,
        max_seq_length: int = 256,
        assistant_only_loss: bool = True,
        return_doc_ids: bool = False,
    ) -> None:
        self.max_seq_length = int(max_seq_length)
        self.return_doc_ids = bool(return_doc_ids)
        raw_pad = getattr(tokenizer, "pad_token_id", 0)
        pad_id = int(raw_pad) if raw_pad is not None else 0
        raw_eos = getattr(tokenizer, "eos_token_id", 2)
        eos_id = int(raw_eos) if raw_eos is not None else 2

        stream_ids: list[int] = []
        stream_labels: list[int] = []
        stream_docs: list[int] = []
        for doc_idx, s in enumerate(samples):
            sample_ids: list[int] = []
            sample_labels: list[int] = []
            if "messages" in s:
                for mi, m in enumerate(s["messages"]):
                    turn_txt = f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n"
                    t_ids = tokenizer.encode(turn_txt, add_bos=(mi == 0), add_eos=False)
                    sample_ids.extend(t_ids)
                    if assistant_only_loss and m.get("role") != "assistant":
                        sample_labels.extend([-100] * len(t_ids))
                    else:
                        sample_labels.extend(t_ids)
                if not sample_ids or sample_ids[-1] != eos_id:
                    sample_ids.append(eos_id)
                    sample_labels.append(eos_id if not assistant_only_loss else -100)
            else:
                prompt_text = str(s.get("prompt", ""))
                asst_text = str(s.get("response", s.get("completion", s.get("text", ""))))
                p_ids = tokenizer.encode(prompt_text, add_bos=True, add_eos=False) if prompt_text else []
                r_ids = tokenizer.encode(asst_text, add_bos=(not p_ids), add_eos=True)
                if not r_ids or r_ids[-1] != eos_id:
                    r_ids.append(eos_id)
                sample_ids = p_ids + r_ids
                sample_labels = ([-100] * len(p_ids) + r_ids) if assistant_only_loss else list(sample_ids)
            stream_ids.extend(sample_ids)
            stream_labels.extend(sample_labels)
            stream_docs.extend([doc_idx] * len(sample_ids))

        self.input_ids: list[torch.Tensor] = []
        self.labels: list[torch.Tensor] = []
        self.doc_ids: list[torch.Tensor] = []
        for start in range(0, len(stream_ids), self.max_seq_length):
            chunk_i = stream_ids[start : start + self.max_seq_length]
            chunk_l = stream_labels[start : start + self.max_seq_length]
            chunk_d = stream_docs[start : start + self.max_seq_length]
            if len(chunk_i) < 2:
                continue
            pad_len = self.max_seq_length - len(chunk_i)
            if pad_len > 0:
                chunk_i = chunk_i + [pad_id] * pad_len
                chunk_l = chunk_l + [-100] * pad_len
                chunk_d = chunk_d + [-1] * pad_len
            self.input_ids.append(torch.tensor(chunk_i, dtype=torch.long))
            self.labels.append(torch.tensor(chunk_l, dtype=torch.long))
            self.doc_ids.append(torch.tensor(chunk_d, dtype=torch.long))

    def __len__(self) -> int:
        return len(self.input_ids)

    def __getitem__(self, idx: int) -> Any:
        if self.return_doc_ids:
            return self.input_ids[idx], self.labels[idx], self.doc_ids[idx]
        return self.input_ids[idx], self.labels[idx]


class StreamingShardLoader:
    """Deterministic shard-resumable JSONL loader (zero duplicate/dropped samples on resume, VG-8)."""

    def __init__(self, shard_paths: Sequence[str | Path]) -> None:
        self.shard_paths = [Path(p) for p in sorted(str(x) for x in shard_paths)]
        self.shard_idx = 0
        self.line_idx = 0

    def state_dict(self) -> dict[str, int]:
        return {"shard_idx": self.shard_idx, "line_idx": self.line_idx}

    def load_state_dict(self, state: dict[str, int]) -> None:
        self.shard_idx = int(state["shard_idx"])
        self.line_idx = int(state["line_idx"])

    def __iter__(self) -> Iterable[dict[str, Any]]:
        while self.shard_idx < len(self.shard_paths):
            path = self.shard_paths[self.shard_idx]
            with open(path, "r", encoding="utf-8") as f:
                for cur_line, raw in enumerate(f):
                    if cur_line < self.line_idx:
                        continue
                    line = raw.strip()
                    self.line_idx = cur_line + 1
                    if not line:
                        continue
                    yield json.loads(line)
            self.shard_idx += 1
            self.line_idx = 0


def load_hf_streaming_dataset(name: str, *, split: str = "train", streaming: bool = True) -> Any:
    """Load a Hugging Face streaming dataset (requires optional `burgq[llm]`)."""
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError(
            "Streaming Hugging Face datasets requires 'datasets'. Install with: pip install 'burgq[llm]'"
        ) from exc
    return load_dataset(name, split=split, streaming=streaming)


__all__ = [
    "BurgQBPETokenizer",
    "PackedSequenceDataset",
    "SimpleByteTokenizer",
    "StreamingShardLoader",
    "format_chat_messages",
    "load_hf_streaming_dataset",
    "load_tokenizer",
]
