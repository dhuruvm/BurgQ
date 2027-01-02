"""BURG Q v3 `FastQuantumModel` & unified `BurgQCausalLM` (`3:1` GDN-2 + GQA/YaRN + `inputs_embeds` + `doc_ids`).

Fixes `BUG-06`, `BUG-07`, `BUG-08`, `BUG-13`, and `BUG-25`:
- Supports configurable `layer_types="hybrid_3_1"` (3 `GatedDeltaNet2Block` : 1 GQA Attention) or
  default all-GQA for 100% backward compatibility with existing checkpoints
- `inputs_embeds` for native multimodal `BurgQOmniVLM` early fusion
- `doc_ids` block-diagonal packed sequence attention mask (`0.0` cross-doc leakage)
- `disable_adapters()` context manager for zero-copy `DPO`/`GRPO`/`GSPO` reference passes
- Two-pass streaming `save_pretrained_gguf` supporting `f32`, `f16`, `q8_0`, `q4_k_m`, `q5_k_m`, `q6_k`
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import math
from pathlib import Path
from typing import Any, Iterator

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as torch_checkpoint

from burgq.backends.torch_backend import resolve_torch_device
from burgq.export import export_gguf, export_llama_gguf, export_peft_adapter, load_safetensors, save_safetensors
from burgq.llm.adapters import disable_adapters as _disable_adapters_ctx, inject_adapters
from burgq.llm.gdn2 import GatedDeltaNet2Block
from burgq.llm.kernels import RMSNorm, RotaryEmbedding, SwiGLUMLP, apply_rotary_pos_emb, chunked_cross_entropy
from burgq.llm.quantization import quantize_linear_layers


@dataclasses.dataclass
class BurgQLMConfig:
    """Configuration for `BurgQCausalLM v3` (Llama/Qwen/GDN-2 hybrid compatible)."""

    vocab_size: int = 261
    hidden_size: int = 128
    intermediate_size: int = 256
    num_hidden_layers: int = 2
    num_attention_heads: int = 4
    num_key_value_heads: int = 2
    max_position_embeddings: int = 2048
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    rope_scaling_factor: float = 1.0
    qk_norm: bool = False
    tie_word_embeddings: bool = True
    use_chunked_ce: bool = True
    ce_chunk_size: int = 128
    gradient_checkpointing: bool = False
    layer_types: str | list[str] | None = None  # None -> all full_attn; "hybrid_3_1" -> 3 GDN-2 : 1 GQA
    gdn2_chunk_size: int = 32

    def resolved_layer_types(self) -> list[str]:
        if isinstance(self.layer_types, list):
            if len(self.layer_types) != self.num_hidden_layers:
                raise ValueError(
                    f"layer_types length ({len(self.layer_types)}) != num_hidden_layers ({self.num_hidden_layers})"
                )
            return [str(x).lower() for x in self.layer_types]
        if isinstance(self.layer_types, str) and self.layer_types.lower() in ("hybrid_3_1", "gdn2_hybrid"):
            return [("full_attn" if ((i + 1) % 4 == 0 or i == self.num_hidden_layers - 1) else "gdn2") for i in range(self.num_hidden_layers)]
        if isinstance(self.layer_types, str) and self.layer_types.lower() == "gdn2":
            return ["gdn2"] * self.num_hidden_layers
        return ["full_attn"] * self.num_hidden_layers

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BurgQLMConfig:
        valid = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in valid})


class _GQAAttention(nn.Module):
    def __init__(self, cfg: BurgQLMConfig) -> None:
        super().__init__()
        self.n_heads = cfg.num_attention_heads
        self.n_kv = cfg.num_key_value_heads
        self.head_dim = cfg.hidden_size // cfg.num_attention_heads
        self.n_rep = self.n_heads // self.n_kv
        self.use_qk_norm = bool(cfg.qk_norm)
        self.q_proj = nn.Linear(cfg.hidden_size, self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_size, self.n_kv * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_size, self.n_kv * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, cfg.hidden_size, bias=False)
        if self.use_qk_norm:
            self.q_norm = RMSNorm(self.head_dim, cfg.rms_norm_eps)
            self.k_norm = RMSNorm(self.head_dim, cfg.rms_norm_eps)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
        attn_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        bsz, seq_len, _ = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.n_kv, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_kv, self.head_dim).transpose(1, 2)
        if self.use_qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        if kv_cache is not None:
            k = torch.cat([kv_cache[0].to(dtype=k.dtype), k], dim=2)
            v = torch.cat([kv_cache[1].to(dtype=v.dtype), v], dim=2)
        new_cache = (k, v)
        if self.n_rep > 1:
            k_att = k.repeat_interleave(self.n_rep, dim=1)
            v_att = v.repeat_interleave(self.n_rep, dim=1)
        else:
            k_att, v_att = k, v
        # Strictly align q, k, v dtypes before SDPA (fixes BUG-06 T4 mixed-dtype RuntimeError!)
        target_dt = v_att.dtype
        if q.dtype != target_dt:
            q = q.to(dtype=target_dt)
        if k_att.dtype != target_dt:
            k_att = k_att.to(dtype=target_dt)
        if attn_mask is not None:
            out = F.scaled_dot_product_attention(q, k_att, v_att, attn_mask=attn_mask, is_causal=False)
        elif kv_cache is not None and seq_len > 1:
            # Explicit offset causal mask for multi-token chunked prefill with existing KV cache
            total_k = int(k_att.shape[2])
            past_len = total_k - seq_len
            q_idx = torch.arange(past_len, total_k, device=x.device).unsqueeze(1)
            k_idx = torch.arange(total_k, device=x.device).unsqueeze(0)
            causal_mask = (q_idx >= k_idx).unsqueeze(0).unsqueeze(0)  # (1, 1, seq_len, total_k)
            out = F.scaled_dot_product_attention(q, k_att, v_att, attn_mask=causal_mask, is_causal=False)
        else:
            is_causal = kv_cache is None and seq_len > 1
            out = F.scaled_dot_product_attention(q, k_att, v_att, is_causal=is_causal)
        return self.o_proj(out.transpose(1, 2).contiguous().view(bsz, seq_len, -1)), new_cache


class _DecoderBlock(nn.Module):
    def __init__(self, cfg: BurgQLMConfig, block_type: str = "full_attn") -> None:
        super().__init__()
        self.block_type = block_type
        self.is_gdn2 = block_type == "gdn2"
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        if self.is_gdn2:
            self.gdn2 = GatedDeltaNet2Block(
                cfg.hidden_size,
                num_heads=cfg.num_attention_heads,
                chunk_size=cfg.gdn2_chunk_size,
            )
        else:
            self.self_attn = _GQAAttention(cfg)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.mlp = SwiGLUMLP(cfg.hidden_size, cfg.intermediate_size, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: Any = None,
        attn_mask: torch.Tensor | None = None,
        doc_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, Any]:
        normed = self.input_layernorm(x)
        if self.is_gdn2:
            h, new_state = self.gdn2(normed, state_cache=kv_cache, doc_ids=doc_ids)
        else:
            h, new_state = self.self_attn(normed, cos, sin, kv_cache=kv_cache, attn_mask=attn_mask)
        x = x + h
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x, new_state


def _build_packed_causal_mask(doc_ids: torch.Tensor) -> torch.Tensor:
    """Build bool `(B, 1, T, T)` mask blocking cross-document attention (`0.0` leakage)."""
    bsz, t = doc_ids.shape
    idx = torch.arange(t, device=doc_ids.device)
    causal = idx.unsqueeze(1) >= idx.unsqueeze(0)  # (T, T)
    same_doc = doc_ids.unsqueeze(2) == doc_ids.unsqueeze(1)  # (B, T, T)
    return (causal.unsqueeze(0) & same_doc).unsqueeze(1)  # (B, 1, T, T)


class BurgQCausalLM(nn.Module):
    """Unified v3 Causal LLM supporting GQA, `3:1` Gated DeltaNet-2, YaRN RoPE, NF4/FP8, and QuantumLoRA."""

    def __init__(self, config: BurgQLMConfig) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.rotary_emb = RotaryEmbedding(
            config.hidden_size // config.num_attention_heads,
            max_position_embeddings=config.max_position_embeddings,
            base=config.rope_theta,
            scaling_factor=config.rope_scaling_factor,
        )
        ltypes = config.resolved_layer_types()
        self.layers = nn.ModuleList([_DecoderBlock(config, block_type=lt) for lt in ltypes])
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self._init_weights()
        if config.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

    def _init_weights(self) -> None:
        std = 0.02
        resid_std = std / math.sqrt(2.0 * max(1, self.config.num_hidden_layers))
        for name, module in self.named_modules():
            if isinstance(module, nn.Linear):
                target_std = resid_std if (name.endswith(".o_proj") or name.endswith(".down_proj")) else std
                nn.init.normal_(module.weight, mean=0.0, std=target_std)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=std)

    @contextlib.contextmanager
    def disable_adapters(self) -> Iterator[None]:
        """Zero-VRAM context manager disabling LoRA/DoRA/QuantumLoRA adapters."""
        with _disable_adapters_ctx(self):
            yield

    def forward_hidden(
        self,
        input_ids: torch.Tensor | None = None,
        *,
        inputs_embeds: torch.Tensor | None = None,
        doc_ids: torch.Tensor | None = None,
        past_key_values: list[Any] | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, list[Any] | None]:
        if inputs_embeds is not None:
            x = inputs_embeds
            seq_len = int(x.shape[1])
        elif input_ids is not None:
            seq_len = int(input_ids.shape[1])
            x = self.embed_tokens(input_ids)
        else:
            raise ValueError("Provide either input_ids or inputs_embeds.")

        # Infer offset from first full-attention cache entry
        offset = 0
        if past_key_values:
            for blk, st in zip(self.layers, past_key_values):
                if st is not None and not getattr(blk, "is_gdn2", False):
                    offset = int(st[0].shape[2])
                    break

        cos, sin = self.rotary_emb(seq_len, offset=offset, dtype=x.dtype)
        attn_mask = _build_packed_causal_mask(doc_ids) if (doc_ids is not None and past_key_values is None) else None
        new_kvs: list[Any] | None = [] if use_cache else None
        use_ckpt = bool(self.training and self.config.gradient_checkpointing and not use_cache)
        for i, blk in enumerate(self.layers):
            if use_ckpt:
                def _run_blk(
                    h: torch.Tensor,
                    c: torch.Tensor,
                    s: torch.Tensor,
                    _blk: _DecoderBlock = blk,
                    _am: torch.Tensor | None = attn_mask,
                    _di: torch.Tensor | None = doc_ids,
                ) -> torch.Tensor:
                    return _blk(h, c, s, kv_cache=None, attn_mask=_am, doc_ids=_di)[0]

                x = torch_checkpoint(_run_blk, x, cos, sin, use_reentrant=False)
                continue
            kv_i = past_key_values[i] if past_key_values is not None else None
            x, nkv = blk(
                x, cos, sin, kv_cache=kv_i, attn_mask=attn_mask, doc_ids=(doc_ids if past_key_values is None else None)
            )
            if new_kvs is not None:
                new_kvs.append(nkv)
        return self.norm(x), new_kvs

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        *,
        inputs_embeds: torch.Tensor | None = None,
        doc_ids: torch.Tensor | None = None,
        past_key_values: list[Any] | None = None,
        use_cache: bool = False,
    ) -> dict[str, Any]:
        hidden, new_kvs = self.forward_hidden(
            input_ids,
            inputs_embeds=inputs_embeds,
            doc_ids=doc_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
        )
        if labels is not None and self.config.use_chunked_ce and not use_cache:
            if hidden.shape[1] < 2:
                loss = hidden.sum() * 0.0
            else:
                shift_h = hidden[:, :-1, :].contiguous()
                shift_y = labels[:, 1:].contiguous()
                if int((shift_y != -100).sum().item()) == 0:
                    loss = shift_h.sum() * 0.0
                else:
                    loss = chunked_cross_entropy(
                        shift_h, self.lm_head.weight, shift_y, chunk_size=self.config.ce_chunk_size
                    )
            return {"loss": loss, "hidden_states": hidden}
        w_head = self.lm_head.weight
        h_in = hidden if hidden.dtype == w_head.dtype else hidden.to(dtype=w_head.dtype)
        logits = F.linear(h_in, w_head)
        out: dict[str, Any] = {"logits": logits}
        if labels is not None:
            if logits.shape[1] < 2:
                out["loss"] = logits.sum() * 0.0
            else:
                shift_logits = logits[:, :-1, :].reshape(-1, logits.shape[-1]).float()
                shift_labels = labels[:, 1:].reshape(-1)
                if int((shift_labels != -100).sum().item()) == 0:
                    out["loss"] = shift_logits.sum() * 0.0
                else:
                    out["loss"] = F.cross_entropy(shift_logits, shift_labels, ignore_index=-100)
        if use_cache:
            out["past_key_values"] = new_kvs
        return out

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        *,
        max_new_tokens: int = 32,
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 0,
        repetition_penalty: float = 1.0,
        eos_token_id: int | None = None,
        stop_token_ids: list[int] | None = None,
        streamer: Any | None = None,
    ) -> torch.Tensor:
        """Fast autoregressive decoding supporting mixed KV + GDN-2 recurrent state caches."""
        if not math.isfinite(temperature) or temperature < 0.0:
            raise ValueError(f"temperature must be finite and >= 0.0, got {temperature}")
        if not math.isfinite(repetition_penalty) or repetition_penalty <= 0.0:
            raise ValueError(f"repetition_penalty must be finite and > 0.0, got {repetition_penalty}")
        was_training = self.training
        self.eval()
        try:
            ids = input_ids.clone()
            n_steps = max(0, int(max_new_tokens))
            if n_steps == 0:
                return ids
            stop_set: set[int] = set(int(t) for t in stop_token_ids) if stop_token_ids else set()
            if eos_token_id is not None:
                stop_set.add(int(eos_token_id))
            out = self.forward(ids, use_cache=True)
            past = out["past_key_values"]
            next_logits = out["logits"][:, -1, :]
            for step_idx in range(n_steps):
                logits = next_logits.float().clone()
                if repetition_penalty != 1.0:
                    for b in range(logits.shape[0]):
                        seen = torch.unique(ids[b])
                        vals = logits[b, seen]
                        logits[b, seen] = torch.where(
                            vals > 0.0, vals / repetition_penalty, vals * repetition_penalty
                        )
                if temperature <= 0.0:
                    next_tok = logits.argmax(dim=-1, keepdim=True)
                else:
                    logits = logits / temperature
                    if top_k > 0 and top_k < logits.shape[-1]:
                        kth = torch.topk(logits, top_k, dim=-1).values[:, -1:]
                        logits = logits.masked_fill(logits < kth, float("-inf"))
                    if 0.0 < top_p < 1.0:
                        sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
                        cumulative_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
                        sorted_indices_to_remove = cumulative_probs > top_p
                        sorted_indices_to_remove[:, 1:] = sorted_indices_to_remove[:, :-1].clone()
                        sorted_indices_to_remove[:, 0] = False
                        remove_mask = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
                        logits = logits.masked_fill(remove_mask, float("-inf"))
                    probs = torch.softmax(logits, dim=-1)
                    next_tok = torch.multinomial(probs, num_samples=1)
                ids = torch.cat([ids, next_tok], dim=1)
                if streamer is not None:
                    streamer(int(next_tok[0, 0].item()))
                if stop_set and ids.shape[0] == 1 and int(next_tok[0, 0].item()) in stop_set:
                    break
                if eos_token_id is not None and bool((next_tok == eos_token_id).all().item()):
                    break
                if step_idx + 1 < n_steps:
                    out = self.forward(next_tok, past_key_values=past, use_cache=True)
                    past = out["past_key_values"]
                    next_logits = out["logits"][:, -1, :]
            return ids
        finally:
            self.train(was_training)

    def save_pretrained_safetensors(self, output_dir: str | Path) -> Path:
        import burgq as _bq

        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "config.json").write_text(json.dumps(self.config.to_dict(), indent=2), encoding="utf-8")
        save_safetensors(
            out_dir / "model.safetensors",
            self.state_dict(),
            metadata={"architecture": "burgq_lm", "burgq_version": str(_bq.__version__)},
        )
        return out_dir


class FastQuantumModel:
    """Unified loader, quantizer, adapter injector, and exporter for BURG Q v3 LLMs."""

    @staticmethod
    def from_config(
        config: BurgQLMConfig,
        *,
        load_in_4bit: bool = False,
        load_in_8bit: bool = False,
        device: str | torch.device = "auto",
        compute_dtype: torch.dtype = torch.float16,
    ) -> BurgQCausalLM:
        dev = resolve_torch_device(device)
        model = BurgQCausalLM(config).to(dev)
        if load_in_4bit:
            quantize_linear_layers(model, bits=4, compute_dtype=compute_dtype)
        elif load_in_8bit:
            quantize_linear_layers(model, bits=8, compute_dtype=compute_dtype)
        return model

    @staticmethod
    def from_pretrained(
        model_name_or_path: str | Path,
        *,
        max_seq_length: int = 2048,
        load_in_4bit: bool = False,
        load_in_8bit: bool = False,
        device: str | torch.device = "auto",
        trust_remote_code: bool = False,
    ) -> tuple[nn.Module, Any]:
        p = Path(model_name_or_path)
        dev = resolve_torch_device(device)
        if p.is_dir() and (p / "config.json").is_file() and (p / "model.safetensors").is_file():
            cfg_data = json.loads((p / "config.json").read_text(encoding="utf-8"))
            if "hidden_size" in cfg_data and "num_attention_heads" in cfg_data and "model_type" not in cfg_data:
                cfg = BurgQLMConfig.from_dict(cfg_data)
                model = BurgQCausalLM(cfg)
                state, _ = load_safetensors(p / "model.safetensors", as_torch=True, device=str(dev))
                model.load_state_dict(state, strict=False)
                model = model.to(dev)
                if load_in_4bit:
                    quantize_linear_layers(model, bits=4)
                elif load_in_8bit:
                    quantize_linear_layers(model, bits=8)
                from burgq.data_pipeline import BurgQBPETokenizer, SimpleByteTokenizer

                tok_path = p / "tokenizer.json"
                tok = BurgQBPETokenizer.from_file(tok_path) if tok_path.is_file() else SimpleByteTokenizer()
                return model, tok

        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise ImportError(
                f"Loading Hugging Face model '{model_name_or_path}' requires 'transformers'. "
                "Install with: pip install 'burgq[llm]'"
            ) from exc
        del max_seq_length
        tok = AutoTokenizer.from_pretrained(str(model_name_or_path), trust_remote_code=trust_remote_code)
        hf_kwargs: dict[str, Any] = {"trust_remote_code": trust_remote_code}
        if load_in_4bit or load_in_8bit:
            try:
                import bitsandbytes  # noqa: F401
                from transformers import BitsAndBytesConfig

                hf_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=load_in_4bit,
                    load_in_8bit=load_in_8bit,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                )
            except ImportError:
                pass
        model = AutoModelForCausalLM.from_pretrained(str(model_name_or_path), **hf_kwargs)
        if not (load_in_4bit or load_in_8bit):
            model = model.to(dev)
        return model, tok

    @staticmethod
    def get_peft_model(
        model: nn.Module,
        *,
        mode: str = "qlora_quantum",
        r: int = 8,
        lora_alpha: float = 16.0,
        lora_dropout: float = 0.0,
        use_rslora: bool = False,
        target_modules: str | list[str] = r".*(q_proj|v_proj)$",
        quantum_qubits: int = 4,
        quantum_layers: int = 1,
        quantum_backend: str = "torch_simulator",
        seed: int = 42,
    ) -> nn.Module:
        return inject_adapters(
            model,
            mode=mode,
            target_modules=target_modules,
            r=r,
            alpha=lora_alpha,
            dropout=lora_dropout,
            use_rslora=use_rslora,
            quantum_qubits=quantum_qubits,
            quantum_layers=quantum_layers,
            quantum_backend=quantum_backend,
            seed=seed,
        )

    @staticmethod
    def save_pretrained_peft(model: nn.Module, output_dir: str | Path, **kwargs: Any) -> Path:
        return export_peft_adapter(model, output_dir, **kwargs)

    @staticmethod
    def save_pretrained_gguf(
        model: nn.Module,
        output_path: str | Path,
        quantization: str = "q4_k_m",
        *,
        tokenizer_json_path: str | Path | None = None,
        model_name: str = "Burg Mantis",
    ) -> Path:
        out = Path(output_path)
        tok_p = Path(tokenizer_json_path) if tokenizer_json_path is not None else (out.parent / "tokenizer.json")
        if isinstance(model, BurgQCausalLM) and tok_p.is_file():
            return export_llama_gguf(
                out,
                model,
                tokenizer_json_path=tok_p,
                quantization=quantization,
                model_name=model_name,
            )
        return export_gguf(out, model.state_dict(), quantization=quantization)


__all__ = ["BurgQCausalLM", "BurgQLMConfig", "FastQuantumModel"]
