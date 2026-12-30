"""Unsloth-class FastQuantumModel & built-in modern decoder LLM (RoPE, GQA, RMSNorm, SwiGLU, SDPA)."""

from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as torch_checkpoint

from burgq.backends.torch_backend import resolve_torch_device
from burgq.export import export_gguf, export_llama_gguf, export_peft_adapter, load_safetensors, save_safetensors
from burgq.llm.adapters import inject_adapters
from burgq.llm.kernels import RMSNorm, RotaryEmbedding, SwiGLUMLP, apply_rotary_pos_emb, chunked_cross_entropy
from burgq.llm.quantization import quantize_linear_layers


@dataclasses.dataclass
class BurgQLMConfig:
    """Configuration for the built-in Llama/Qwen-style decoder LLM (`BurgQCausalLM`)."""

    vocab_size: int = 261
    hidden_size: int = 128
    intermediate_size: int = 256
    num_hidden_layers: int = 2
    num_attention_heads: int = 4
    num_key_value_heads: int = 2
    max_position_embeddings: int = 2048
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    tie_word_embeddings: bool = True
    use_chunked_ce: bool = True
    ce_chunk_size: int = 128
    gradient_checkpointing: bool = False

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
        self.q_proj = nn.Linear(cfg.hidden_size, self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_size, self.n_kv * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_size, self.n_kv * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, cfg.hidden_size, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        bsz, seq_len, _ = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.n_kv, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_kv, self.head_dim).transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        if kv_cache is not None:
            k = torch.cat([kv_cache[0], k], dim=2)
            v = torch.cat([kv_cache[1], v], dim=2)
        new_cache = (k, v)
        if self.n_rep > 1:
            k_att = k.repeat_interleave(self.n_rep, dim=1)
            v_att = v.repeat_interleave(self.n_rep, dim=1)
        else:
            k_att, v_att = k, v
        is_causal = kv_cache is None and seq_len > 1
        out = F.scaled_dot_product_attention(q, k_att, v_att, is_causal=is_causal)
        return self.o_proj(out.transpose(1, 2).contiguous().view(bsz, seq_len, -1)), new_cache


class _DecoderBlock(nn.Module):
    def __init__(self, cfg: BurgQLMConfig) -> None:
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.self_attn = _GQAAttention(cfg)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.mlp = SwiGLUMLP(cfg.hidden_size, cfg.intermediate_size, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        h, new_kv = self.self_attn(self.input_layernorm(x), cos, sin, kv_cache=kv_cache)
        x = x + h
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x, new_kv


class BurgQCausalLM(nn.Module):
    """Modern Llama/Qwen-compatible causal LLM supporting NF4 QLoRA, QuantumLoRA, and KV caching."""

    def __init__(self, config: BurgQLMConfig) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.rotary_emb = RotaryEmbedding(
            config.hidden_size // config.num_attention_heads,
            max_position_embeddings=config.max_position_embeddings,
            base=config.rope_theta,
        )
        self.layers = nn.ModuleList([_DecoderBlock(config) for _ in range(config.num_hidden_layers)])
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self._init_weights()
        if config.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

    def _init_weights(self) -> None:
        """Initialize weights with GPT/Llama standard N(0, 0.02) and residual depth scaling."""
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

    def forward_hidden(
        self,
        input_ids: torch.Tensor,
        *,
        past_key_values: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]] | None]:
        seq_len = int(input_ids.shape[1])
        offset = int(past_key_values[0][0].shape[2]) if (past_key_values is not None and past_key_values) else 0
        x = self.embed_tokens(input_ids)
        cos, sin = self.rotary_emb(seq_len, offset=offset, dtype=x.dtype)
        new_kvs: list[tuple[torch.Tensor, torch.Tensor]] | None = [] if use_cache else None
        use_ckpt = bool(self.training and self.config.gradient_checkpointing and not use_cache)
        for i, blk in enumerate(self.layers):
            if use_ckpt:
                def _run_blk(h: torch.Tensor, c: torch.Tensor, s: torch.Tensor, _blk: _DecoderBlock = blk) -> torch.Tensor:
                    return _blk(h, c, s, kv_cache=None)[0]

                x = torch_checkpoint(_run_blk, x, cos, sin, use_reentrant=False)
                continue
            kv_i = past_key_values[i] if past_key_values is not None else None
            x, nkv = blk(x, cos, sin, kv_cache=kv_i)
            if new_kvs is not None:
                new_kvs.append(nkv)
        return self.norm(x), new_kvs

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor | None = None,
        *,
        past_key_values: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        use_cache: bool = False,
    ) -> dict[str, Any]:
        hidden, new_kvs = self.forward_hidden(input_ids, past_key_values=past_key_values, use_cache=use_cache)
        if labels is not None and self.config.use_chunked_ce and not use_cache:
            # Causal shift: predict token t+1 from hidden state t
            shift_h = hidden[:, :-1, :].contiguous()
            shift_y = labels[:, 1:].contiguous()
            loss = chunked_cross_entropy(
                shift_h, self.lm_head.weight, shift_y, chunk_size=self.config.ce_chunk_size
            )
            return {"loss": loss, "hidden_states": hidden}
        logits = self.lm_head(hidden)
        out: dict[str, Any] = {"logits": logits}
        if labels is not None:
            shift_logits = logits[:, :-1, :].reshape(-1, logits.shape[-1]).float()
            shift_labels = labels[:, 1:].reshape(-1)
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
    ) -> torch.Tensor:
        """Fast autoregressive decoding using layer-wise KV caching."""
        self.eval()
        ids = input_ids.clone()
        stop_set: set[int] = set(int(t) for t in stop_token_ids) if stop_token_ids else set()
        if eos_token_id is not None:
            stop_set.add(int(eos_token_id))
        out = self.forward(ids, use_cache=True)
        past = out["past_key_values"]
        next_logits = out["logits"][:, -1, :]
        for _ in range(max_new_tokens):
            logits = next_logits.float().clone()
            if repetition_penalty != 1.0:
                for b in range(logits.shape[0]):
                    seen = torch.unique(ids[b])
                    vals = logits[b, seen]
                    logits[b, seen] = torch.where(
                        vals > 0.0,
                        vals / repetition_penalty,
                        vals * repetition_penalty,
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
            if stop_set and ids.shape[0] == 1 and int(next_tok[0, 0].item()) in stop_set:
                break
            if eos_token_id is not None and bool((next_tok == eos_token_id).all().item()):
                break
            out = self.forward(next_tok, past_key_values=past, use_cache=True)
            past = out["past_key_values"]
            next_logits = out["logits"][:, -1, :]
        return ids

    def save_pretrained_safetensors(self, output_dir: str | Path) -> Path:
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "config.json").write_text(json.dumps(self.config.to_dict(), indent=2), encoding="utf-8")
        save_safetensors(out_dir / "model.safetensors", self.state_dict(), metadata={"architecture": "burgq_lm"})
        return out_dir


class FastQuantumModel:
    """Unsloth-class unified loader, quantizer, adapter injector, and exporter for LLMs."""

    @staticmethod
    def from_config(
        config: BurgQLMConfig,
        *,
        load_in_4bit: bool = False,
        load_in_8bit: bool = False,
        device: str | torch.device = "auto",
    ) -> BurgQCausalLM:
        dev = resolve_torch_device(device)
        model = BurgQCausalLM(config).to(dev)
        if load_in_4bit:
            quantize_linear_layers(model, bits=4)
        elif load_in_8bit:
            quantize_linear_layers(model, bits=8)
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
        """Load a local `BurgQCausalLM` SafeTensors dir OR a remote HF `AutoModelForCausalLM`."""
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
        quantization: str = "q8_0",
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
