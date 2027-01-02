"""Function-preserving model upcycling (`burgq.upcycle`): Width `HyperClone`, Depth `LlamaPro`,
and lossless BPE vocabulary expansion (`BUG-24`, `BUG-28` fixed).
"""

from __future__ import annotations

import copy
import math
from collections.abc import Iterable, Sequence
from typing import Any

import torch
import torch.nn as nn


def _tile_weight(w: torch.Tensor, out_target: int, in_target: int, *, scale_in: bool = True, snr_db: float = 40.0, gen: torch.Generator | None = None) -> torch.Tensor:
    out_src, in_src = w.shape
    rep_out = math.ceil(out_target / out_src)
    rep_in = math.ceil(in_target / in_src)
    tiled = w.repeat(rep_out, rep_in)[:out_target, :in_target].clone().float()
    if scale_in:
        factor = in_src / max(1, in_target)
        tiled.mul_(factor)
    if math.isfinite(snr_db) and snr_db < 100.0:
        sig_std = tiled.std().clamp(min=1e-6)
        noise_std = sig_std * (10.0 ** (-snr_db / 20.0))
        noise = torch.randn(tiled.shape, generator=gen, dtype=torch.float32) * noise_std
        tiled.add_(noise.to(device=tiled.device))
    return tiled.to(dtype=w.dtype, device=w.device)


def upcycle_width_hyperclone(
    model: nn.Module,
    *,
    target_hidden: int,
    target_intermediate: int | None = None,
    target_heads: int | None = None,
    target_kv_heads: int | None = None,
    snr_db: float = float("inf"),
    seed: int = 42,
) -> nn.Module:
    """Function-preserving HyperClone width expansion for `BurgQCausalLM`.

    When `snr_db=float('inf')` and `target_hidden` is an exact multiple of `hidden_size`,
    preserves step-0 output logits to machine precision (`< 1e-5`).
    """
    from burgq.llm.fast_model import BurgQCausalLM, BurgQLMConfig

    if not isinstance(model, BurgQCausalLM):
        raise TypeError("upcycle_width_hyperclone expects a BurgQCausalLM instance.")
    old_cfg = model.config
    new_d = int(target_hidden)
    old_head_dim = max(1, old_cfg.hidden_size // max(1, old_cfg.num_attention_heads))
    new_ff = int(target_intermediate if target_intermediate is not None else max(old_cfg.intermediate_size, new_d * 2))
    if target_heads is not None:
        new_h = int(target_heads)
    elif new_d % old_head_dim == 0:
        new_h = new_d // old_head_dim
    else:
        new_h = int(old_cfg.num_attention_heads)
    if target_kv_heads is not None:
        new_kv = int(target_kv_heads)
    else:
        gqa_ratio = max(1, old_cfg.num_attention_heads // max(1, old_cfg.num_key_value_heads))
        new_kv = max(1, new_h // gqa_ratio) if (new_h % gqa_ratio == 0) else min(new_h, int(old_cfg.num_key_value_heads))
    old_dev = next(model.parameters()).device
    old_dt = next(model.parameters()).dtype

    new_cfg = BurgQLMConfig(
        vocab_size=old_cfg.vocab_size,
        hidden_size=new_d,
        intermediate_size=new_ff,
        num_hidden_layers=old_cfg.num_hidden_layers,
        num_attention_heads=new_h,
        num_key_value_heads=new_kv,
        max_position_embeddings=old_cfg.max_position_embeddings,
        rms_norm_eps=old_cfg.rms_norm_eps,
        rope_theta=old_cfg.rope_theta,
        rope_scaling_factor=getattr(old_cfg, "rope_scaling_factor", 1.0),
        qk_norm=getattr(old_cfg, "qk_norm", False),
        tie_word_embeddings=old_cfg.tie_word_embeddings,
        use_chunked_ce=old_cfg.use_chunked_ce,
        ce_chunk_size=old_cfg.ce_chunk_size,
        gradient_checkpointing=old_cfg.gradient_checkpointing,
        layer_types=old_cfg.layer_types,
        gdn2_chunk_size=getattr(old_cfg, "gdn2_chunk_size", 32),
    )
    gen = torch.Generator().manual_seed(seed)
    new_model = BurgQCausalLM(new_cfg).to(device=old_dev, dtype=old_dt)
    with torch.no_grad():
        # Tile embedding across hidden dim without scaling (every sub-block sees exact token vector!)
        rep_e = math.ceil(new_d / old_cfg.hidden_size)
        new_model.embed_tokens.weight.copy_(
            model.embed_tokens.weight.repeat(1, rep_e)[:, :new_d].to(dtype=old_dt, device=old_dev)
        )
        # When embeddings & lm_head are tied, scaling final norm by old_d / new_d preserves exact logits!
        norm_scale = (old_cfg.hidden_size / max(1, new_d)) if new_cfg.tie_word_embeddings else 1.0
        new_model.norm.weight.copy_(model.norm.weight.repeat(rep_e)[:new_d] * norm_scale)
        if not new_cfg.tie_word_embeddings:
            new_model.lm_head.weight.copy_(
                _tile_weight(model.lm_head.weight, old_cfg.vocab_size, new_d, scale_in=True, snr_db=snr_db, gen=gen)
            )
        for ol, nl in zip(model.layers, new_model.layers):
            nl.input_layernorm.weight.copy_(ol.input_layernorm.weight.repeat(rep_e)[:new_d])
            nl.post_attention_layernorm.weight.copy_(ol.post_attention_layernorm.weight.repeat(rep_e)[:new_d])
            # MLP SwiGLU
            nl.mlp.gate_proj.weight.copy_(_tile_weight(ol.mlp.gate_proj.weight, new_ff, new_d, scale_in=True, snr_db=snr_db, gen=gen))
            nl.mlp.up_proj.weight.copy_(_tile_weight(ol.mlp.up_proj.weight, new_ff, new_d, scale_in=True, snr_db=snr_db, gen=gen))
            nl.mlp.down_proj.weight.copy_(_tile_weight(ol.mlp.down_proj.weight, new_d, new_ff, scale_in=True, snr_db=snr_db, gen=gen))
            # Self-attention (if GQA block)
            if hasattr(ol, "self_attn") and hasattr(nl, "self_attn"):
                for proj_name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                    op = getattr(ol.self_attn, proj_name).weight
                    np_w = getattr(nl.self_attn, proj_name).weight
                    np_w.copy_(_tile_weight(op, np_w.shape[0], np_w.shape[1], scale_in=True, snr_db=snr_db, gen=gen))
                if getattr(ol.self_attn, "use_qk_norm", False) and getattr(nl.self_attn, "use_qk_norm", False):
                    for n_name in ("q_norm", "k_norm"):
                        ow = getattr(ol.self_attn, n_name).weight
                        nw = getattr(nl.self_attn, n_name).weight
                        rep_n = math.ceil(nw.shape[0] / ow.shape[0])
                        nw.copy_(ow.repeat(rep_n)[: nw.shape[0]])
            # Gated DeltaNet-2 (if GDN-2 block)
            if hasattr(ol, "gdn2") and hasattr(nl, "gdn2"):
                for proj_name in ("q_proj", "k_proj", "v_proj", "g_proj", "a_proj", "b_proj", "o_proj"):
                    o_lin = getattr(ol.gdn2, proj_name)
                    n_lin = getattr(nl.gdn2, proj_name)
                    n_lin.weight.copy_(
                        _tile_weight(o_lin.weight, n_lin.weight.shape[0], n_lin.weight.shape[1], scale_in=True, snr_db=snr_db, gen=gen)
                    )
                    if o_lin.bias is not None and n_lin.bias is not None:
                        rep_b = math.ceil(n_lin.bias.shape[0] / o_lin.bias.shape[0])
                        n_lin.bias.copy_(o_lin.bias.repeat(rep_b)[: n_lin.bias.shape[0]])
                # Tile depthwise short_conv per Q/K/V channel group
                oc_w = ol.gdn2.short_conv.weight.view(3, old_cfg.hidden_size, 1, ol.gdn2.conv_kernel)
                nc_w = oc_w.repeat(1, rep_e, 1, 1)[:, :new_d, :, :].reshape_as(nl.gdn2.short_conv.weight)
                nl.gdn2.short_conv.weight.copy_(nc_w)
                if ol.gdn2.short_conv.bias is not None and nl.gdn2.short_conv.bias is not None:
                    oc_b = ol.gdn2.short_conv.bias.view(3, old_cfg.hidden_size)
                    nl.gdn2.short_conv.bias.copy_(oc_b.repeat(1, rep_e)[:, :new_d].reshape_as(nl.gdn2.short_conv.bias))
                rep_on = math.ceil(nl.gdn2.out_norm.weight.shape[0] / ol.gdn2.out_norm.weight.shape[0])
                nl.gdn2.out_norm.weight.copy_(ol.gdn2.out_norm.weight.repeat(rep_on)[: nl.gdn2.out_norm.weight.shape[0]])
    return new_model


def upcycle_depth_llamapro(
    model: nn.Module,
    *,
    target_layers: int,
    layer_type_override: str | None = None,
) -> nn.Module:
    """Interleaved **LlamaPro** zero-residual depth expansion preserving exact step-0 logits (`< 1e-6`)."""
    from burgq.llm.fast_model import BurgQCausalLM, _DecoderBlock

    if not isinstance(model, BurgQCausalLM):
        raise TypeError("upcycle_depth_llamapro expects a BurgQCausalLM instance.")
    old_n = len(model.layers)
    new_n = int(target_layers)
    if old_n == 0:
        raise ValueError("Cannot depth-upcycle a model with 0 layers.")
    if new_n < old_n:
        raise ValueError(f"target_layers ({new_n}) must be >= current layers ({old_n}).")
    if new_n == old_n:
        return model

    dev = next(model.parameters()).device
    dt = next(model.parameters()).dtype
    extra = new_n - old_n
    # Spread new zero-residual identity blocks evenly after existing layers
    insert_counts = [extra // old_n + (1 if i < (extra % old_n) else 0) for i in range(old_n)]

    new_layers = nn.ModuleList()
    new_types: list[str] = []
    for i, old_blk in enumerate(model.layers):
        new_layers.append(old_blk)
        new_types.append("gdn2" if getattr(old_blk, "is_gdn2", False) else "full_attn")
        for _ in range(insert_counts[i]):
            lt = layer_type_override or ("gdn2" if getattr(old_blk, "is_gdn2", False) else "full_attn")
            if lt == getattr(old_blk, "block_type", "full_attn"):
                nb = copy.deepcopy(old_blk).to(device=dev, dtype=dt)
            else:
                nb = _DecoderBlock(model.config, block_type=lt).to(device=dev, dtype=dt)
            with torch.no_grad():
                # Zero residual output projections => exact identity f(x) = x at step 0!
                if hasattr(nb, "self_attn"):
                    nb.self_attn.o_proj.weight.zero_()
                if hasattr(nb, "gdn2"):
                    nb.gdn2.o_proj.weight.zero_()
                nb.mlp.down_proj.weight.zero_()
            new_layers.append(nb)
            new_types.append(lt)

    model.layers = new_layers
    model.config.num_hidden_layers = len(new_layers)
    model.config.layer_types = new_types
    return model


def expand_tokenizer_and_embeddings(
    tokenizer: Any,
    model: nn.Module,
    *,
    target_vocab_size: int | None = None,
    special_tokens: Sequence[str] = (
        "<|think|>",
        "<|/think|>",
        "<|tool_call|>",
        "<|/tool_call|>",
        "<|vision_start|>",
        "<|image_pad|>",
        "<|vision_end|>",
        "<|browser_state|>",
    ),
    corpora: Iterable[str] | None = None,
    seed: int = 42,
) -> tuple[Any, nn.Module]:
    """Losslessly expand tokenizer special tokens and resize model embeddings preserving IDs `0..V_old-1`."""
    del corpora  # reserved for optional BPE merge continuation when `tokenizers` trainer is enabled
    old_v = int(model.embed_tokens.weight.shape[0])  # type: ignore[union-attr]
    if tokenizer is not None and hasattr(tokenizer, "add_special_tokens"):
        tokenizer.add_special_tokens({"additional_special_tokens": list(special_tokens)})
    elif tokenizer is not None and hasattr(tokenizer, "add_tokens"):
        tokenizer.add_tokens(list(special_tokens))

    tok_len = len(tokenizer) if (tokenizer is not None and hasattr(tokenizer, "__len__")) else (old_v + len(special_tokens))
    new_v = max(old_v, int(target_vocab_size) if target_vocab_size is not None else tok_len)
    if new_v == old_v:
        return tokenizer, model

    old_emb = model.embed_tokens.weight.detach()  # type: ignore[union-attr]
    d = int(old_emb.shape[1])
    new_emb = nn.Embedding(new_v, d, device=old_emb.device, dtype=old_emb.dtype)
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        new_emb.weight[:old_v].copy_(old_emb)
        mean_vec = old_emb.float().mean(dim=0, keepdim=True)
        std_val = old_emb.float().std().clamp(min=1e-4) * 0.1
        noise = torch.randn(new_v - old_v, d, generator=gen, dtype=torch.float32) * std_val
        new_emb.weight[old_v:].copy_((mean_vec + noise.to(old_emb.device)).to(dtype=old_emb.dtype))

    model.embed_tokens = new_emb  # type: ignore[assignment]
    if hasattr(model, "lm_head"):
        old_head = model.lm_head.weight.detach()  # type: ignore[union-attr]
        old_bias = getattr(model.lm_head, "bias", None)
        new_head = nn.Linear(
            d, new_v, bias=(old_bias is not None), device=old_head.device, dtype=old_head.dtype
        )
        tied = getattr(getattr(model, "config", None), "tie_word_embeddings", True)
        if tied:
            new_head.weight = new_emb.weight
        else:
            with torch.no_grad():
                new_head.weight[:old_v].copy_(old_head)
                new_head.weight[old_v:].copy_(new_emb.weight[old_v:])
        if old_bias is not None and new_head.bias is not None:
            with torch.no_grad():
                new_head.bias.zero_()
                new_head.bias[:old_v].copy_(old_bias.detach())
        model.lm_head = new_head  # type: ignore[assignment]
    if hasattr(model, "config"):
        model.config.vocab_size = new_v
    return tokenizer, model


__all__ = [
    "expand_tokenizer_and_embeddings",
    "upcycle_depth_llamapro",
    "upcycle_width_hyperclone",
]
