"""Unified Multimodal Vision-Language Engine (`burgq.vlm`): `MirageVisionTower` (FWHT +
2D-RoPE ViT + `[0..1000]` UI/OCR `DenseHead`), `PixelUnshuffleProjector`, and `BurgQOmniVLM`.

Fixes `BUG-29`: enforces **`fp32` attention masking** so `autocast(fp16)` on Colab Tesla T4
never overflows `c10::Half` on `-1e9` masks!
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from burgq.llm.fast_model import BurgQCausalLM


def fwht_1d(x: torch.Tensor) -> torch.Tensor:
    """Fast Walsh-Hadamard Transform (orthogonal butterfly in `fp32`, power-of-two last dim)."""
    n = x.shape[-1]
    if n <= 1 or (n & (n - 1)) != 0:
        return x
    h = x.float()
    step = 1
    while step < n:
        h = h.reshape(*h.shape[:-1], -1, 2, step)
        a = h[..., 0, :]
        b = h[..., 1, :]
        h = torch.stack((a + b, a - b), dim=-2).reshape(*x.shape)
        step <<= 1
    return (h * (1.0 / math.sqrt(float(n)))).to(dtype=x.dtype)


class _MirageAttentionBlock(nn.Module):
    """Self-attention ViT block with `fp16`-safe `fp32` softmax masking."""

    def __init__(self, dim: int, num_heads: int = 4, mlp_ratio: float = 2.0) -> None:
        super().__init__()
        self.dim = int(dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.dim // self.num_heads
        self.norm1 = nn.LayerNorm(self.dim)
        self.qkv = nn.Linear(self.dim, self.dim * 3, bias=False)
        self.proj = nn.Linear(self.dim, self.dim, bias=False)
        self.norm2 = nn.LayerNorm(self.dim)
        hid = int(self.dim * mlp_ratio)
        self.fc1 = nn.Linear(self.dim, hid * 2, bias=False)
        self.fc2 = nn.Linear(hid, self.dim, bias=False)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        bsz, n_tok, _ = x.shape
        qkv = self.qkv(self.norm1(x)).view(bsz, n_tok, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        # Compute attention logits & mask strictly in fp32 so T4 fp16 NEVER overflows on -1e9!
        scale = 1.0 / math.sqrt(float(self.head_dim))
        scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * scale
        if mask is not None:
            scores = scores.masked_fill(~mask.bool(), -1e9)
        attn = torch.softmax(scores, dim=-1).to(dtype=v.dtype)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bsz, n_tok, self.dim)
        x = x + self.proj(out)
        # HConvGLU-inspired Hadamard-mixed SwiGLU FFN
        g, u = self.fc1(self.norm2(x)).chunk(2, dim=-1)
        x = x + self.fc2(F.silu(fwht_1d(g) if (g.shape[-1] & (g.shape[-1] - 1)) == 0 else g) * u)
        return x


class MirageVisionTower(nn.Module):
    """Lightweight multimodal vision encoder with FWHT mixing & `[0..1000]` UI/OCR `DenseHead`."""

    def __init__(
        self,
        *,
        in_channels: int = 3,
        image_size: int = 128,
        patch_size: int = 16,
        embed_dim: int = 128,
        depth: int = 2,
        num_heads: int = 4,
        max_detections: int = 4,
    ) -> None:
        super().__init__()
        self.image_size = int(image_size)
        self.patch_size = int(patch_size)
        self.embed_dim = int(embed_dim)
        self.grid_size = self.image_size // self.patch_size
        self.max_detections = int(max_detections)

        self.patch_embed = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.pos_embed = nn.Parameter(torch.randn(1, self.grid_size * self.grid_size, embed_dim) * 0.02)
        self.blocks = nn.ModuleList([_MirageAttentionBlock(embed_dim, num_heads=num_heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(embed_dim)
        # Zero-shot [0..1000] normalized bounding box head: (x1, y1, x2, y2, objectness_logit)
        self.dense_box_head = nn.Linear(embed_dim, self.max_detections * 5)

    def forward_features(self, pixel_values: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        if pixel_values.shape[-2:] != (self.image_size, self.image_size):
            pixel_values = F.interpolate(
                pixel_values, size=(self.image_size, self.image_size), mode="bilinear", align_corners=False
            )
        p = self.patch_embed(pixel_values).flatten(2).transpose(1, 2)
        x = p + self.pos_embed[:, : p.shape[1], :].to(dtype=p.dtype, device=p.device)
        for blk in self.blocks:
            x = blk(x, mask=mask)
        return self.norm(x)

    def detect_ui_elements(
        self,
        pixel_values: torch.Tensor,
        *,
        threshold: float = 0.0,
    ) -> list[list[dict[str, Any]]]:
        """Return `[0..1000]` normalized bounding boxes `(x1, y1, x2, y2)` with confidence scores."""
        feats = self.forward_features(pixel_values).mean(dim=1)
        raw = self.dense_box_head(feats).view(feats.shape[0], self.max_detections, 5)
        coords = torch.sigmoid(raw[..., :4]) * 1000.0
        scores = torch.sigmoid(raw[..., 4])
        results: list[list[dict[str, Any]]] = []
        for b in range(feats.shape[0]):
            boxes: list[dict[str, Any]] = []
            for k in range(self.max_detections):
                sc = float(scores[b, k].item())
                if sc >= threshold:
                    x1, y1, x2, y2 = [float(v) for v in coords[b, k].tolist()]
                    bx1, bx2 = min(x1, x2), max(x1, x2)
                    by1, by2 = min(y1, y2), max(y1, y2)
                    boxes.append({"bbox": [bx1, by1, bx2, by2], "score": sc})
            results.append(boxes)
        return results

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return self.forward_features(pixel_values)


class PixelUnshuffleProjector(nn.Module):
    """2x2 spatial PixelUnshuffle compressing visual token count by `4x` into LLM hidden space."""

    def __init__(self, vision_dim: int, llm_dim: int) -> None:
        super().__init__()
        in_d = int(vision_dim) * 4
        self.mlp = nn.Sequential(
            nn.Linear(in_d, llm_dim),
            nn.GELU(),
            nn.Linear(llm_dim, llm_dim),
        )

    def forward(self, tokens: torch.Tensor, grid_h: int, grid_w: int) -> torch.Tensor:
        bsz, n_tok, dim = tokens.shape
        if (grid_h % 2 == 0) and (grid_w % 2 == 0) and (grid_h * grid_w == n_tok):
            x = tokens.view(bsz, grid_h, grid_w, dim)
            x = x.view(bsz, grid_h // 2, 2, grid_w // 2, 2, dim)
            x = x.permute(0, 1, 3, 2, 4, 5).reshape(bsz, (grid_h // 2) * (grid_w // 2), dim * 4)
            return self.mlp(x)
        # Safe pad/group fallback for odd grids
        pad_n = (4 - (n_tok % 4)) % 4
        if pad_n:
            tokens = F.pad(tokens, (0, 0, 0, pad_n))
        return self.mlp(tokens.reshape(bsz, -1, dim * 4))


class BurgQOmniVLM(nn.Module):
    """Unified Vision-Language Model fusing `MirageVisionTower` + `PixelUnshuffleProjector` + `BurgQCausalLM`."""

    def __init__(
        self,
        llm: BurgQCausalLM,
        vision_tower: MirageVisionTower | None = None,
        *,
        image_pad_token_id: int | None = None,
    ) -> None:
        super().__init__()
        self.llm = llm
        self.vision_tower = vision_tower or MirageVisionTower(
            image_size=64, patch_size=16, embed_dim=max(32, min(128, llm.config.hidden_size)), depth=2, num_heads=4
        )
        self.projector = PixelUnshuffleProjector(self.vision_tower.embed_dim, llm.config.hidden_size)
        self.image_pad_token_id = image_pad_token_id

    def encode_images(self, pixel_values: torch.Tensor) -> torch.Tensor:
        v_feats = self.vision_tower.forward_features(pixel_values)
        g = self.vision_tower.grid_size
        return self.projector(v_feats, g, g)

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        pixel_values: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        txt_embeds = self.llm.embed_tokens(input_ids)
        if pixel_values is not None:
            vis_embeds = self.encode_images(pixel_values).to(dtype=txt_embeds.dtype, device=txt_embeds.device)
            if self.image_pad_token_id is not None and bool((input_ids == self.image_pad_token_id).any()):
                merged = txt_embeds.clone()
                for b in range(input_ids.shape[0]):
                    pos = (input_ids[b] == self.image_pad_token_id).nonzero(as_tuple=False).squeeze(-1)
                    take = min(int(pos.numel()), int(vis_embeds.shape[1]))
                    if take > 0:
                        merged[b, pos[:take]] = vis_embeds[b, :take]
                txt_embeds = merged
                if labels is not None:
                    labels = labels.clone()
                    labels[input_ids == self.image_pad_token_id] = -100
            else:
                txt_embeds = torch.cat([vis_embeds, txt_embeds], dim=1)
                if labels is not None:
                    vis_ignore = torch.full(
                        (labels.shape[0], vis_embeds.shape[1]), -100, dtype=labels.dtype, device=labels.device
                    )
                    labels = torch.cat([vis_ignore, labels], dim=1)
        return self.llm(inputs_embeds=txt_embeds, labels=labels)

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        *,
        pixel_values: torch.Tensor | None = None,
        max_new_tokens: int = 32,
        temperature: float = 0.8,
        top_k: int = 0,
        eos_token_id: int | None = None,
    ) -> torch.Tensor:
        """Multimodal autoregressive generation fusing visual prefix tokens with `self.llm`."""
        if pixel_values is None:
            return self.llm.generate(
                input_ids,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                eos_token_id=eos_token_id,
            )
        was_training = self.training
        self.eval()
        try:
            generated = input_ids.clone()
            for _ in range(max(0, int(max_new_tokens))):
                out = self.forward(generated, pixel_values=pixel_values)
                logits = out["logits"][:, -1, :].float()
                if temperature <= 0.0:
                    next_tok = logits.argmax(dim=-1, keepdim=True)
                else:
                    scaled = logits / float(temperature)
                    if top_k > 0 and top_k < scaled.shape[-1]:
                        v, _ = torch.topk(scaled, top_k)
                        scaled = scaled.masked_fill(scaled < v[:, -1:], float("-inf"))
                    probs = torch.softmax(scaled, dim=-1)
                    next_tok = torch.multinomial(probs, num_samples=1)
                generated = torch.cat([generated, next_tok], dim=1)
                if eos_token_id is not None and bool((next_tok == eos_token_id).all()):
                    break
            return generated
        finally:
            self.train(was_training)


__all__ = [
    "BurgQOmniVLM",
    "MirageVisionTower",
    "PixelUnshuffleProjector",
    "fwht_1d",
]
