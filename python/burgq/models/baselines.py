"""Classical Transformer and MLP baselines with parameter-budget matching."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from burgq.layers.quantum import QuantumLayer


class ClassicalMLPBaseline(nn.Module):
    """Purely classical MLP baseline for fair controlled comparisons."""

    def __init__(
        self,
        in_features: int,
        hidden_dim: int,
        out_features: int,
        n_hidden_layers: int = 1,
        activation: str = "tanh",
    ) -> None:
        super().__init__()
        act_cls = nn.Tanh if activation == "tanh" else nn.GELU if activation == "gelu" else nn.ReLU
        layers: list[nn.Module] = [nn.Linear(in_features, hidden_dim), act_cls()]
        for _ in range(max(0, n_hidden_layers - 1)):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), act_cls()])
        layers.append(nn.Linear(hidden_dim, out_features))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def quantum_layers(self) -> list[QuantumLayer]:
        return []

    def parameter_summary(self) -> dict[str, int]:
        total = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {
            "classical_params": total,
            "quantum_params": 0,
            "total_params": total,
            "quantum_layers": 0,
        }


class ClassicalSelfAttention(nn.Module):
    """Standard scaled dot-product multi-head self-attention."""

    def __init__(self, d_model: int, n_heads: int = 2, dropout: float = 0.1) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.d_model = d_model
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.d_head).permute(0, 2, 1, 3)
        k = self.k_proj(x).view(bsz, seq_len, self.n_heads, self.d_head).permute(0, 2, 1, 3)
        v = self.v_proj(x).view(bsz, seq_len, self.n_heads, self.d_head).permute(0, 2, 1, 3)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)
        if attn_mask is not None:
            scores = scores.masked_fill(attn_mask == 0, float("-inf"))
        w = self.drop(torch.nan_to_num(F.softmax(scores, dim=-1), nan=0.0))
        out = torch.matmul(w, v).permute(0, 2, 1, 3).contiguous().view(bsz, seq_len, self.d_model)
        return self.out_proj(out)


class TransformerEncoderBlock(nn.Module):
    """Pre-norm Transformer encoder block with pluggable attention and FFN/mixer sublayers."""

    def __init__(
        self,
        d_model: int,
        n_heads: int = 2,
        d_ff: int = 64,
        dropout: float = 0.1,
        attn_module: nn.Module | None = None,
        ffn_module: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = attn_module if attn_module is not None else ClassicalSelfAttention(d_model, n_heads, dropout)
        self.drop1 = nn.Dropout(dropout)
        if ffn_module is not None:
            self.ffn: nn.Module = ffn_module
            self._ffn_handles_residual = True
        else:
            self.norm2 = nn.LayerNorm(d_model)
            self.ffn = nn.Sequential(
                nn.Linear(d_model, d_ff),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_ff, d_model),
                nn.Dropout(dropout),
            )
            self._ffn_handles_residual = False

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        x = x + self.drop1(self.attn(self.norm1(x), attn_mask=attn_mask))
        if self._ffn_handles_residual:
            x = self.ffn(x)
        else:
            x = x + self.ffn(self.norm2(x))
        return x


class ClassicalTransformerBaseline(nn.Module):
    """Compact classical Transformer encoder baseline for controlled ablations."""

    def __init__(
        self,
        *,
        vocab_size: int | None = 16,
        input_dim: int | None = None,
        d_model: int = 16,
        n_heads: int = 2,
        n_layers: int = 2,
        d_ff: int = 32,
        max_seq_len: int = 32,
        num_classes: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        if input_dim is not None:
            self.token_embed: nn.Module = nn.Linear(input_dim, d_model)
        else:
            assert vocab_size is not None
            self.token_embed = nn.Embedding(vocab_size, d_model)
        self.pos_embed = nn.Parameter(torch.randn(1, max_seq_len, d_model) * 0.02)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [TransformerEncoderBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)]
        )
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, num_classes)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        seq_len = x.shape[1]
        if seq_len > self.pos_embed.shape[1]:
            raise ValueError(
                f"Input seq_len ({seq_len}) exceeds ClassicalTransformerBaseline max_seq_len ({self.pos_embed.shape[1]})"
            )
        h = self.token_embed(x) + self.pos_embed[:, :seq_len, :]
        h = self.drop(h)
        for blk in self.blocks:
            h = blk(h, attn_mask=attn_mask)
        pooled = self.norm(h).mean(dim=1)
        return self.head(pooled)

    def quantum_layers(self) -> list[QuantumLayer]:
        return []

    def parameter_summary(self) -> dict[str, int]:
        total = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {
            "classical_params": total,
            "quantum_params": 0,
            "total_params": total,
            "quantum_layers": 0,
        }
