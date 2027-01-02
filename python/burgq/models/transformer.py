"""Experimental Hybrid Quantum-Classical Transformer supporting all Section 7 placements."""

from __future__ import annotations

import torch
import torch.nn as nn

from burgq.backends import QuantumBackend
from burgq.layers.attention import (
    QuantumClassificationHead,
    QuantumFeatureMixer,
    QuantumFeatureTransform,
    QuantumMultiHeadAttention,
)
from burgq.layers.quantum import QuantumLayer
from burgq.models.baselines import TransformerEncoderBlock

VALID_PLACEMENTS = (
    "classical_baseline",
    "feature_transform",
    "projection_mixer",
    "quantum_attention",
    "classification_head",
)


class HybridQuantumTransformer(nn.Module):
    """Research Transformer placing a parameterized quantum component in one of four positions:

    - ``"classical_baseline"``: Pure classical control architecture.
    - ``"feature_transform"``: Quantum feature transformation after token embeddings.
    - ``"projection_mixer"``: Quantum feature-mixing block replacing final FFN.
    - ``"quantum_attention"``: Quantum Q/K feature-mapped attention in final encoder block.
    - ``"classification_head"``: Quantum-assisted head over pooled sequence representation.
    """

    def __init__(
        self,
        *,
        placement: str = "classification_head",
        vocab_size: int | None = 16,
        input_dim: int | None = None,
        d_model: int = 16,
        n_heads: int = 2,
        n_layers: int = 2,
        d_ff: int = 32,
        max_seq_len: int = 32,
        num_classes: int = 2,
        qubits: int = 4,
        q_layers: int = 1,
        dropout: float = 0.1,
        backend: str | QuantumBackend = "rust_simulator",
        gradient: str = "auto",
        shots: int | None = None,
        seed: int = 42,
    ) -> None:
        super().__init__()
        if placement not in VALID_PLACEMENTS:
            raise ValueError(
                f"Unknown placement '{placement}'. Choose from: {', '.join(VALID_PLACEMENTS)}"
            )
        self.placement = placement
        self.d_model = d_model
        self.qubits = qubits

        if input_dim is not None:
            self.token_embed: nn.Module = nn.Linear(input_dim, d_model)
        else:
            assert vocab_size is not None
            self.token_embed = nn.Embedding(vocab_size, d_model)
        self.pos_embed = nn.Parameter(torch.randn(1, max_seq_len, d_model) * 0.02)
        self.drop = nn.Dropout(dropout)

        self.feature_transform: nn.Module | None = None
        if placement == "feature_transform":
            self.feature_transform = QuantumFeatureTransform(
                d_model=d_model,
                qubits=qubits,
                n_layers=q_layers,
                backend=backend,
                gradient=gradient,
                shots=shots,
                seed=seed,
            )

        blocks: list[TransformerEncoderBlock] = []
        for idx in range(n_layers):
            is_last = idx == n_layers - 1
            attn_mod = None
            ffn_mod = None
            if is_last and placement == "quantum_attention":
                attn_mod = QuantumMultiHeadAttention(
                    d_model=d_model,
                    n_heads=n_heads,
                    qubits=qubits,
                    n_layers=q_layers,
                    dropout=dropout,
                    backend=backend,
                    gradient=gradient,
                    shots=shots,
                    seed=seed,
                )
            if is_last and placement == "projection_mixer":
                ffn_mod = QuantumFeatureMixer(
                    d_model=d_model,
                    qubits=qubits,
                    n_layers=q_layers,
                    dropout=dropout,
                    backend=backend,
                    gradient=gradient,
                    shots=shots,
                    seed=seed,
                )
            blocks.append(
                TransformerEncoderBlock(
                    d_model=d_model,
                    n_heads=n_heads,
                    d_ff=d_ff,
                    dropout=dropout,
                    attn_module=attn_mod,
                    ffn_module=ffn_mod,
                )
            )
        self.blocks = nn.ModuleList(blocks)
        self.norm = nn.LayerNorm(d_model)

        if placement == "classification_head":
            self.head: nn.Module = QuantumClassificationHead(
                d_model=d_model,
                num_classes=num_classes,
                qubits=qubits,
                n_layers=q_layers,
                backend=backend,
                gradient=gradient,
                shots=shots,
                seed=seed,
            )
        else:
            self.head = nn.Linear(d_model, num_classes)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        seq_len = x.shape[1]
        if seq_len > self.pos_embed.shape[1]:
            raise ValueError(
                f"Input seq_len ({seq_len}) exceeds HybridQuantumTransformer max_seq_len ({self.pos_embed.shape[1]})"
            )
        h = self.token_embed(x) + self.pos_embed[:, :seq_len, :]
        h = self.drop(h)
        if self.feature_transform is not None:
            h = self.feature_transform(h)
        for blk in self.blocks:
            h = blk(h, attn_mask=attn_mask)
        pooled = self.norm(h).mean(dim=1)
        return self.head(pooled)

    def quantum_layers(self) -> list[QuantumLayer]:
        return [m for m in self.modules() if isinstance(m, QuantumLayer)]

    def parameter_summary(self) -> dict[str, int]:
        q_ids = {id(ql.weights) for ql in self.quantum_layers()}
        classical_p = 0
        quantum_p = 0
        for p in self.parameters():
            if not p.requires_grad:
                continue
            if id(p) in q_ids:
                quantum_p += int(p.numel())
            else:
                classical_p += int(p.numel())
        return {
            "classical_params": classical_p,
            "quantum_params": quantum_p,
            "total_params": classical_p + quantum_p,
            "quantum_layers": len(q_ids),
        }
