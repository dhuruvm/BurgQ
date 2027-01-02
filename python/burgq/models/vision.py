"""Multimodal & Vision / Time-Series hybrid quantum-classical architectures."""

from __future__ import annotations

import torch
import torch.nn as nn

from burgq.backends import QuantumBackend
from burgq.layers.quantum import QuantumLayer


class VisionQuantumHybrid(nn.Module):
    """Patch-based ViT-style encoder (or optional `timm` backbone) paired with a QuantumLayer head."""

    def __init__(
        self,
        *,
        in_channels: int = 3,
        image_size: int = 16,
        patch_size: int = 4,
        d_model: int = 32,
        n_heads: int = 4,
        num_classes: int = 4,
        qubits: int = 4,
        q_layers: int = 1,
        backend: str | QuantumBackend = "torch_simulator",
        gradient: str = "auto",
        timm_backbone: str | None = None,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.timm_backbone_name = timm_backbone
        if timm_backbone is not None:
            try:
                import timm
            except ImportError as exc:
                raise ImportError(
                    "timm_backbone requires 'timm'. Install with: pip install 'burgq[vision]'"
                ) from exc
            self.backbone: nn.Module = timm.create_model(timm_backbone, pretrained=False, num_classes=0)
            feat_dim = int(self.backbone.num_features)  # type: ignore[arg-type]
            self.proj = nn.Linear(feat_dim, d_model)
            self.patch_embed: nn.Module | None = None
            self.encoder: nn.Module | None = None
        else:
            if patch_size < 1 or image_size < patch_size:
                raise ValueError(f"Invalid patch_size ({patch_size}) for image_size ({image_size})")
            self.backbone = nn.Identity()
            self.patch_embed = nn.Conv2d(in_channels, d_model, kernel_size=patch_size, stride=patch_size)
            n_patches = (image_size // patch_size) ** 2
            self.pos_embed = nn.Parameter(torch.randn(1, n_patches, d_model) * 0.02)
            layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 2, batch_first=True)
            self.encoder = nn.TransformerEncoder(layer, num_layers=1)
            self.proj = nn.Linear(d_model, d_model)

        self.norm = nn.LayerNorm(d_model)
        self.quantum = QuantumLayer(
            qubits=qubits,
            circuit="variational",
            n_layers=q_layers,
            in_features=d_model,
            backend=backend,
            gradient=gradient,
            init_strategy="identity_block",
            trainable_scaling=True,
            seed=seed,
        )
        self.head = nn.Linear(d_model + self.quantum.out_features, num_classes)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        if self.patch_embed is not None and self.encoder is not None:
            x = self.patch_embed(images).flatten(2).transpose(1, 2)
            if x.shape[1] > self.pos_embed.shape[1]:
                raise ValueError(
                    f"Input image yields {x.shape[1]} patches, exceeding configured pos_embed capacity ({self.pos_embed.shape[1]})"
                )
            x = x + self.pos_embed[:, : x.shape[1], :]
            feat = self.encoder(x).mean(dim=1)
        else:
            feat = self.backbone(images)
        feat = self.norm(self.proj(feat))
        q_out = self.quantum(feat)
        return self.head(torch.cat([feat, q_out], dim=-1))


class TimeSeriesQuantumHybrid(nn.Module):
    """Multi-scale 1D convolutional encoder paired with a QuantumLayer forecasting/classification head."""

    def __init__(
        self,
        *,
        in_features: int = 4,
        d_model: int = 24,
        num_outputs: int = 3,
        qubits: int = 4,
        q_layers: int = 1,
        backend: str | QuantumBackend = "torch_simulator",
        gradient: str = "auto",
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_features, d_model, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(d_model, d_model, kernel_size=5, padding=2),
            nn.GELU(),
        )
        self.norm = nn.LayerNorm(d_model)
        self.quantum = QuantumLayer(
            qubits=qubits,
            circuit="variational",
            n_layers=q_layers,
            in_features=d_model,
            backend=backend,
            gradient=gradient,
            init_strategy="identity_block",
            trainable_scaling=True,
            seed=seed,
        )
        self.head = nn.Linear(d_model + self.quantum.out_features, num_outputs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, F)
        h = self.conv(x.transpose(1, 2)).mean(dim=-1)
        h = self.norm(h)
        q_out = self.quantum(h)
        return self.head(torch.cat([h, q_out], dim=-1))


__all__ = ["TimeSeriesQuantumHybrid", "VisionQuantumHybrid"]
