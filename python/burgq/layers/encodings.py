"""Reusable quantum input encoding descriptors and angle normalization modules."""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class AngleScaling(nn.Module):
    """Smoothly bounds classical features into [-scale*pi, +scale*pi] for rotation gates."""

    def __init__(self, scale: float = 1.0, learnable: bool = False) -> None:
        super().__init__()
        init_val = float(scale)
        if learnable:
            self.scale = nn.Parameter(torch.tensor(init_val, dtype=torch.float32))
        else:
            self.register_buffer("scale", torch.tensor(init_val, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.tanh(x) * (math.pi * self.scale)


class AngleEncoding:
    """Configuration descriptor for single-qubit rotation feature encoding."""

    def __init__(self, axis: str = "ry") -> None:
        axis_l = axis.lower()
        if axis_l not in ("rx", "ry", "rz"):
            raise ValueError(f"AngleEncoding axis must be rx, ry, or rz; got '{axis}'")
        self.name = f"angle_{axis_l}"
        self.axis = axis_l


class IQPEncoding:
    """Configuration descriptor for IQP-style Hadamard + Rz + Rzz encoding."""

    name = "iqp"


class DataReuploadingEncoding:
    """Configuration descriptor for interleaved input re-encoding and variational layers."""

    def __init__(self, axis: str = "ry") -> None:
        axis_l = axis.lower()
        if axis_l not in ("rx", "ry", "rz"):
            raise ValueError(f"DataReuploadingEncoding axis must be rx, ry, or rz; got '{axis}'")
        self.name = f"angle_{axis_l}"
        self.template = "data_reuploading"
