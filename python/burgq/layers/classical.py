"""Classical neural network layers for BURG Q hybrid models."""

from __future__ import annotations

import torch
import torch.nn as nn


def _make_activation(activation: str | None) -> nn.Module | None:
    if activation is None or activation.lower() in ("none", "linear", "identity"):
        return None
    act = activation.lower()
    if act == "relu":
        return nn.ReLU()
    if act == "gelu":
        return nn.GELU()
    if act == "tanh":
        return nn.Tanh()
    if act == "silu" or act == "swish":
        return nn.SiLU()
    if act == "sigmoid":
        return nn.Sigmoid()
    if act == "leaky_relu":
        return nn.LeakyReLU(0.01)
    raise ValueError(
        f"Unsupported activation '{activation}'. "
        "Supported: None, relu, gelu, tanh, silu, sigmoid, leaky_relu."
    )


class Dense(nn.Module):
    """Fully connected classical layer supporting lazy input dimension inference.

    Matches both explicit (`Dense(16, in_features=4)`) and concise spec syntax
    (`Dense(16)`), defaulting to linear activation (`activation=None`) so final
    output layers emit unconstrained logits cleanly.
    """

    def __init__(
        self,
        out_features: int,
        in_features: int | None = None,
        *,
        activation: str | None = None,
        dropout: float = 0.0,
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.out_features = int(out_features)
        self.in_features = int(in_features) if in_features is not None else None
        self.activation_name = activation
        self.dropout_rate = float(dropout)
        if in_features is None:
            self.linear: nn.Module = nn.LazyLinear(out_features, bias=bias)
        else:
            self.linear = nn.Linear(in_features, out_features, bias=bias)
        self.activation = _make_activation(activation)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.linear(x)
        if self.activation is not None:
            out = self.activation(out)
        if self.dropout is not None:
            out = self.dropout(out)
        return out


class ResidualMLP(nn.Module):
    """Pre-norm residual MLP block used in classical baselines and hybrid models."""

    def __init__(
        self,
        d_model: int,
        d_hidden: int | None = None,
        dropout: float = 0.1,
        activation: str = "gelu",
    ) -> None:
        super().__init__()
        hidden = d_hidden if d_hidden is not None else d_model * 2
        self.norm = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, hidden)
        self.act = _make_activation(activation) or nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        h = self.fc1(h)
        h = self.act(h)
        h = self.drop(h)
        h = self.fc2(h)
        return x + self.drop(h)
