"""Gradient verification helpers comparing analytical quantum gradients against finite diffs."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import torch

if TYPE_CHECKING:
    from burgq.layers.quantum import QuantumLayer


def verify_layer_gradients(
    layer: QuantumLayer,
    sample_input: torch.Tensor | None = None,
    *,
    epsilon: float = 1e-6,
    atol: float = 1e-5,
) -> dict[str, Any]:
    """Verify QuantumLayer weight and input gradients against central finite differences."""
    if epsilon <= 0.0 or not np.isfinite(epsilon):
        raise ValueError(f"epsilon must be finite and > 0, got {epsilon}")
    orig_dtype = layer.weights.dtype
    dev = layer.weights.device
    layer_d = layer.double()
    try:
        layer_d.zero_grad(set_to_none=True)
        if sample_input is None:
            g = torch.Generator().manual_seed(123)
            x = ((torch.rand(2, layer_d.num_inputs, generator=g, dtype=torch.float64) * 2.0 - 1.0) * 1.2).to(device=dev)
        else:
            x = sample_input.detach().clone().to(device=dev, dtype=torch.float64)
        x.requires_grad_(True)

        # Random linear scalarization of outputs
        g_out = torch.Generator().manual_seed(456)
        out = layer_d(x)
        coeff = torch.randn(out.shape, generator=g_out, dtype=torch.float64).to(device=out.device)
        loss = (out * coeff).sum()
        loss.backward()

        assert layer_d.weights.grad is not None, "layer.weights.grad was None after backward()"
        assert x.grad is not None, "input x.grad was None after backward()"
        ana_w = layer_d.weights.grad.detach().cpu().numpy().copy()
        ana_x = x.grad.detach().cpu().numpy().copy()

        num_w = np.zeros_like(ana_w)
        num_x = np.zeros_like(ana_x)

        with torch.no_grad():
            for j in range(layer_d.weights.numel()):
                orig = float(layer_d.weights[j].item())
                layer_d.weights[j] = orig + epsilon
                lp = float((layer_d(x) * coeff).sum().item())
                layer_d.weights[j] = orig - epsilon
                lm = float((layer_d(x) * coeff).sum().item())
                layer_d.weights[j] = orig
                num_w[j] = (lp - lm) / (2.0 * epsilon)

            x_det = x.detach().clone()
            for idx in np.ndindex(x_det.shape):
                orig = float(x_det[idx].item())
                x_det[idx] = orig + epsilon
                lp = float((layer_d(x_det) * coeff).sum().item())
                x_det[idx] = orig - epsilon
                lm = float((layer_d(x_det) * coeff).sum().item())
                x_det[idx] = orig
                num_x[idx] = (lp - lm) / (2.0 * epsilon)
    finally:
        layer.to(dtype=orig_dtype)

    max_w_err = float(np.max(np.abs(ana_w - num_w))) if ana_w.size else 0.0
    max_x_err = float(np.max(np.abs(ana_x - num_x))) if ana_x.size else 0.0
    return {
        "gradient_method": layer.gradient_method,
        "backend": layer.backend.name,
        "max_weight_error": max_w_err,
        "max_input_error": max_x_err,
        "passed": bool(max_w_err <= atol and max_x_err <= atol),
        "tolerance": atol,
        "epsilon": epsilon,
    }
