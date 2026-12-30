"""Autograd gradcheck and gradient accuracy tests across Adjoint, Parameter-Shift, and SPSA."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from burgq import _burgq_core
from burgq.layers import QuantumLayer
from burgq.training.gradients import verify_layer_gradients


@pytest.mark.parametrize("method", ["adjoint", "parameter_shift"])
@pytest.mark.parametrize("template", ["variational", "strongly_entangling", "data_reuploading", "quantum_attention"])
def test_quantum_layer_gradients_match_finite_diff(method: str, template: str) -> None:
    layer = QuantumLayer(
        qubits=3,
        circuit=template,
        n_layers=1,
        gradient=method,
        auto_project_inputs=False,
        seed=42,
    )
    report = verify_layer_gradients(layer, atol=1e-5)
    assert report["passed"], f"Failed for {template}/{method}: {report}"


def test_pytorch_autograd_gradcheck_adjoint_and_param_shift() -> None:
    spec = _burgq_core.CircuitSpec("gradcheck_spec", 2, 2, 3)
    spec.add_gate("Ry", [0], "input", param_index=0, scale=1.3)
    spec.add_gate("Rx", [1], "input", param_index=1)
    spec.add_gate("CRy", [0, 1], "weight", param_index=0)
    spec.add_gate("Rzz", [0, 1], "weight", param_index=1)
    spec.add_gate("CRz", [1, 0], "weight", param_index=2)
    spec.add_observable("Z0")
    spec.add_observable("X0 Y1")

    for method in ("adjoint", "parameter_shift"):
        layer = QuantumLayer(
            qubits=2,
            circuit=spec,
            gradient=method,
            auto_project_inputs=False,
            dtype=torch.float64,
        )
        x = torch.tensor([[0.35, -0.72]], dtype=torch.float64, requires_grad=True)
        assert torch.autograd.gradcheck(lambda inp, w: layer(inp), (x, layer.weights), eps=1e-6, atol=1e-5)


def test_spsa_positive_cosine_similarity_with_exact() -> None:
    layer_adj = QuantumLayer(
        qubits=3, circuit="variational", n_layers=1, gradient="adjoint", auto_project_inputs=False, seed=7
    ).double()
    layer_spsa = QuantumLayer(
        qubits=3,
        circuit="variational",
        n_layers=1,
        gradient="spsa",
        spsa_perturbation=0.05,
        spsa_samples=64,
        auto_project_inputs=False,
        seed=7,
    ).double()
    x = torch.tensor([[0.4, -0.5, 0.9]], dtype=torch.float64)
    layer_adj(x).sum().backward()
    layer_spsa(x).sum().backward()
    g_true = layer_adj.weights.grad.numpy()
    g_est = layer_spsa.weights.grad.numpy()
    cos = float(np.dot(g_true, g_est) / (np.linalg.norm(g_true) * np.linalg.norm(g_est) + 1e-12))
    assert cos > 0.75, f"Expected SPSA gradient alignment > 0.75, got {cos:.3f}"
