"""Integration tests verifying all 4 experimental Quantum Transformer placements."""

from __future__ import annotations

import pytest
import torch

import burgq as bq
from burgq.models import VALID_PLACEMENTS, HybridQuantumTransformer


@pytest.mark.parametrize("placement", VALID_PLACEMENTS)
def test_quantum_transformer_forward_backward_and_step(placement: str) -> None:
    tr, te = bq.data.make_symbolic_sequence_dataset(n_samples=64, seq_len=6, vocab_size=10, seed=42)
    model = HybridQuantumTransformer(
        placement=placement,
        vocab_size=10,
        d_model=8,
        n_heads=2,
        n_layers=1,
        d_ff=16,
        max_seq_len=12,
        num_classes=2,
        qubits=2,
        q_layers=1,
        seed=42,
    )
    bx = torch.as_tensor(tr[0][:8])
    by = torch.as_tensor(tr[1][:8])
    logits = model(bx)
    assert logits.shape == (8, 2)
    loss = torch.nn.functional.cross_entropy(logits, by)
    loss.backward()

    # Ensure gradients reach token embeddings and every quantum layer parameter
    assert model.token_embed.weight.grad is not None
    for ql in model.quantum_layers():
        assert ql.weights.grad is not None
        assert torch.isfinite(ql.weights.grad).all()

    trainer = bq.Trainer(model=model, optimizer="adam", learning_rate=0.02, seed=42, verbose=False)
    hist = trainer.fit(tr, val_data=te, epochs=2, batch_size=16)
    assert len(hist) == 2
    if placement != "classical_baseline":
        assert hist[-1].forward_circuits > 0
