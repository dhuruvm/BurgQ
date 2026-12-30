"""Tests for Rust memory arena, budget guard, expectation cache, and long-context Transformers."""

from __future__ import annotations

import pytest
import torch

import burgq as bq
from burgq.backends import get_backend
from burgq.compiler import build_circuit_spec
from burgq.layers import QuantumLinearAttention
from burgq.memory import (
    EpisodicContextStore,
    clear_memory_pool,
    get_memory_stats,
    memory_budget,
    recommend_execution_plan,
    reset_memory_stats,
)
from burgq.models import ClassicalTransformerBaseline, LongContextQuantumTransformer


def test_memory_budget_and_pool_reuse_and_cache() -> None:
    clear_memory_pool()
    reset_memory_stats()

    spec = build_circuit_spec("variational", qubits=4, n_layers=1)
    bk = get_backend("rust_simulator")
    xs = [[0.2, -0.3, 0.4, -0.5]]
    ws = [0.1 * (i + 1) for i in range(spec.num_weights)]

    # First call populates cache; second call hits cache
    _ = bk.execute_batch_forward(spec, xs, ws)
    _ = bk.execute_batch_forward(spec, xs, ws)
    # Adjoint calls reuse thread-local pooled scratch arena
    go = [[1.0] * spec.num_observables]
    _ = bk.execute_batch_vjp(spec, xs, ws, go, method="adjoint")
    _ = bk.execute_batch_vjp(spec, xs, ws, go, method="adjoint")

    stats = get_memory_stats()
    assert stats["cache_hits"] >= 1
    assert stats["pooled_reuses"] >= 4

    # Budget rejection restores cleanly after context manager exits
    with memory_budget(0.01):
        with pytest.raises(ValueError, match="(?i)memory budget"):
            _ = bk.execute_batch_forward(build_circuit_spec("variational", qubits=14, n_layers=1), [[0.0] * 14], [0.0] * 28)

    plan = recommend_execution_plan(qubits=6, seq_len=512, batch_size=4)
    assert plan["recommended_use_linear_attention"] is True
    assert plan["gpu_required"] is False


def test_quantum_linear_attention_long_sequence() -> None:
    attn = QuantumLinearAttention(d_model=16, n_heads=2, qubits=3, n_layers=1, causal=False, segment_quantum=True)
    x = torch.randn(2, 256, 16, requires_grad=True)
    out = attn(x)
    assert out.shape == (2, 256, 16)
    out.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert attn.quantum.weights.grad is not None and torch.isfinite(attn.quantum.weights.grad).all()


def test_long_context_transformer_variable_length_and_recall() -> None:
    tr, te = bq.data.make_long_context_recall_dataset(
        n_samples=160, seq_len=96, vocab_size=12, signal_tokens=4, seed=42
    )
    model = LongContextQuantumTransformer(
        vocab_size=12,
        d_model=16,
        n_heads=2,
        n_layers=1,
        d_ff=32,
        window_size=16,
        num_memory_tokens=4,
        num_classes=2,
        qubits=3,
        q_layers=1,
        activation_checkpointing=True,
        seed=42,
    )
    # Variable-length extrapolation (64 -> 192 with window_size=16)
    with torch.no_grad():
        assert model(torch.randint(0, 12, (2, 64))).shape == (2, 2)
        assert model(torch.randint(0, 12, (2, 192))).shape == (2, 2)

    trainer = bq.Trainer(model, optimizer="adam", learning_rate=0.03, seed=42, verbose=False)
    trainer.fit(tr, val_data=te, epochs=24, batch_size=32)
    lc_ev = trainer.evaluate(te)

    trunc_model = ClassicalTransformerBaseline(
        vocab_size=12, d_model=16, n_heads=2, n_layers=1, d_ff=32, max_seq_len=16, num_classes=2
    )
    t_tr = bq.Trainer(trunc_model, optimizer="adam", learning_rate=0.03, seed=42, verbose=False)
    t_tr.fit((tr[0][:, -16:], tr[1]), val_data=(te[0][:, -16:], te[1]), epochs=24, batch_size=32)
    trunc_ev = t_tr.evaluate((te[0][:, -16:], te[1]))

    assert lc_ev["accuracy"] >= 0.80, f"Expected long-context recall >= 0.80, got {lc_ev['accuracy']:.3f}"
    assert trunc_ev["accuracy"] <= 0.68, f"Expected truncated window near chance, got {trunc_ev['accuracy']:.3f}"


def test_episodic_context_store_eviction_and_roundtrip() -> None:
    store = EpisodicContextStore(key_dim=4, value_dim=4, capacity=3, decay=0.9)
    store.write(torch.tensor([[1.0, 0.0, 0.0, 0.0]]), torch.tensor([[10.0, 0.0, 0.0, 0.0]]), importance=5.0)
    store.write(torch.tensor([[0.0, 1.0, 0.0, 0.0]]), torch.tensor([[0.0, 20.0, 0.0, 0.0]]), importance=0.1)
    store.write(torch.tensor([[0.0, 0.0, 1.0, 0.0]]), torch.tensor([[0.0, 0.0, 30.0, 0.0]]), importance=4.0)
    # Writing 4th entry must evict the lowest-importance entry (index 1: [0, 20, 0, 0])
    store.write(torch.tensor([[0.0, 0.0, 0.0, 1.0]]), torch.tensor([[0.0, 0.0, 0.0, 40.0]]), importance=3.0)
    assert store.count == 3

    q = torch.tensor([[1.0, 0.0, 0.0, 0.0]], requires_grad=True)
    ret, w = store.retrieve(q, top_k=2)
    assert ret.shape == (1, 4)
    assert w.shape == (1, 2)
    assert ret[0, 0].item() > 8.0
    ret.sum().backward()
    assert q.grad is not None and torch.isfinite(q.grad).all()

    state = store.state_dict()
    store2 = EpisodicContextStore(key_dim=4, value_dim=4, capacity=1)
    store2.load_state_dict(state)
    assert store2.count == 3
    assert torch.allclose(store2.values, store.values)
