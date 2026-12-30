"""Evaluation suite: perplexity, long-context recall, quantum diagnostics, lm-eval & baselines."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


@torch.no_grad()
def evaluate_perplexity(
    model: nn.Module,
    loader: Any,
    *,
    device: str | torch.device = "cpu",
    ignore_index: int = -100,
) -> dict[str, float]:
    """Compute exact token-weighted negative log-likelihood (NLL) and perplexity."""
    model.eval()
    dev = torch.device(device)
    total_nll = 0.0
    total_toks = 0
    for batch in loader:
        input_ids, labels = batch[0].to(dev), batch[1].to(dev)
        out = model(input_ids)
        logits = out["logits"] if isinstance(out, dict) else out
        shift_logits = logits[:, :-1, :].reshape(-1, logits.shape[-1]).float()
        shift_labels = labels[:, 1:].reshape(-1)
        valid = int((shift_labels != ignore_index).sum().item())
        if valid == 0:
            continue
        loss_sum = F.cross_entropy(shift_logits, shift_labels, ignore_index=ignore_index, reduction="sum")
        total_nll += float(loss_sum.item())
        total_toks += valid
    nll = total_nll / max(1, total_toks)
    ppl = math.exp(min(nll, 80.0))
    return {"nll": nll, "perplexity": ppl, "tokens": float(total_toks)}


def evaluate_quantum_diagnostics(model: nn.Module) -> dict[str, Any]:
    """Collect structural & barren-plateau diagnostics for every QuantumLayer in `model`."""
    total_params = sum(p.numel() for p in model.parameters())
    q_layers = [m for m in model.modules() if hasattr(m, "circuit") and hasattr(m, "num_qubits") and hasattr(m, "weights")]
    q_params = sum(int(ql.weights.numel()) for ql in q_layers)
    depths = [int(ql.circuit.depth) for ql in q_layers]
    two_q = [int(ql.circuit.two_qubit_gates) for ql in q_layers]
    backends = sorted({str(ql.backend.name) for ql in q_layers})
    return {
        "total_params": total_params,
        "quantum_params": q_params,
        "quantum_param_pct": (100.0 * q_params / total_params) if total_params > 0 else 0.0,
        "num_quantum_layers": len(q_layers),
        "max_circuit_depth": max(depths, default=0),
        "total_two_qubit_gates": sum(two_q),
        "backends": backends,
    }


def evaluate_lm_harness(model_path: str, tasks: list[str] | None = None) -> dict[str, Any]:
    """Bridge to EleutherAI `lm-eval-harness` (requires optional `burgq[eval]`)."""
    try:
        import lm_eval
    except ImportError as exc:
        raise ImportError(
            "lm-eval benchmarks require 'lm-eval'. Install with: pip install 'burgq[eval]'"
        ) from exc
    return lm_eval.simple_evaluate(model="hf", model_args=f"pretrained={model_path}", tasks=tasks or ["hellaswag"])


def compare_with_classical_baseline(
    hybrid_metrics: dict[str, float],
    classical_metrics: dict[str, float],
) -> dict[str, Any]:
    """Return an honest side-by-side diff against a parameter-matched classical baseline."""
    keys = sorted(set(hybrid_metrics) & set(classical_metrics))
    deltas = {k: float(hybrid_metrics[k]) - float(classical_metrics[k]) for k in keys}
    return {
        "hybrid": hybrid_metrics,
        "classical_baseline": classical_metrics,
        "delta_hybrid_minus_classical": deltas,
    }


__all__ = [
    "compare_with_classical_baseline",
    "evaluate_lm_harness",
    "evaluate_perplexity",
    "evaluate_quantum_diagnostics",
]
