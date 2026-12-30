"""Metrics, classification reports, and quantum execution cost tracking (with pure-NumPy fallbacks)."""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np

try:
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

    _HAS_SKLEARN = True
except ImportError:
    _HAS_SKLEARN = False


@dataclasses.dataclass
class QuantumExecutionTracker:
    """Accumulates exact circuit execution counts, shots, depth, and wall-clock quantum time."""

    forward_circuits: int = 0
    backward_circuits: int = 0
    total_shots: int = 0
    total_time_us: int = 0
    last_depth: int = 0
    last_two_qubit_gates: int = 0

    def record_forward(
        self,
        *,
        circuits: int,
        shots: int,
        time_us: int,
        depth: int,
        two_qubit_gates: int,
    ) -> None:
        self.forward_circuits += int(circuits)
        self.total_shots += int(shots)
        self.total_time_us += int(time_us)
        self.last_depth = int(depth)
        self.last_two_qubit_gates = int(two_qubit_gates)

    def record_backward(self, *, circuits: int, shots: int, time_us: int) -> None:
        self.backward_circuits += int(circuits)
        self.total_shots += int(shots)
        self.total_time_us += int(time_us)

    def snapshot(self) -> dict[str, Any]:
        return {
            "forward_circuits": self.forward_circuits,
            "backward_circuits": self.backward_circuits,
            "total_circuits": self.forward_circuits + self.backward_circuits,
            "total_shots": self.total_shots,
            "quantum_time_s": self.total_time_us / 1_000_000.0,
            "circuit_depth": self.last_depth,
            "two_qubit_gates": self.last_two_qubit_gates,
        }

    def delta_since(self, prev: dict[str, Any]) -> dict[str, Any]:
        cur = self.snapshot()
        return {
            "forward_circuits": cur["forward_circuits"] - prev["forward_circuits"],
            "backward_circuits": cur["backward_circuits"] - prev["backward_circuits"],
            "total_circuits": cur["total_circuits"] - prev["total_circuits"],
            "total_shots": cur["total_shots"] - prev["total_shots"],
            "quantum_time_s": cur["quantum_time_s"] - prev["quantum_time_s"],
            "circuit_depth": cur["circuit_depth"],
            "two_qubit_gates": cur["two_qubit_gates"],
        }


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute accuracy, macro precision, recall, and F1 score (uses sklearn when installed, else NumPy)."""
    yt = np.asarray(y_true).reshape(-1)
    yp = np.asarray(y_pred).reshape(-1)
    if _HAS_SKLEARN:
        return {
            "accuracy": float(accuracy_score(yt, yp)),
            "precision": float(precision_score(yt, yp, average="macro", zero_division=0)),
            "recall": float(recall_score(yt, yp, average="macro", zero_division=0)),
            "macro_f1": float(f1_score(yt, yp, average="macro", zero_division=0)),
        }
    acc = float(np.mean(yt == yp)) if yt.size else 0.0
    classes = np.unique(np.concatenate([yt, yp])) if yt.size else np.array([])
    precs, recs, f1s = [], [], []
    for c in classes:
        tp = float(np.sum((yt == c) & (yp == c)))
        fp = float(np.sum((yt != c) & (yp == c)))
        fn = float(np.sum((yt == c) & (yp != c)))
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f = (2.0 * p * r / (p + r)) if (p + r) > 0 else 0.0
        precs.append(p)
        recs.append(r)
        f1s.append(f)
    return {
        "accuracy": acc,
        "precision": float(np.mean(precs)) if precs else 0.0,
        "recall": float(np.mean(recs)) if recs else 0.0,
        "macro_f1": float(np.mean(f1s)) if f1s else 0.0,
    }
