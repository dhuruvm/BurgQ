"""Fault-Tolerant Quantum Error Correction (FTQC / QEC) syndrome sampling & AI neural decoders.

Backed by BURG Q's parallel Rust Pauli-frame engine (`sample_qec_syndromes`) supporting
**Rotated Surface Codes** (`d = 3, 5, 7, ...`) and **Bivariate Bicycle `qLDPC` Codes**
(`[[72, 12, 6]]`, `[[144, 12, 12]]`).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from burgq import _burgq_core


def sample_syndromes(
    code_kind: str = "rotated_surface",
    size_param: int = 3,
    *,
    rounds: int = 3,
    phys_error_rate: float = 0.01,
    shots: int = 4096,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample detector events `(shots, num_detectors)` and logical flips `(shots, num_logicals)` in Rust."""
    if int(shots) < 1:
        raise ValueError(f"shots must be >= 1, got {shots}")
    det_b, log_b, n_det, n_log = _burgq_core.py_sample_qec_syndromes(
        code_kind,
        int(size_param),
        int(rounds),
        float(phys_error_rate),
        int(shots),
        int(seed),
    )
    dets = np.frombuffer(det_b, dtype=np.uint8).reshape(int(shots), int(n_det)).copy()
    logs = np.frombuffer(log_b, dtype=np.uint8).reshape(int(shots), int(n_log)).copy()
    return dets, logs


class NeuralSyndromeDecoder(nn.Module):
    """Residual neural QEC decoder mapping syndrome detector bitstreams to logical-flip logits."""

    def __init__(self, num_detectors: int, num_logicals: int, hidden_dim: int = 128, num_blocks: int = 2) -> None:
        super().__init__()
        self.num_detectors = int(num_detectors)
        self.num_logicals = int(num_logicals)
        self.input_proj = nn.Sequential(
            nn.Linear(self.num_detectors, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.LayerNorm(hidden_dim),
                    nn.GELU(),
                    nn.Linear(hidden_dim, hidden_dim),
                )
                for _ in range(num_blocks)
            ]
        )
        self.head = nn.Linear(hidden_dim, self.num_logicals)

    def forward(self, detectors: torch.Tensor) -> torch.Tensor:
        h = self.input_proj(detectors.float())
        for blk in self.blocks:
            h = h + blk(h)
        return self.head(h)


def train_qec_decoder(
    code_kind: str = "rotated_surface",
    size_param: int = 3,
    *,
    rounds: int = 2,
    phys_error_rate: float = 0.015,
    train_shots: int = 8192,
    val_shots: int = 2048,
    epochs: int = 4,
    batch_size: int = 256,
    lr: float = 2e-3,
    hidden_dim: int = 128,
    device: str = "auto",
    seed: int = 42,
) -> dict[str, Any]:
    """Sample syndromes in Rust and train a `NeuralSyndromeDecoder` end-to-end."""
    from burgq.backends.torch_backend import resolve_torch_device

    if int(train_shots) < 1 or int(val_shots) < 1 or int(batch_size) < 1:
        raise ValueError("train_shots, val_shots, and batch_size must all be >= 1.")
    dev = resolve_torch_device(device)
    torch.manual_seed(seed)
    tr_d, tr_l = sample_syndromes(code_kind, size_param, rounds=rounds, phys_error_rate=phys_error_rate, shots=train_shots, seed=seed)
    va_d, va_l = sample_syndromes(code_kind, size_param, rounds=rounds, phys_error_rate=phys_error_rate, shots=val_shots, seed=seed + 10_000)

    decoder = NeuralSyndromeDecoder(tr_d.shape[1], tr_l.shape[1], hidden_dim=hidden_dim).to(dev)
    opt = torch.optim.AdamW(decoder.parameters(), lr=lr)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(tr_d).float(), torch.from_numpy(tr_l).float()),
        batch_size=batch_size,
        shuffle=True,
    )
    history = []
    for ep in range(1, epochs + 1):
        decoder.train()
        tot_loss = 0.0
        for bx, by in loader:
            bx, by = bx.to(dev), by.to(dev)
            opt.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(decoder(bx), by)
            loss.backward()
            opt.step()
            tot_loss += float(loss.item())
        history.append(tot_loss / max(1, len(loader)))

    decoder.eval()
    with torch.no_grad():
        logits = decoder(torch.from_numpy(va_d).float().to(dev))
        preds = (logits > 0.0).float().cpu().numpy()
        ler = float(np.mean(np.any(preds != va_l, axis=1)))
        raw_ler = float(np.mean(np.any(va_l != 0, axis=1)))
    return {
        "decoder": decoder,
        "loss_history": history,
        "val_logical_error_rate": ler,
        "uncorrected_logical_error_rate": raw_ler,
        "num_detectors": int(tr_d.shape[1]),
        "num_logicals": int(tr_l.shape[1]),
    }


__all__ = ["NeuralSyndromeDecoder", "sample_syndromes", "train_qec_decoder"]
