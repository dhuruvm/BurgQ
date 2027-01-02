"""Experimental Quantum Transformer components aligned with Section 7 of the specification."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from burgq.backends import QuantumBackend
from burgq.layers.quantum import QuantumLayer


class QuantumFeatureTransform(nn.Module):
    """Placement 1: Gated residual quantum feature transformation on token embeddings."""

    def __init__(
        self,
        d_model: int,
        qubits: int = 4,
        n_layers: int = 1,
        circuit: str = "variational",
        backend: str | QuantumBackend = "rust_simulator",
        gradient: str = "auto",
        shots: int | None = None,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.down = nn.Linear(d_model, qubits)
        self.quantum = QuantumLayer(
            qubits=qubits,
            circuit=circuit,
            n_layers=n_layers,
            backend=backend,
            gradient=gradient,
            shots=shots,
            in_features=qubits,
            auto_project_inputs=False,
            seed=seed,
        )
        self.up = nn.Linear(self.quantum.out_features, d_model)
        self.gate = nn.Parameter(torch.tensor(0.25, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        angles = torch.tanh(self.down(h)) * math.pi
        q_out = self.quantum(angles)
        return x + self.gate * self.up(q_out)


class QuantumFeatureMixer(nn.Module):
    """Placement 2: Quantum feature-mixing block replacing a Transformer FFN sublayer."""

    def __init__(
        self,
        d_model: int,
        qubits: int = 4,
        n_layers: int = 1,
        circuit: str = "data_reuploading",
        dropout: float = 0.1,
        backend: str | QuantumBackend = "rust_simulator",
        gradient: str = "auto",
        shots: int | None = None,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.down = nn.Linear(d_model, qubits)
        self.quantum = QuantumLayer(
            qubits=qubits,
            circuit=circuit,
            n_layers=n_layers,
            backend=backend,
            gradient=gradient,
            shots=shots,
            in_features=qubits,
            auto_project_inputs=False,
            seed=seed,
        )
        self.up = nn.Linear(self.quantum.out_features, d_model)
        self.drop = nn.Dropout(dropout)
        self.gate = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        angles = torch.tanh(self.down(h)) * math.pi
        q_out = self.quantum(angles)
        return x + self.drop(self.gate * self.up(q_out))


class QuantumMultiHeadAttention(nn.Module):
    """Placement 3: Experimental multi-head attention with quantum Q/K feature maps."""

    def __init__(
        self,
        d_model: int,
        n_heads: int = 2,
        qubits: int = 4,
        n_layers: int = 1,
        dropout: float = 0.1,
        backend: str | QuantumBackend = "rust_simulator",
        gradient: str = "auto",
        shots: int | None = None,
        seed: int = 42,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.qubits = qubits

        self.q_proj = nn.Linear(d_model, n_heads * qubits)
        self.k_proj = nn.Linear(d_model, n_heads * qubits)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

        self.q_quantum = QuantumLayer(
            qubits=qubits,
            circuit="quantum_attention",
            n_layers=n_layers,
            backend=backend,
            gradient=gradient,
            shots=shots,
            in_features=qubits,
            auto_project_inputs=False,
            seed=seed,
        )
        self.k_quantum = QuantumLayer(
            qubits=qubits,
            circuit="quantum_attention",
            n_layers=n_layers,
            backend=backend,
            gradient=gradient,
            shots=shots,
            in_features=qubits,
            auto_project_inputs=False,
            seed=seed + 101,
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        q_raw = torch.tanh(self.q_proj(x).view(bsz, seq_len, self.n_heads, self.qubits)) * math.pi
        k_raw = torch.tanh(self.k_proj(x).view(bsz, seq_len, self.n_heads, self.qubits)) * math.pi

        q_feat = self.q_quantum(q_raw).permute(0, 2, 1, 3)  # (B, H, T, Q)
        k_feat = self.k_quantum(k_raw).permute(0, 2, 1, 3)  # (B, H, T, Q)
        v = self.v_proj(x).view(bsz, seq_len, self.n_heads, self.d_head).permute(0, 2, 1, 3)

        scores = torch.matmul(q_feat, k_feat.transpose(-2, -1)) / math.sqrt(self.qubits)
        if attn_mask is not None:
            scores = scores.masked_fill(attn_mask == 0, float("-inf"))
            all_masked = (attn_mask == 0).all(dim=-1, keepdim=True)
            scores = scores.masked_fill(all_masked, 0.0)
            weights = F.softmax(scores, dim=-1).masked_fill(all_masked, 0.0)
        else:
            weights = F.softmax(scores, dim=-1)
        weights = self.drop(weights)
        ctx = torch.matmul(weights, v).permute(0, 2, 1, 3).contiguous().view(bsz, seq_len, self.d_model)
        return self.out_proj(ctx)


class QuantumClassificationHead(nn.Module):
    """Placement 4: Quantum-assisted classification head over pooled sequence representations."""

    def __init__(
        self,
        d_model: int,
        num_classes: int,
        qubits: int = 4,
        n_layers: int = 2,
        circuit: str = "strongly_entangling",
        backend: str | QuantumBackend = "rust_simulator",
        gradient: str = "auto",
        shots: int | None = None,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.down = nn.Linear(d_model, qubits)
        self.quantum = QuantumLayer(
            qubits=qubits,
            circuit=circuit,
            n_layers=n_layers,
            backend=backend,
            gradient=gradient,
            shots=shots,
            in_features=qubits,
            auto_project_inputs=False,
            seed=seed,
        )
        self.classifier = nn.Linear(self.quantum.out_features, num_classes)

    def forward(self, pooled: torch.Tensor) -> torch.Tensor:
        angles = torch.tanh(self.down(self.norm(pooled))) * math.pi
        q_out = self.quantum(angles)
        return self.classifier(q_out)


class QuantumLinearAttention(nn.Module):
    """O(T * d) associative positive-kernel attention with quantum context modulation.

    Avoids materializing O(T^2) attention matrices so long sequences execute cleanly on CPU
    or constrained GPUs. By default (`segment_quantum=True`), one quantum circuit runs per
    pooled sequence summary instead of per token, keeping circuit count O(1) per segment.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int = 2,
        qubits: int = 4,
        n_layers: int = 1,
        *,
        causal: bool = False,
        segment_quantum: bool = True,
        dropout: float = 0.1,
        backend: str | QuantumBackend = "rust_simulator",
        gradient: str = "auto",
        shots: int | None = None,
        seed: int = 42,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.causal = causal
        self.segment_quantum = segment_quantum
        self.qubits = qubits

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.ctx_down = nn.Linear(d_model, qubits)
        self.quantum = QuantumLayer(
            qubits=qubits,
            circuit="variational",
            n_layers=n_layers,
            backend=backend,
            gradient=gradient,
            shots=shots,
            in_features=qubits,
            auto_project_inputs=False,
            init_strategy="identity_block",
            trainable_scaling=True,
            seed=seed,
        )
        self.ctx_gate = nn.Linear(self.quantum.out_features, n_heads * self.d_head)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        del attn_mask  # associative linear kernel uses causal/global summation directly
        bsz, seq_len, _ = x.shape
        q = F.elu(self.q_proj(x)) + 1.0 + 1e-4
        k = F.elu(self.k_proj(x)) + 1.0 + 1e-4
        v = self.v_proj(x)

        if self.segment_quantum:
            if self.causal:
                # Strictly causal prefix mean avoids future-token leakage in causal mode!
                counts = torch.arange(1, seq_len + 1, device=x.device, dtype=x.dtype).view(1, seq_len, 1)
                prefix_mean = torch.cumsum(x, dim=1) / counts
                q_in = torch.tanh(self.ctx_down(prefix_mean)) * math.pi
                q_ctx = self.quantum(q_in)  # (B, T, M)
                mod = 1.0 + 0.5 * torch.tanh(self.ctx_gate(q_ctx))
                q = q * mod
            else:
                summary = x.mean(dim=1)  # (B, D)
                q_in = torch.tanh(self.ctx_down(summary)) * math.pi
                q_ctx = self.quantum(q_in)  # (B, M)
                mod = (1.0 + 0.5 * torch.tanh(self.ctx_gate(q_ctx))).unsqueeze(1)  # (B, 1, D)
                q = q * mod
        else:
            q_in = torch.tanh(self.ctx_down(x)) * math.pi
            q_ctx = self.quantum(q_in)  # (B, T, M)
            mod = 1.0 + 0.5 * torch.tanh(self.ctx_gate(q_ctx))
            q = q * mod

        q = q.view(bsz, seq_len, self.n_heads, self.d_head).permute(0, 2, 1, 3)  # (B, H, T, dh)
        k = k.view(bsz, seq_len, self.n_heads, self.d_head).permute(0, 2, 1, 3)
        v = v.view(bsz, seq_len, self.n_heads, self.d_head).permute(0, 2, 1, 3)

        if self.causal:
            kv = torch.cumsum(torch.einsum("bhtd,bhte->bhtde", k, v), dim=2)
            k_sum = torch.cumsum(k, dim=2)
            num = torch.einsum("bhtd,bhtde->bhte", q, kv)
            den = torch.sum(q * k_sum, dim=-1, keepdim=True).clamp(min=1e-6)
            out = num / den
        else:
            kv = torch.einsum("bhtd,bhte->bhde", k, v)  # O(T * d^2) — no T x T matrix!
            k_sum = k.sum(dim=2, keepdim=True)  # (B, H, 1, dh)
            num = torch.einsum("bhtd,bhde->bhte", q, kv)
            den = (q * k_sum).sum(dim=-1, keepdim=True).clamp(min=1e-6)
            out = num / den

        out = self.drop(out).permute(0, 2, 1, 3).contiguous().view(bsz, seq_len, self.d_model)
        return self.out_proj(out)


class QuantumMemoryCell(nn.Module):
    """Recurrent dual-input quantum memory compressor for cross-segment long-term context."""

    def __init__(
        self,
        d_model: int,
        qubits: int = 4,
        n_layers: int = 1,
        *,
        backend: str | QuantumBackend = "rust_simulator",
        gradient: str = "auto",
        shots: int | None = None,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.qubits = int(qubits)
        self.in_down = nn.Linear(d_model, self.qubits)
        self.quantum = QuantumLayer(
            qubits=self.qubits,
            circuit="quantum_memory_cell",
            n_layers=n_layers,
            backend=backend,
            gradient=gradient,
            shots=shots,
            in_features=self.qubits * 2,
            auto_project_inputs=False,
            init_strategy="identity_block",
            trainable_scaling=True,
            seed=seed,
        )
        self.state_proj = nn.Linear(self.quantum.out_features, self.qubits)
        self.decay_logit = nn.Parameter(torch.full((self.qubits,), 2.0))

    def forward(self, seg_summary: torch.Tensor, prev_q_state: torch.Tensor) -> torch.Tensor:
        cur_angles = torch.tanh(self.in_down(seg_summary)) * math.pi
        prev_angles = torch.tanh(prev_q_state) * math.pi
        q_in = torch.cat([cur_angles, prev_angles], dim=-1)
        q_out = self.quantum(q_in)
        d = torch.sigmoid(self.decay_logit)
        return d * prev_q_state + (1.0 - d) * torch.tanh(self.state_proj(q_out)) + 0.25 * torch.tanh(self.state_proj(q_out))
