"""Memory-bounded Long-Context Quantum Transformer with persistent recurrent & episodic memory."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.utils.checkpoint as torch_ckpt

from burgq.backends import QuantumBackend
from burgq.layers.attention import QuantumLinearAttention, QuantumMemoryCell
from burgq.layers.quantum import QuantumLayer
from burgq.memory.episodic import EpisodicContextStore
from burgq.models.baselines import TransformerEncoderBlock


def _multiscale_pos_features(
    start: int,
    seg_len: int,
    d_pos: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Streaming multiscale horizon + sinusoidal position features with no `seq_len` bound."""
    t = torch.arange(start, start + seg_len, device=device, dtype=dtype).unsqueeze(1)
    feats: list[torch.Tensor] = [1.0 / (1.0 + t / tau) for tau in (4.0, 16.0, 64.0, 256.0)]
    feats.append(torch.log1p(t) * 0.2)
    n_rem = max(2, d_pos - len(feats))
    n_pairs = (n_rem + 1) // 2
    freqs = torch.exp(
        torch.arange(n_pairs, device=device, dtype=dtype) * (-math.log(512.0) / max(1, n_pairs))
    )
    angles = t * freqs.unsqueeze(0)
    feats.extend([torch.sin(angles), torch.cos(angles)])
    return torch.cat(feats, dim=-1)[:, :d_pos].unsqueeze(0)


class LongContextQuantumTransformer(nn.Module):
    """Processes arbitrarily long sequences in bounded windows without O(T^2) GPU memory burn.

    Combines:
    - Streaming multiscale horizon + sinusoidal positional features (unbounded length T).
    - O(1)-state cross-window causal depthwise short convolution.
    - O(W * d) `QuantumLinearAttention` inside each segment.
    - Value-decoupled multi-head online log-sum-exp streaming salience accumulator with
      learnable multi-timescale horizon slopes (O(B * K * D) memory, -inf-free).
    - Dual-input `QuantumMemoryCell` compressing segment summaries into a recurrent qubit state.
    - High-retention gated persistent memory highway + optional CPU `EpisodicContextStore`.
    - Optional activation checkpointing (`torch.utils.checkpoint`) during training.
    """

    def __init__(
        self,
        *,
        vocab_size: int | None = 16,
        input_dim: int | None = None,
        d_model: int = 24,
        n_heads: int = 2,
        n_layers: int = 1,
        d_ff: int = 48,
        window_size: int = 32,
        num_memory_tokens: int = 4,
        num_classes: int = 2,
        qubits: int = 4,
        q_layers: int = 1,
        dropout: float = 0.05,
        activation_checkpointing: bool = True,
        use_quantum_memory: bool = True,
        episodic_store: EpisodicContextStore | None = None,
        backend: str | QuantumBackend = "rust_simulator",
        gradient: str = "auto",
        shots: int | None = None,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.window_size = int(window_size)
        self.num_memory_tokens = int(num_memory_tokens)
        self.qubits = int(qubits)
        self.activation_checkpointing = bool(activation_checkpointing)
        self.use_quantum_memory = bool(use_quantum_memory)
        self.episodic_store = episodic_store

        if input_dim is not None:
            self.token_embed: nn.Module = nn.Linear(input_dim, d_model)
        else:
            assert vocab_size is not None
            self.token_embed = nn.Embedding(vocab_size, d_model)

        self.embed_norm = nn.LayerNorm(d_model)
        self.short_conv = nn.Conv1d(d_model, d_model, kernel_size=4, groups=d_model)
        self.pos_proj = nn.Linear(d_model, d_model)

        # Segment-relative positional embeddings -> works for ANY sequence length T!
        self.pos_embed = nn.Parameter(
            torch.randn(1, self.num_memory_tokens + self.window_size, d_model) * 0.02
        )
        self.init_mem = nn.Parameter(torch.randn(1, self.num_memory_tokens, d_model) * 0.05)

        self.blocks = nn.ModuleList(
            [
                TransformerEncoderBlock(
                    d_model=d_model,
                    n_heads=n_heads,
                    d_ff=d_ff,
                    dropout=dropout,
                    attn_module=QuantumLinearAttention(
                        d_model=d_model,
                        n_heads=n_heads,
                        qubits=qubits,
                        n_layers=q_layers,
                        segment_quantum=True,
                        dropout=dropout,
                        backend=backend,
                        gradient=gradient,
                        shots=shots,
                        seed=seed + i * 71,
                    ),
                )
                for i in range(n_layers)
            ]
        )

        # Multi-head streaming salience scorer with learnable multi-timescale horizon slopes
        self.n_stream_heads = max(4, self.num_memory_tokens)
        self.salience_score = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Linear(d_model, self.n_stream_heads),
        )
        init_slopes = torch.zeros(self.n_stream_heads, dtype=torch.float32)
        for i, s in enumerate((0.25, 0.06, 0.015, 0.0)):
            if i < self.n_stream_heads:
                init_slopes[i] = s
        self.horizon_slopes = nn.Parameter(init_slopes)
        self.stream_proj = nn.Linear(self.n_stream_heads * d_model, d_model)

        self.q_mem_cell: QuantumMemoryCell | None = None
        if self.use_quantum_memory:
            self.q_mem_cell = QuantumMemoryCell(
                d_model=d_model,
                qubits=qubits,
                n_layers=q_layers,
                backend=backend,
                gradient=gradient,
                shots=shots,
                seed=seed + 503,
            )
        self.q_to_mem = nn.Linear(qubits, d_model)

        # Additive high-retention recurrent highway (decay initialized near 0.95)
        self.mem_write_gate = nn.Linear(d_model * 2, d_model)
        with torch.no_grad():
            self.mem_write_gate.bias.fill_(-0.5)
        self.mem_decay_logit = nn.Parameter(torch.full((d_model,), 3.0))
        self.q_write_scale = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))

        self.mem_read_norm = nn.LayerNorm(d_model)
        fuse_dim = d_model * 4 + (episodic_store.value_dim if episodic_store is not None else 0)
        self.head = nn.Sequential(
            nn.Linear(fuse_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, num_classes),
        )
        self.head_skip = nn.Linear(fuse_dim, num_classes)

    def _run_block(self, block: nn.Module, x: torch.Tensor) -> torch.Tensor:
        if self.training and self.activation_checkpointing:
            return torch_ckpt.checkpoint(block, x, use_reentrant=False)
        return block(x)

    def forward(
        self,
        x: torch.Tensor,
        *,
        write_episodic: bool = False,
    ) -> torch.Tensor:
        bsz, seq_len = x.shape[0], x.shape[1]
        raw_tok = self.embed_norm(self.token_embed(x))  # (B, T, D)
        mem = self.init_mem.expand(bsz, -1, -1).contiguous()
        q_state = torch.zeros(bsz, self.qubits, device=raw_tok.device, dtype=raw_tok.dtype)
        conv_cache = torch.zeros(bsz, 3, self.d_model, device=raw_tok.device, dtype=raw_tok.dtype)
        last_val = raw_tok[:, -1:, :]
        decay = torch.sigmoid(self.mem_decay_logit)  # ~0.95 at init

        m_run: torch.Tensor | None = None
        d_run: torch.Tensor | None = None
        acc_run: torch.Tensor | None = None

        for start in range(0, seq_len, self.window_size):
            tok_in = raw_tok[:, start : start + self.window_size, :]
            seg_len = tok_in.shape[1]

            # O(1)-state streaming causal depthwise short-conv across segment boundaries
            padded = torch.cat([conv_cache, tok_in], dim=1)
            conv_cache = padded[:, -3:, :]
            tok_seg = tok_in + 0.5 * torch.tanh(self.short_conv(padded.transpose(1, 2)).transpose(1, 2))

            p_raw = _multiscale_pos_features(start, seg_len, self.d_model, tok_seg.device, tok_seg.dtype)
            p_emb = self.pos_proj(p_raw).expand(bsz, -1, -1)
            seg = tok_seg + p_emb

            combined = torch.cat([mem, seg], dim=1)  # (B, M + w, D)
            combined = combined + self.pos_embed[:, : self.num_memory_tokens + seg_len, :]

            for blk in self.blocks:
                combined = self._run_block(blk, combined)

            cand_mem = combined[:, : self.num_memory_tokens, :]
            out_seg = combined[:, self.num_memory_tokens :, :]
            # Decouple additive position bias from streamed content values
            val_seg = tok_seg + (out_seg - seg)
            last_val = val_seg

            t_idx = torch.arange(start, start + seg_len, device=tok_seg.device, dtype=tok_seg.dtype).view(
                1, seg_len, 1
            )
            horizon_bias = -t_idx * torch.relu(self.horizon_slopes).view(1, 1, self.n_stream_heads)

            sal_logits = self.salience_score(torch.cat([val_seg, p_emb], dim=-1)) + horizon_bias
            sal_w = torch.softmax(sal_logits, dim=1)  # (B, w, K)
            seg_summary = torch.einsum("bwk,bwd->bkd", sal_w, val_seg).mean(dim=1)  # (B, D)

            # Exact -inf-free multi-head online log-sum-exp update (O(B * K * D) memory)
            seg_max = sal_logits.max(dim=1).values  # (B, K)
            if m_run is None or d_run is None or acc_run is None:
                m_run = seg_max
                exp_s = torch.exp(sal_logits - m_run.unsqueeze(1))
                d_run = exp_s.sum(dim=1)
                acc_run = torch.einsum("bwk,bwd->bkd", exp_s, val_seg)
            else:
                m_new = torch.maximum(m_run, seg_max)
                alpha = torch.exp(m_run - m_new)
                exp_s = torch.exp(sal_logits - m_new.unsqueeze(1))
                d_run = alpha * d_run + exp_s.sum(dim=1)
                acc_run = alpha.unsqueeze(-1) * acc_run + torch.einsum("bwk,bwd->bkd", exp_s, val_seg)
                m_run = m_new

            if self.q_mem_cell is not None:
                q_state = self.q_mem_cell(seg_summary, q_state)
            q_mem = self.q_to_mem(q_state).unsqueeze(1)

            cand_enriched = cand_mem + self.q_write_scale * q_mem
            write_g = torch.sigmoid(self.mem_write_gate(torch.cat([mem, cand_enriched], dim=-1)))
            mem = decay * mem + write_g * cand_enriched

        if acc_run is None or d_run is None:
            stream_ctx = self.mem_read_norm(last_val[:, -1, :])
        else:
            stream_heads = acc_run / d_run.clamp(min=1e-6).unsqueeze(-1)
            stream_ctx = self.mem_read_norm(self.stream_proj(stream_heads.reshape(bsz, -1)))

        if self.q_mem_cell is not None:
            q_state = self.q_mem_cell(stream_ctx, q_state)

        mem_pooled = self.mem_read_norm(mem).mean(dim=1)
        last_tok = self.mem_read_norm(last_val[:, -1, :])
        q_feat = self.q_to_mem(q_state)
        parts = [mem_pooled, stream_ctx, last_tok, q_feat]

        if self.episodic_store is not None:
            retrieved, _ = self.episodic_store.retrieve(mem_pooled, top_k=4)
            parts.append(retrieved)
            if write_episodic:
                self.episodic_store.write(mem_pooled, last_tok, importance=1.0)

        fused = torch.cat(parts, dim=-1)
        return self.head_skip(fused) + self.head(fused)

    def quantum_layers(self) -> list[QuantumLayer]:
        return [m for m in self.modules() if isinstance(m, QuantumLayer)]

    def parameter_summary(self) -> dict[str, int]:
        q_ids = {id(ql.weights) for ql in self.quantum_layers()}
        classical_p = 0
        quantum_p = 0
        for p in self.parameters():
            if not p.requires_grad:
                continue
            if id(p) in q_ids:
                quantum_p += int(p.numel())
            else:
                classical_p += int(p.numel())
        return {
            "classical_params": classical_p,
            "quantum_params": quantum_p,
            "total_params": classical_p + quantum_p,
            "quantum_layers": len(q_ids),
        }
