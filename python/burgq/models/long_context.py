"""Memory-bounded Long-Context Quantum Transformer with persistent recurrent & episodic memory."""

from __future__ import annotations

import dataclasses
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as torch_ckpt

from burgq.backends import QuantumBackend
from burgq.layers.attention import QuantumLinearAttention, QuantumMemoryCell
from burgq.layers.quantum import QuantumLayer
from burgq.memory.episodic import EpisodicContextStore
from burgq.models.baselines import TransformerEncoderBlock


@dataclasses.dataclass
class QuantumRecurrentCache:
    """Bounded O(1)-in-sequence-length recurrent state for streaming causal generation."""

    mem: torch.Tensor
    q_state: torch.Tensor
    conv_cache: torch.Tensor
    delta_state: torch.Tensor  # (B, D, D) Gated Delta-Rule associative matrix memory
    m_run: torch.Tensor | None = None
    d_run: torch.Tensor | None = None
    acc_run: torch.Tensor | None = None
    position: int = 0

    def detach(self) -> QuantumRecurrentCache:
        return QuantumRecurrentCache(
            mem=self.mem.detach(),
            q_state=self.q_state.detach(),
            conv_cache=self.conv_cache.detach(),
            delta_state=self.delta_state.detach(),
            m_run=self.m_run.detach() if self.m_run is not None else None,
            d_run=self.d_run.detach() if self.d_run is not None else None,
            acc_run=self.acc_run.detach() if self.acc_run is not None else None,
            position=self.position,
        )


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
        task: str = "classification",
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
        if task not in ("classification", "causal_lm"):
            raise ValueError(f"Unsupported task '{task}'. Expected: classification, causal_lm.")
        self.task = task
        self.vocab_size = vocab_size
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
        # Cross-channel GLU causal short-conv (binds adjacent tokens such as key-value pairs)
        self.short_conv = nn.Conv1d(d_model, d_model, kernel_size=4, groups=d_model)
        self.conv_glu = nn.Linear(d_model, d_model * 2)
        self.pos_proj = nn.Linear(d_model, d_model)

        # Gated Delta-Rule associative matrix memory (O(B * D * D) constant state for any T)
        self.delta_k = nn.Linear(d_model, d_model, bias=False)
        self.delta_v = nn.Linear(d_model, d_model, bias=False)
        self.delta_q = nn.Linear(d_model, d_model, bias=False)
        nn.init.normal_(self.delta_k.weight, mean=0.0, std=0.1)
        nn.init.normal_(self.delta_q.weight, mean=0.0, std=0.1)
        self.delta_write_gate = nn.Linear(d_model * 2, 1)
        with torch.no_grad():
            self.delta_write_gate.bias.fill_(-3.0)
        self.delta_decay_logit = nn.Parameter(torch.tensor(8.5, dtype=torch.float32))
        self.delta_norm = nn.LayerNorm(d_model)
        self.delta_head = nn.Linear(d_model, num_classes)
        self.lm_head: nn.Linear | None = (
            nn.Linear(d_model, int(vocab_size)) if (task == "causal_lm" and vocab_size is not None) else None
        )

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
        fuse_dim = d_model * 5 + (episodic_store.value_dim if episodic_store is not None else 0)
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

    def init_cache(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> QuantumRecurrentCache:
        return QuantumRecurrentCache(
            mem=self.init_mem.to(device=device, dtype=dtype).expand(batch_size, -1, -1).contiguous(),
            q_state=torch.zeros(batch_size, self.qubits, device=device, dtype=dtype),
            conv_cache=torch.zeros(batch_size, 3, self.d_model, device=device, dtype=dtype),
            delta_state=torch.zeros(batch_size, self.d_model, self.d_model, device=device, dtype=dtype),
            position=0,
        )

    def _update_delta_memory(
        self,
        delta_state: torch.Tensor,
        prev_tok: torch.Tensor,
        tok_in: torch.Tensor,
        *,
        return_reads: bool = False,
        use_chunkwise: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Exact Gated Delta-Rule associative binding update across a token chunk.

        When `use_chunkwise=True`, uses the exact WY block-matrix parallel representation
        solving `(I + strictly_lower(B K K^T))` in one batched triangular solve per chunk
        (`VG-13`: matches sequential recurrence identically while eliminating Python loops).
        """
        bsz, seg_len, _ = tok_in.shape
        shifted_prev = torch.cat([prev_tok.unsqueeze(1), tok_in[:, :-1, :]], dim=1)  # (B, w, D)
        k_seq = F.normalize(shifted_prev + self.delta_k(shifted_prev), dim=-1, eps=1e-6)  # (B, w, D)
        v_seq = self.delta_v(tok_in)  # (B, w, D)
        beta_seq = torch.sigmoid(self.delta_write_gate(torch.cat([shifted_prev, tok_in], dim=-1)))  # (B, w, 1)
        forget = torch.sigmoid(self.delta_decay_logit)
        q_seq = F.normalize(tok_in + self.delta_q(tok_in), dim=-1, eps=1e-6) if return_reads else None

        if use_chunkwise and seg_len > 1:
            # Exact WY representation for S_t = alpha * S_{t-1} + beta_t * (v_t - alpha * S_{t-1} k_t) k_t^T
            # Define cumulative decay weights: d_t = alpha^{t+1} (for initial state),
            # and strictly lower matrix G[t, j] = beta_t * alpha^{t - j} * (k_t . k_j) for j < t.
            idx = torch.arange(seg_len, device=tok_in.device, dtype=tok_in.dtype)
            diff = idx.unsqueeze(1) - idx.unsqueeze(0)  # (w, w)
            strictly_lower = diff > 0
            lower_eq = diff >= 0

            alpha_pow = torch.where(
                lower_eq,
                forget.pow(diff.clamp(min=0)),
                torch.zeros_like(diff),
            )  # (w, w), lower-triangular including diag
            strict_alpha = torch.where(
                strictly_lower,
                forget.pow(diff.clamp(min=0)),
                torch.zeros_like(diff),
            )  # (w, w), strictly lower

            # Base prediction from chunk-start state: (B, w, D)
            d_init = forget.pow(idx + 1.0).view(1, seg_len, 1)  # (1, w, 1)
            k_init = torch.bmm(k_seq, delta_state.transpose(1, 2))  # (B, w, D) = (S_0 k_t)^T
            rhs = beta_seq * (v_seq - d_init * k_init)  # (B, w, D)

            # Solve (I + M) U = rhs where M[t, j] = beta_t * alpha^{t-j} * (k_t . k_j) for j < t
            kk = torch.bmm(k_seq, k_seq.transpose(1, 2))  # (B, w, w)
            m_mat = beta_seq * strict_alpha.unsqueeze(0) * kk  # (B, w, w)
            eye = torch.eye(seg_len, device=tok_in.device, dtype=tok_in.dtype).unsqueeze(0)
            u_seq = torch.linalg.solve_triangular(eye + m_mat, rhs, upper=False, unitriangular=True)  # (B, w, D)

            # Chunk-end state: S_w = alpha^w * S_0 + sum_{j=0}^{w-1} alpha^{w-1-j} * u_j k_j^T
            tail_decay = forget.pow((seg_len - 1.0) - idx).view(1, seg_len, 1)  # (1, w, 1)
            s_new = forget.pow(float(seg_len)) * delta_state + torch.bmm(
                (u_seq * tail_decay).transpose(1, 2), k_seq
            )
            if return_reads and q_seq is not None:
                qk = torch.bmm(q_seq, k_seq.transpose(1, 2))  # (B, w, w)
                causal_w = alpha_pow.unsqueeze(0) * qk  # (B, w, w)
                reads_init = d_init * torch.bmm(q_seq, delta_state.transpose(1, 2))
                reads = reads_init + torch.bmm(causal_w, u_seq)
                return s_new, reads
            return s_new, None

        reads_list: list[torch.Tensor] | None = [] if return_reads else None
        s = delta_state
        for t in range(seg_len):
            kt = k_seq[:, t, :]  # (B, D)
            vt = v_seq[:, t, :]  # (B, D)
            bt = beta_seq[:, t, :]  # (B, 1)
            pred_v = torch.bmm(s, kt.unsqueeze(-1)).squeeze(-1)  # (B, D)
            err = vt - pred_v
            s = forget * s + torch.bmm((bt * err).unsqueeze(-1), kt.unsqueeze(1))
            if reads_list is not None and q_seq is not None:
                reads_list.append(torch.bmm(s, q_seq[:, t, :].unsqueeze(-1)).squeeze(-1))
        if reads_list is not None:
            return s, torch.stack(reads_list, dim=1)
        return s, None

    def forward_step(
        self,
        token_ids: torch.Tensor,
        cache: QuantumRecurrentCache | None = None,
    ) -> tuple[torch.Tensor, QuantumRecurrentCache]:
        """Streaming O(1)-memory step for causal generation / incremental ingestion."""
        if token_ids.ndim == 1:
            token_ids = token_ids.unsqueeze(1)
        bsz = token_ids.shape[0]
        raw_tok = self.embed_norm(self.token_embed(token_ids))
        if cache is None:
            cache = self.init_cache(bsz, raw_tok.device, raw_tok.dtype)
        prev_tok = cache.conv_cache[:, -1, :]
        padded = torch.cat([cache.conv_cache, raw_tok], dim=1)
        new_conv_cache = padded[:, -3:, :]
        conv_out = self.short_conv(padded.transpose(1, 2)).transpose(1, 2)
        g_u, g_v = self.conv_glu(conv_out).chunk(2, dim=-1)
        tok_seg = raw_tok + 0.5 * (g_u * torch.sigmoid(g_v))

        delta_state, delta_reads = self._update_delta_memory(
            cache.delta_state, prev_tok, raw_tok, return_reads=True
        )
        assert delta_reads is not None
        out_hidden = self.delta_norm(tok_seg + delta_reads)
        if self.lm_head is not None:
            logits = self.lm_head(out_hidden)
        else:
            logits = out_hidden
        new_cache = QuantumRecurrentCache(
            mem=cache.mem,
            q_state=cache.q_state,
            conv_cache=new_conv_cache,
            delta_state=delta_state,
            m_run=cache.m_run,
            d_run=cache.d_run,
            acc_run=cache.acc_run,
            position=cache.position + int(token_ids.shape[1]),
        )
        return logits, new_cache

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
        delta_state = torch.zeros(bsz, self.d_model, self.d_model, device=raw_tok.device, dtype=raw_tok.dtype)
        last_val = raw_tok[:, -1:, :]
        decay = torch.sigmoid(self.mem_decay_logit)  # ~0.95 at init

        m_run: torch.Tensor | None = None
        d_run: torch.Tensor | None = None
        acc_run: torch.Tensor | None = None
        lm_chunks: list[torch.Tensor] | None = [] if self.task == "causal_lm" else None

        for start in range(0, seq_len, self.window_size):
            tok_in = raw_tok[:, start : start + self.window_size, :]
            seg_len = tok_in.shape[1]
            prev_tok = conv_cache[:, -1, :]

            # O(1)-state streaming cross-channel GLU causal short-conv across segment boundaries
            padded = torch.cat([conv_cache, tok_in], dim=1)
            conv_cache = padded[:, -3:, :]
            conv_out = self.short_conv(padded.transpose(1, 2)).transpose(1, 2)
            g_u, g_v = self.conv_glu(conv_out).chunk(2, dim=-1)
            tok_seg = tok_in + 0.5 * (g_u * torch.sigmoid(g_v))

            # Update Gated Delta-Rule associative matrix memory (binds key_{t-1} -> val_t)
            delta_state, delta_reads = self._update_delta_memory(
                delta_state, prev_tok, tok_in, return_reads=(self.task == "causal_lm")
            )
            if lm_chunks is not None and delta_reads is not None:
                h_lm = self.delta_norm(tok_seg + delta_reads)
                lm_chunks.append(self.lm_head(h_lm) if self.lm_head is not None else h_lm)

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

        if lm_chunks is not None:
            return torch.cat(lm_chunks, dim=1)

        if acc_run is None or d_run is None:
            stream_ctx = self.mem_read_norm(last_val[:, -1, :])
        else:
            stream_heads = acc_run / d_run.clamp(min=1e-6).unsqueeze(-1)
            stream_ctx = self.mem_read_norm(self.stream_proj(stream_heads.reshape(bsz, -1)))

        if self.q_mem_cell is not None:
            q_state = self.q_mem_cell(stream_ctx, q_state)

        # Query Gated Delta-Rule associative matrix memory with final query token
        q_last = F.normalize(raw_tok[:, -1, :] + self.delta_q(raw_tok[:, -1, :]), dim=-1, eps=1e-6)
        delta_ctx = self.delta_norm(torch.bmm(delta_state, q_last.unsqueeze(-1)).squeeze(-1))

        mem_pooled = self.mem_read_norm(mem).mean(dim=1)
        last_tok = self.mem_read_norm(last_val[:, -1, :])
        q_feat = self.q_to_mem(q_state)
        parts = [mem_pooled, stream_ctx, delta_ctx, last_tok, q_feat]

        if self.episodic_store is not None:
            retrieved, _ = self.episodic_store.retrieve(mem_pooled, top_k=4)
            parts.append(retrieved)
            if write_episodic:
                self.episodic_store.write(mem_pooled, last_tok, importance=1.0)

        fused = torch.cat(parts, dim=-1)
        return self.delta_head(delta_ctx) + self.head_skip(fused) + self.head(fused)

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
