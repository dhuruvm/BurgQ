"""Bounded CPU-resident episodic memory store for long-term context without GPU burn."""

from __future__ import annotations

import math
from typing import Any

import torch


class EpisodicContextStore:
    """Fixed-capacity key-value memory bank with importance-weighted decay eviction.

    Stores normalized summary keys and values in contiguous float32 CPU buffers so
    models can retrieve historical context far beyond any transformer window without
    growing O(T^2) attention matrices or occupying GPU VRAM.
    """

    def __init__(
        self,
        key_dim: int,
        value_dim: int,
        *,
        capacity: int = 2048,
        decay: float = 0.995,
    ) -> None:
        if capacity <= 0:
            raise ValueError(f"capacity must be >= 1, got {capacity}")
        self.key_dim = int(key_dim)
        self.value_dim = int(value_dim)
        self.capacity = int(capacity)
        self.decay = float(decay)

        self.keys = torch.zeros(self.capacity, self.key_dim, dtype=torch.float32)
        self.values = torch.zeros(self.capacity, self.value_dim, dtype=torch.float32)
        self.importance = torch.zeros(self.capacity, dtype=torch.float32)
        self.timestamps = torch.zeros(self.capacity, dtype=torch.float32)
        self.count = 0
        self.step = 0
        self._hnsw: Any | None = None
        self._hnsw_dirty = True

    def clear(self) -> None:
        self.keys.zero_()
        self.values.zero_()
        self.importance.zero_()
        self.timestamps.zero_()
        self.count = 0
        self.step = 0
        self._hnsw = None
        self._hnsw_dirty = True

    def _effective_scores(self) -> torch.Tensor:
        age = (float(self.step) - self.timestamps[: self.count]).clamp(min=0.0)
        return self.importance[: self.count] * (self.decay**age)

    @torch.no_grad()
    def write(
        self,
        keys: torch.Tensor,
        values: torch.Tensor,
        importance: float | torch.Tensor = 1.0,
    ) -> int:
        """Write a batch of `(key, value)` pairs, evicting lowest decayed-importance entries."""
        k_cpu = keys.detach().to(device="cpu", dtype=torch.float32).reshape(-1, self.key_dim)
        v_cpu = values.detach().to(device="cpu", dtype=torch.float32).reshape(-1, self.value_dim)
        if k_cpu.shape[0] != v_cpu.shape[0]:
            raise ValueError(f"key batch ({k_cpu.shape[0]}) != value batch ({v_cpu.shape[0]})")
        n = k_cpu.shape[0]
        if n == 0:
            return 0

        k_norm = torch.nn.functional.normalize(k_cpu, dim=-1, eps=1e-8)
        if isinstance(importance, torch.Tensor):
            imp = importance.detach().to(device="cpu", dtype=torch.float32).reshape(-1)
            if imp.numel() == 1:
                imp = imp.expand(n)
        else:
            imp = torch.full((n,), float(importance), dtype=torch.float32)

        self.step += 1
        ts = float(self.step)
        written = 0
        free = self.capacity - self.count
        if free > 0:
            take = min(free, n)
            end = self.count + take
            self.keys[self.count : end] = k_norm[:take]
            self.values[self.count : end] = v_cpu[:take]
            self.importance[self.count : end] = imp[:take]
            self.timestamps[self.count : end] = ts
            self.count = end
            written += take
        rem = n - written
        if rem > 0:
            # Vectorized O(capacity) eviction selecting the `rem` lowest decayed-importance slots
            k_rem = k_norm[written:]
            v_rem = v_cpu[written:]
            i_rem = imp[written:]
            if rem >= self.capacity:
                k_rem = k_rem[-self.capacity :]
                v_rem = v_rem[-self.capacity :]
                i_rem = i_rem[-self.capacity :]
                rem = self.capacity
            scores = self._effective_scores()
            _, evict_idx = torch.topk(scores, k=rem, largest=False)
            self.keys[evict_idx] = k_rem
            self.values[evict_idx] = v_rem
            self.importance[evict_idx] = i_rem
            self.timestamps[evict_idx] = ts
            written += rem
        self._hnsw_dirty = True
        return written

    def retrieve(
        self,
        queries: torch.Tensor,
        *,
        top_k: int = 4,
        temperature: float = 0.25,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Retrieve top-k context values differentiably while keeping the full bank on CPU.

        Performs similarity scoring and `topk` index selection on CPU so only the selected
        `(B, top_k, value_dim)` slices ever cross PCIe to the GPU (resolving F-15).
        """
        if int(top_k) < 1:
            raise ValueError(f"top_k must be >= 1, got {top_k}")
        if not math.isfinite(temperature) or float(temperature) <= 0.0:
            raise ValueError(f"temperature must be finite and > 0.0, got {temperature}")
        orig_device = queries.device
        orig_dtype = queries.dtype
        q_2d = queries.reshape(-1, self.key_dim)
        bsz = q_2d.shape[0]
        if self.count == 0:
            empty_v = torch.zeros(bsz, self.value_dim, device=orig_device, dtype=orig_dtype)
            empty_w = torch.zeros(bsz, 0, device=orig_device, dtype=orig_dtype)
            return empty_v, empty_w

        q_norm = torch.nn.functional.normalize(q_2d.float(), dim=-1, eps=1e-8)
        with torch.no_grad():
            q_cpu = q_norm.detach().cpu().contiguous()
            mem_k_cpu = self.keys[: self.count].contiguous()
            k = min(int(top_k), self.count)
            # Use O(log N) Rust HNSW for large episodic banks (>= 2048), or exact parallel Rust top-k (>= 256)
            if self.count >= 2048:
                try:
                    from burgq import _burgq_core

                    if hasattr(_burgq_core, "RustHnswIndex"):
                        if self._hnsw is None or self._hnsw_dirty:
                            hidx = _burgq_core.RustHnswIndex(int(self.key_dim), 16, 128, 42)
                            hidx.insert_batch_bytes(mem_k_cpu.numpy().tobytes(), int(self.count))
                            self._hnsw = hidx
                            self._hnsw_dirty = False
                        idx_flat, _ = self._hnsw.search_batch_bytes(
                            q_cpu.numpy().tobytes(), int(bsz), int(k), max(64, int(k) * 4)
                        )
                        top_idx_cpu = torch.tensor(idx_flat, dtype=torch.long).reshape(bsz, k)
                    else:
                        idx_flat, _ = _burgq_core.topk_cosine_bytes(
                            q_cpu.numpy().tobytes(), mem_k_cpu.numpy().tobytes(),
                            int(bsz), int(self.count), int(self.key_dim), int(k),
                        )
                        top_idx_cpu = torch.tensor(idx_flat, dtype=torch.long).reshape(bsz, k)
                except Exception:
                    sims_cpu = torch.matmul(q_cpu, mem_k_cpu.t())
                    _, top_idx_cpu = torch.topk(sims_cpu, k=k, dim=-1)
            elif self.count >= 256:
                try:
                    from burgq import _burgq_core

                    if hasattr(_burgq_core, "topk_cosine_bytes"):
                        idx_flat, _ = _burgq_core.topk_cosine_bytes(
                            q_cpu.numpy().tobytes(),
                            mem_k_cpu.numpy().tobytes(),
                            int(bsz),
                            int(self.count),
                            int(self.key_dim),
                            int(k),
                        )
                        top_idx_cpu = torch.tensor(idx_flat, dtype=torch.long).reshape(bsz, k)
                    else:
                        sims_cpu = torch.matmul(q_cpu, mem_k_cpu.t())
                        _, top_idx_cpu = torch.topk(sims_cpu, k=k, dim=-1)
                except Exception:
                    sims_cpu = torch.matmul(q_cpu, mem_k_cpu.t())
                    _, top_idx_cpu = torch.topk(sims_cpu, k=k, dim=-1)
            else:
                sims_cpu = torch.matmul(q_cpu, mem_k_cpu.t())  # (B, count) on CPU
                _, top_idx_cpu = torch.topk(sims_cpu, k=k, dim=-1)
            gathered_k_cpu = mem_k_cpu[top_idx_cpu]  # (B, k, key_dim)
            gathered_v_cpu = self.values[: self.count][top_idx_cpu]  # (B, k, value_dim)

        # Transfer ONLY the top-k slices to GPU for differentiable query weighting
        gathered_k = gathered_k_cpu.to(device=orig_device, dtype=torch.float32)
        gathered_v = gathered_v_cpu.to(device=orig_device, dtype=torch.float32)
        top_vals = torch.einsum("bd,bkd->bk", q_norm, gathered_k)
        weights = torch.softmax(top_vals / max(temperature, 1e-4), dim=-1)
        retrieved = torch.sum(weights.unsqueeze(-1) * gathered_v, dim=1)
        return retrieved.to(dtype=orig_dtype), weights.to(dtype=orig_dtype)

    def stats(self) -> dict[str, Any]:
        return {
            "count": self.count,
            "capacity": self.capacity,
            "step": self.step,
            "key_dim": self.key_dim,
            "value_dim": self.value_dim,
            "memory_bytes": int((self.keys.numel() + self.values.numel() + self.importance.numel() + self.timestamps.numel()) * 4),
        }

    def state_dict(self) -> dict[str, Any]:
        return {
            "key_dim": self.key_dim,
            "value_dim": self.value_dim,
            "capacity": self.capacity,
            "decay": self.decay,
            "count": self.count,
            "step": self.step,
            "keys": self.keys.clone(),
            "values": self.values.clone(),
            "importance": self.importance.clone(),
            "timestamps": self.timestamps.clone(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.key_dim = int(state["key_dim"])
        self.value_dim = int(state["value_dim"])
        self.capacity = int(state["capacity"])
        self.decay = float(state["decay"])
        self.count = int(state["count"])
        self.step = int(state["step"])
        self.keys = state["keys"].detach().to(device="cpu", dtype=torch.float32).clone()
        self.values = state["values"].detach().to(device="cpu", dtype=torch.float32).clone()
        self.importance = state["importance"].detach().to(device="cpu", dtype=torch.float32).clone()
        self.timestamps = state["timestamps"].detach().to(device="cpu", dtype=torch.float32).clone()
        self._hnsw = None
        self._hnsw_dirty = True
