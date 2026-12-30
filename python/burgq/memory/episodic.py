"""Bounded CPU-resident episodic memory store for long-term context without GPU burn."""

from __future__ import annotations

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

    def clear(self) -> None:
        self.keys.zero_()
        self.values.zero_()
        self.importance.zero_()
        self.timestamps.zero_()
        self.count = 0
        self.step = 0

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
        for i in range(n):
            if self.count < self.capacity:
                slot = self.count
                self.count += 1
            else:
                scores = self._effective_scores()
                slot = int(torch.argmin(scores).item())
            self.keys[slot] = k_norm[i]
            self.values[slot] = v_cpu[i]
            self.importance[slot] = imp[i]
            self.timestamps[slot] = ts
            written += 1
        return written

    def retrieve(
        self,
        queries: torch.Tensor,
        *,
        top_k: int = 4,
        temperature: float = 0.25,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Retrieve top-k context values differentiably with respect to `queries`."""
        orig_device = queries.device
        orig_dtype = queries.dtype
        q_2d = queries.reshape(-1, self.key_dim)
        bsz = q_2d.shape[0]
        if self.count == 0:
            empty_v = torch.zeros(bsz, self.value_dim, device=orig_device, dtype=orig_dtype)
            empty_w = torch.zeros(bsz, 0, device=orig_device, dtype=orig_dtype)
            return empty_v, empty_w

        q_norm = torch.nn.functional.normalize(q_2d.float(), dim=-1, eps=1e-8)
        mem_k = self.keys[: self.count].to(device=orig_device, dtype=torch.float32)
        mem_v = self.values[: self.count].to(device=orig_device, dtype=torch.float32)

        sims = torch.matmul(q_norm, mem_k.t())  # (B, count)
        k = min(int(top_k), self.count)
        top_vals, top_idx = torch.topk(sims, k=k, dim=-1)
        weights = torch.softmax(top_vals / max(temperature, 1e-4), dim=-1)  # (B, k)
        gathered_v = mem_v[top_idx]  # (B, k, value_dim)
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
        self.keys = state["keys"].clone()
        self.values = state["values"].clone()
        self.importance = state["importance"].clone()
        self.timestamps = state["timestamps"].clone()
