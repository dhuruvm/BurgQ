"""NeMo/TRL-class post-training trainers: SFT, DPO/SimPO/ORPO, GRPO, and KTO."""

from __future__ import annotations

import copy
from collections.abc import Callable, Sequence
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from burgq.backends.torch_backend import resolve_torch_device
from burgq.memory import memory_budget


def _sequence_logprob(
    model: nn.Module,
    input_ids: torch.Tensor,
    prompt_lens: Sequence[int] | None = None,
    *,
    average: bool = False,
) -> torch.Tensor:
    """Compute per-sequence summed (or length-normalized) completion log-probabilities."""
    out = model(input_ids)
    logits = out["logits"] if isinstance(out, dict) else out
    shift_logits = logits[:, :-1, :].float()
    shift_targets = input_ids[:, 1:]
    log_probs = F.log_softmax(shift_logits, dim=-1)
    tok_lp = torch.gather(log_probs, dim=-1, index=shift_targets.unsqueeze(-1)).squeeze(-1)

    mask = torch.ones_like(tok_lp)
    if prompt_lens is not None:
        for b, pl in enumerate(prompt_lens):
            cut = max(0, int(pl) - 1)
            mask[b, :cut] = 0.0
    masked = tok_lp * mask
    if average:
        return masked.sum(dim=-1) / mask.sum(dim=-1).clamp(min=1.0)
    return masked.sum(dim=-1)


def _pad_batch(
    seqs: Sequence[list[int]],
    pad_id: int,
    device: torch.device,
) -> torch.Tensor:
    max_len = max(len(s) for s in seqs)
    buf = torch.full((len(seqs), max_len), pad_id, dtype=torch.long, device=device)
    for i, s in enumerate(seqs):
        buf[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
    return buf


class SFTTrainer:
    """Supervised Fine-Tuning trainer with chunked CE, grad accumulation, and memory budget."""

    def __init__(
        self,
        model: nn.Module,
        dataset: Any,
        *,
        lr: float = 2e-4,
        batch_size: int = 8,
        grad_accum_steps: int = 1,
        weight_decay: float = 0.01,
        max_grad_norm: float = 1.0,
        memory_budget_mb: float | None = None,
        device: str | torch.device = "auto",
    ) -> None:
        self.device = resolve_torch_device(device)
        self.model = model.to(self.device)
        self.dataset = dataset
        self.batch_size = max(1, int(batch_size))
        self.grad_accum_steps = max(1, int(grad_accum_steps))
        self.max_grad_norm = float(max_grad_norm)
        self.memory_budget_mb = memory_budget_mb
        params = [p for p in self.model.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)

    def train(self, epochs: int = 1) -> list[dict[str, float]]:
        loader = DataLoader(self.dataset, batch_size=self.batch_size, shuffle=True)
        history: list[dict[str, float]] = []
        ctx = memory_budget(self.memory_budget_mb) if self.memory_budget_mb is not None else torch.enable_grad()
        with ctx:
            for ep in range(1, epochs + 1):
                self.model.train()
                self.optimizer.zero_grad(set_to_none=True)
                total_loss = 0.0
                steps = 0
                for bi, (input_ids, labels) in enumerate(loader):
                    input_ids = input_ids.to(self.device)
                    labels = labels.to(self.device)
                    out = self.model(input_ids, labels=labels)
                    loss = out["loss"] if isinstance(out, dict) else F.cross_entropy(
                        out[:, :-1, :].reshape(-1, out.shape[-1]).float(),
                        labels[:, 1:].reshape(-1),
                        ignore_index=-100,
                    )
                    (loss / self.grad_accum_steps).backward()
                    if ((bi + 1) % self.grad_accum_steps == 0) or (bi + 1 == len(loader)):
                        torch.nn.utils.clip_grad_norm_(
                            [p for p in self.model.parameters() if p.requires_grad],
                            self.max_grad_norm,
                        )
                        self.optimizer.step()
                        self.optimizer.zero_grad(set_to_none=True)
                    total_loss += float(loss.item())
                    steps += 1
                history.append({"epoch": float(ep), "loss": total_loss / max(1, steps)})
        return history


class DPOTrainer:
    """Preference optimization supporting standard `dpo`, reference-free `simpo`, and `orpo`."""

    def __init__(
        self,
        model: nn.Module,
        tokenizer: Any,
        *,
        loss_type: str = "dpo",
        beta: float = 0.1,
        gamma: float = 0.5,
        lr: float = 5e-5,
        device: str | torch.device = "auto",
    ) -> None:
        if loss_type not in ("dpo", "simpo", "orpo"):
            raise ValueError(f"Unsupported loss_type '{loss_type}'. Expected: dpo, simpo, orpo.")
        self.device = resolve_torch_device(device)
        self.model = model.to(self.device)
        self.tokenizer = tokenizer
        self.loss_type = loss_type
        self.beta = float(beta)
        self.gamma = float(gamma)
        self.ref_model: nn.Module | None = None
        if loss_type == "dpo":
            self.ref_model = copy.deepcopy(self.model).to(self.device).eval()
            for p in self.ref_model.parameters():
                p.requires_grad_(False)
        params = [p for p in self.model.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(params, lr=lr)

    def train(self, pairs: Sequence[dict[str, str]], *, epochs: int = 1, batch_size: int = 4) -> list[dict[str, float]]:
        pad_id = int(getattr(self.tokenizer, "pad_token_id", 0) or 0)
        history: list[dict[str, float]] = []
        for ep in range(1, epochs + 1):
            self.model.train()
            losses: list[float] = []
            margins: list[float] = []
            for start in range(0, len(pairs), batch_size):
                chunk = pairs[start : start + batch_size]
                p_lens = [len(self.tokenizer.encode(c["prompt"], add_bos=True, add_eos=False)) for c in chunk]
                c_seqs = [
                    self.tokenizer.encode(c["prompt"], add_bos=True, add_eos=False)
                    + self.tokenizer.encode(c["chosen"], add_bos=False, add_eos=True)
                    for c in chunk
                ]
                r_seqs = [
                    self.tokenizer.encode(c["prompt"], add_bos=True, add_eos=False)
                    + self.tokenizer.encode(c["rejected"], add_bos=False, add_eos=True)
                    for c in chunk
                ]
                c_t = _pad_batch(c_seqs, pad_id, self.device)
                r_t = _pad_batch(r_seqs, pad_id, self.device)

                if self.loss_type == "dpo" and self.ref_model is not None:
                    pol_c = _sequence_logprob(self.model, c_t, p_lens)
                    pol_r = _sequence_logprob(self.model, r_t, p_lens)
                    with torch.no_grad():
                        ref_c = _sequence_logprob(self.ref_model, c_t, p_lens)
                        ref_r = _sequence_logprob(self.ref_model, r_t, p_lens)
                    margin = self.beta * ((pol_c - ref_c) - (pol_r - ref_r))
                    loss = -F.logsigmoid(margin).mean()
                elif self.loss_type == "simpo":
                    pol_c = _sequence_logprob(self.model, c_t, p_lens, average=True)
                    pol_r = _sequence_logprob(self.model, r_t, p_lens, average=True)
                    margin = self.beta * (pol_c - pol_r) - self.gamma
                    loss = -F.logsigmoid(margin).mean()
                else:  # ORPO
                    pol_c = _sequence_logprob(self.model, c_t, p_lens, average=True)
                    pol_r = _sequence_logprob(self.model, r_t, p_lens, average=True)
                    sft_loss = -pol_c.mean()
                    odds_c = pol_c.exp().clamp(1e-6, 1.0 - 1e-6)
                    odds_r = pol_r.exp().clamp(1e-6, 1.0 - 1e-6)
                    log_odds = torch.log(odds_c / (1.0 - odds_c)) - torch.log(odds_r / (1.0 - odds_r))
                    margin = log_odds
                    loss = sft_loss - self.beta * F.logsigmoid(log_odds).mean()

                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    [p for p in self.model.parameters() if p.requires_grad], 1.0
                )
                self.optimizer.step()
                losses.append(float(loss.item()))
                margins.append(float(margin.mean().item()))
            history.append({
                "epoch": float(ep),
                "loss": sum(losses) / max(1, len(losses)),
                "reward_margin": sum(margins) / max(1, len(margins)),
            })
        return history


class GRPOTrainer:
    """Group Relative Policy Optimization with verifiable reward functions & KL regularization."""

    def __init__(
        self,
        model: nn.Module,
        tokenizer: Any,
        reward_fn: Callable[[str, str], float],
        *,
        group_size: int = 4,
        max_new_tokens: int = 16,
        kl_beta: float = 0.04,
        lr: float = 5e-5,
        temperature: float = 0.8,
        device: str | torch.device = "auto",
    ) -> None:
        self.device = resolve_torch_device(device)
        self.model = model.to(self.device)
        self.tokenizer = tokenizer
        self.reward_fn = reward_fn
        self.group_size = max(2, int(group_size))
        self.max_new_tokens = int(max_new_tokens)
        self.kl_beta = float(kl_beta)
        self.temperature = float(temperature)
        self.ref_model = copy.deepcopy(self.model).to(self.device).eval()
        for p in self.ref_model.parameters():
            p.requires_grad_(False)
        params = [p for p in self.model.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(params, lr=lr)

    def train(self, prompts: Sequence[str], *, epochs: int = 1) -> list[dict[str, float]]:
        history: list[dict[str, float]] = []
        for ep in range(1, epochs + 1):
            losses: list[float] = []
            mean_rewards: list[float] = []
            for prompt in prompts:
                p_ids = self.tokenizer.encode(prompt, add_bos=True, add_eos=False)
                p_t = torch.tensor([p_ids] * self.group_size, dtype=torch.long, device=self.device)
                # Generate group of completions using KV-cache
                if hasattr(self.model, "generate"):
                    full_ids = self.model.generate(
                        p_t,
                        max_new_tokens=self.max_new_tokens,
                        temperature=self.temperature,
                    )
                else:
                    full_ids = p_t
                rewards_list = []
                for g in range(self.group_size):
                    comp_text = self.tokenizer.decode(full_ids[g, len(p_ids) :].tolist())
                    rewards_list.append(float(self.reward_fn(prompt, comp_text)))
                rewards = torch.tensor(rewards_list, dtype=torch.float32, device=self.device)
                adv = (rewards - rewards.mean()) / (rewards.std(unbiased=False) + 1e-6)

                self.model.train()
                p_lens = [len(p_ids)] * self.group_size
                pol_lp = _sequence_logprob(self.model, full_ids, p_lens, average=True)
                with torch.no_grad():
                    ref_lp = _sequence_logprob(self.ref_model, full_ids, p_lens, average=True)
                # GRPO objective: -E[adv * log pi] + beta * KL(pi || ref) approx
                kl_approx = (ref_lp - pol_lp).exp() - (ref_lp - pol_lp) - 1.0
                loss = -(adv.detach() * pol_lp).mean() + self.kl_beta * kl_approx.clamp(min=0.0).mean()

                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    [p for p in self.model.parameters() if p.requires_grad], 1.0
                )
                self.optimizer.step()
                losses.append(float(loss.item()))
                mean_rewards.append(float(rewards.mean().item()))
            history.append({
                "epoch": float(ep),
                "loss": sum(losses) / max(1, len(losses)),
                "mean_reward": sum(mean_rewards) / max(1, len(mean_rewards)),
            })
        return history


class KTOTrainer:
    """Kahneman-Tversky Optimization on unpaired `(prompt, completion, desirable)` feedback."""

    def __init__(
        self,
        model: nn.Module,
        tokenizer: Any,
        *,
        beta: float = 0.1,
        lr: float = 5e-5,
        device: str | torch.device = "auto",
    ) -> None:
        self.device = resolve_torch_device(device)
        self.model = model.to(self.device)
        self.tokenizer = tokenizer
        self.beta = float(beta)
        self.ref_model = copy.deepcopy(self.model).to(self.device).eval()
        for p in self.ref_model.parameters():
            p.requires_grad_(False)
        self.optimizer = torch.optim.AdamW([p for p in self.model.parameters() if p.requires_grad], lr=lr)

    def train(self, items: Sequence[dict[str, Any]], *, epochs: int = 1, batch_size: int = 4) -> list[dict[str, float]]:
        pad_id = int(getattr(self.tokenizer, "pad_token_id", 0) or 0)
        history: list[dict[str, float]] = []
        for ep in range(1, epochs + 1):
            self.model.train()
            losses: list[float] = []
            for start in range(0, len(items), batch_size):
                chunk = items[start : start + batch_size]
                p_lens = [len(self.tokenizer.encode(c["prompt"], add_bos=True, add_eos=False)) for c in chunk]
                seqs = [
                    self.tokenizer.encode(c["prompt"], add_bos=True, add_eos=False)
                    + self.tokenizer.encode(c["completion"], add_bos=False, add_eos=True)
                    for c in chunk
                ]
                signs = torch.tensor(
                    [1.0 if bool(c["desirable"]) else -1.0 for c in chunk],
                    dtype=torch.float32,
                    device=self.device,
                )
                t_batch = _pad_batch(seqs, pad_id, self.device)
                pol_lp = _sequence_logprob(self.model, t_batch, p_lens)
                with torch.no_grad():
                    ref_lp = _sequence_logprob(self.ref_model, t_batch, p_lens)
                kl_ref = (pol_lp - ref_lp).detach().mean().clamp(min=0.0)
                kto_val = signs * self.beta * ((pol_lp - ref_lp) - kl_ref)
                loss = (1.0 - torch.sigmoid(kto_val)).mean()
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                self.optimizer.step()
                losses.append(float(loss.item()))
            history.append({"epoch": float(ep), "loss": sum(losses) / max(1, len(losses))})
        return history


__all__ = ["DPOTrainer", "GRPOTrainer", "KTOTrainer", "SFTTrainer"]
