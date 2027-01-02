"""NeMo/TRL-class post-training trainers: SFT, DPO/SimPO/ORPO, GRPO, GSPO, and KTO (v3.0).

Upgrades over v2:
- All trainers route mixed precision through `AMPOrchestrator` (fixes `BUG-06` FP16 unscale crash on T4).
- `DPOTrainer`, `GRPOTrainer`, `GSPOTrainer`, and `KTOTrainer` use **zero-VRAM adapter-bypassed**
  reference forward passes (`with disable_adapters(self.model):`) instead of `copy.deepcopy(model)`
  whenever adapters are attached (`BUG-12` fixed).
- `GRPOTrainer` / `GSPOTrainer` add token-level asymmetric PPO clipping (`eps_low=0.20`, `eps_high=0.28`),
  zero-std reward-group skipping, non-negative `k3` KL penalty, and optional multimodal `pixel_values`.
"""

from __future__ import annotations

import contextlib
import copy
from collections.abc import Callable, Iterator, Sequence
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from burgq.amp import AMPOrchestrator
from burgq.backends.torch_backend import resolve_torch_device
from burgq.llm.adapters import disable_adapters, has_adapters
from burgq.memory import memory_budget


def _build_ref_model(
    model: nn.Module, device: torch.device
) -> tuple[nn.Module | None, bool, dict[str, torch.Tensor] | None]:
    """Return `(ref_model, uses_adapter_bypass, ref_state_snapshot)`.

    Avoids `copy.deepcopy` when PEFT adapters exist AND falls back cleanly to a CPU state-dict
    snapshot when a model contains non-deepcopyable Rust PyO3 handles (e.g., `QuantumLayer`).
    """
    if has_adapters(model):
        return None, True, None
    try:
        ref = copy.deepcopy(model).to(device).eval()
        for p in ref.parameters():
            p.requires_grad_(False)
        return ref, False, None
    except Exception:
        snap = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        return None, False, snap


@contextlib.contextmanager
def _eval_mode(model: nn.Module) -> Iterator[None]:
    was_training = model.training
    model.eval()
    try:
        yield
    finally:
        model.train(was_training)


@contextlib.contextmanager
def _temporary_state(model: nn.Module, snapshot: dict[str, torch.Tensor], device: torch.device) -> Iterator[None]:
    cur = {k: v.detach().clone() for k, v in model.state_dict().items()}
    try:
        model.load_state_dict({k: v.to(device=device) for k, v in snapshot.items()}, strict=False)
        yield
    finally:
        model.load_state_dict(cur, strict=False)


def _token_logprobs(
    model: nn.Module,
    input_ids: torch.Tensor,
    prompt_lens: Sequence[int] | None = None,
    *,
    pixel_values: torch.Tensor | None = None,
    pad_id: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return `(per_token_logprobs, completion_mask)` for shifted target tokens.

    Aligns logits cleanly even when a VLM prepends visual prefix embeddings (`logits.shape[1] > seq_len`)
    and excludes trailing `pad_id` padding positions from the completion mask.
    """
    if pixel_values is not None:
        out = model(input_ids, pixel_values=pixel_values)
    else:
        out = model(input_ids)
    logits = out["logits"] if isinstance(out, dict) else out
    seq_len = int(input_ids.shape[1])
    if seq_len < 2:
        empty = logits.new_zeros((input_ids.shape[0], 0), dtype=torch.float32)
        return empty, empty
    # Slice the last `seq_len` positions before shifting so prepended VLM visual tokens align cleanly.
    shift_logits = logits[:, -seq_len:-1, :].float()
    shift_targets = input_ids[:, 1:]
    log_probs = F.log_softmax(shift_logits, dim=-1)
    tok_lp = torch.gather(log_probs, dim=-1, index=shift_targets.unsqueeze(-1)).squeeze(-1)

    mask = torch.ones_like(tok_lp)
    if prompt_lens is not None:
        for b, pl in enumerate(prompt_lens):
            cut = max(0, int(pl) - 1)
            mask[b, :cut] = 0.0
    if pad_id is not None:
        mask = mask * (shift_targets != int(pad_id)).to(dtype=mask.dtype)
    return tok_lp, mask


def _sequence_logprob(
    model: nn.Module,
    input_ids: torch.Tensor,
    prompt_lens: Sequence[int] | None = None,
    *,
    average: bool = False,
    pixel_values: torch.Tensor | None = None,
    pad_id: int | None = None,
) -> torch.Tensor:
    """Compute per-sequence summed (or length-normalized) completion log-probabilities."""
    tok_lp, mask = _token_logprobs(
        model, input_ids, prompt_lens, pixel_values=pixel_values, pad_id=pad_id
    )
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
    """Supervised Fine-Tuning trainer with chunked CE, AMPOrchestrator, grad accumulation, and memory budget."""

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
        amp_dtype: str | None = None,
        device: str | torch.device = "auto",
    ) -> None:
        self.device = resolve_torch_device(device)
        self.model = model.to(self.device)
        self.amp = AMPOrchestrator(self.device, amp_dtype=amp_dtype, promote_fp16_masters=True)
        self.amp.prepare_model(self.model)
        self.dataset = dataset
        self.batch_size = max(1, int(batch_size))
        self.grad_accum_steps = max(1, int(grad_accum_steps))
        self.max_grad_norm = float(max_grad_norm)
        self.memory_budget_mb = memory_budget_mb
        self._params = [p for p in self.model.parameters() if p.requires_grad]
        if not self._params:
            raise ValueError("SFTTrainer requires at least one trainable parameter (requires_grad=True).")
        self.optimizer = torch.optim.AdamW(self._params, lr=lr, weight_decay=weight_decay)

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
                for bi, batch in enumerate(loader):
                    if len(batch) == 3:
                        input_ids, labels, doc_ids = batch
                        doc_ids = doc_ids.to(self.device)
                    else:
                        input_ids, labels = batch
                        doc_ids = None
                    input_ids = input_ids.to(self.device)
                    labels = labels.to(self.device)
                    with self.amp.autocast():
                        if doc_ids is not None:
                            try:
                                out = self.model(input_ids, labels=labels, doc_ids=doc_ids)
                            except TypeError:
                                out = self.model(input_ids, labels=labels)
                        else:
                            out = self.model(input_ids, labels=labels)
                        loss = out["loss"] if isinstance(out, dict) else F.cross_entropy(
                            out[:, :-1, :].reshape(-1, out.shape[-1]).float(),
                            labels[:, 1:].reshape(-1),
                            ignore_index=-100,
                        )
                    self.amp.backward(loss / self.grad_accum_steps)
                    if ((bi + 1) % self.grad_accum_steps == 0) or (bi + 1 == len(loader)):
                        self.amp.step(self.optimizer, self._params, max_grad_norm=self.max_grad_norm)
                        self.optimizer.zero_grad(set_to_none=True)
                    total_loss += float(loss.item())
                    steps += 1
                history.append({"epoch": float(ep), "loss": total_loss / max(1, steps)})
        return history


class DPOTrainer:
    """Preference optimization supporting standard `dpo` (zero-VRAM adapter ref), `simpo`, and `orpo`."""

    def __init__(
        self,
        model: nn.Module,
        tokenizer: Any,
        *,
        loss_type: str = "dpo",
        beta: float = 0.1,
        gamma: float = 0.5,
        lr: float = 5e-5,
        amp_dtype: str | None = None,
        device: str | torch.device = "auto",
    ) -> None:
        if loss_type not in ("dpo", "simpo", "orpo"):
            raise ValueError(f"Unsupported loss_type '{loss_type}'. Expected: dpo, simpo, orpo.")
        self.device = resolve_torch_device(device)
        self.model = model.to(self.device)
        self.amp = AMPOrchestrator(self.device, amp_dtype=amp_dtype, promote_fp16_masters=True)
        self.amp.prepare_model(self.model)
        self.tokenizer = tokenizer
        self.loss_type = loss_type
        self.beta = float(beta)
        self.gamma = float(gamma)
        self.ref_model: nn.Module | None = None
        self._use_adapter_bypass: bool = False
        self._ref_snapshot: dict[str, torch.Tensor] | None = None
        if loss_type == "dpo":
            self.ref_model, self._use_adapter_bypass, self._ref_snapshot = _build_ref_model(self.model, self.device)
        self._params = [p for p in self.model.parameters() if p.requires_grad]
        if not self._params:
            raise ValueError("DPOTrainer requires at least one trainable parameter (requires_grad=True).")
        self.optimizer = torch.optim.AdamW(self._params, lr=lr)

    def _ref_logprob(self, seq_t: torch.Tensor, p_lens: Sequence[int], pad_id: int) -> torch.Tensor:
        with torch.no_grad(), self.amp.autocast():
            if self._use_adapter_bypass:
                with _eval_mode(self.model), disable_adapters(self.model):
                    return _sequence_logprob(self.model, seq_t, p_lens, pad_id=pad_id)
            if self._ref_snapshot is not None:
                with _eval_mode(self.model), _temporary_state(self.model, self._ref_snapshot, self.device):
                    return _sequence_logprob(self.model, seq_t, p_lens, pad_id=pad_id)
            assert self.ref_model is not None
            return _sequence_logprob(self.ref_model, seq_t, p_lens, pad_id=pad_id)

    def train(self, pairs: Sequence[dict[str, str]], *, epochs: int = 1, batch_size: int = 4) -> list[dict[str, float]]:
        batch_size = max(1, int(batch_size))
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

                with self.amp.autocast():
                    if self.loss_type == "dpo":
                        pol_c = _sequence_logprob(self.model, c_t, p_lens, pad_id=pad_id)
                        pol_r = _sequence_logprob(self.model, r_t, p_lens, pad_id=pad_id)
                        ref_c = self._ref_logprob(c_t, p_lens, pad_id)
                        ref_r = self._ref_logprob(r_t, p_lens, pad_id)
                        margin = self.beta * ((pol_c - ref_c) - (pol_r - ref_r))
                        loss = -F.logsigmoid(margin).mean()
                    elif self.loss_type == "simpo":
                        pol_c = _sequence_logprob(self.model, c_t, p_lens, average=True, pad_id=pad_id)
                        pol_r = _sequence_logprob(self.model, r_t, p_lens, average=True, pad_id=pad_id)
                        margin = self.beta * (pol_c - pol_r) - self.gamma
                        loss = -F.logsigmoid(margin).mean()
                    else:  # ORPO (log-space stable log-odds via expm1)
                        pol_c = _sequence_logprob(self.model, c_t, p_lens, average=True, pad_id=pad_id)
                        pol_r = _sequence_logprob(self.model, r_t, p_lens, average=True, pad_id=pad_id)
                        sft_loss = -pol_c.mean()
                        log_1m_c = torch.log((-torch.expm1(pol_c.clamp(max=-1e-7))).clamp(min=1e-12))
                        log_1m_r = torch.log((-torch.expm1(pol_r.clamp(max=-1e-7))).clamp(min=1e-12))
                        log_odds = (pol_c - log_1m_c) - (pol_r - log_1m_r)
                        margin = log_odds
                        loss = sft_loss - self.beta * F.logsigmoid(log_odds).mean()

                self.optimizer.zero_grad(set_to_none=True)
                self.amp.backward(loss)
                self.amp.step(self.optimizer, self._params, max_grad_norm=1.0)
                losses.append(float(loss.item()))
                margins.append(float(margin.mean().item()))
            history.append({
                "epoch": float(ep),
                "loss": sum(losses) / max(1, len(losses)),
                "reward_margin": sum(margins) / max(1, len(margins)),
            })
        return history


class GRPOTrainer:
    """Group Relative Policy Optimization with DAPO asymmetric clipping, zero-std guard, `k3` KL & VLM support."""

    def __init__(
        self,
        model: nn.Module,
        tokenizer: Any,
        reward_fn: Callable[[str, str], float],
        *,
        group_size: int = 4,
        max_new_tokens: int = 16,
        kl_beta: float = 0.04,
        clip_eps_low: float = 0.20,
        clip_eps_high: float = 0.28,
        lr: float = 5e-5,
        temperature: float = 0.8,
        amp_dtype: str | None = None,
        device: str | torch.device = "auto",
    ) -> None:
        self.device = resolve_torch_device(device)
        self.model = model.to(self.device)
        self.amp = AMPOrchestrator(self.device, amp_dtype=amp_dtype, promote_fp16_masters=True)
        self.amp.prepare_model(self.model)
        self.tokenizer = tokenizer
        self.reward_fn = reward_fn
        self.group_size = max(2, int(group_size))
        self.max_new_tokens = int(max_new_tokens)
        self.kl_beta = float(kl_beta)
        self.clip_eps_low = float(clip_eps_low)
        self.clip_eps_high = float(clip_eps_high)
        self.temperature = float(temperature)
        self.ref_model, self._use_adapter_bypass, self._ref_snapshot = _build_ref_model(self.model, self.device)
        self._params = [p for p in self.model.parameters() if p.requires_grad]
        if not self._params:
            raise ValueError("GRPOTrainer requires at least one trainable parameter (requires_grad=True).")
        self.optimizer = torch.optim.AdamW(self._params, lr=lr)

    def _ref_token_lp(
        self,
        full_ids: torch.Tensor,
        p_lens: Sequence[int],
        pixel_values: torch.Tensor | None,
    ) -> torch.Tensor:
        with torch.no_grad(), self.amp.autocast():
            if self._use_adapter_bypass:
                with _eval_mode(self.model), disable_adapters(self.model):
                    ref_tok, _ = _token_logprobs(self.model, full_ids, p_lens, pixel_values=pixel_values)
                    return ref_tok
            if self._ref_snapshot is not None:
                with _eval_mode(self.model), _temporary_state(self.model, self._ref_snapshot, self.device):
                    ref_tok, _ = _token_logprobs(self.model, full_ids, p_lens, pixel_values=pixel_values)
                    return ref_tok
            assert self.ref_model is not None
            ref_tok, _ = _token_logprobs(self.ref_model, full_ids, p_lens, pixel_values=pixel_values)
            return ref_tok

    def train(
        self,
        prompts: Sequence[str],
        *,
        epochs: int = 1,
        pixel_values_list: Sequence[torch.Tensor | None] | None = None,
    ) -> list[dict[str, float]]:
        history: list[dict[str, float]] = []
        for ep in range(1, epochs + 1):
            losses: list[float] = []
            mean_rewards: list[float] = []
            skipped_zero_std = 0
            for idx, prompt in enumerate(prompts):
                pv_one = pixel_values_list[idx] if pixel_values_list is not None else None
                pv_grp = (
                    pv_one.to(self.device).repeat(self.group_size, *([1] * (pv_one.ndim - 1)))
                    if pv_one is not None
                    else None
                )
                p_ids = self.tokenizer.encode(prompt, add_bos=True, add_eos=False)
                p_t = torch.tensor([p_ids] * self.group_size, dtype=torch.long, device=self.device)
                if hasattr(self.model, "generate"):
                    with torch.no_grad(), self.amp.autocast():
                        if pv_grp is not None:
                            full_ids = self.model.generate(
                                p_t,
                                max_new_tokens=self.max_new_tokens,
                                temperature=self.temperature,
                                pixel_values=pv_grp,
                            )
                        else:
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
                std = rewards.std(unbiased=False)
                mean_rewards.append(float(rewards.mean().item()))
                if float(std.item()) < 1e-6:
                    skipped_zero_std += 1
                    continue
                adv = (rewards - rewards.mean()) / (std + 1e-6)

                p_lens = [len(p_ids)] * self.group_size
                with torch.no_grad(), self.amp.autocast():
                    old_tok_lp, mask = _token_logprobs(self.model, full_ids, p_lens, pixel_values=pv_grp)
                ref_tok_lp = self._ref_token_lp(full_ids, p_lens, pv_grp)

                self.model.train()
                with self.amp.autocast():
                    pol_tok_lp, _ = _token_logprobs(self.model, full_ids, p_lens, pixel_values=pv_grp)
                    # Asymmetric PPO/DAPO token clipping [1 - eps_low, 1 + eps_high]
                    ratio = torch.exp((pol_tok_lp - old_tok_lp).clamp(-20.0, 20.0))
                    clipped = ratio.clamp(1.0 - self.clip_eps_low, 1.0 + self.clip_eps_high)
                    adv_tok = adv.detach().unsqueeze(-1)
                    surr = torch.minimum(ratio * adv_tok, clipped * adv_tok)
                    # Non-negative k3 KL estimator: exp(ref - pol) - (ref - pol) - 1 >= 0
                    diff = (ref_tok_lp - pol_tok_lp).clamp(-20.0, 20.0)
                    kl_k3 = (diff.exp() - diff - 1.0).clamp(min=0.0)
                    tok_loss = (-surr + self.kl_beta * kl_k3) * mask
                    loss = tok_loss.sum() / mask.sum().clamp(min=1.0)

                self.optimizer.zero_grad(set_to_none=True)
                self.amp.backward(loss)
                self.amp.step(self.optimizer, self._params, max_grad_norm=1.0)
                losses.append(float(loss.item()))

            history.append({
                "epoch": float(ep),
                "loss": sum(losses) / len(losses) if losses else 0.0,
                "mean_reward": sum(mean_rewards) / max(1, len(mean_rewards)),
                "skipped_zero_std_groups": float(skipped_zero_std),
            })
        return history


class GSPOTrainer(GRPOTrainer):
    """Group Sequence Policy Optimization (sequence-level geometric-mean importance ratio + `k3` KL)."""

    def train(
        self,
        prompts: Sequence[str],
        *,
        epochs: int = 1,
        pixel_values_list: Sequence[torch.Tensor | None] | None = None,
    ) -> list[dict[str, float]]:
        history: list[dict[str, float]] = []
        for ep in range(1, epochs + 1):
            losses: list[float] = []
            mean_rewards: list[float] = []
            skipped_zero_std = 0
            for idx, prompt in enumerate(prompts):
                pv_one = pixel_values_list[idx] if pixel_values_list is not None else None
                pv_grp = (
                    pv_one.to(self.device).repeat(self.group_size, *([1] * (pv_one.ndim - 1)))
                    if pv_one is not None
                    else None
                )
                p_ids = self.tokenizer.encode(prompt, add_bos=True, add_eos=False)
                p_t = torch.tensor([p_ids] * self.group_size, dtype=torch.long, device=self.device)
                if hasattr(self.model, "generate"):
                    with torch.no_grad(), self.amp.autocast():
                        if pv_grp is not None:
                            full_ids = self.model.generate(
                                p_t,
                                max_new_tokens=self.max_new_tokens,
                                temperature=self.temperature,
                                pixel_values=pv_grp,
                            )
                        else:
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
                std = rewards.std(unbiased=False)
                mean_rewards.append(float(rewards.mean().item()))
                if float(std.item()) < 1e-6:
                    skipped_zero_std += 1
                    continue
                adv = (rewards - rewards.mean()) / (std + 1e-6)

                p_lens = [len(p_ids)] * self.group_size
                with torch.no_grad(), self.amp.autocast():
                    old_seq = _sequence_logprob(self.model, full_ids, p_lens, average=True, pixel_values=pv_grp)
                    if self._use_adapter_bypass:
                        with _eval_mode(self.model), disable_adapters(self.model):
                            ref_seq = _sequence_logprob(self.model, full_ids, p_lens, average=True, pixel_values=pv_grp)
                    elif self._ref_snapshot is not None:
                        with _eval_mode(self.model), _temporary_state(self.model, self._ref_snapshot, self.device):
                            ref_seq = _sequence_logprob(self.model, full_ids, p_lens, average=True, pixel_values=pv_grp)
                    else:
                        assert self.ref_model is not None
                        ref_seq = _sequence_logprob(self.ref_model, full_ids, p_lens, average=True, pixel_values=pv_grp)

                self.model.train()
                with self.amp.autocast():
                    pol_seq = _sequence_logprob(self.model, full_ids, p_lens, average=True, pixel_values=pv_grp)
                    # Sequence-level geometric-mean importance ratio
                    ratio = torch.exp((pol_seq - old_seq).clamp(-20.0, 20.0))
                    clipped = ratio.clamp(1.0 - self.clip_eps_low, 1.0 + self.clip_eps_high)
                    surr = torch.minimum(ratio * adv.detach(), clipped * adv.detach())
                    diff = (ref_seq - pol_seq).clamp(-20.0, 20.0)
                    kl_k3 = (diff.exp() - diff - 1.0).clamp(min=0.0)
                    loss = (-surr + self.kl_beta * kl_k3).mean()

                self.optimizer.zero_grad(set_to_none=True)
                self.amp.backward(loss)
                self.amp.step(self.optimizer, self._params, max_grad_norm=1.0)
                losses.append(float(loss.item()))

            history.append({
                "epoch": float(ep),
                "loss": sum(losses) / len(losses) if losses else 0.0,
                "mean_reward": sum(mean_rewards) / max(1, len(mean_rewards)),
                "skipped_zero_std_groups": float(skipped_zero_std),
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
        amp_dtype: str | None = None,
        device: str | torch.device = "auto",
    ) -> None:
        self.device = resolve_torch_device(device)
        self.model = model.to(self.device)
        self.amp = AMPOrchestrator(self.device, amp_dtype=amp_dtype, promote_fp16_masters=True)
        self.amp.prepare_model(self.model)
        self.tokenizer = tokenizer
        self.beta = float(beta)
        self.ref_model, self._use_adapter_bypass, self._ref_snapshot = _build_ref_model(self.model, self.device)
        self._params = [p for p in self.model.parameters() if p.requires_grad]
        if not self._params:
            raise ValueError("KTOTrainer requires at least one trainable parameter (requires_grad=True).")
        self.optimizer = torch.optim.AdamW(self._params, lr=lr)

    def train(self, items: Sequence[dict[str, Any]], *, epochs: int = 1, batch_size: int = 4) -> list[dict[str, float]]:
        batch_size = max(1, int(batch_size))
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
                with self.amp.autocast():
                    pol_lp = _sequence_logprob(self.model, t_batch, p_lens, pad_id=pad_id)
                    with torch.no_grad():
                        if self._use_adapter_bypass:
                            with _eval_mode(self.model), disable_adapters(self.model):
                                ref_lp = _sequence_logprob(self.model, t_batch, p_lens, pad_id=pad_id)
                        elif self._ref_snapshot is not None:
                            with _eval_mode(self.model), _temporary_state(self.model, self._ref_snapshot, self.device):
                                ref_lp = _sequence_logprob(self.model, t_batch, p_lens, pad_id=pad_id)
                        else:
                            assert self.ref_model is not None
                            ref_lp = _sequence_logprob(self.ref_model, t_batch, p_lens, pad_id=pad_id)
                    kl_ref = (pol_lp - ref_lp).detach().mean().clamp(min=0.0)
                    kto_val = signs * self.beta * ((pol_lp - ref_lp) - kl_ref)
                    loss = (1.0 - torch.sigmoid(kto_val)).mean()
                self.optimizer.zero_grad(set_to_none=True)
                self.amp.backward(loss)
                self.amp.step(self.optimizer, self._params, max_grad_norm=1.0)
                losses.append(float(loss.item()))
            history.append({"epoch": float(ep), "loss": sum(losses) / max(1, len(losses))})
        return history


__all__ = ["DPOTrainer", "GRPOTrainer", "GSPOTrainer", "KTOTrainer", "SFTTrainer"]
