"""Unified hybrid quantum-classical training coordinator."""

from __future__ import annotations

import dataclasses
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from burgq.amp import AMPOrchestrator
from burgq.backends.torch_backend import resolve_torch_device
from burgq.config import ExperimentConfig, seed_everything
from burgq.data import to_dataloader
from burgq.layers.quantum import QuantumLayer
from burgq.logging_utils import TelemetryWriter, get_logger
from burgq.memory import memory_budget
from burgq.optim import HybridOptimizer, QuantumNaturalGradientOptimizer
from burgq.training.checkpoints import load_checkpoint, save_checkpoint
from burgq.training.metrics import classification_metrics


@dataclasses.dataclass
class EpochMetrics:
    """Comprehensive metrics recorded after every training epoch."""

    epoch: int
    train_loss: float
    train_acc: float | None
    val_loss: float | None
    val_acc: float | None
    val_macro_f1: float | None
    classical_grad_norm: float
    quantum_grad_norm: float
    quantum_grad_variance: float
    barren_plateau_warning: bool
    forward_circuits: int
    backward_circuits: int
    total_shots: int
    wall_time_s: float
    quantum_time_s: float

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


class Trainer:
    """End-to-end training coordinator for BURG Q hybrid and classical models."""

    def __init__(
        self,
        model: nn.Module,
        *,
        optimizer: str | torch.optim.Optimizer = "adam",
        learning_rate: float = 0.005,
        quantum_learning_rate: float | None = None,
        loss: str | nn.Module = "auto",
        weight_decay: float = 0.0,
        gradient_clip: float | None = 1.0,
        device: str | torch.device = "auto",
        seed: int = 42,
        log_interval: int = 1,
        grad_accum_steps: int = 1,
        amp_dtype: str | None = None,
        lr_scheduler: str | None = None,
        memory_budget_mb: float | None = None,
        telemetry_path: str | Path | None = None,
        verbose: bool = True,
    ) -> None:
        self.device = resolve_torch_device(device)
        self.model = model.to(self.device)
        self.optimizer_spec = optimizer
        self.learning_rate = float(learning_rate)
        self.quantum_learning_rate = quantum_learning_rate
        self.loss_spec = loss
        self.weight_decay = float(weight_decay)
        self.gradient_clip = gradient_clip
        self.seed = int(seed)
        self.log_interval = max(1, int(log_interval))
        self.grad_accum_steps = max(1, int(grad_accum_steps))
        self.amp_dtype = amp_dtype
        self.lr_scheduler_spec = lr_scheduler
        self.memory_budget_mb = memory_budget_mb
        self.verbose = bool(verbose)
        self.logger = get_logger("burgq.trainer")
        self.telemetry = TelemetryWriter(telemetry_path)
        self.optimizer: HybridOptimizer | QuantumNaturalGradientOptimizer | None = None
        self.scheduler: Any | None = None
        self.loss_fn: nn.Module | None = None
        self.history: list[EpochMetrics] = []
        self._is_classification: bool = True
        self._is_bce: bool = False
        self.amp: AMPOrchestrator | None = None
        self.scaler: torch.amp.GradScaler | None = None
        self._scheduler_per_step: bool = False

    def _quantum_layers(self) -> list[QuantumLayer]:
        return [m for m in self.model.modules() if isinstance(m, QuantumLayer)]

    def _snapshot_quantum(self) -> list[dict[str, Any]]:
        return [ql.execution_tracker.snapshot() for ql in self._quantum_layers()]

    def _delta_quantum(self, prev: list[dict[str, Any]]) -> dict[str, Any]:
        totals = {
            "forward_circuits": 0,
            "backward_circuits": 0,
            "total_shots": 0,
            "quantum_time_s": 0.0,
        }
        for ql, p in zip(self._quantum_layers(), prev):
            d = ql.execution_tracker.delta_since(p)
            totals["forward_circuits"] += d["forward_circuits"]
            totals["backward_circuits"] += d["backward_circuits"]
            totals["total_shots"] += d["total_shots"]
            totals["quantum_time_s"] += d["quantum_time_s"]
        return totals

    def _resolve_loss(self, targets: torch.Tensor) -> nn.Module:
        if isinstance(self.loss_spec, nn.Module):
            self._is_bce = isinstance(self.loss_spec, nn.BCEWithLogitsLoss)
            self._is_classification = isinstance(
                self.loss_spec, (nn.CrossEntropyLoss, nn.NLLLoss, nn.BCEWithLogitsLoss)
            )
            return self.loss_spec
        name = self.loss_spec.lower()
        if name == "auto":
            self._is_bce = False
            if targets.dtype in (torch.int64, torch.int32, torch.long):
                self._is_classification = True
                return nn.CrossEntropyLoss()
            self._is_classification = False
            return nn.MSELoss()
        if name in ("ce", "cross_entropy"):
            self._is_bce = False
            self._is_classification = True
            return nn.CrossEntropyLoss()
        if name == "mse":
            self._is_bce = False
            self._is_classification = False
            return nn.MSELoss()
        if name == "bce":
            self._is_bce = True
            self._is_classification = True
            return nn.BCEWithLogitsLoss()
        raise ValueError(f"Unsupported loss '{self.loss_spec}'. Expected: auto, cross_entropy, mse, bce.")

    def _ensure_initialized(self, loader: DataLoader) -> None:
        batch_x, batch_y = next(iter(loader))
        batch_x = batch_x.to(self.device)
        batch_y = batch_y.to(self.device)
        # Dry forward pass materializes any LazyLinear / lazy QuantumLayer input projections
        was_training = self.model.training
        self.model.eval()
        with torch.no_grad():
            _ = self.model(batch_x[: min(2, len(batch_x))])
        if was_training:
            self.model.train()
        if self.loss_fn is None:
            self.loss_fn = self._resolve_loss(batch_y)
        if self.optimizer is None:
            if isinstance(self.optimizer_spec, str) and self.optimizer_spec.lower() == "qng":
                self.optimizer = QuantumNaturalGradientOptimizer(
                    self.model,
                    learning_rate=self.learning_rate,
                    quantum_learning_rate=self.quantum_learning_rate,
                    weight_decay=self.weight_decay,
                    gradient_clip=self.gradient_clip,
                )
            else:
                self.optimizer = HybridOptimizer(
                    self.model,
                    optimizer=self.optimizer_spec,
                    learning_rate=self.learning_rate,
                    quantum_learning_rate=self.quantum_learning_rate,
                    weight_decay=self.weight_decay,
                    gradient_clip=self.gradient_clip,
                )

    def fit(
        self,
        train_data: DataLoader | tuple[np.ndarray | torch.Tensor, np.ndarray | torch.Tensor],
        val_data: DataLoader | tuple[np.ndarray | torch.Tensor, np.ndarray | torch.Tensor] | None = None,
        *,
        epochs: int = 10,
        batch_size: int = 32,
        checkpoint_dir: str | Path | None = None,
        early_stopping_patience: int | None = None,
        restore_best_weights: bool = True,
        resume_from: str | Path | None = None,
    ) -> list[EpochMetrics]:
        """Train the model deterministically on CUDA, Apple MPS, or CPU with full telemetry."""
        seed_everything(self.seed)
        for i, ql in enumerate(self._quantum_layers()):
            ql.reset_seed(self.seed + i * 10007)

        train_loader = to_dataloader(train_data, batch_size=batch_size, shuffle=True, seed=self.seed)
        val_loader = (
            to_dataloader(val_data, batch_size=batch_size, shuffle=False, seed=self.seed)
            if val_data is not None
            else None
        )
        # Configure AMP & promote trainable FP16 master params BEFORE initializing optimizer / resuming
        self.amp = AMPOrchestrator(self.device, amp_dtype=self.amp_dtype, promote_fp16_masters=True)
        self.amp.prepare_model(self.model)
        self.scaler = self.amp.scaler

        self._ensure_initialized(train_loader)
        assert self.optimizer is not None and self.loss_fn is not None

        is_rank0 = (
            not torch.distributed.is_available()
            or not torch.distributed.is_initialized()
            or torch.distributed.get_rank() == 0
        )

        start_epoch = 1
        if resume_from is not None:
            ck = load_checkpoint(resume_from, self.model, optimizer=self.optimizer, map_location=self.device)
            start_epoch = int(ck.get("metadata", {}).get("epoch", 0)) + 1

        best_val_loss = float("inf")
        best_state: dict[str, torch.Tensor] | None = None
        patience_counter = 0
        ckpt_dir = Path(checkpoint_dir) if checkpoint_dir is not None else None
        if ckpt_dir is not None and is_rank0:
            ckpt_dir.mkdir(parents=True, exist_ok=True)

        cfg = ExperimentConfig(
            name=getattr(self.model, "name", self.model.__class__.__name__),
            seed=self.seed,
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=self.learning_rate,
            quantum_learning_rate=self.quantum_learning_rate,
            optimizer=self.optimizer_spec if isinstance(self.optimizer_spec, str) else self.optimizer_spec.__class__.__name__,
        )

        if self.scheduler is None and self.lr_scheduler_spec is not None:
            sched_name = self.lr_scheduler_spec.lower()
            steps_per_epoch = max(1, (len(train_loader) + self.grad_accum_steps - 1) // self.grad_accum_steps)
            total_steps = max(1, epochs * steps_per_epoch)
            if sched_name in ("cosine", "cosine_epoch"):
                self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                    self.optimizer.inner, T_max=max(1, epochs)
                )
                self._scheduler_per_step = False
            elif sched_name in ("cosine_warmup", "warmup_cosine"):
                warmup = max(1, int(0.05 * total_steps))
                def _lr_cos(step: int) -> float:
                    if step < warmup:
                        return float(step + 1) / float(warmup)
                    prog = min(1.0, float(step - warmup) / max(1, total_steps - warmup))
                    return 0.1 + 0.9 * 0.5 * (1.0 + float(np.cos(np.pi * prog)))
                self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer.inner, lr_lambda=_lr_cos)
                self._scheduler_per_step = True
            elif sched_name == "wsd":
                warmup = max(1, int(0.05 * total_steps))
                decay_start = max(warmup + 1, int(0.85 * total_steps))
                def _lr_wsd(step: int) -> float:
                    if step < warmup:
                        return float(step + 1) / float(warmup)
                    if step < decay_start:
                        return 1.0
                    prog = min(1.0, float(step - decay_start) / max(1, total_steps - decay_start))
                    return 0.1 + 0.9 * (1.0 - prog)
                self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer.inner, lr_lambda=_lr_wsd)
                self._scheduler_per_step = True
            else:
                raise ValueError(
                    f"Unsupported lr_scheduler '{self.lr_scheduler_spec}'. "
                    "Expected: None, cosine, cosine_epoch, cosine_warmup, wsd."
                )

        amp_torch_dtype = self.amp.compute_dtype

        budget_ctx = (
            memory_budget(self.memory_budget_mb)
            if self.memory_budget_mb is not None
            else torch.enable_grad()
        )
        with budget_ctx:
            for epoch in range(start_epoch, epochs + 1):
                t0 = time.perf_counter()
                q_before = self._snapshot_quantum()
                self.model.train()
                running_loss = 0.0
                n_samples = 0
                all_preds: list[np.ndarray] = []
                all_targets: list[np.ndarray] = []
                c_norms: list[float] = []
                q_norms: list[float] = []
                q_vars: list[float] = []
                bp_warn = False

                self.optimizer.zero_grad()
                num_batches = len(train_loader)
                for b_idx, (bx, by) in enumerate(train_loader):
                    bx = bx.to(self.device)
                    by = by.to(self.device)
                    if amp_torch_dtype is not None and self.amp is not None:
                        with self.amp.autocast():
                            logits = self.model(bx)
                            loss = self.loss_fn(logits, by)
                    else:
                        logits = self.model(bx)
                        loss = self.loss_fn(logits, by)
                    scaled_loss = loss / self.grad_accum_steps
                    if self.amp is not None:
                        self.amp.backward(scaled_loss)
                    else:
                        scaled_loss.backward()

                    should_step = ((b_idx + 1) % self.grad_accum_steps == 0) or (b_idx + 1 == num_batches)
                    if should_step:
                        if self.scaler is not None:
                            if self.amp is not None:
                                self.amp.clear_stale_fp16_grads(self.model)
                            self.scaler.unscale_(self.optimizer.inner)
                            stats = self.optimizer.step(scaler=self.scaler)
                            self.scaler.update()
                        else:
                            stats = self.optimizer.step()
                        if self.scheduler is not None and self._scheduler_per_step:
                            self.scheduler.step()
                        self.optimizer.zero_grad()
                        c_norms.append(stats["classical_grad_norm"])
                        q_norms.append(stats["quantum_grad_norm"])
                        q_vars.append(stats["quantum_grad_variance"])
                        bp_warn = bp_warn or bool(stats["barren_plateau_warning"])

                    bsz = int(by.shape[0])
                    running_loss += float(loss.item()) * bsz
                    n_samples += bsz
                    if self._is_classification:
                        if self._is_bce:
                            all_preds.append((logits.detach() > 0.0).long().reshape(-1).cpu().numpy())
                            all_targets.append((by.detach() > 0.5).long().reshape(-1).cpu().numpy())
                        elif logits.ndim >= 2:
                            all_preds.append(logits.detach().argmax(dim=-1).cpu().numpy())
                            all_targets.append(by.detach().cpu().numpy())

                if self.scheduler is not None and not self._scheduler_per_step:
                    self.scheduler.step()

                train_loss = running_loss / max(1, n_samples)
                train_acc: float | None = None
                if all_preds:
                    m = classification_metrics(np.concatenate(all_targets), np.concatenate(all_preds))
                    train_acc = m["accuracy"]

                val_loss: float | None = None
                val_acc: float | None = None
                val_f1: float | None = None
                if val_loader is not None:
                    ev = self.evaluate(val_loader)
                    val_loss = ev["loss"]
                    val_acc = ev.get("accuracy")
                    val_f1 = ev.get("macro_f1")

                q_delta = self._delta_quantum(q_before)
                wall_s = time.perf_counter() - t0
                metrics = EpochMetrics(
                    epoch=epoch,
                    train_loss=train_loss,
                    train_acc=train_acc,
                    val_loss=val_loss,
                    val_acc=val_acc,
                    val_macro_f1=val_f1,
                    classical_grad_norm=float(np.mean(c_norms)) if c_norms else 0.0,
                    quantum_grad_norm=float(np.mean(q_norms)) if q_norms else 0.0,
                    quantum_grad_variance=float(np.mean(q_vars)) if q_vars else 0.0,
                    barren_plateau_warning=bp_warn,
                    forward_circuits=int(q_delta["forward_circuits"]),
                    backward_circuits=int(q_delta["backward_circuits"]),
                    total_shots=int(q_delta["total_shots"]),
                    wall_time_s=wall_s,
                    quantum_time_s=float(q_delta["quantum_time_s"]),
                )
                self.history.append(metrics)
                self.telemetry.log("epoch", metrics.to_dict())

                if self.verbose and (epoch == 1 or epoch == epochs or epoch % self.log_interval == 0):
                    acc_s = f" | train_acc={train_acc:.3f}" if train_acc is not None else ""
                    val_s = f" | val_loss={val_loss:.4f} val_acc={val_acc:.3f}" if val_loss is not None and val_acc is not None else ""
                    self.logger.info(
                        "Epoch %d/%d | loss=%.4f%s%s | c_gn=%.3f q_gn=%.3f | circs=%d | %.2fs",
                        epoch,
                        epochs,
                        train_loss,
                        acc_s,
                        val_s,
                        metrics.classical_grad_norm,
                        metrics.quantum_grad_norm,
                        metrics.forward_circuits + metrics.backward_circuits,
                        wall_s,
                    )

                if ckpt_dir is not None and is_rank0:
                    save_checkpoint(
                        ckpt_dir / "last.bqckpt",
                        self.model,
                        optimizer=self.optimizer,
                        epoch=epoch,
                        metrics=metrics.to_dict(),
                        config=cfg,
                    )
                if val_loss is not None:
                    if val_loss < best_val_loss - 1e-6:
                        best_val_loss = val_loss
                        patience_counter = 0
                        if ckpt_dir is not None and is_rank0:
                            save_checkpoint(
                                ckpt_dir / "best.bqckpt",
                                self.model,
                                optimizer=self.optimizer,
                                epoch=epoch,
                                metrics=metrics.to_dict(),
                                config=cfg,
                            )
                        elif restore_best_weights:
                            best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
                    else:
                        patience_counter += 1
                        if early_stopping_patience is not None and patience_counter >= early_stopping_patience:
                            break

            if restore_best_weights:
                if ckpt_dir is not None and (ckpt_dir / "best.bqckpt").is_file():
                    load_checkpoint(ckpt_dir / "best.bqckpt", self.model, map_location=self.device)
                elif best_state is not None:
                    self.model.load_state_dict({k: v.to(device=self.device) for k, v in best_state.items()})

        return self.history

    @torch.no_grad()
    def evaluate(
        self,
        data: DataLoader | tuple[np.ndarray | torch.Tensor, np.ndarray | torch.Tensor],
        batch_size: int = 64,
    ) -> dict[str, float]:
        """Evaluate model loss and classification metrics on a dataset."""
        loader = to_dataloader(data, batch_size=batch_size, shuffle=False, seed=self.seed)
        if self.loss_fn is None:
            self._ensure_initialized(loader)
        assert self.loss_fn is not None

        self.model.eval()
        running_loss = 0.0
        n_samples = 0
        preds: list[np.ndarray] = []
        targets: list[np.ndarray] = []
        for bx, by in loader:
            bx = bx.to(self.device)
            by = by.to(self.device)
            out = self.model(bx)
            loss = self.loss_fn(out, by)
            bsz = int(by.shape[0])
            running_loss += float(loss.item()) * bsz
            n_samples += bsz
            if self._is_classification:
                if self._is_bce:
                    preds.append((out > 0.0).long().reshape(-1).cpu().numpy())
                    targets.append((by > 0.5).long().reshape(-1).cpu().numpy())
                elif out.ndim >= 2:
                    preds.append(out.argmax(dim=-1).cpu().numpy())
                    targets.append(by.cpu().numpy())

        metrics: dict[str, float] = {"loss": running_loss / max(1, n_samples)}
        if preds:
            metrics.update(classification_metrics(np.concatenate(targets), np.concatenate(preds)))
        return metrics

    @torch.no_grad()
    def predict(self, x: np.ndarray | torch.Tensor) -> np.ndarray:
        self.model.eval()
        t = x if isinstance(x, torch.Tensor) else torch.as_tensor(x)
        return self.model(t.to(self.device)).cpu().numpy()
