"""Declarative Pydantic v2 YAML training recipes (NeMo-style `burgq train --recipe`)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field


class AdapterRecipe(BaseModel):
    model_config = ConfigDict(extra="forbid")
    mode: Literal["qlora_quantum", "lora", "dora", "full"] = "qlora_quantum"
    target_modules: str = r".*(q_proj|v_proj)$"
    r: int = 8
    lora_alpha: float = 16.0
    quantum_qubits: int = 4
    quantum_layers: int = 1
    quantum_backend: str = "torch_simulator"


class ModelRecipe(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name_or_path: str = "burgq_tiny_lm"
    hidden_size: int = 64
    intermediate_size: int = 128
    num_hidden_layers: int = 2
    num_attention_heads: int = 4
    num_key_value_heads: int = 2
    max_seq_length: int = 256
    load_in_4bit: bool = False
    load_in_8bit: bool = False
    qubits: int = 4
    adapter: AdapterRecipe = Field(default_factory=AdapterRecipe)


class TrainRecipe(BaseModel):
    model_config = ConfigDict(extra="forbid")
    epochs: int = 3
    batch_size: int = 16
    grad_accum_steps: int = 1
    learning_rate: float = 1e-3
    optimizer: str = "adamw"
    device: str = "auto"
    memory_budget_mb: float | None = None
    checkpoint_dir: str | None = None


class DistributedRecipe(BaseModel):
    model_config = ConfigDict(extra="forbid")
    strategy: Literal["single", "ddp", "fsdp2", "deepspeed_zero2", "deepspeed_zero3"] = "single"
    context_parallel_size: int = 1
    tensor_parallel_size: int = 1


class RecipeConfig(BaseModel):
    """Strict schema-validated recipe driving end-to-end BURG Q training jobs."""

    model_config = ConfigDict(extra="forbid")
    schema_version: int = 2
    recipe: Literal["sft", "dpo", "grpo", "kto", "causal_lm", "long_context", "hybrid_qnn", "vision_hybrid"] = "hybrid_qnn"
    seed: int = 42
    model: ModelRecipe = Field(default_factory=ModelRecipe)
    train: TrainRecipe = Field(default_factory=TrainRecipe)
    distributed: DistributedRecipe = Field(default_factory=DistributedRecipe)
    export_formats: list[str] = Field(default_factory=list)


def _apply_override(data: dict[str, Any], expr: str) -> None:
    if "=" not in expr:
        raise ValueError(f"Invalid override '{expr}'. Expected dotted key=value.")
    key_path, raw_val = expr.split("=", 1)
    parts = [p.strip() for p in key_path.strip().split(".") if p.strip()]
    cur: dict[str, Any] = data
    for p in parts[:-1]:
        if p not in cur or not isinstance(cur[p], dict):
            cur[p] = {}
        cur = cur[p]
    cur[parts[-1]] = yaml.safe_load(raw_val)


def load_recipe(path: str | Path, *, overrides: Sequence[str] | None = None) -> RecipeConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Recipe file '{path}' must contain a YAML mapping.")
    for ov in overrides or ():
        _apply_override(raw, ov)
    return RecipeConfig.model_validate(raw)


def run_recipe(
    recipe_or_path: RecipeConfig | str | Path,
    *,
    overrides: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Execute a declarative YAML recipe and return structured evaluation metrics."""
    cfg = load_recipe(recipe_or_path, overrides=overrides) if not isinstance(recipe_or_path, RecipeConfig) else recipe_or_path

    if cfg.recipe == "hybrid_qnn":
        import burgq as bq

        tr, te = bq.data.make_quantum_moons(n_samples=160, noise=0.12, seed=cfg.seed)
        model = bq.HybridModel(
            classical=bq.layers.Dense(cfg.model.qubits, in_features=2, activation="tanh"),
            quantum=bq.layers.QuantumLayer(
                qubits=cfg.model.qubits,
                circuit="variational",
                n_layers=cfg.model.adapter.quantum_layers,
                backend=cfg.model.adapter.quantum_backend,
                seed=cfg.seed,
            ),
            output=bq.layers.Dense(2, in_features=cfg.model.qubits),
        )
        trainer = bq.Trainer(
            model,
            optimizer=cfg.train.optimizer,
            learning_rate=cfg.train.learning_rate,
            device=cfg.train.device,
            memory_budget_mb=cfg.train.memory_budget_mb,
            seed=cfg.seed,
            verbose=False,
        )
        trainer.fit(tr, val_data=te, epochs=cfg.train.epochs, batch_size=cfg.train.batch_size, checkpoint_dir=cfg.train.checkpoint_dir)
        return {"recipe": cfg.recipe, "metrics": trainer.evaluate(te)}

    if cfg.recipe == "long_context":
        import burgq as bq

        tr, te = bq.data.make_long_context_recall_dataset(n_samples=160, seq_len=128, vocab_size=16, seed=cfg.seed)
        model = bq.LongContextQuantumTransformer(
            vocab_size=16,
            d_model=24,
            window_size=16,
            qubits=cfg.model.qubits,
            backend=cfg.model.adapter.quantum_backend,
            activation_checkpointing=False,
            seed=cfg.seed,
        )
        trainer = bq.Trainer(model, optimizer=cfg.train.optimizer, learning_rate=cfg.train.learning_rate, device=cfg.train.device, seed=cfg.seed, verbose=False)
        trainer.fit(tr, val_data=te, epochs=cfg.train.epochs, batch_size=cfg.train.batch_size)
        return {"recipe": cfg.recipe, "metrics": trainer.evaluate(te)}

    if cfg.recipe in ("sft", "causal_lm"):
        from burgq.data_pipeline import PackedSequenceDataset, SimpleByteTokenizer
        from burgq.llm import BurgQLMConfig, FastQuantumModel
        from burgq.posttrain import SFTTrainer

        tok = SimpleByteTokenizer()
        lm_cfg = BurgQLMConfig(
            vocab_size=tok.vocab_size,
            hidden_size=cfg.model.hidden_size,
            intermediate_size=cfg.model.intermediate_size,
            num_hidden_layers=cfg.model.num_hidden_layers,
            num_attention_heads=cfg.model.num_attention_heads,
            num_key_value_heads=cfg.model.num_key_value_heads,
            max_position_embeddings=cfg.model.max_seq_length,
        )
        model = FastQuantumModel.from_config(
            lm_cfg,
            load_in_4bit=cfg.model.load_in_4bit,
            load_in_8bit=cfg.model.load_in_8bit,
            device=cfg.train.device,
        )
        model = FastQuantumModel.get_peft_model(
            model,
            mode=cfg.model.adapter.mode,
            r=cfg.model.adapter.r,
            lora_alpha=cfg.model.adapter.lora_alpha,
            target_modules=cfg.model.adapter.target_modules,
            quantum_qubits=cfg.model.adapter.quantum_qubits,
            quantum_layers=cfg.model.adapter.quantum_layers,
            quantum_backend=cfg.model.adapter.quantum_backend,
            seed=cfg.seed,
        )
        ds = PackedSequenceDataset(
            [{"prompt": "Explain qubits:", "response": "Qubits are quantum bits supporting superposition and entanglement."}] * 8,
            tok,
            max_seq_length=min(cfg.model.max_seq_length, 64),
        )
        sft = SFTTrainer(model, ds, lr=cfg.train.learning_rate, batch_size=cfg.train.batch_size, device=cfg.train.device)
        hist = sft.train(epochs=cfg.train.epochs)
        return {"recipe": cfg.recipe, "metrics": hist[-1] if hist else {}}

    raise ValueError(f"Recipe runner for '{cfg.recipe}' requires user-supplied dataset/reward callback via Python API.")


__all__ = ["AdapterRecipe", "DistributedRecipe", "ModelRecipe", "RecipeConfig", "TrainRecipe", "load_recipe", "run_recipe"]
