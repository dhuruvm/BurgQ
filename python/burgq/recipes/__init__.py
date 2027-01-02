"""Declarative Pydantic v2 YAML training recipes (v3.0 — real JSONL / HF streaming, zero fake data)."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field


class AdapterRecipe(BaseModel):
    model_config = ConfigDict(extra="forbid")
    mode: Literal["qlora_quantum", "lora", "dora", "rslora", "full"] = "qlora_quantum"
    target_modules: str = r".*(q_proj|v_proj)$"
    r: int = Field(default=8, gt=0)
    lora_alpha: float = Field(default=16.0, gt=0.0)
    quantum_qubits: int = Field(default=4, gt=0)
    quantum_layers: int = Field(default=1, gt=0)
    quantum_backend: str = "torch_simulator"


class ModelRecipe(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name_or_path: str = "burgq_tiny_lm"
    hidden_size: int = Field(default=64, gt=0)
    intermediate_size: int = Field(default=128, gt=0)
    num_hidden_layers: int = Field(default=2, gt=0)
    num_attention_heads: int = Field(default=4, gt=0)
    num_key_value_heads: int = Field(default=2, gt=0)
    max_seq_length: int = Field(default=256, gt=1)
    layer_types: str = "full"
    load_in_4bit: bool = False
    load_in_8bit: bool = False
    qubits: int = Field(default=4, gt=0)
    adapter: AdapterRecipe = Field(default_factory=AdapterRecipe)


class DataRecipe(BaseModel):
    model_config = ConfigDict(extra="forbid")
    path: str | None = None
    hf_dataset: str | None = None
    split: str = "train"
    prompt_field: str = "prompt"
    response_field: str = "response"
    chosen_field: str = "chosen"
    rejected_field: str = "rejected"
    desirable_field: str = "desirable"
    max_samples: int = Field(default=0, ge=0)


class TrainRecipe(BaseModel):
    model_config = ConfigDict(extra="forbid")
    epochs: int = Field(default=3, gt=0)
    batch_size: int = Field(default=16, gt=0)
    grad_accum_steps: int = Field(default=1, gt=0)
    learning_rate: float = Field(default=1e-3, gt=0.0)
    optimizer: str = "adamw"
    amp_dtype: str | None = None
    lr_scheduler: str | None = None
    device: str = "auto"
    memory_budget_mb: float | None = None
    checkpoint_dir: str | None = None


class DistributedRecipe(BaseModel):
    model_config = ConfigDict(extra="forbid")
    strategy: Literal["single", "ddp", "fsdp2", "deepspeed_zero2", "deepspeed_zero3"] = "single"
    context_parallel_size: int = 1
    tensor_parallel_size: int = 1


class RecipeConfig(BaseModel):
    """Strict schema-validated recipe driving end-to-end BURG Q v3 training jobs."""

    model_config = ConfigDict(extra="forbid")
    schema_version: int = 3
    recipe: Literal[
        "sft",
        "dpo",
        "grpo",
        "gspo",
        "kto",
        "vlm_sft",
        "causal_lm",
        "long_context",
        "hybrid_qnn",
        "vision_hybrid",
    ] = "hybrid_qnn"
    seed: int = 42
    model: ModelRecipe = Field(default_factory=ModelRecipe)
    data: DataRecipe = Field(default_factory=DataRecipe)
    train: TrainRecipe = Field(default_factory=TrainRecipe)
    distributed: DistributedRecipe = Field(default_factory=DistributedRecipe)
    export_formats: list[str] = Field(default_factory=list)


def _apply_override(data: dict[str, Any], expr: str) -> None:
    if "=" not in expr:
        raise ValueError(f"Invalid override '{expr}'. Expected dotted key=value.")
    key_path, raw_val = expr.split("=", 1)
    parts = [p.strip() for p in key_path.strip().split(".") if p.strip()]
    if not parts:
        raise ValueError(f"Invalid override '{expr}': empty key path.")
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


def _load_records(data_cfg: DataRecipe) -> list[dict[str, Any]]:
    """Load real training records from a local JSONL file or Hugging Face `datasets` hub."""
    records: list[dict[str, Any]] = []
    limit = int(data_cfg.max_samples) if data_cfg.max_samples and data_cfg.max_samples > 0 else 0

    if data_cfg.path is not None:
        p = Path(data_cfg.path)
        if not p.is_file():
            raise FileNotFoundError(f"Recipe dataset file not found: {p}")
        with open(p, encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                records.append(json.loads(s))
                if limit and len(records) >= limit:
                    break
        if not records:
            raise ValueError(f"Recipe dataset file '{p}' contained 0 JSONL records.")
        return records

    if data_cfg.hf_dataset is not None:
        try:
            from datasets import load_dataset  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "Loading `data.hf_dataset` requires `datasets`. Install with: pip install 'burgq[hf]'"
            ) from exc
        ds = load_dataset(data_cfg.hf_dataset, split=data_cfg.split, streaming=True)
        for row in ds:
            records.append(dict(row))
            if limit and len(records) >= limit:
                break
        if not records:
            raise ValueError(f"Hugging Face dataset '{data_cfg.hf_dataset}' ({data_cfg.split}) yielded 0 rows.")
        return records

    raise ValueError(
        "No dataset configured for text/post-training recipe. Set `data.path` (JSONL) or `data.hf_dataset` "
        "(BURG Q v3 forbids silent dummy-string training)."
    )


def _build_lm_and_adapter(cfg: RecipeConfig, vocab_size: int) -> Any:
    from burgq.llm import BurgQLMConfig, FastQuantumModel

    pretrained_path = Path(cfg.model.name_or_path)
    if cfg.model.name_or_path != "burgq_tiny_lm" and pretrained_path.exists():
        model, _ = FastQuantumModel.from_pretrained(
            pretrained_path,
            max_seq_length=cfg.model.max_seq_length,
            load_in_4bit=cfg.model.load_in_4bit,
            load_in_8bit=cfg.model.load_in_8bit,
            device=cfg.train.device,
        )
    else:
        lm_cfg = BurgQLMConfig(
            vocab_size=vocab_size,
            hidden_size=cfg.model.hidden_size,
            intermediate_size=cfg.model.intermediate_size,
            num_hidden_layers=cfg.model.num_hidden_layers,
            num_attention_heads=cfg.model.num_attention_heads,
            num_key_value_heads=cfg.model.num_key_value_heads,
            max_position_embeddings=cfg.model.max_seq_length,
            layer_types=cfg.model.layer_types,
        )
        model = FastQuantumModel.from_config(
            lm_cfg,
            load_in_4bit=cfg.model.load_in_4bit,
            load_in_8bit=cfg.model.load_in_8bit,
            device=cfg.train.device,
        )
    if cfg.model.adapter.mode != "full":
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
    return model


def run_recipe(
    recipe_or_path: RecipeConfig | str | Path,
    *,
    overrides: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Execute a declarative YAML recipe and return structured evaluation metrics."""
    if isinstance(recipe_or_path, RecipeConfig):
        if overrides:
            raw = recipe_or_path.model_dump()
            for ov in overrides:
                _apply_override(raw, ov)
            cfg = RecipeConfig.model_validate(raw)
        else:
            cfg = recipe_or_path
    else:
        cfg = load_recipe(recipe_or_path, overrides=overrides)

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
            amp_dtype=cfg.train.amp_dtype,
            lr_scheduler=cfg.train.lr_scheduler,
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
        trainer = bq.Trainer(
            model,
            optimizer=cfg.train.optimizer,
            learning_rate=cfg.train.learning_rate,
            device=cfg.train.device,
            amp_dtype=cfg.train.amp_dtype,
            lr_scheduler=cfg.train.lr_scheduler,
            seed=cfg.seed,
            verbose=False,
        )
        trainer.fit(tr, val_data=te, epochs=cfg.train.epochs, batch_size=cfg.train.batch_size)
        return {"recipe": cfg.recipe, "metrics": trainer.evaluate(te)}

    if cfg.recipe in ("sft", "causal_lm"):
        from burgq.data_pipeline import PackedSequenceDataset, SimpleByteTokenizer
        from burgq.posttrain import SFTTrainer

        records = _load_records(cfg.data)
        norm = [
            {
                "prompt": str(r.get(cfg.data.prompt_field, r.get("instruction", ""))),
                "response": str(r.get(cfg.data.response_field, r.get("output", r.get("text", "")))),
            }
            for r in records
        ]
        tok = SimpleByteTokenizer()
        model = _build_lm_and_adapter(cfg, tok.vocab_size)
        ds = PackedSequenceDataset(norm, tok, max_seq_length=cfg.model.max_seq_length)
        sft = SFTTrainer(
            model,
            ds,
            lr=cfg.train.learning_rate,
            batch_size=cfg.train.batch_size,
            grad_accum_steps=cfg.train.grad_accum_steps,
            amp_dtype=cfg.train.amp_dtype,
            memory_budget_mb=cfg.train.memory_budget_mb,
            device=cfg.train.device,
        )
        hist = sft.train(epochs=cfg.train.epochs)
        return {"recipe": cfg.recipe, "num_records": len(norm), "metrics": hist[-1] if hist else {}}

    if cfg.recipe == "dpo":
        from burgq.data_pipeline import SimpleByteTokenizer
        from burgq.posttrain import DPOTrainer

        records = _load_records(cfg.data)
        pairs = [
            {
                "prompt": str(r[cfg.data.prompt_field]),
                "chosen": str(r[cfg.data.chosen_field]),
                "rejected": str(r[cfg.data.rejected_field]),
            }
            for r in records
        ]
        tok = SimpleByteTokenizer()
        model = _build_lm_and_adapter(cfg, tok.vocab_size)
        dpo = DPOTrainer(model, tok, loss_type="dpo", lr=cfg.train.learning_rate, amp_dtype=cfg.train.amp_dtype, device=cfg.train.device)
        hist = dpo.train(pairs, epochs=cfg.train.epochs, batch_size=cfg.train.batch_size)
        return {"recipe": cfg.recipe, "num_records": len(pairs), "metrics": hist[-1] if hist else {}}

    if cfg.recipe == "kto":
        from burgq.data_pipeline import SimpleByteTokenizer
        from burgq.posttrain import KTOTrainer

        records = _load_records(cfg.data)
        items = [
            {
                "prompt": str(r[cfg.data.prompt_field]),
                "completion": str(r.get(cfg.data.response_field, r.get("completion", ""))),
                "desirable": bool(r[cfg.data.desirable_field]),
            }
            for r in records
        ]
        tok = SimpleByteTokenizer()
        model = _build_lm_and_adapter(cfg, tok.vocab_size)
        kto = KTOTrainer(model, tok, lr=cfg.train.learning_rate, amp_dtype=cfg.train.amp_dtype, device=cfg.train.device)
        hist = kto.train(items, epochs=cfg.train.epochs, batch_size=cfg.train.batch_size)
        return {"recipe": cfg.recipe, "num_records": len(items), "metrics": hist[-1] if hist else {}}

    if cfg.recipe in ("grpo", "gspo"):
        from burgq.data_pipeline import SimpleByteTokenizer
        from burgq.posttrain import GRPOTrainer, GSPOTrainer
        from burgq.verifiers import MathVerifier

        records = _load_records(cfg.data)
        prompts = [str(r[cfg.data.prompt_field]) for r in records]
        expected_map = {str(r[cfg.data.prompt_field]): str(r.get("answer", r.get(cfg.data.response_field, ""))) for r in records}
        mv = MathVerifier()

        def _reward(p: str, c: str) -> float:
            exp = expected_map.get(p, "")
            return float(mv.score(c, exp)) if exp else (1.0 if c.strip() else 0.0)

        tok = SimpleByteTokenizer()
        model = _build_lm_and_adapter(cfg, tok.vocab_size)
        cls = GSPOTrainer if cfg.recipe == "gspo" else GRPOTrainer
        rl = cls(model, tok, _reward, lr=cfg.train.learning_rate, amp_dtype=cfg.train.amp_dtype, device=cfg.train.device)
        hist = rl.train(prompts, epochs=cfg.train.epochs)
        return {"recipe": cfg.recipe, "num_records": len(prompts), "metrics": hist[-1] if hist else {}}

    raise ValueError(f"Recipe runner for '{cfg.recipe}' requires user-supplied multimodal/vision inputs via Python API.")


__all__ = [
    "AdapterRecipe",
    "DataRecipe",
    "DistributedRecipe",
    "ModelRecipe",
    "RecipeConfig",
    "TrainRecipe",
    "load_recipe",
    "run_recipe",
]
