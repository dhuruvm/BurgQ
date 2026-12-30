"""From-scratch RTX 5050 CUDA trainer for Burg Mantis (46M) using BURG Q v2.0.0.

Architecture (no pretrained base model — 100% trained from random init):
  - BurgQCausalLM (Llama/Qwen-style: RoPE, GQA, RMSNorm, SwiGLU, SDPA, Tied Embeddings)
  - 12 layers, hidden=512, intermediate=1536, heads=8, kv_heads=4, vocab=16384 (~46M params)
  - Custom 16,384-vocab Byte-Level BPE tokenizer trained on EN/HI/Hinglish/Maths/Code/Web-Tools
  - Stage 1: Full-corpus multilingual causal LM pretraining (bf16 + gradient checkpointing + fused AdamW)
  - Stage 2: Assistant-masked SFT across Chat, Hindi, Hinglish, Maths, Coding, and Tool-Calling/Web Research
  - Stage 3: SafeTensors + GGUF v3 (q8_0) export + optional BURG Q QuantumLoRA adapter pass
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any

# Save Burg Mantis model, checkpoints, logs, and HF caches on F:\BurgMantis
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

DEFAULT_RUN_DIR = Path(r"F:\BurgMantis")
os.environ.setdefault("HF_HOME", r"F:\BurgMantis\.cache\hf")
os.environ.setdefault("HF_DATASETS_CACHE", r"F:\BurgMantis\.cache\hf\datasets")
os.environ.setdefault("TEMP", r"F:\BurgMantis\.tmp")
os.environ.setdefault("TMP", r"F:\BurgMantis\.tmp")
_TOKEN_FILE = Path(r"F:\BurgMantis\.cache\hf\token")
if "HF_TOKEN" not in os.environ and _TOKEN_FILE.is_file():
    _tok_val = _TOKEN_FILE.read_text(encoding="utf-8").strip()
    if _tok_val:
        os.environ["HF_TOKEN"] = _tok_val

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch

from burgq.data_pipeline import BurgQBPETokenizer
from burgq.export import load_safetensors
from burgq.llm import BurgQCausalLM, BurgQLMConfig, FastQuantumModel
from burgq.observability import MetricsRegistry
from datasets_hf import SYSTEM_PROMPT, build_corpus

PROBE_PROMPTS: list[tuple[str, str]] = [
    ("english", f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\nExplain photosynthesis in two simple sentences.<|im_end|>\n<|im_start|>assistant\n"),
    ("hindi", f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\nभारत की राजधानी क्या है और इसके बारे में दो वाक्य लिखो।<|im_end|>\n<|im_start|>assistant\n"),
    ("hinglish", f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\nBhai, Python seekhne ke liye best 3 tips batao.<|im_end|>\n<|im_start|>assistant\n"),
    ("maths", f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\nIf a train travels 120 km in 2 hours, what is its average speed?<|im_end|>\n<|im_start|>assistant\n"),
    ("coding", f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\nWrite a Python function to check if a number is prime.<|im_end|>\n<|im_start|>assistant\n"),
    ("web_tools", f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\nSearch the web for the latest Python release version.<|im_end|>\n<|im_start|>assistant\n"),
]


class DualLogger:
    """Writes timestamped log lines to both stdout and train.log."""

    def __init__(self, log_path: Path) -> None:
        self.log_path = log_path
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, msg: str) -> None:
        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{ts}] {msg}"
        print(line, flush=True)
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")


def _safe_num(val: str, as_int: bool = False) -> float | int | str:
    v = val.strip()
    if not v or "N/A" in v.upper():
        return "N/A"
    try:
        f = float(v)
        return int(f) if as_int else round(f, 1)
    except ValueError:
        return "N/A"


def query_nvidia_smi() -> dict[str, Any]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,temperature.gpu,power.draw,power.limit,memory.used,memory.total,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
            stderr=subprocess.DEVNULL,
        ).strip()
        if not out:
            return {}
        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        return {
            "name": parts[0],
            "temp_c": _safe_num(parts[1]),
            "power_w": _safe_num(parts[2]),
            "power_limit_w": _safe_num(parts[3]),
            "vram_used_mib": _safe_num(parts[4], as_int=True),
            "vram_total_mib": _safe_num(parts[5], as_int=True),
            "util_pct": _safe_num(parts[6], as_int=True),
        }
    except Exception:
        return {}


def atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    payload = json.dumps(data, indent=2, ensure_ascii=False)
    tmp.write_text(payload, encoding="utf-8")
    for attempt in range(8):
        try:
            os.replace(tmp, path)
            return
        except OSError:
            time.sleep(0.025 * (attempt + 1))
    # Fallback overwrite if reader still holds handle
    try:
        path.write_text(payload, encoding="utf-8")
    except OSError:
        pass
    finally:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass


def build_memmap_tokens(
    jsonl_path: Path,
    bin_path: Path,
    tokenizer: BurgQBPETokenizer,
    logger: DualLogger,
    *,
    rebuild: bool = False,
) -> np.memmap:
    if not rebuild and bin_path.is_file() and bin_path.stat().st_size > 4096:
        arr = np.memmap(bin_path, dtype=np.uint16, mode="r")
        logger.log(f"[PACK] Reusing {bin_path.name}: {len(arr):,} tokens")
        return arr

    logger.log(f"[PACK] Tokenizing {jsonl_path.name} -> {bin_path.name}...")
    eos_id = tokenizer.eos_token_id
    buf: list[int] = []
    n_docs = 0
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            txt = obj.get("text") or (obj.get("prompt", "") + obj.get("response", ""))
            ids = tokenizer.encode(txt, add_bos=True, add_eos=True)
            if not ids or ids[-1] != eos_id:
                ids.append(eos_id)
            buf.extend(ids)
            n_docs += 1
    arr_np = np.asarray(buf, dtype=np.uint16)
    arr_np.tofile(bin_path)
    logger.log(f"[PACK] Wrote {len(arr_np):,} tokens from {n_docs:,} docs ({bin_path.stat().st_size / 1e6:.1f} MB)")
    return np.memmap(bin_path, dtype=np.uint16, mode="r")


def load_sft_packed(
    jsonl_path: Path,
    tokenizer: BurgQBPETokenizer,
    seq_len: int,
    logger: DualLogger,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Packs `(prompt, response)` pairs into fixed `seq_len` arrays with `-100` prompt masking."""
    pad_id = tokenizer.pad_token_id
    eos_id = tokenizer.eos_token_id
    stream_i: list[int] = []
    stream_l: list[int] = []
    n_samples = 0
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            p_ids = tokenizer.encode(obj.get("prompt", ""), add_bos=True, add_eos=False)
            r_ids = tokenizer.encode(obj.get("response", ""), add_bos=False, add_eos=True)
            if not r_ids or r_ids[-1] != eos_id:
                r_ids.append(eos_id)
            # Cap single sample to seq_len so huge items don't drop assistant targets
            if len(p_ids) + len(r_ids) > seq_len:
                keep_r = min(len(r_ids), max(64, seq_len // 2))
                r_ids = r_ids[:keep_r]
                keep_p = seq_len - len(r_ids)
                p_ids = p_ids[-keep_p:] if keep_p > 0 else []
            stream_i.extend(p_ids + r_ids)
            stream_l.extend([-100] * len(p_ids) + r_ids)
            n_samples += 1

    blocks: list[tuple[np.ndarray, np.ndarray]] = []
    for start in range(0, len(stream_i) - seq_len, seq_len):
        xi = np.asarray(stream_i[start : start + seq_len], dtype=np.int64)
        xl = np.asarray(stream_l[start : start + seq_len], dtype=np.int64)
        if np.any(xl[1:] != -100):
            blocks.append((xi, xl))
    # Ensure final tail block isn't wasted if valid
    if not blocks and len(stream_i) > 2:
        rem = seq_len - len(stream_i)
        xi = np.asarray(stream_i + [pad_id] * rem, dtype=np.int64)
        xl = np.asarray(stream_l + [-100] * rem, dtype=np.int64)
        blocks.append((xi, xl))
    logger.log(f"[SFT] Packed {n_samples:,} samples into {len(blocks):,} blocks (seq_len={seq_len})")
    return blocks


def cosine_lr(step: int, total_steps: int, warmup_steps: int, max_lr: float, min_lr: float) -> float:
    if step < warmup_steps:
        return max_lr * (step + 1) / max(1, warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, progress))
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def sample_pretrain_batch(
    tokens: np.memmap,
    batch_size: int,
    seq_len: int,
    rng: np.random.Generator,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    max_start = len(tokens) - seq_len - 1
    starts = rng.integers(0, max_start, size=batch_size)
    arr = np.stack([tokens[s : s + seq_len] for s in starts]).astype(np.int64)
    t = torch.from_numpy(arr).to(device=device, non_blocking=(device.type == "cuda"))
    return t, t


@torch.no_grad()
def evaluate_loss(
    model: BurgQCausalLM,
    val_tokens: np.memmap,
    batch_size: int,
    seq_len: int,
    device: torch.device,
    *,
    num_batches: int = 16,
    use_bf16: bool = True,
) -> float:
    model.eval()
    rng = np.random.default_rng(12345)
    losses: list[float] = []
    max_start = max(1, len(val_tokens) - seq_len - 1)
    for _ in range(num_batches):
        starts = rng.integers(0, max_start, size=batch_size)
        arr = np.stack([val_tokens[s : s + seq_len] for s in starts]).astype(np.int64)
        t = torch.from_numpy(arr).to(device=device)
        if use_bf16 and device.type == "cuda":
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(t, labels=t)
        else:
            out = model(t, labels=t)
        losses.append(float(out["loss"].item()))
    model.train()
    return sum(losses) / max(1, len(losses))


@torch.no_grad()
def run_probes(
    model: BurgQCausalLM,
    tokenizer: BurgQBPETokenizer,
    device: torch.device,
    stage: str,
    global_step: int,
    samples_path: Path,
) -> None:
    model.eval()
    im_end = tokenizer.token_to_id("<|im_end|>")
    stop_ids = [tokenizer.eos_token_id] + ([int(im_end)] if im_end is not None else [])
    results: dict[str, str] = {}
    for domain, prompt in PROBE_PROMPTS:
        p_ids = tokenizer.encode(prompt, add_bos=True, add_eos=False)
        inp = torch.tensor([p_ids], dtype=torch.long, device=device)
        gen = model.generate(
            inp,
            max_new_tokens=64,
            temperature=0.6,
            top_p=0.9,
            repetition_penalty=1.1,
            eos_token_id=tokenizer.eos_token_id,
            stop_token_ids=stop_ids,
        )
        reply = tokenizer.decode(gen[0, len(p_ids) :].tolist(), skip_special_tokens=True).strip()
        results[domain] = reply[:300]
    rec = {"ts": time.time(), "stage": stage, "step": global_step, "samples": results}
    with open(samples_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    model.train()


def save_checkpoint(
    ckpt_dir: Path,
    model: BurgQCausalLM,
    optimizer: torch.optim.Optimizer,
    tokenizer_path: Path,
    state_meta: dict[str, Any],
) -> None:
    tmp_dir = ckpt_dir.with_name(ckpt_dir.name + "_tmp")
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained_safetensors(tmp_dir)
    if tokenizer_path.is_file():
        shutil.copy2(tokenizer_path, tmp_dir / "tokenizer.json")
    torch.save({"optimizer": optimizer.state_dict(), "meta": state_meta}, tmp_dir / "trainer_state.pt")
    if ckpt_dir.exists():
        old_dir = ckpt_dir.with_name(ckpt_dir.name + "_old")
        if old_dir.exists():
            shutil.rmtree(old_dir, ignore_errors=True)
        for attempt in range(8):
            try:
                os.replace(ckpt_dir, old_dir)
                break
            except OSError:
                time.sleep(0.05 * (attempt + 1))
        os.replace(tmp_dir, ckpt_dir)
        shutil.rmtree(old_dir, ignore_errors=True)
    else:
        os.replace(tmp_dir, ckpt_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Burg Mantis (46M) from scratch on RTX 5050 CUDA.")
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--micro-batch-size", type=int, default=8)
    parser.add_argument("--grad-accum-steps", type=int, default=4)
    parser.add_argument("--stage1-steps", type=int, default=4000)
    parser.add_argument("--stage2-steps", type=int, default=1500)
    parser.add_argument("--stage1-lr", type=float, default=6e-4)
    parser.add_argument("--stage2-lr", type=float, default=1.5e-4)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--data-scale", type=float, default=1.0)
    parser.add_argument("--vocab-size", type=int, default=16384)
    parser.add_argument("--rebuild-data", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--quantum-lora", action="store_true")
    args = parser.parse_args()

    run_dir: Path = args.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_root = run_dir / "checkpoints"
    ckpt_latest = ckpt_root / "latest"
    ckpt_best = ckpt_root / "best"
    ckpt_final = ckpt_root / "final"
    data_dir = run_dir / "data"
    tok_path = run_dir / "tokenizer" / "tokenizer.json"
    status_path = run_dir / "status.json"
    metrics_path = run_dir / "metrics.jsonl"
    prom_path = run_dir / "metrics.prom"
    samples_path = run_dir / "samples.jsonl"
    logger = DualLogger(run_dir / "train.log")
    registry = MetricsRegistry(jsonl_path=metrics_path)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    logger.log("=" * 68)
    logger.log("BURG Q v2.0.0 — Burg Mantis (46M) From-Scratch Training Pipeline")
    logger.log(f"Model Save Dir (F: Drive): {run_dir}")
    logger.log(f"Device: {device} | bf16={use_bf16} | PID={os.getpid()}")
    if device.type == "cuda":
        logger.log(f"GPU: {torch.cuda.get_device_name(0)} ({torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB)")
    logger.log("=" * 68)

    # Mark preparing status immediately so live monitor displays progress during HF streaming.
    atomic_write_json(status_path, {
        "model_name": "Burg Mantis",
        "pid": os.getpid(),
        "state": "PREPARING_DATA",
        "stage": "data_prep",
        "step": 0,
        "total_steps": args.stage1_steps + args.stage2_steps,
        "loss": None,
        "val_loss": None,
        "best_val_loss": None,
        "ppl": None,
        "lr": 0.0,
        "tokens_seen": 0,
        "tokens_per_sec": 0.0,
        "eta_seconds": None,
        "device": str(device),
        "gpu": query_nvidia_smi(),
        "latest_checkpoint": None,
        "updated_at": time.time(),
    })

    # Step 1: Stream & build balanced pure HF corpus + custom 16,384-vocab BPE tokenizer
    manifest = build_corpus(
        run_dir,
        vocab_size=args.vocab_size,
        scale=args.data_scale,
        rebuild=args.rebuild_data,
    )
    tokenizer = BurgQBPETokenizer.from_file(tok_path)
    pt_tokens = build_memmap_tokens(
        data_dir / "pretrain.jsonl", data_dir / "pretrain_tokens.bin", tokenizer, logger, rebuild=args.rebuild_data
    )
    val_tokens = build_memmap_tokens(
        data_dir / "val.jsonl", data_dir / "val_tokens.bin", tokenizer, logger, rebuild=args.rebuild_data
    )
    sft_blocks = load_sft_packed(data_dir / "sft.jsonl", tokenizer, args.seq_len, logger)
    logger.log(f"[DATA] Ready | vocab={tokenizer.vocab_size} | pretrain_domains={manifest.get('pretrain_domains')}")

    # Step 2: Build BurgQ-Omni-46M from scratch (zero base model!)
    cfg = BurgQLMConfig(
        vocab_size=tokenizer.vocab_size,
        hidden_size=512,
        intermediate_size=1536,
        num_hidden_layers=12,
        num_attention_heads=8,
        num_key_value_heads=4,
        max_position_embeddings=max(1024, args.seq_len),
        tie_word_embeddings=True,
        use_chunked_ce=True,
        ce_chunk_size=256,
        gradient_checkpointing=True,
    )
    model = FastQuantumModel.from_config(cfg, device=device)
    n_params = sum(p.numel() for p in model.parameters())
    logger.log(f"[MODEL] Initialized Burg Mantis from scratch: {n_params / 1e6:.2f}M parameters (no base model)")

    fused_ok = device.type == "cuda"
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.stage1_lr,
        betas=(0.9, 0.95),
        weight_decay=0.1,
        fused=fused_ok,
    )

    stage = "stage1_pretrain"
    stage_step = 0
    tokens_seen = 0
    best_val_loss = float("inf")
    last_val_loss: float | None = None
    last_loss: float | None = None

    # Auto-resume if checkpoint exists
    if not args.no_resume and (ckpt_latest / "model.safetensors").is_file() and (ckpt_latest / "trainer_state.pt").is_file():
        logger.log(f"[RESUME] Loading checkpoint from {ckpt_latest}...")
        sd, _ = load_safetensors(ckpt_latest / "model.safetensors", as_torch=True, device=str(device))
        model.load_state_dict(sd, strict=False)
        ts = torch.load(ckpt_latest / "trainer_state.pt", map_location=device, weights_only=False)
        optimizer.load_state_dict(ts["optimizer"])
        meta = ts.get("meta", {})
        stage = str(meta.get("stage", "stage1_pretrain"))
        stage_step = int(meta.get("stage_step", 0))
        tokens_seen = int(meta.get("tokens_seen", 0))
        best_val_loss = float(meta.get("best_val_loss", float("inf")))
        last_val_loss = meta.get("last_val_loss")
        logger.log(f"[RESUME] Resumed at {stage} step={stage_step} tokens_seen={tokens_seen:,} best_val={best_val_loss:.4f}")

    total_all_steps = args.stage1_steps + args.stage2_steps
    tok_per_step = args.micro_batch_size * args.grad_accum_steps * args.seq_len
    rng_np = np.random.default_rng(42 + stage_step)
    rng_py = random.Random(42 + stage_step)
    train_start_t = time.perf_counter()
    session_tokens = 0
    ema_tps = 0.0

    def _emit_status(cur_state: str, cur_stage: str, g_step: int, lr_val: float) -> None:
        rem = max(0, total_all_steps - g_step)
        eta = (rem * tok_per_step / ema_tps) if ema_tps > 1.0 else None
        atomic_write_json(status_path, {
            "model_name": "Burg Mantis",
            "pid": os.getpid(),
            "state": cur_state,
            "stage": cur_stage,
            "step": g_step,
            "total_steps": total_all_steps,
            "loss": round(last_loss, 5) if last_loss is not None else None,
            "val_loss": round(last_val_loss, 5) if last_val_loss is not None else None,
            "best_val_loss": round(best_val_loss, 5) if math.isfinite(best_val_loss) else None,
            "ppl": round(math.exp(min(20.0, last_val_loss if last_val_loss is not None else (last_loss or 20.0))), 2)
            if (last_val_loss is not None or last_loss is not None) else None,
            "lr": lr_val,
            "tokens_seen": tokens_seen,
            "tokens_per_sec": round(ema_tps, 1),
            "eta_seconds": round(eta, 1) if eta is not None else None,
            "params_m": round(n_params / 1e6, 2),
            "device": str(device),
            "gpu": query_nvidia_smi(),
            "latest_checkpoint": str(ckpt_latest) if ckpt_latest.exists() else None,
            "updated_at": time.time(),
        })

    # --- STAGE 1: PRETRAINING ---
    if stage == "stage1_pretrain":
        logger.log(f"[STAGE 1] Pretraining for {args.stage1_steps} steps ({tok_per_step:,} tok/step)")
        model.train()
        warmup = min(200, max(10, args.stage1_steps // 10))
        while stage_step < args.stage1_steps:
            t_step0 = time.perf_counter()
            lr_now = cosine_lr(stage_step, args.stage1_steps, warmup, args.stage1_lr, args.stage1_lr * 0.1)
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now
            optimizer.zero_grad(set_to_none=True)
            step_loss = 0.0
            for _ in range(args.grad_accum_steps):
                x, y = sample_pretrain_batch(pt_tokens, args.micro_batch_size, args.seq_len, rng_np, device)
                if use_bf16:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        loss = model(x, labels=y)["loss"]
                else:
                    loss = model(x, labels=y)["loss"]
                (loss / args.grad_accum_steps).backward()
                step_loss += float(loss.item()) / args.grad_accum_steps

            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
            optimizer.step()

            stage_step += 1
            tokens_seen += tok_per_step
            session_tokens += tok_per_step
            last_loss = step_loss
            dt = max(1e-6, time.perf_counter() - t_step0)
            inst_tps = tok_per_step / dt
            ema_tps = inst_tps if ema_tps <= 0.0 else (0.9 * ema_tps + 0.1 * inst_tps)
            g_step = stage_step

            if g_step == 1 or g_step % 5 == 0:
                _emit_status("RUNNING", "stage1_pretrain", g_step, lr_now)
            if g_step == 1 or g_step % 10 == 0:
                registry.set_gauge("train_loss", step_loss)
                registry.set_gauge("train_lr", lr_now)
                registry.set_gauge("tokens_per_sec", ema_tps)
                registry.set_gauge("grad_norm", grad_norm)
                prom_path.write_text(registry.render_prometheus(), encoding="utf-8")
                logger.log(
                    f"[S1 {g_step:4d}/{args.stage1_steps}] loss={step_loss:.4f} ppl={math.exp(min(20.0, step_loss)):.1f} "
                    f"lr={lr_now:.2e} gn={grad_norm:.2f} tps={ema_tps:,.0f} tok={tokens_seen/1e6:.2f}M"
                )

            do_ckpt = (g_step == 50) or (g_step % args.eval_every == 0) or (g_step == args.stage1_steps)
            if do_ckpt:
                vloss = evaluate_loss(model, val_tokens, args.micro_batch_size, args.seq_len, device, use_bf16=use_bf16)
                last_val_loss = vloss
                registry.set_gauge("val_loss", vloss)
                meta = {
                    "stage": "stage1_pretrain",
                    "stage_step": stage_step,
                    "tokens_seen": tokens_seen,
                    "best_val_loss": min(best_val_loss, vloss),
                    "last_val_loss": vloss,
                }
                save_checkpoint(ckpt_latest, model, optimizer, tok_path, meta)
                if vloss < best_val_loss:
                    best_val_loss = vloss
                    save_checkpoint(ckpt_best, model, optimizer, tok_path, meta)
                    logger.log(f"[BEST] New best val_loss={best_val_loss:.4f} (ppl={math.exp(min(20.0, best_val_loss)):.1f})")
                run_probes(model, tokenizer, device, "stage1_pretrain", g_step, samples_path)
                _emit_status("RUNNING", "stage1_pretrain", g_step, lr_now)
                logger.log(f"[EVAL S1 {g_step}] val_loss={vloss:.4f} ppl={math.exp(min(20.0, vloss)):.1f} | saved latest")

        stage = "stage2_sft"
        stage_step = 0
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=args.stage2_lr,
            betas=(0.9, 0.95),
            weight_decay=0.05,
            fused=fused_ok,
        )

    # --- STAGE 2: SUPERVISED FINE-TUNING (Chat + Hindi + Hinglish + Maths + Code + Web Tools) ---
    if stage == "stage2_sft" and args.stage2_steps > 0 and sft_blocks:
        logger.log(f"[STAGE 2] Unified SFT for {args.stage2_steps} steps on {len(sft_blocks):,} packed blocks")
        model.train()
        warmup2 = min(100, max(5, args.stage2_steps // 10))
        while stage_step < args.stage2_steps:
            t_step0 = time.perf_counter()
            lr_now = cosine_lr(stage_step, args.stage2_steps, warmup2, args.stage2_lr, args.stage2_lr * 0.1)
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now
            optimizer.zero_grad(set_to_none=True)
            step_loss = 0.0
            for _ in range(args.grad_accum_steps):
                picks = [sft_blocks[rng_py.randrange(len(sft_blocks))] for _ in range(args.micro_batch_size)]
                x = torch.from_numpy(np.stack([p[0] for p in picks])).to(device=device)
                y = torch.from_numpy(np.stack([p[1] for p in picks])).to(device=device)
                if use_bf16:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        loss = model(x, labels=y)["loss"]
                else:
                    loss = model(x, labels=y)["loss"]
                (loss / args.grad_accum_steps).backward()
                step_loss += float(loss.item()) / args.grad_accum_steps

            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
            optimizer.step()

            stage_step += 1
            tokens_seen += tok_per_step
            last_loss = step_loss
            dt = max(1e-6, time.perf_counter() - t_step0)
            inst_tps = tok_per_step / dt
            ema_tps = inst_tps if ema_tps <= 0.0 else (0.9 * ema_tps + 0.1 * inst_tps)
            g_step = args.stage1_steps + stage_step

            if stage_step == 1 or stage_step % 5 == 0:
                _emit_status("RUNNING", "stage2_sft", g_step, lr_now)
            if stage_step == 1 or stage_step % 10 == 0:
                registry.set_gauge("sft_loss", step_loss)
                registry.set_gauge("train_lr", lr_now)
                registry.set_gauge("tokens_per_sec", ema_tps)
                prom_path.write_text(registry.render_prometheus(), encoding="utf-8")
                logger.log(
                    f"[S2 {stage_step:4d}/{args.stage2_steps}] loss={step_loss:.4f} "
                    f"lr={lr_now:.2e} gn={grad_norm:.2f} tps={ema_tps:,.0f} tok={tokens_seen/1e6:.2f}M"
                )

            do_ckpt = (stage_step % args.eval_every == 0) or (stage_step == args.stage2_steps)
            if do_ckpt:
                vloss = evaluate_loss(model, val_tokens, args.micro_batch_size, args.seq_len, device, use_bf16=use_bf16)
                last_val_loss = vloss
                meta = {
                    "stage": "stage2_sft",
                    "stage_step": stage_step,
                    "tokens_seen": tokens_seen,
                    "best_val_loss": min(best_val_loss, vloss),
                    "last_val_loss": vloss,
                }
                save_checkpoint(ckpt_latest, model, optimizer, tok_path, meta)
                if vloss < best_val_loss:
                    best_val_loss = vloss
                    save_checkpoint(ckpt_best, model, optimizer, tok_path, meta)
                run_probes(model, tokenizer, device, "stage2_sft", g_step, samples_path)
                _emit_status("RUNNING", "stage2_sft", g_step, lr_now)
                logger.log(f"[EVAL S2 {stage_step}] val_loss={vloss:.4f} | saved latest")

    # --- STAGE 3: FINAL EXPORT (SafeTensors + GGUF q8_0 + Optional QuantumLoRA) ---
    logger.log("[STAGE 3] Exporting final SafeTensors + GGUF v3 (q8_0)...")
    ckpt_final.mkdir(parents=True, exist_ok=True)
    model.save_pretrained_safetensors(ckpt_final)
    if tok_path.is_file():
        shutil.copy2(tok_path, ckpt_final / "tokenizer.json")
    gguf_path = ckpt_final / "burg-mantis-46m-q8_0.gguf"
    try:
        FastQuantumModel.save_pretrained_gguf(model, gguf_path, quantization="q8_0")
        logger.log(f"[EXPORT] Wrote GGUF: {gguf_path} ({gguf_path.stat().st_size / 1e6:.1f} MB)")
    except Exception as exc:
        logger.log(f"[EXPORT] WARN GGUF export skipped: {exc}")

    if args.quantum_lora:
        try:
            logger.log("[QUANTUM-LORA] Injecting BURG Q QuantumLoRA adapters on q_proj/v_proj...")
            qmodel = FastQuantumModel.get_peft_model(
                model,
                mode="qlora_quantum",
                r=8,
                quantum_qubits=4,
                quantum_layers=1,
                quantum_backend="torch_simulator",
            )
            FastQuantumModel.save_pretrained_peft(qmodel, ckpt_final / "quantum_lora_adapter")
            logger.log(f"[QUANTUM-LORA] Saved adapter to {ckpt_final / 'quantum_lora_adapter'}")
        except Exception as exc:
            logger.log(f"[QUANTUM-LORA] WARN skipped: {exc}")

    elapsed = time.perf_counter() - train_start_t
    _emit_status("COMPLETED", "completed", total_all_steps, 0.0)
    logger.log(f"[DONE] Burg Mantis training completed in {elapsed/60:.1f} min | saved on F: at {ckpt_final}")


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        tb = traceback.format_exc()
        print(tb, file=sys.stderr, flush=True)
        try:
            with open(DEFAULT_RUN_DIR / "train.log", "a", encoding="utf-8") as _ef:
                _ef.write(f"\n[FATAL EXCEPTION]\n{tb}\n")
        except Exception:
            pass
        raise
