"""Pure, high-quality multilingual Hugging Face dataset streamer & BPE tokenizer trainer for Burg Mantis.

Domains covered (100% public, non-gated Hugging Face datasets, streamed without bulk disk downloads):
  - English (FineWeb-Edu, SmolTalk)
  - Hindi Devanagari (AI4Bharat Sangraha verified/hin, Wikimedia Hindi Wikipedia)
  - Hinglish (AI4Bharat Sangraha synthetic/hin_Latn, BhabhaAI Cross-Hindi-Hinglish-chat,
              Abhishekcr448 Hinglish-Everyday-Conversations-1M)
  - Maths (OpenAI GSM8K, MetaMathQA)
  - Coding (Python Code Instructions 18k, Evol-Instruct-Code-80k)
  - Tool-Calling & Web Research (NousResearch Hermes Function Calling v1,
                                 lugman-madhiai multi-hop-websearch-tool-calling)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

# Store model artifacts, datasets, and HF caches on F:\BurgMantis (89+ GB free)
DEFAULT_RUN_DIR = Path(r"F:\BurgMantis")
DEFAULT_HF_HOME = Path(r"F:\BurgMantis\.cache\hf")
os.environ.setdefault("HF_HOME", str(DEFAULT_HF_HOME))
os.environ.setdefault("HF_DATASETS_CACHE", str(DEFAULT_HF_HOME / "datasets"))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")
_TOKEN_FILE = DEFAULT_HF_HOME / "token"
if "HF_TOKEN" not in os.environ and _TOKEN_FILE.is_file():
    _tok_val = _TOKEN_FILE.read_text(encoding="utf-8").strip()
    if _tok_val:
        os.environ["HF_TOKEN"] = _tok_val

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

from burgq.data_pipeline import BurgQBPETokenizer, format_chat_messages

DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")

SYSTEM_PROMPT = (
    "You are Burg Mantis, a helpful multilingual AI assistant built with BURG Q, fluent in English, "
    "Hindi (हिन्दी), and Hinglish. You excel at mathematics, coding, reasoning, and live web research "
    "using <tool_call>{\"name\": ..., \"arguments\": {...}}</tool_call> when needed."
)


def _clean_text(text: str, max_chars: int = 2000) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    text = re.sub(r"\n{3,}", "\n\n", text)
    if len(text) > max_chars:
        cut = text.rfind(" ", 0, max_chars)
        if cut < max_chars // 2:
            cut = max_chars
        text = text[:cut].strip()
    return text


def _devanagari_ratio(text: str) -> float:
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    deva = sum(1 for c in letters if "\u0900" <= c <= "\u097F")
    return deva / len(letters)


def _md5(text: str) -> str:
    return hashlib.md5(text.encode("utf-8", errors="ignore")).hexdigest()


def _log_data(run_dir: Path | None, msg: str) -> None:
    print(msg, flush=True)
    if run_dir is not None:
        try:
            ts = time.strftime("%Y-%m-%d %H:%M:%S")
            with open(run_dir / "train.log", "a", encoding="utf-8") as f:
                f.write(f"[{ts}] {msg}\n")
        except Exception:
            pass


def _stream_safe(
    dataset_name: str,
    config: str | None,
    split: str,
    limit: int,
    seen: set[str],
    extractor: Any,
    *,
    label: str,
    run_dir: Path | None = None,
    min_chars: int = 24,
    max_raw_chars: int = 6000,
    max_retries: int = 2,
) -> list[dict[str, Any]]:
    from datasets import load_dataset

    if limit <= 0:
        return []
    out: list[dict[str, Any]] = []
    for attempt in range(1, max_retries + 1):
        try:
            _log_data(run_dir, f"  [HF] Streaming {label} ({dataset_name} | cfg={config} | split={split}) target={limit}...")
            ds = (
                load_dataset(dataset_name, config, split=split, streaming=True)
                if config
                else load_dataset(dataset_name, split=split, streaming=True)
            )
            scanned = 0
            scan_cap = max(limit * 8, 2500)
            for row in ds:
                scanned += 1
                if scanned > scan_cap and len(out) >= max(1, limit // 4):
                    break
                try:
                    item = extractor(row)
                except Exception:
                    continue
                if item is None:
                    continue
                check_text = item.get("text") or item.get("response") or ""
                if len(check_text) < min_chars or len(check_text) > max_raw_chars:
                    continue
                sig = _md5((item.get("prompt", "") + "||" + check_text)[:1200])
                if sig in seen:
                    continue
                seen.add(sig)
                out.append(item)
                if len(out) >= limit:
                    break
            _log_data(run_dir, f"  [HF] OK {label}: collected {len(out)}/{limit} (scanned {scanned})")
            return out
        except Exception as exc:
            _log_data(run_dir, f"  [HF] WARN {label} attempt {attempt}/{max_retries} failed: {exc}")
            if attempt < max_retries:
                time.sleep(2.0 * attempt)
    return out


def _messages_to_pair(msgs: list[dict[str, Any]]) -> tuple[str, str] | None:
    norm: list[dict[str, str]] = []
    for m in msgs:
        role = str(m.get("role") or m.get("from") or "").lower()
        content = str(m.get("content") or m.get("value") or "").strip()
        if not content:
            continue
        if role in ("human", "user"):
            norm.append({"role": "user", "content": content})
        elif role in ("gpt", "assistant", "model", "tool"):
            mapped = "assistant" if role != "tool" else "tool"
            norm.append({"role": mapped, "content": content})
        elif role == "system":
            norm.append({"role": "system", "content": content})
    if len(norm) < 2:
        return None
    # Split on the LAST assistant turn for clean SFT prompt/response masking
    last_asst = -1
    for i in range(len(norm) - 1, -1, -1):
        if norm[i]["role"] == "assistant":
            last_asst = i
            break
    if last_asst <= 0:
        return None
    prompt_msgs = norm[:last_asst]
    if not any(m["role"] == "system" for m in prompt_msgs):
        prompt_msgs = [{"role": "system", "content": SYSTEM_PROMPT}] + prompt_msgs
    prompt = format_chat_messages(prompt_msgs, template="chatml") + "<|im_start|>assistant\n"
    response = _clean_text(norm[last_asst]["content"], max_chars=2400) + "<|im_end|>\n"
    return prompt, response


def build_corpus(
    run_dir: Path,
    *,
    vocab_size: int = 16384,
    scale: float = 1.0,
    seed: int = 42,
    rebuild: bool = False,
) -> dict[str, Any]:
    data_dir = run_dir / "data"
    tok_dir = run_dir / "tokenizer"
    data_dir.mkdir(parents=True, exist_ok=True)
    tok_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = data_dir / "dataset_manifest.json"
    tok_path = tok_dir / "tokenizer.json"
    pretrain_path = data_dir / "pretrain.jsonl"
    sft_path = data_dir / "sft.jsonl"
    val_path = data_dir / "val.jsonl"

    if (
        not rebuild
        and manifest_path.is_file()
        and tok_path.is_file()
        and pretrain_path.is_file()
        and sft_path.is_file()
        and val_path.is_file()
    ):
        print(f"[DATA] Reusing existing curated corpus & tokenizer in {run_dir}", flush=True)
        return json.loads(manifest_path.read_text(encoding="utf-8"))

    t0 = time.perf_counter()

    # Fast-resume: if the 3 JSONL files already finished streaming, skip HF re-download and
    # jump straight to training the custom BPE tokenizer & writing dataset_manifest.json!
    if (
        not rebuild
        and pretrain_path.is_file()
        and pretrain_path.stat().st_size > 1024
        and sft_path.is_file()
        and sft_path.stat().st_size > 1024
        and val_path.is_file()
        and val_path.stat().st_size > 256
    ):
        _log_data(run_dir, f"[DATA] Found existing streamed JSONL shards in {data_dir}; skipping HF re-download.")

        def _load_meta(p: Path) -> tuple[int, int, Counter[str], Counter[str]]:
            cnt = 0
            chars = 0
            doms: Counter[str] = Counter()
            srcs: Counter[str] = Counter()
            with open(p, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    r = json.loads(line)
                    cnt += 1
                    txt = r.get("text") or (r.get("prompt", "") + r.get("response", ""))
                    chars += len(txt)
                    doms[str(r.get("domain", "unknown"))] += 1
                    srcs[str(r.get("source", "unknown"))] += 1
            return cnt, chars, doms, srcs

        pt_cnt, pt_chars, pt_doms, pt_srcs = _load_meta(pretrain_path)
        sft_cnt, sft_chars, sft_doms, sft_srcs = _load_meta(sft_path)
        val_cnt, val_chars, val_doms, _ = _load_meta(val_path)

        if not tok_path.is_file() or rebuild:
            _log_data(run_dir, f"[TOKENIZER] Training custom {vocab_size}-vocab Byte-Level BPE tokenizer from scratch...")

            def _existing_tok_iter() -> Any:
                with open(pretrain_path, "r", encoding="utf-8") as f:
                    for line in f:
                        if line.strip():
                            r = json.loads(line)
                            yield r.get("text", "")
                with open(sft_path, "r", encoding="utf-8") as f:
                    for i, line in enumerate(f):
                        if i >= 12000:
                            break
                        if line.strip():
                            r = json.loads(line)
                            yield r.get("prompt", "") + r.get("response", "")

            tokenizer = BurgQBPETokenizer.train_from_iterator(_existing_tok_iter(), vocab_size=vocab_size, min_frequency=2)
            tokenizer.save(tok_path)
            _log_data(run_dir, f"[TOKENIZER] Saved {tok_path} (vocab_size={tokenizer.vocab_size})")
        else:
            tokenizer = BurgQBPETokenizer.from_file(tok_path)

        all_srcs = pt_srcs + sft_srcs
        manifest = {
            "created_at": time.time(),
            "elapsed_sec": round(time.perf_counter() - t0, 2),
            "vocab_size": tokenizer.vocab_size,
            "scale": scale,
            "counts": {"pretrain": pt_cnt, "sft": sft_cnt, "val": val_cnt},
            "chars": {"pretrain": pt_chars, "sft": sft_chars, "val": val_chars},
            "pretrain_domains": dict(pt_doms),
            "sft_domains": dict(sft_doms),
            "val_domains": dict(val_doms),
            "sources": dict(all_srcs),
        }
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        _log_data(
            run_dir,
            f"[DATA] DONE in {manifest['elapsed_sec']}s | pretrain={pt_cnt} ({pt_chars/1e6:.1f}M chars) "
            f"| sft={sft_cnt} ({sft_chars/1e6:.1f}M chars) | val={val_cnt}",
        )
        return manifest
    rng = random.Random(seed)
    seen: set[str] = set()

    def _n(base: int) -> int:
        return max(100, int(round(base * scale)))

    print(f"[DATA] Building pure multilingual HF corpus (scale={scale}) -> {data_dir}", flush=True)

    pretrain_items: list[dict[str, Any]] = []
    sft_items: list[dict[str, Any]] = []

    # 1. ENGLISH (FineWeb-Edu + SmolTalk)
    def ext_fineweb(r: dict[str, Any]) -> dict[str, Any] | None:
        score = r.get("score")
        if score is not None and float(score) < 3.0:
            return None
        txt = _clean_text(str(r.get("text", "")), max_chars=2000)
        return {"domain": "english", "source": "fineweb-edu", "text": txt}

    pretrain_items.extend(
        _stream_safe(
            "HuggingFaceFW/fineweb-edu", "sample-10BT", "train", _n(7500), seen, ext_fineweb,
            label="EN:FineWeb-Edu", run_dir=run_dir, min_chars=80,
        )
    )

    def ext_smoltalk(r: dict[str, Any]) -> dict[str, Any] | None:
        msgs = r.get("messages")
        if not isinstance(msgs, list):
            return None
        pair = _messages_to_pair(msgs)
        if pair is None:
            return None
        return {"domain": "english", "source": "smoltalk", "prompt": pair[0], "response": pair[1]}

    sft_items.extend(
        _stream_safe(
            "HuggingFaceTB/smoltalk", "all", "train", _n(6500), seen, ext_smoltalk,
            label="EN:SmolTalk", run_dir=run_dir, min_chars=30,
        )
    )

    # 2. HINDI (Pure Devanagari: AI4Bharat Sangraha verified/hin + Hindi Wikipedia)
    def ext_sangraha_hi(r: dict[str, Any]) -> dict[str, Any] | None:
        txt = _clean_text(str(r.get("text", "")), max_chars=2000)
        if _devanagari_ratio(txt) < 0.45:
            return None
        return {"domain": "hindi", "source": "sangraha-hin", "text": txt}

    pretrain_items.extend(
        _stream_safe(
            "ai4bharat/sangraha", "verified", "hin", _n(5000), seen, ext_sangraha_hi,
            label="HI:Sangraha-verified", run_dir=run_dir, min_chars=60,
        )
    )

    def ext_hi_wiki(r: dict[str, Any]) -> dict[str, Any] | None:
        title = str(r.get("title", "")).strip()
        body = str(r.get("text", "")).strip()
        txt = _clean_text(f"{title}\n\n{body}" if title else body, max_chars=2000)
        if _devanagari_ratio(txt) < 0.45:
            return None
        return {"domain": "hindi", "source": "wikipedia-hi", "text": txt}

    pretrain_items.extend(
        _stream_safe(
            "wikimedia/wikipedia", "20231101.hi", "train", _n(3500), seen, ext_hi_wiki,
            label="HI:Wikipedia", run_dir=run_dir, min_chars=80,
        )
    )

    # 3. HINGLISH (Code-mixed Romanized Hindi + Chat)
    def ext_sangraha_hinglish(r: dict[str, Any]) -> dict[str, Any] | None:
        txt = _clean_text(str(r.get("text", "")), max_chars=2000)
        return {"domain": "hinglish", "source": "sangraha-hin-latn", "text": txt}

    pretrain_items.extend(
        _stream_safe(
            "ai4bharat/sangraha", "synthetic", "hin_Latn", _n(5500), seen, ext_sangraha_hinglish,
            label="HINGLISH:Sangraha-hin_Latn", run_dir=run_dir, min_chars=50,
        )
    )

    def ext_bhabha(r: dict[str, Any]) -> dict[str, Any] | None:
        convs = r.get("conversations")
        if not isinstance(convs, list):
            return None
        pair = _messages_to_pair(convs)
        if pair is None:
            return None
        return {"domain": "hinglish", "source": "bhabha-hinglish-chat", "prompt": pair[0], "response": pair[1]}

    sft_items.extend(
        _stream_safe(
            "BhabhaAI/Cross-Hindi-Hinglish-chat", "default", "train", _n(4500), seen, ext_bhabha,
            label="HINGLISH:BhabhaAI-chat", run_dir=run_dir, min_chars=20,
        )
    )

    def ext_hinglish_conv(r: dict[str, Any]) -> dict[str, Any] | None:
        inp = str(r.get("input", "")).strip()
        out = str(r.get("output", "")).strip()
        if not inp or not out:
            return None
        prompt = format_chat_messages(
            [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": inp}],
            template="chatml",
        ) + "<|im_start|>assistant\n"
        return {
            "domain": "hinglish",
            "source": "hinglish-everyday-1m",
            "prompt": prompt,
            "response": _clean_text(out, max_chars=1200) + "<|im_end|>\n",
        }

    sft_items.extend(
        _stream_safe(
            "Abhishekcr448/Hinglish-Everyday-Conversations-1M", "default", "train", _n(4000), seen, ext_hinglish_conv,
            label="HINGLISH:Everyday-1M", run_dir=run_dir, min_chars=12,
        )
    )

    # 4. MATHS (GSM8K + MetaMathQA)
    def ext_gsm8k(r: dict[str, Any]) -> dict[str, Any] | None:
        q = str(r.get("question", "")).strip()
        a = str(r.get("answer", "")).strip()
        if not q or not a:
            return None
        prompt = format_chat_messages(
            [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": q}],
            template="chatml",
        ) + "<|im_start|>assistant\n"
        return {
            "domain": "maths",
            "source": "gsm8k",
            "prompt": prompt,
            "response": _clean_text(a, max_chars=2000) + "<|im_end|>\n",
        }

    sft_items.extend(
        _stream_safe(
            "openai/gsm8k", "main", "train", _n(3500), seen, ext_gsm8k,
            label="MATH:GSM8K", run_dir=run_dir, min_chars=24,
        )
    )

    def ext_metamath(r: dict[str, Any]) -> dict[str, Any] | None:
        q = str(r.get("query", "")).strip()
        a = str(r.get("response", "")).strip()
        if not q or not a:
            return None
        prompt = format_chat_messages(
            [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": q}],
            template="chatml",
        ) + "<|im_start|>assistant\n"
        return {
            "domain": "maths",
            "source": "metamathqa",
            "prompt": prompt,
            "response": _clean_text(a, max_chars=2200) + "<|im_end|>\n",
        }

    sft_items.extend(
        _stream_safe(
            "meta-math/MetaMathQA", "default", "train", _n(3500), seen, ext_metamath,
            label="MATH:MetaMathQA", run_dir=run_dir, min_chars=24,
        )
    )

    # 5. CODING (Python Instructions 18k + Evol-Instruct-Code 80k)
    def ext_py_code(r: dict[str, Any]) -> dict[str, Any] | None:
        inst = str(r.get("instruction", "")).strip()
        inp = str(r.get("input", "")).strip()
        out = str(r.get("output", "")).strip()
        if not inst or not out:
            return None
        user_msg = f"{inst}\n\nInput:\n{inp}" if inp else inst
        prompt = format_chat_messages(
            [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_msg}],
            template="chatml",
        ) + "<|im_start|>assistant\n"
        return {
            "domain": "coding",
            "source": "python-code-18k",
            "prompt": prompt,
            "response": _clean_text(out, max_chars=2400) + "<|im_end|>\n",
        }

    sft_items.extend(
        _stream_safe(
            "iamtarun/python_code_instructions_18k_alpaca", "default", "train", _n(3500), seen, ext_py_code,
            label="CODE:Python-18k", run_dir=run_dir, min_chars=24,
        )
    )

    def ext_evol_code(r: dict[str, Any]) -> dict[str, Any] | None:
        inst = str(r.get("instruction", "")).strip()
        out = str(r.get("output", "")).strip()
        if not inst or not out:
            return None
        prompt = format_chat_messages(
            [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": inst}],
            template="chatml",
        ) + "<|im_start|>assistant\n"
        return {
            "domain": "coding",
            "source": "evol-code-80k",
            "prompt": prompt,
            "response": _clean_text(out, max_chars=2400) + "<|im_end|>\n",
        }

    sft_items.extend(
        _stream_safe(
            "nickrosh/Evol-Instruct-Code-80k-v1", "default", "train", _n(3500), seen, ext_evol_code,
            label="CODE:Evol-Code-80k", run_dir=run_dir, min_chars=24,
        )
    )

    # 6. TOOL-CALLING & WEB RESEARCH (Hermes Function Calling + Multi-Hop WebSearch Tool Calling)
    def ext_hermes(r: dict[str, Any]) -> dict[str, Any] | None:
        convs = r.get("conversations")
        if not isinstance(convs, list):
            return None
        pair = _messages_to_pair(convs)
        if pair is None:
            return None
        return {"domain": "web_tools", "source": "hermes-func-calling", "prompt": pair[0], "response": pair[1]}

    sft_items.extend(
        _stream_safe(
            "NousResearch/hermes-function-calling-v1", "func_calling_singleturn", "train", _n(2500), seen, ext_hermes,
            label="TOOLS:Hermes-FuncCall", run_dir=run_dir, min_chars=24,
        )
    )

    def ext_websearch(r: dict[str, Any]) -> dict[str, Any] | None:
        msgs = r.get("messages")
        if not isinstance(msgs, list):
            return None
        pair = _messages_to_pair(msgs)
        if pair is None:
            return None
        return {"domain": "web_tools", "source": "multi-hop-websearch", "prompt": pair[0], "response": pair[1]}

    sft_items.extend(
        _stream_safe(
            "lugman-madhiai/multi-hop-websearch-tool-calling", "default", "train", _n(2500), seen, ext_websearch,
            label="WEB:MultiHop-WebSearch", run_dir=run_dir, min_chars=24,
        )
    )

    # Also mirror a balanced subset of formatted SFT samples into pretrain so Stage 1 learns
    # English, Hindi, Hinglish, Maths, Coding, and Tool/Web syntax right from step 1.
    for item in rng.sample(sft_items, min(len(sft_items), _n(15000))):
        pretrain_items.append({
            "domain": item["domain"],
            "source": f"pt_mix:{item['source']}",
            "text": item["prompt"] + item["response"],
        })

    # Shuffle and carve out a balanced held-out validation set (~1,200 docs)
    rng.shuffle(pretrain_items)
    rng.shuffle(sft_items)

    val_items: list[dict[str, Any]] = []
    pt_train: list[dict[str, Any]] = []
    val_per_domain_target = max(50, _n(200))
    val_domain_counts: Counter[str] = Counter()
    for item in pretrain_items:
        dom = item["domain"]
        if val_domain_counts[dom] < val_per_domain_target and len(val_items) < _n(1200):
            val_items.append(item)
            val_domain_counts[dom] += 1
        else:
            pt_train.append(item)

    def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> int:
        total_chars = 0
        with open(path, "w", encoding="utf-8") as f:
            for r in rows:
                txt = r.get("text") or (r.get("prompt", "") + r.get("response", ""))
                total_chars += len(txt)
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        return total_chars

    pt_chars = _write_jsonl(pretrain_path, pt_train)
    sft_chars = _write_jsonl(sft_path, sft_items)
    val_chars = _write_jsonl(val_path, val_items)

    print(f"[TOKENIZER] Training custom {vocab_size}-vocab Byte-Level BPE tokenizer from scratch...", flush=True)

    def _tok_iter() -> Any:
        for r in pt_train:
            yield r["text"]
        for r in sft_items[: min(len(sft_items), 12000)]:
            yield r["prompt"] + r["response"]

    tokenizer = BurgQBPETokenizer.train_from_iterator(_tok_iter(), vocab_size=vocab_size, min_frequency=2)
    tokenizer.save(tok_path)
    print(f"[TOKENIZER] Saved {tok_path} (vocab_size={tokenizer.vocab_size})", flush=True)

    manifest = {
        "created_at": time.time(),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "vocab_size": tokenizer.vocab_size,
        "scale": scale,
        "counts": {
            "pretrain": len(pt_train),
            "sft": len(sft_items),
            "val": len(val_items),
        },
        "chars": {
            "pretrain": pt_chars,
            "sft": sft_chars,
            "val": val_chars,
        },
        "pretrain_domains": dict(Counter(r["domain"] for r in pt_train)),
        "sft_domains": dict(Counter(r["domain"] for r in sft_items)),
        "val_domains": dict(Counter(r["domain"] for r in val_items)),
        "sources": dict(Counter(r["source"] for r in pt_train + sft_items)),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[DATA] DONE in {manifest['elapsed_sec']}s | pretrain={len(pt_train)} ({pt_chars/1e6:.1f}M chars) "
        f"| sft={len(sft_items)} ({sft_chars/1e6:.1f}M chars) | val={len(val_items)}",
        flush=True,
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Stream & prepare pure multilingual HF corpus for Burg Mantis.")
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--vocab-size", type=int, default=16384)
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rebuild-data", action="store_true")
    args = parser.parse_args()
    build_corpus(
        args.run_dir,
        vocab_size=args.vocab_size,
        scale=args.scale,
        seed=args.seed,
        rebuild=args.rebuild_data,
    )


if __name__ == "__main__":
    main()
