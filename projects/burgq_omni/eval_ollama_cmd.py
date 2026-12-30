"""Live monitored Ollama GGUF chat & multi-domain evaluation suite for Burg Mantis (46.15M).

Streams every prompt/response token-by-token inside a visible CMD terminal while monitoring
live NVIDIA RTX 5050 GPU telemetry (`nvidia-smi` + `ollama ps`), runs functional Python execution
verifiers on generated code snippets, and writes complete unedited benchmark artifacts to
`I:\QNN\results\burg_mantis_real_test\ollama_chat_benchmark.json`.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import requests

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT_JSON = REPO_ROOT / "results" / "burg_mantis_real_test" / "ollama_chat_benchmark.json"
OLLAMA_URL = "http://127.0.0.1:11434"


def query_gpu() -> dict[str, Any]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,temperature.gpu,power.draw,memory.used,memory.total,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=4,
            stderr=subprocess.DEVNULL,
        ).strip()
        if not out:
            return {}
        p = [x.strip() for x in out.splitlines()[0].split(",")]

        def _num(s: str) -> float | str:
            try:
                return round(float(s), 1)
            except ValueError:
                return s

        return {
            "name": p[0],
            "temp_c": _num(p[1]),
            "power_w": _num(p[2]),
            "vram_used_mib": _num(p[3]),
            "vram_total_mib": _num(p[4]),
            "util_pct": _num(p[5]),
        }
    except Exception:
        return {}


def query_ollama_ps() -> str:
    try:
        return subprocess.check_output(["ollama", "ps"], text=True, timeout=5, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return ""


def stream_ollama_chat(
    model: str,
    messages: list[dict[str, str]],
    *,
    num_predict: int = 128,
    temperature: float = 0.3,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    ttft_ms: float | None = None
    chunks: list[str] = []
    final_meta: dict[str, Any] = {}

    with requests.post(
        f"{OLLAMA_URL}/api/chat",
        json={
            "model": model,
            "messages": messages,
            "stream": True,
            "options": {"num_predict": num_predict, "temperature": temperature, "top_p": 0.9, "repeat_penalty": 1.1},
        },
        stream=True,
        timeout=60,
    ) as resp:
        resp.raise_for_status()
        for raw_line in resp.iter_lines(decode_unicode=True):
            if not raw_line:
                continue
            pkt = json.loads(raw_line)
            tok_txt = pkt.get("message", {}).get("content", "")
            if tok_txt:
                if ttft_ms is None:
                    ttft_ms = (time.perf_counter() - t0) * 1000.0
                print(tok_txt, end="", flush=True)
                chunks.append(tok_txt)
            if pkt.get("done"):
                final_meta = pkt
                break
    print(flush=True)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    eval_count = int(final_meta.get("eval_count") or len(chunks))
    eval_dur_s = float(final_meta.get("eval_duration") or 0) / 1e9
    prompt_count = int(final_meta.get("prompt_eval_count") or 0)
    prompt_dur_s = float(final_meta.get("prompt_eval_duration") or 0) / 1e9
    tok_per_s = (eval_count / eval_dur_s) if eval_dur_s > 1e-6 else (eval_count / max(1e-3, wall_ms / 1000.0))
    prompt_tok_per_s = (prompt_count / prompt_dur_s) if prompt_dur_s > 1e-6 else 0.0
    return {
        "response": "".join(chunks).strip(),
        "done_reason": final_meta.get("done_reason", "unknown"),
        "prompt_tokens": prompt_count,
        "completion_tokens": eval_count,
        "ttft_ms": round(ttft_ms or wall_ms, 2),
        "wall_ms": round(wall_ms, 2),
        "eval_tok_per_sec": round(tok_per_s, 1),
        "prompt_tok_per_sec": round(prompt_tok_per_s, 1),
    }


def _extract_python_code(text: str) -> str:
    m = re.search(r"```(?:python)?\s*(.*?)```", text, re.DOTALL)
    return m.group(1).strip() if m else text.strip()


def verify_prime_code(text: str) -> dict[str, Any]:
    code = _extract_python_code(text)
    fn_match = re.search(r"def\s+([a-zA-Z_]\w*)\s*\(", code)
    if not fn_match:
        return {"passed": False, "detail": "No function definition found"}
    fn_name = fn_match.group(1)
    # Keep only the first top-level function block so trailing example prints don't fail
    lines = []
    started = False
    for line in code.splitlines():
        if line.startswith(f"def {fn_name}("):
            started = True
            lines.append(line)
        elif started:
            if line and not line[0].isspace() and not line.startswith("#"):
                break
            lines.append(line)
    clean_fn = "import math\n" + "\n".join(lines)
    test_script = (
        clean_fn
        + f"\nassert {fn_name}(2) is True\n"
        + f"assert {fn_name}(17) is True\n"
        + f"assert {fn_name}(18) is False\n"
        + f"assert {fn_name}(1) is False\n"
        + "print('PRIME_VERIFIED_OK')\n"
    )
    try:
        out = subprocess.check_output([sys.executable, "-c", test_script], text=True, timeout=5, stderr=subprocess.STDOUT)
        return {"passed": "PRIME_VERIFIED_OK" in out, "function": fn_name, "detail": out.strip()}
    except Exception as exc:
        return {"passed": False, "function": fn_name, "detail": str(exc)[:240]}


def main() -> None:
    parser = argparse.ArgumentParser(description="Live Ollama CMD chat & monitor benchmark for Burg Mantis.")
    parser.add_argument("--model", default="burg-mantis")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_JSON)
    args = parser.parse_args()

    print("=" * 76)
    print("  BURG Q v2.0.0 — BURG MANTIS (46.15M GGUF Q8_0) LIVE OLLAMA CHAT & MONITOR")
    print("=" * 76)
    ver = requests.get(f"{OLLAMA_URL}/api/version", timeout=5).json()
    g0 = query_gpu()
    print(f"  Ollama Version : {ver.get('version')}  |  Model: {args.model}")
    print(f"  GPU Hardware   : {g0.get('name', 'N/A')} ({g0.get('vram_total_mib', '?')} MiB VRAM)")
    print("=" * 76 + "\n", flush=True)

    sys_msg = {
        "role": "system",
        "content": (
            "You are Burg Mantis, a helpful multilingual AI assistant built with BURG Q, "
            "fluent in English, Hindi (हिन्दी), and Hinglish. You excel at mathematics, coding, and reasoning."
        ),
    }

    test_cases: list[dict[str, Any]] = [
        {"id": "code_prime", "domain": "coding", "prompt": "Write a Python function to check if a number is prime."},
        {"id": "code_factorial", "domain": "coding", "prompt": "Write a Python function to calculate the factorial of n."},
        {"id": "code_reverse", "domain": "coding", "prompt": "Write a Python function to reverse a string."},
        {"id": "math_speed", "domain": "maths", "prompt": "If a car travels 180 km in 3 hours, what is its average speed?"},
        {"id": "math_apples", "domain": "maths", "prompt": "A store sells apples for $2 each. John buys 6 apples and pays with a $20 bill. How much change does he receive?"},
        {"id": "math_algebra", "domain": "maths", "prompt": "Solve for x: 3x + 5 = 20."},
        {"id": "en_ml", "domain": "english", "prompt": "Explain what machine learning is in simple words."},
        {"id": "en_photo", "domain": "english", "prompt": "Explain photosynthesis in two simple sentences."},
        {"id": "hi_india", "domain": "hindi", "prompt": "भारत की राजधानी क्या है और इसके बारे में दो वाक्य लिखो।"},
        {"id": "hinglish_python", "domain": "hinglish", "prompt": "Bhai, Python programming seekhne ke liye best 3 tips batao."},
    ]

    records: list[dict[str, Any]] = []
    for idx, tc in enumerate(test_cases, 1):
        print(f"[{idx:02d}/{len(test_cases) + 2:02d}] ({tc['domain'].upper()}) User > {tc['prompt']}")
        print("Burg Mantis > ", end="", flush=True)
        res = stream_ollama_chat(args.model, [sys_msg, {"role": "user", "content": tc["prompt"]}], num_predict=140)
        gpu_now = query_gpu()
        rec: dict[str, Any] = {**tc, **res, "gpu": gpu_now}
        if tc["id"] == "code_prime":
            rec["verification"] = verify_prime_code(res["response"])
            print(f"  [Code Verifier] Prime test passed={rec['verification']['passed']} ({rec['verification'].get('detail')})")
        elif tc["id"] == "math_speed":
            rec["verification"] = {"contains_60": "60" in res["response"]}
            print(f"  [Math Verifier] Contains exact answer '60': {rec['verification']['contains_60']}")
        print(
            f"  [Monitor] {res['eval_tok_per_sec']} tok/s | TTFT {res['ttft_ms']} ms | "
            f"{res['completion_tokens']} tok | stop={res['done_reason']} | "
            f"GPU {gpu_now.get('temp_c')}C, {gpu_now.get('vram_used_mib')}/{gpu_now.get('vram_total_mib')} MiB\n",
            flush=True,
        )
        records.append(rec)

    # Multi-turn conversation (Turns 11 & 12)
    t1_prompt = "I am starting a new Python project. Give me 3 short tips for writing clean code."
    print(f"[{len(test_cases)+1:02d}/{len(test_cases)+2:02d}] (MULTI-TURN 1) User > {t1_prompt}")
    print("Burg Mantis > ", end="", flush=True)
    r1 = stream_ollama_chat(args.model, [sys_msg, {"role": "user", "content": t1_prompt}], num_predict=140)
    g1 = query_gpu()
    print(f"  [Monitor] {r1['eval_tok_per_sec']} tok/s | TTFT {r1['ttft_ms']} ms | GPU {g1.get('temp_c')}C\n")
    records.append({"id": "multiturn_1", "domain": "multi_turn", "prompt": t1_prompt, **r1, "gpu": g1})

    t2_prompt = "Write a short Python function example showing clean naming and docstrings."
    print(f"[{len(test_cases)+2:02d}/{len(test_cases)+2:02d}] (MULTI-TURN 2) User > {t2_prompt}")
    print("Burg Mantis > ", end="", flush=True)
    r2 = stream_ollama_chat(
        args.model,
        [
            sys_msg,
            {"role": "user", "content": t1_prompt},
            {"role": "assistant", "content": r1["response"]},
            {"role": "user", "content": t2_prompt},
        ],
        num_predict=140,
    )
    g2 = query_gpu()
    print(f"  [Monitor] {r2['eval_tok_per_sec']} tok/s | TTFT {r2['ttft_ms']} ms | GPU {g2.get('temp_c')}C\n")
    records.append({"id": "multiturn_2", "domain": "multi_turn", "prompt": t2_prompt, **r2, "gpu": g2})

    ps_out = query_ollama_ps()
    print("=== OLLAMA PS (LOADED RUNNER STATE) ===")
    print(ps_out or "(no active runner listed)")

    avg_tps = round(sum(r["eval_tok_per_sec"] for r in records) / len(records), 1)
    peak_tps = round(max(r["eval_tok_per_sec"] for r in records), 1)
    avg_ttft = round(sum(r["ttft_ms"] for r in records) / len(records), 2)
    total_gen_tokens = sum(r["completion_tokens"] for r in records)

    summary = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "model_name": "Burg Mantis",
        "ollama_tag": f"{args.model}:latest",
        "ollama_version": ver.get("version"),
        "gguf_path": r"F:\BurgMantis\checkpoints\final\burg-mantis-46m-q8_0.gguf",
        "architecture": "BurgQCausalLM -> llama GGUF v3 Q8_0 (46.15M params, 12L, 512d, GQA 8/4, 16384 BPE, from scratch)",
        "hardware": g0,
        "ollama_ps": ps_out,
        "aggregate_metrics": {
            "num_prompts": len(records),
            "total_generated_tokens": total_gen_tokens,
            "mean_eval_tok_per_sec": avg_tps,
            "peak_eval_tok_per_sec": peak_tps,
            "mean_ttft_ms": avg_ttft,
            "prime_code_execution_passed": bool(records[0].get("verification", {}).get("passed")),
            "speed_math_exact_60": bool(records[3].get("verification", {}).get("contains_60")),
        },
        "turns": records,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    f_copy = Path(r"F:\BurgMantis\ollama_chat_benchmark.json")
    if f_copy.parent.is_dir():
        f_copy.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n" + "=" * 76)
    print(
        f"  BENCHMARK COMPLETE: {len(records)} chats | {total_gen_tokens} tokens | "
        f"avg {avg_tps} tok/s (peak {peak_tps} tok/s) | avg TTFT {avg_ttft} ms"
    )
    print(f"  Saved report JSON -> {args.out}")
    print("=" * 76, flush=True)


if __name__ == "__main__":
    main()
