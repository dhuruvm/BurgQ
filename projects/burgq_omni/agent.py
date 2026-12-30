"""Interactive Burg Mantis agent with real live Web Research, safe Calculator, Episodic Memory & OpenAI server."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import operator
import os
import re
import sys
import urllib.parse
from pathlib import Path
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

DEFAULT_RUN_DIR = Path(r"F:\BurgMantis")
_FINAL_DIR = DEFAULT_RUN_DIR / "checkpoints" / "final"
DEFAULT_CKPT_DIR = _FINAL_DIR if (_FINAL_DIR / "model.safetensors").is_file() else (DEFAULT_RUN_DIR / "checkpoints" / "latest")

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

import requests
import torch
from bs4 import BeautifulSoup

from burgq.memory.episodic import EpisodicContextStore

SYSTEM_PROMPT = (
    "You are Burg Mantis, a helpful multilingual AI assistant built with BURG Q, fluent in English, "
    "Hindi (हिन्दी), and Hinglish. You excel at mathematics, coding, reasoning, and live web research "
    "using <tool_call>{\"name\": ..., \"arguments\": {...}}</tool_call> when needed."
)

TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)

_SAFE_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}
_SAFE_FUNCS = {
    name: getattr(math, name)
    for name in (
        "sqrt", "sin", "cos", "tan", "asin", "acos", "atan", "log", "log10", "exp",
        "ceil", "floor", "factorial", "gcd", "fabs", "pow",
    )
}
_SAFE_CONSTS = {"pi": math.pi, "e": math.e, "tau": math.tau}


def _eval_ast(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_ast(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.Name) and node.id in _SAFE_CONSTS:
        return float(_SAFE_CONSTS[node.id])
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_OPS:
        if isinstance(node.op, ast.Pow):
            rhs = _eval_ast(node.right)
            if abs(rhs) > 1000:
                raise ValueError("Exponent too large")
            return float(_SAFE_OPS[ast.Pow](_eval_ast(node.left), rhs))
        return float(_SAFE_OPS[type(node.op)](_eval_ast(node.left), _eval_ast(node.right)))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_OPS:
        return float(_SAFE_OPS[type(node.op)](_eval_ast(node.operand)))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _SAFE_FUNCS:
        args = [_eval_ast(a) for a in node.args]
        return float(_SAFE_FUNCS[node.func.id](*args))
    raise ValueError(f"Unsupported expression element: {type(node).__name__}")


def python_calc(expression: str) -> str:
    """Safe AST-validated math evaluator (zero arbitrary code execution)."""
    try:
        tree = ast.parse(expression.strip(), mode="eval")
        val = _eval_ast(tree)
        if val.is_integer() and abs(val) < 1e15:
            return str(int(val))
        return f"{val:.10g}"
    except Exception as exc:
        return f"Calculator error: {exc}"


def web_search(query: str, max_results: int = 5) -> list[dict[str, str]]:
    """Live web search via `ddgs` with DuckDuckGo HTML fallback."""
    results: list[dict[str, str]] = []
    try:
        from ddgs import DDGS

        with DDGS() as ddgs:
            for item in ddgs.text(query, max_results=max_results):
                results.append({
                    "title": str(item.get("title", "")).strip(),
                    "url": str(item.get("href") or item.get("url") or "").strip(),
                    "snippet": str(item.get("body") or item.get("snippet") or "").strip(),
                })
        if results:
            return results
    except Exception:
        pass

    # Fallback: DuckDuckGo lite HTML endpoint
    try:
        url = "https://html.duckduckgo.com/html/?q=" + urllib.parse.quote_plus(query)
        resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=12)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")
        for node in soup.select(".result")[:max_results]:
            a = node.select_one(".result__a")
            snip = node.select_one(".result__snippet")
            if a is None:
                continue
            results.append({
                "title": a.get_text(" ", strip=True),
                "url": str(a.get("href", "")).strip(),
                "snippet": snip.get_text(" ", strip=True) if snip else "",
            })
    except Exception as exc:
        return [{"title": "Search error", "url": "", "snippet": str(exc)}]
    return results


def fetch_webpage(url: str, max_chars: int = 2500) -> str:
    """Fetch and extract readable text from a public URL."""
    try:
        resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=12)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")
        for tag in soup(["script", "style", "noscript", "header", "footer", "nav"]):
            tag.decompose()
        text = " ".join(soup.get_text(" ", strip=True).split())
        return text[:max_chars]
    except Exception as exc:
        return f"Fetch error: {exc}"


class TextEpisodicMemory:
    """BURG Q CPU-resident EpisodicContextStore keyed by deterministic 64-dim hashed embeddings."""

    def __init__(self, dim: int = 64, capacity: int = 1024) -> None:
        self.dim = dim
        self.store = EpisodicContextStore(key_dim=dim, value_dim=1, capacity=capacity)
        self.texts: list[str] = []

    def _embed(self, text: str) -> torch.Tensor:
        vec = torch.zeros(1, self.dim, dtype=torch.float32)
        tokens = re.findall(r"\w+", text.lower())
        if not tokens:
            tokens = [text.lower()[:8] or "empty"]
        for tok in tokens:
            h = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(h[:4], "little") % self.dim
            sign = 1.0 if (h[4] & 1) == 0 else -1.0
            vec[0, idx] += sign
        return vec

    def add(self, text: str) -> None:
        idx = len(self.texts)
        self.texts.append(text)
        self.store.write(self._embed(text), torch.tensor([[float(idx)]], dtype=torch.float32))

    def search(self, query: str, top_k: int = 3) -> list[str]:
        if self.store.count == 0:
            return []
        vals, _ = self.store.retrieve(self._embed(query), top_k=min(top_k, self.store.count))
        out: list[str] = []
        for idx_f in vals.reshape(-1).tolist():
            i = int(round(idx_f))
            if 0 <= i < len(self.texts) and self.texts[i] not in out:
                out.append(self.texts[i])
        return out


def dispatch_tool(name: str, arguments: dict[str, Any]) -> str:
    n = name.lower()
    if n in ("web_search", "search", "google", "bing"):
        q = str(arguments.get("query") or arguments.get("q") or "")
        return json.dumps(web_search(q, max_results=int(arguments.get("max_results", 5))), ensure_ascii=False)
    if n in ("fetch_webpage", "fetch", "browse", "open_url"):
        return fetch_webpage(str(arguments.get("url", "")))
    if n in ("python_calc", "calc", "calculator", "math"):
        return python_calc(str(arguments.get("expression") or arguments.get("expr") or ""))
    return f"Unknown tool: {name}"


def load_agent_model(ckpt_dir: Path) -> tuple[Any, Any, torch.device]:
    from burgq.llm import FastQuantumModel

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tok = FastQuantumModel.from_pretrained(ckpt_dir, device=device)
    model.eval()
    return model, tok, device


def generate_reply(
    model: Any,
    tok: Any,
    device: torch.device,
    prompt: str,
    *,
    max_new_tokens: int = 160,
    temperature: float = 0.6,
    top_p: float = 0.9,
) -> str:
    im_end = tok.token_to_id("<|im_end|>") if hasattr(tok, "token_to_id") else None
    stop_ids = [tok.eos_token_id] + ([int(im_end)] if im_end is not None else [])
    p_ids = tok.encode(prompt, add_bos=True, add_eos=False)
    # Keep last 800 tokens if prompt gets long
    if len(p_ids) > 800:
        p_ids = p_ids[-800:]
    inp = torch.tensor([p_ids], dtype=torch.long, device=device)
    gen = model.generate(
        inp,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        repetition_penalty=1.1,
        eos_token_id=tok.eos_token_id,
        stop_token_ids=stop_ids,
    )
    return tok.decode(gen[0, len(p_ids) :].tolist(), skip_special_tokens=False).replace("<|im_end|>", "").replace("<|eos|>", "").strip()


def run_self_test() -> None:
    print("=== Burg Mantis Agent Self-Test ===")
    calc_out = python_calc("sqrt(144) + 15 * 3")
    print(f"[CALC] sqrt(144) + 15 * 3 = {calc_out}")
    assert calc_out == "57", f"Expected 57, got {calc_out}"

    mem = TextEpisodicMemory()
    mem.add("User's favorite language is Hinglish and project is BurgQ.")
    mem.add("RTX 5050 Laptop GPU has 8 GB VRAM.")
    hits = mem.search("What GPU does the laptop have?", top_k=1)
    print(f"[MEMORY] Retrieved: {hits}")
    assert hits and "RTX 5050" in hits[0]

    res = web_search("Python latest stable release", max_results=3)
    print(f"[WEB] Returned {len(res)} results; top: {res[0]['title'] if res else 'NONE'}")
    assert res and res[0].get("title") and res[0].get("title") != "Search error", f"Web search failed: {res}"
    print("=== SELF-TEST PASSED ===")


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive chat + live web research agent for BurgQ-Omni-46M.")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CKPT_DIR)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--serve", action="store_true")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    mem = TextEpisodicMemory()
    model = None
    tok = None
    device = torch.device("cpu")
    if args.checkpoint.is_dir() and (args.checkpoint / "model.safetensors").is_file():
        print(f"Loading checkpoint: {args.checkpoint}...", flush=True)
        model, tok, device = load_agent_model(args.checkpoint)
        print(f"Loaded on {device} (vocab={tok.vocab_size})", flush=True)
    else:
        print(f"No checkpoint found at {args.checkpoint} yet. Slash tools (/web, /fetch, /calc, /mem) still work!", flush=True)

    if args.serve:
        from burgq.serve import create_openai_server

        def _gen_fn(prompt: str, max_tokens: int) -> str:
            if model is None:
                return "Model checkpoint not ready yet."
            return generate_reply(model, tok, device, prompt, max_new_tokens=max_tokens)

        srv = create_openai_server(model_name="burg-mantis", generate_fn=_gen_fn, host="127.0.0.1", port=args.port)
        print(f"OpenAI-compatible API running at http://127.0.0.1:{args.port}/v1", flush=True)
        srv.serve_forever()
        return

    print("\nCommands: /web <query> | /fetch <url> | /calc <expr> | /mem <query> | /status | /quit\n")
    while True:
        try:
            user_msg = input("You > ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not user_msg:
            continue
        if user_msg.lower() in ("/quit", "/exit"):
            break
        if user_msg.startswith("/web "):
            q = user_msg[5:].strip()
            hits = web_search(q, max_results=5)
            for i, h in enumerate(hits, 1):
                print(f"  {i}. {h['title']}\n     {h['url']}\n     {h['snippet'][:180]}")
            mem.add(f"Web search '{q}': " + "; ".join(h["title"] for h in hits[:3]))
            continue
        if user_msg.startswith("/fetch "):
            txt = fetch_webpage(user_msg[7:].strip())
            print(txt[:1500])
            continue
        if user_msg.startswith("/calc "):
            print("= " + python_calc(user_msg[6:].strip()))
            continue
        if user_msg.startswith("/mem "):
            for h in mem.search(user_msg[5:].strip(), top_k=3):
                print("  • " + h)
            continue
        if user_msg == "/status":
            sp = DEFAULT_RUN_DIR / "status.json"
            print(sp.read_text(encoding="utf-8") if sp.is_file() else "No status.json yet.")
            continue

        if model is None:
            print("Model checkpoint not ready yet. Use /web, /fetch, /calc, or wait for step 50.")
            continue

        recalled = mem.search(user_msg, top_k=2)
        mem_ctx = ("\nRelevant memory: " + " | ".join(recalled)) if recalled else ""
        prompt = (
            f"<|im_start|>system\n{SYSTEM_PROMPT}{mem_ctx}<|im_end|>\n"
            f"<|im_start|>user\n{user_msg}<|im_end|>\n<|im_start|>assistant\n"
        )
        reply = ""
        for _ in range(3):
            reply = generate_reply(model, tok, device, prompt)
            m = TOOL_CALL_RE.search(reply)
            if not m:
                break
            try:
                call = json.loads(m.group(1))
                tname = str(call.get("name", ""))
                targs = dict(call.get("arguments") or {})
                print(f"  [tool] {tname}({targs})", flush=True)
                tres = dispatch_tool(tname, targs)
            except Exception as exc:
                tres = f"Tool parse error: {exc}"
            prompt += f"{reply}<|im_end|>\n<|im_start|>tool\n<tool_response>{tres[:1200]}</tool_response><|im_end|>\n<|im_start|>assistant\n"
        print(f"Burg Mantis > {reply}\n")
        mem.add(f"User: {user_msg} | Assistant: {reply[:200]}")


if __name__ == "__main__":
    main()
