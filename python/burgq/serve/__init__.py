"""OpenAI-compatible local HTTP inference server + production vLLM launcher wrapper."""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import torch


def create_openai_server(
    model: Any,
    tokenizer: Any,
    *,
    host: str = "127.0.0.1",
    port: int = 0,
    model_id: str = "burgq-lm",
) -> tuple[ThreadingHTTPServer, str]:
    """Create a zero-dependency OpenAI-compatible HTTP server (`/health`, `/v1/models`, `/v1/chat/completions`)."""
    model.eval()
    device = next(model.parameters()).device

    class _Handler(BaseHTTPRequestHandler):
        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            del format, args

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/health":
                self._send_json(200, {"status": "ok", "model": model_id, "version": "2.0.0"})
            elif self.path == "/v1/models":
                self._send_json(200, {
                    "object": "list",
                    "data": [{"id": model_id, "object": "model", "created": int(time.time()), "owned_by": "burgq"}],
                })
            else:
                self._send_json(404, {"error": f"Unknown path '{self.path}'"})

        def do_POST(self) -> None:  # noqa: N802
            if self.path != "/v1/chat/completions":
                self._send_json(404, {"error": f"Unknown path '{self.path}'"})
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            req = json.loads(raw.decode("utf-8"))
            messages = req.get("messages", [])
            max_tokens = int(req.get("max_tokens", 16))
            temperature = float(req.get("temperature", 0.0))
            prompt = "".join(f"{m.get('role', 'user')}: {m.get('content', '')}\n" for m in messages) + "assistant: "
            p_ids = tokenizer.encode(prompt, add_bos=True, add_eos=False)
            p_t = torch.tensor([p_ids], dtype=torch.long, device=device)
            with torch.no_grad():
                out_ids = model.generate(p_t, max_new_tokens=max_tokens, temperature=temperature)
            gen_ids = out_ids[0, len(p_ids) :].tolist()
            reply = tokenizer.decode(gen_ids)
            self._send_json(200, {
                "id": f"chatcmpl-burgq-{int(time.time() * 1000)}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": model_id,
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": reply},
                    "finish_reason": "stop",
                }],
                "usage": {
                    "prompt_tokens": len(p_ids),
                    "completion_tokens": len(gen_ids),
                    "total_tokens": len(p_ids) + len(gen_ids),
                },
            })

    server = ThreadingHTTPServer((host, int(port)), _Handler)
    actual_host, actual_port = server.server_address[:2]
    url = f"http://{actual_host}:{actual_port}"
    return server, url


def start_background_server(server: ThreadingHTTPServer) -> threading.Thread:
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    return th


def launch_vllm_server(model_path: str, *, host: str = "0.0.0.0", port: int = 8000) -> Any:
    """Launch production vLLM OpenAI server (requires optional `burgq[serve]`)."""
    try:
        import vllm  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "Production vLLM serving requires 'vllm'. Install with: pip install 'burgq[serve]'"
        ) from exc
    import subprocess
    import sys

    return subprocess.Popen([sys.executable, "-m", "vllm.entrypoints.openai.api_server", "--model", model_path, "--host", host, "--port", str(port)])


__all__ = ["create_openai_server", "launch_vllm_server", "start_background_server"]
