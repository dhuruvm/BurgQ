"""OpenAI-compatible hardened HTTP inference server + vLLM plugin registration (`v3.1 LTS`).

Hardening:
- Socket read timeout (`HTTP 408`) + bounded concurrency semaphore (`HTTP 503`)
- Pre-auth LRU-bounded sliding-window per-IP rate limiting (`HTTP 429`) across GET & POST
- `4 MiB` request-body limit (`HTTP 413`) + strict Content-Length / JSON / schema validation (`HTTP 400`)
- Constant-time Bearer `api_key` enforcement (`HTTP 401`), including `/metrics` when auth enabled
- Single-GPU serialization mutex + clean SSE disconnect handling
- `/healthz`, `/health`, `/v1/models`, `/metrics` (Prometheus 0.0.4)
- `register_vllm_models()` entry point registered under `vllm.general_plugins`
"""

from __future__ import annotations

import collections
import hmac
import json
import math
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import torch

from burgq.observability import MetricsRegistry, render_prometheus_metrics

_MAX_BODY_BYTES = 4 * 1024 * 1024  # 4 MiB
_ALLOWED_ROLES = frozenset({"system", "user", "assistant", "tool"})


def _extract_prompt_and_images(messages: list[dict[str, Any]]) -> tuple[str, list[str]]:
    """Format OpenAI messages into ChatML and collect any multimodal `image_url` references."""
    parts: list[str] = []
    image_urls: list[str] = []
    for m in messages:
        role = str(m.get("role", "user"))
        content = m.get("content", "")
        if isinstance(content, list):
            text_segs: list[str] = []
            for block in content:
                if not isinstance(block, dict):
                    continue
                btype = block.get("type")
                if btype == "text":
                    text_segs.append(str(block.get("text", "")))
                elif btype == "image_url":
                    img = block.get("image_url", {})
                    url = img.get("url", "") if isinstance(img, dict) else str(img)
                    if url:
                        image_urls.append(str(url))
                        text_segs.append("<|image|>")
            body = "".join(text_segs)
        else:
            body = str(content)
        parts.append(f"<|im_start|>{role}\n{body}<|im_end|>\n")
    parts.append("<|im_start|>assistant\n")
    return "".join(parts), image_urls


class _RateLimiter:
    """LRU-bounded sliding-window per-client rate limiter (prevents unbounded IP dict growth)."""

    def __init__(self, max_per_minute: int, max_clients: int = 4096) -> None:
        self.max_per_minute = max(0, int(max_per_minute))
        self.max_clients = max(16, int(max_clients))
        self._lock = threading.Lock()
        self._hits: collections.OrderedDict[str, collections.deque[float]] = collections.OrderedDict()

    def allow(self, client_ip: str) -> bool:
        if self.max_per_minute <= 0:
            return True
        now = time.monotonic()
        cutoff = now - 60.0
        with self._lock:
            dq = self._hits.get(client_ip)
            if dq is None:
                if len(self._hits) >= self.max_clients:
                    # Evict stale buckets first, then oldest LRU key
                    stale = [k for k, v in self._hits.items() if not v or v[-1] < cutoff]
                    for k in stale[: max(1, len(stale))]:
                        del self._hits[k]
                    while len(self._hits) >= self.max_clients:
                        self._hits.popitem(last=False)
                dq = collections.deque()
                self._hits[client_ip] = dq
            else:
                self._hits.move_to_end(client_ip)
            while dq and dq[0] < cutoff:
                dq.popleft()
            if len(dq) >= self.max_per_minute:
                return False
            dq.append(now)
            return True


def create_openai_server(
    model: Any,
    tokenizer: Any,
    *,
    host: str = "127.0.0.1",
    port: int = 0,
    model_id: str = "burgq-lm",
    api_key: str | None = None,
    max_requests_per_minute: int = 120,
    max_body_bytes: int = _MAX_BODY_BYTES,
    request_timeout_s: float = 15.0,
    max_concurrent_requests: int = 32,
    require_auth_for_metrics: bool = True,
    metrics: MetricsRegistry | None = None,
) -> tuple[ThreadingHTTPServer, str]:
    """Create a hardened zero-dependency OpenAI-compatible HTTP server."""
    if api_key is not None and not str(api_key).strip():
        raise ValueError("api_key cannot be empty whitespace; pass None to disable authentication.")
    model.eval()
    params = list(model.parameters())
    device = params[0].device if params else torch.device("cpu")
    gpu_mutex = threading.Lock()
    concurrency_sem = threading.BoundedSemaphore(max(1, int(max_concurrent_requests)))
    limiter = _RateLimiter(max_requests_per_minute)
    reg = metrics or MetricsRegistry()

    class _Handler(BaseHTTPRequestHandler):
        def setup(self) -> None:
            super().setup()
            try:
                self.connection.settimeout(float(request_timeout_s))
            except Exception:
                pass

        def _client_ip(self) -> str:
            return self.client_address[0] if self.client_address else "unknown"

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            try:
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass

        def _check_auth(self) -> bool:
            if api_key is None:
                return True
            hdr = self.headers.get("Authorization", "")
            expected = f"Bearer {api_key}"
            return hmac.compare_digest(hdr, expected)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            del format, args

        def do_GET(self) -> None:  # noqa: N802
            if not limiter.allow(self._client_ip()):
                reg.inc_counter("http_429_total")
                self._send_json(429, {"error": "Rate limit exceeded."})
                return
            if self.path in ("/health", "/healthz"):
                import burgq as _bq

                self._send_json(200, {"status": "ok", "model": model_id, "version": _bq.__version__})
            elif self.path == "/metrics":
                if require_auth_for_metrics and not self._check_auth():
                    reg.inc_counter("http_401_total")
                    self._send_json(401, {"error": "Unauthorized"})
                    return
                body = (reg.render_prometheus() or render_prometheus_metrics()).encode("utf-8")
                try:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
            elif self.path == "/v1/models":
                if not self._check_auth():
                    reg.inc_counter("http_401_total")
                    self._send_json(401, {"error": "Unauthorized"})
                    return
                self._send_json(200, {
                    "object": "list",
                    "data": [{"id": model_id, "object": "model", "created": int(time.time()), "owned_by": "obscuro-studio"}],
                })
            else:
                self._send_json(404, {"error": f"Unknown path '{self.path}'"})

        def do_POST(self) -> None:  # noqa: N802
            if not limiter.allow(self._client_ip()):
                reg.inc_counter("http_429_total")
                self._send_json(429, {"error": "Rate limit exceeded."})
                return
            if self.path != "/v1/chat/completions":
                self._send_json(404, {"error": f"Unknown path '{self.path}'"})
                return
            if not self._check_auth():
                reg.inc_counter("http_401_total")
                self._send_json(401, {"error": "Unauthorized: invalid or missing Bearer token."})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json(400, {"error": "Invalid Content-Length header."})
                return
            if length < 0:
                self._send_json(400, {"error": "Negative Content-Length is invalid."})
                return
            if length > max_body_bytes:
                reg.inc_counter("http_413_total")
                self._send_json(413, {"error": f"Payload exceeds {max_body_bytes} byte limit."})
                return
            try:
                raw = self.rfile.read(length) if length > 0 else b"{}"
            except (socket.timeout, TimeoutError):
                reg.inc_counter("http_408_total")
                self._send_json(408, {"error": "Request body read timed out."})
                return
            try:
                req = json.loads(raw.decode("utf-8"))
            except Exception as exc:
                self._send_json(400, {"error": f"Malformed JSON body: {exc}"})
                return
            if not isinstance(req, dict):
                self._send_json(400, {"error": "Request body must be a JSON object."})
                return

            messages = req.get("messages", [])
            if not isinstance(messages, list):
                self._send_json(400, {"error": "'messages' must be a list of message objects."})
                return
            for msg in messages:
                if not isinstance(msg, dict):
                    self._send_json(400, {"error": "Each item in 'messages' must be a JSON object."})
                    return
                role = str(msg.get("role", "user"))
                if role not in _ALLOWED_ROLES:
                    self._send_json(400, {"error": f"Unsupported message role '{role}'."})
                    return

            try:
                raw_max_toks = req.get("max_tokens", 16)
                if isinstance(raw_max_toks, bool):
                    raise ValueError("max_tokens cannot be boolean")
                max_tokens = int(raw_max_toks)
                if max_tokens < 1 or max_tokens > 4096:
                    raise ValueError("max_tokens must be in [1, 4096]")
                raw_temp = req.get("temperature", 0.0)
                if isinstance(raw_temp, bool):
                    raise ValueError("temperature cannot be boolean")
                temperature = float(raw_temp)
                if not math.isfinite(temperature) or temperature < 0.0 or temperature > 2.0:
                    raise ValueError("temperature must be finite and in [0.0, 2.0]")
            except (TypeError, ValueError) as exc:
                self._send_json(400, {"error": f"Invalid generation parameter: {exc}"})
                return

            stream = bool(req.get("stream", False))
            if not concurrency_sem.acquire(blocking=False):
                reg.inc_counter("http_503_total")
                self._send_json(503, {"error": "Server overloaded; retry later."})
                return
            try:
                prompt, image_urls = _extract_prompt_and_images(messages)
                p_ids = tokenizer.encode(prompt, add_bos=True, add_eos=False)
                p_t = torch.tensor([p_ids], dtype=torch.long, device=device)

                t0 = time.perf_counter()
                with gpu_mutex, torch.no_grad():
                    out_ids = model.generate(p_t, max_new_tokens=max_tokens, temperature=temperature)
                latency_ms = (time.perf_counter() - t0) * 1000.0
                gen_ids = out_ids[0, len(p_ids) :].tolist()
                reply = tokenizer.decode(gen_ids)
                reg.inc_counter("chat_requests_total")
                reg.inc_counter("completion_tokens_total", float(len(gen_ids)))
                reg.set_gauge("last_latency_ms", latency_ms)
            except Exception:
                reg.inc_counter("http_500_total")
                self._send_json(500, {"error": "Internal inference error."})
                return
            finally:
                concurrency_sem.release()

            cmpl_id = f"chatcmpl-burgq-{int(time.time() * 1000)}"
            created = int(time.time())
            if stream:
                try:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()
                    for tid in gen_ids:
                        tok_txt = tokenizer.decode([tid])
                        chunk = {
                            "id": cmpl_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_id,
                            "choices": [{"index": 0, "delta": {"content": tok_txt}, "finish_reason": None}],
                        }
                        self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                    done = {
                        "id": cmpl_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_id,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    }
                    self.wfile.write(f"data: {json.dumps(done)}\n\ndata: [DONE]\n\n".encode("utf-8"))
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
                return

            payload: dict[str, Any] = {
                "id": cmpl_id,
                "object": "chat.completion",
                "created": created,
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
            }
            if image_urls:
                payload["burgq_images_received"] = len(image_urls)
            self._send_json(200, payload)

    server = ThreadingHTTPServer((host, int(port)), _Handler)
    actual_host, actual_port = server.server_address[:2]
    url = f"http://{actual_host}:{actual_port}"
    return server, url


def start_background_server(server: ThreadingHTTPServer) -> threading.Thread:
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    return th


def register_vllm_models() -> dict[str, Any]:
    """Entry point invoked by vLLM `vllm.general_plugins` to register BURG Q architectures."""
    try:
        from vllm import ModelRegistry  # type: ignore[import-not-found]
    except ImportError:
        return {"registered": False, "reason": "vllm not installed"}
    from burgq.llm.fast_model import BurgQCausalLM

    ModelRegistry.register_model("BurgQCausalLM", BurgQCausalLM)
    return {"registered": True, "models": ["BurgQCausalLM"]}


def launch_vllm_server(model_path: str, *, host: str = "127.0.0.1", port: int = 8000) -> Any:
    """Launch production vLLM OpenAI server (requires optional `burgq[serve]`)."""
    try:
        import vllm  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "Production vLLM serving requires 'vllm'. Install with: pip install 'burgq[serve]'"
        ) from exc
    import subprocess
    import sys

    return subprocess.Popen([
        sys.executable, "-m", "vllm.entrypoints.openai.api_server",
        "--model", model_path, "--host", host, "--port", str(port),
    ])


__all__ = [
    "create_openai_server",
    "launch_vllm_server",
    "register_vllm_models",
    "start_background_server",
]
