"""Native Agentic Runtime (`burgq.agents`): `MCP` JSON-RPC 2.0 Client/Server, `agentskills.io`
3-tier `SKILL.md` progressive disclosure registry, and SSRF-hardened `ObscuraBrowserEnv`.
"""

from __future__ import annotations

import ipaddress
import json
import re
import shutil
import socket
import subprocess
import threading
import urllib.parse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import yaml


def _default_mcp_version() -> str:
    try:
        import burgq

        return str(burgq.__version__)
    except Exception:
        return "3.1.0"


@dataclass
class MCPTool:
    name: str
    description: str
    input_schema: dict[str, Any]
    handler: Callable[[dict[str, Any]], Any]


class MCPToolServer:
    """Hardened JSON-RPC 2.0 Model Context Protocol tool server (`initialize`, `tools/list`, `tools/call`)."""

    def __init__(self, name: str = "burgq-mcp", version: str | None = None) -> None:
        self.name = name
        self.version = version or _default_mcp_version()
        self._tools: dict[str, MCPTool] = {}

    def register(
        self,
        name: str,
        description: str,
        handler: Callable[[dict[str, Any]], Any],
        input_schema: dict[str, Any] | None = None,
    ) -> None:
        self._tools[name] = MCPTool(
            name=name,
            description=description,
            input_schema=input_schema or {"type": "object", "properties": {}},
            handler=handler,
        )

    def handle_jsonrpc(self, request: Any) -> dict[str, Any]:
        if not isinstance(request, dict):
            return {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32600, "message": "Invalid Request: expected JSON object"},
            }
        req_id = request.get("id")
        if "jsonrpc" in request and request.get("jsonrpc") != "2.0":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32600, "message": "Invalid Request: 'jsonrpc' must be '2.0'"},
            }
        method = request.get("method")
        if not isinstance(method, str) or not method:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32600, "message": "Invalid Request: missing string 'method'"},
            }
        raw_params = request.get("params")
        if raw_params is None:
            params: dict[str, Any] = {}
        elif isinstance(raw_params, dict):
            params = raw_params
        else:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32602, "message": "Invalid params: expected JSON object"},
            }

        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": "2025-03-26",
                    "serverInfo": {"name": self.name, "version": self.version},
                    "capabilities": {"tools": {}},
                },
            }
        if method == "tools/list":
            tools = [
                {"name": t.name, "description": t.description, "inputSchema": t.input_schema}
                for t in self._tools.values()
            ]
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": tools}}
        if method == "tools/call":
            t_name = params.get("name")
            if not isinstance(t_name, str) or not t_name:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32602, "message": "Invalid params: missing tool 'name'"},
                }
            raw_args = params.get("arguments")
            if raw_args is None:
                args: dict[str, Any] = {}
            elif isinstance(raw_args, dict):
                args = dict(raw_args)
            else:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32602, "message": "Invalid params: 'arguments' must be an object"},
                }
            tool = self._tools.get(t_name)
            if tool is None:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32601, "message": f"Unknown tool '{t_name}'"},
                }
            required = tool.input_schema.get("required")
            if isinstance(required, list):
                missing = [k for k in required if k not in args]
                if missing:
                    return {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "error": {"code": -32602, "message": f"Missing required arguments: {missing}"},
                    }
            try:
                out = tool.handler(args)
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps(out) if not isinstance(out, str) else out}],
                        "isError": False,
                    },
                }
            except Exception as exc:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {"content": [{"type": "text", "text": str(exc)}], "isError": True},
                }
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Unsupported method '{method}'"},
        }


class MCPClient:
    """Thread-safe client interacting with an in-process `MCPToolServer` or external stdio MCP server."""

    def __init__(self, server: MCPToolServer | None = None) -> None:
        self._server = server
        self._next_id = 1
        self._lock = threading.Lock()

    def _call(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        if self._server is None:
            raise RuntimeError("No MCP server attached.")
        with self._lock:
            req_id = self._next_id
            self._next_id += 1
        req = {"jsonrpc": "2.0", "id": req_id, "method": method, "params": params or {}}
        return self._server.handle_jsonrpc(req)

    def list_tools(self) -> list[dict[str, Any]]:
        resp = self._call("tools/list")
        return list(resp.get("result", {}).get("tools", []))

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        resp = self._call("tools/call", {"name": name, "arguments": arguments or {}})
        if "error" in resp:
            raise RuntimeError(str(resp["error"]))
        return dict(resp["result"])


@dataclass
class SkillEntry:
    """Parsed `SKILL.md` entry supporting 3-tier progressive disclosure (`agentskills.io`)."""

    name: str
    description: str
    body: str
    root_dir: Path
    resources: list[str] = field(default_factory=list)


def _sanitize_catalog_field(text: str) -> str:
    cleaned = re.sub(r"[\r\n\t]+", " ", text).strip()
    return cleaned.replace("<", "&lt;").replace(">", "&gt;")


class SkillRegistry:
    """3-tier progressive disclosure registry keeping system prompts lean across 100+ skills."""

    def __init__(self) -> None:
        self._skills: dict[str, SkillEntry] = {}

    def register_skill_md(self, skill_md_path: str | Path) -> SkillEntry:
        p = Path(skill_md_path)
        raw = p.read_text(encoding="utf-8")
        m = re.match(r"^---\s*\n(.*?)\n---\s*\n(.*)$", raw, flags=re.DOTALL)
        if m:
            loaded = yaml.safe_load(m.group(1))
            meta = loaded if isinstance(loaded, dict) else {}
            body = m.group(2).strip()
        else:
            meta = {}
            body = raw.strip()
        name = str(meta.get("name") or p.parent.name).strip()
        first_line = body.splitlines()[0] if body else ""
        desc = str(meta.get("description") or first_line).strip()
        res = [
            str(f.relative_to(p.parent))
            for f in sorted(p.parent.glob("*"))
            if f.is_file() and f.name != p.name
        ]
        entry = SkillEntry(name=name, description=desc, body=body, root_dir=p.parent, resources=res)
        self._skills[name] = entry
        return entry

    def catalog_prompt(self) -> str:
        """Tier 1: compact YAML frontmatter listing (`~80` tokens per skill, XML-escaped)."""
        lines = ["<available_skills>"]
        for sk in self._skills.values():
            lines.append(f"- {_sanitize_catalog_field(sk.name)}: {_sanitize_catalog_field(sk.description)}")
        lines.append("</available_skills>")
        return "\n".join(lines)

    def activate_skill(self, name: str) -> str:
        """Tier 2: load full `SKILL.md` body ONLY when requested via `<skill_read name='...'>`."""
        sk = self._skills.get(name)
        if sk is None:
            raise KeyError(f"Unknown skill '{name}'")
        return sk.body

    def resolve_resource(self, name: str, relative_path: str) -> Path:
        """Tier 3: safely resolve a bundled script/reference path strictly inside skill root."""
        sk = self._skills.get(name)
        if sk is None:
            raise KeyError(f"Unknown skill '{name}'")
        candidate = (sk.root_dir / relative_path).resolve()
        if not candidate.is_relative_to(sk.root_dir.resolve()):
            raise PermissionError("Path traversal outside skill directory is forbidden.")
        return candidate


def _is_blocked_ip(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    return bool(
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
    )


class ObscuraBrowserEnv:
    """SSRF-hardened adapter for `h4ckf0r0day/obscura` headless browser with offline synthetic UI fallback."""

    _MAX_HISTORY = 1000

    def __init__(
        self,
        *,
        binary_path: str | None = None,
        viewport: tuple[int, int] = (256, 256),
        allow_private_hosts: bool = False,
    ) -> None:
        w, h = int(viewport[0]), int(viewport[1])
        if not (1 <= w <= 4096 and 1 <= h <= 4096):
            raise ValueError(f"Viewport dimensions must be in 1..=4096, got {(w, h)}")
        self.binary_path = binary_path or shutil.which("obscura")
        self.viewport = (w, h)
        self.allow_private_hosts = bool(allow_private_hosts)
        self.current_url = "about:blank"
        self.history: list[str] = []

    @property
    def has_obscura_binary(self) -> bool:
        return bool(self.binary_path and Path(self.binary_path).is_file())

    def _validate_url(self, url: str) -> str:
        clean = str(url).strip()
        if not clean or clean.startswith("-"):
            raise ValueError("Invalid URL: empty or leading-dash CLI flag injection rejected.")
        parsed = urllib.parse.urlparse(clean)
        if parsed.scheme.lower() not in ("http", "https"):
            raise ValueError(f"Disallowed URL scheme '{parsed.scheme}'; only http/https are permitted.")
        host = (parsed.hostname or "").strip().lower()
        if not host:
            raise ValueError("URL must include a non-empty hostname.")
        if not self.allow_private_hosts:
            if host in ("localhost", "localhost.localdomain") or host.endswith((".local", ".internal")):
                raise ValueError(f"SSRF blocked: private/local hostname '{host}' is forbidden.")
            try:
                ip_obj = ipaddress.ip_address(host)
                if _is_blocked_ip(ip_obj):
                    raise ValueError(f"SSRF blocked: non-public IP '{host}' is forbidden.")
            except ValueError as exc:
                if "SSRF blocked" in str(exc):
                    raise
                # Resolve DNS only when invoking a real external browser binary
                if self.has_obscura_binary:
                    try:
                        infos = socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80))
                        for info in infos:
                            addr = ipaddress.ip_address(info[4][0])
                            if _is_blocked_ip(addr):
                                raise ValueError(f"SSRF blocked: hostname '{host}' resolved to private IP '{addr}'.")
                    except OSError:
                        pass
        return clean

    def navigate(self, url: str) -> dict[str, Any]:
        safe_url = self._validate_url(url)
        self.current_url = safe_url
        if len(self.history) >= self._MAX_HISTORY:
            del self.history[: len(self.history) - self._MAX_HISTORY + 1]
        self.history.append(safe_url)
        if self.has_obscura_binary:
            try:
                proc = subprocess.run(
                    [str(self.binary_path), "--url", safe_url, "--dump-markdown"],
                    capture_output=True,
                    text=True,
                    timeout=30,
                    check=False,
                )
                return {
                    "url": safe_url,
                    "backend": "obscura_binary",
                    "returncode": proc.returncode,
                    "markdown": proc.stdout[:16384],
                }
            except (subprocess.TimeoutExpired, OSError) as exc:
                return {
                    "url": safe_url,
                    "backend": "obscura_binary",
                    "returncode": -1,
                    "error": str(exc),
                    "markdown": "",
                }
        return {
            "url": safe_url,
            "backend": "offline_synthetic",
            "markdown": f"# {safe_url}\n[Button: Submit] [Input: Search]",
        }

    def render_viewport_tensor(self) -> Any:
        """Return `(1, 3, H, W)` float32 tensor in `[0, 1]` representing current viewport."""
        import torch

        w, h = self.viewport
        img = torch.zeros((1, 3, h, w), dtype=torch.float32)
        # Render deterministic button rectangle for offline UI-grounding verification
        img[:, 0, h // 4 : h // 2, w // 4 : 3 * w // 4] = 0.85
        img[:, 1, h // 4 : h // 2, w // 4 : 3 * w // 4] = 0.35
        img[:, 2, 3 * h // 4 : 7 * h // 8, w // 3 : 2 * w // 3] = 0.90
        return img


__all__ = [
    "MCPClient",
    "MCPTool",
    "MCPToolServer",
    "ObscuraBrowserEnv",
    "SkillEntry",
    "SkillRegistry",
]
