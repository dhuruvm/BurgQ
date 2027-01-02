"""Deterministic RLVR verifiers (`burgq.verifiers`) for `GRPOTrainer` / `GSPOTrainer`:
- `MathVerifier` (bounded AST arithmetic/LaTeX evaluator; zero `eval()` / `sympify()` RCE)
- `SandboxedPythonVerifier` (isolated tempdir, import guard, output cap, full process-tree kill)
- `JsonToolSchemaVerifier` (streaming `JSONDecoder.raw_decode` extraction)
- `UIBoundingBoxIoUVerifier` (`[0..1000]` ScreenSpot / browser grounding)
- `QuantumCircuitFidelityVerifier`
"""

from __future__ import annotations

import ast
import json
import math
import operator
import os
import re
import signal
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

_MAX_MATH_EXPR_LEN = 256
_MAX_MATH_AST_NODES = 64
_MAX_MATH_EXPONENT = 64.0
_MAX_MATH_BASE = 1e6

_SAFE_BINOPS: dict[type[ast.operator], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}

_SAFE_FUNCS: dict[str, Any] = {
    "abs": abs,
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "log": math.log,
    "exp": math.exp,
    "floor": math.floor,
    "ceil": math.ceil,
}

_SAFE_CONSTS: dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
}


def _extract_balanced_boxed(text: str) -> str | None:
    """Extract the content of the last balanced `\\boxed{...}` expression (supports nested braces)."""
    marker = r"\boxed{"
    idx = text.rfind(marker)
    if idx < 0:
        return None
    start = idx + len(marker)
    depth = 1
    pos = start
    n = len(text)
    while pos < n and depth > 0:
        ch = text[pos]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start:pos].strip()
        pos += 1
    return None


def _extract_final_answer(text: str) -> str:
    boxed = _extract_balanced_boxed(text)
    if boxed is not None:
        return boxed
    m2 = re.search(r"####\s*([^\n]+)", text)
    if m2:
        return m2.group(1).strip()
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    return lines[-1] if lines else text.strip()


def _replace_latex_frac_and_sqrt(expr: str) -> str:
    """Expand nested `\\frac{a}{b}` and `\\sqrt{x}` into arithmetic expressions without regex backtracking."""
    s = expr.strip()
    s = s.replace("$", "").replace(r"\left", "").replace(r"\right", "")
    s = s.replace(r"\cdot", "*").replace(r"\times", "*").replace(r"\div", "/")
    s = s.replace(r"\pi", "pi").replace("^", "**")

    def _read_braced(src: str, pos: int) -> tuple[str, int] | None:
        if pos >= len(src) or src[pos] != "{":
            return None
        depth = 1
        i = pos + 1
        while i < len(src) and depth > 0:
            if src[i] == "{":
                depth += 1
            elif src[i] == "}":
                depth -= 1
            i += 1
        if depth != 0:
            return None
        return src[pos + 1 : i - 1], i

    for _ in range(16):
        changed = False
        idx = s.find(r"\frac{")
        if idx >= 0:
            first = _read_braced(s, idx + 5)
            if first is not None:
                num, p2 = first
                second = _read_braced(s, p2)
                if second is not None:
                    den, p3 = second
                    s = f"{s[:idx]}(({num})/({den})){s[p3:]}"
                    changed = True
        idx_sq = s.find(r"\sqrt{")
        if idx_sq >= 0:
            arg = _read_braced(s, idx_sq + 5)
            if arg is not None:
                inner, p2 = arg
                s = f"{s[:idx_sq]}sqrt({inner}){s[p2:]}"
                changed = True
        if not changed:
            break
    return s.strip()


def _safe_eval_math(expr: str) -> float | None:
    """Strictly bounded AST arithmetic evaluator (zero `eval()`, zero `sympify()` RCE/DoS)."""
    if not expr or len(expr) > _MAX_MATH_EXPR_LEN:
        return None
    norm = _replace_latex_frac_and_sqrt(expr)
    if not norm or len(norm) > _MAX_MATH_EXPR_LEN:
        return None
    try:
        tree = ast.parse(norm, mode="eval")
    except SyntaxError:
        return None

    node_count = 0

    def _eval(node: ast.AST) -> float:
        nonlocal node_count
        node_count += 1
        if node_count > _MAX_MATH_AST_NODES:
            raise ValueError("Expression AST exceeds complexity budget")
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                raise ValueError("Only numeric constants are allowed")
            val = float(node.value)
            if not math.isfinite(val):
                raise ValueError("Non-finite constant")
            return val
        if isinstance(node, ast.Name):
            if node.id in _SAFE_CONSTS:
                return _SAFE_CONSTS[node.id]
            raise ValueError(f"Unknown symbol '{node.id}'")
        if isinstance(node, ast.UnaryOp):
            operand = _eval(node.operand)
            if isinstance(node.op, ast.UAdd):
                return +operand
            if isinstance(node.op, ast.USub):
                return -operand
            raise ValueError("Unsupported unary operator")
        if isinstance(node, ast.BinOp):
            left = _eval(node.left)
            right = _eval(node.right)
            if isinstance(node.op, ast.Pow):
                if abs(right) > _MAX_MATH_EXPONENT or abs(left) > _MAX_MATH_BASE:
                    raise ValueError("Exponentiation bounds exceeded")
                res = float(left**right)
                if not math.isfinite(res):
                    raise ValueError("Non-finite power result")
                return res
            op_fn = _SAFE_BINOPS.get(type(node.op))
            if op_fn is None:
                raise ValueError("Unsupported binary operator")
            if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0.0:
                raise ZeroDivisionError("Division by zero")
            res = float(op_fn(left, right))
            if not math.isfinite(res):
                raise ValueError("Non-finite arithmetic result")
            return res
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.keywords or len(node.args) != 1:
                raise ValueError("Only 1-arg whitelisted math calls allowed")
            fn = _SAFE_FUNCS.get(node.func.id)
            if fn is None:
                raise ValueError(f"Disallowed function '{node.func.id}'")
            res = float(fn(_eval(node.args[0])))
            if not math.isfinite(res):
                raise ValueError("Non-finite function result")
            return res
        raise ValueError(f"Disallowed AST node: {type(node).__name__}")

    try:
        return _eval(tree)
    except Exception:
        return None


class MathVerifier:
    """Deterministic mathematical equivalence verifier (safe AST + LaTeX arithmetic; zero `sympify` RCE)."""

    def score(self, response: str, expected: str, *, tol: float = 1e-6) -> float:
        cand = _extract_final_answer(response).replace(",", "").strip()
        exp = str(expected).strip().replace(",", "")
        if cand == exp:
            return 1.0
        v_cand = _safe_eval_math(cand)
        v_exp = _safe_eval_math(exp)
        if v_cand is not None and v_exp is not None:
            return 1.0 if abs(v_cand - v_exp) <= tol else 0.0
        try:
            fc, fe = float(cand), float(exp)
            if math.isfinite(fc) and math.isfinite(fe):
                return 1.0 if abs(fc - fe) <= tol else 0.0
        except Exception:
            pass
        return 0.0


_SANDBOX_RUNNER = r"""
import builtins
import importlib.abc
import os
import sys

_BLOCKED_PREFIXES = frozenset({
    "os", "posix", "nt", "shutil", "pathlib", "signal",
    "socket", "_socket", "ssl", "_ssl", "http", "urllib", "ftplib", "smtplib",
    "telnetlib", "xmlrpc", "asyncio", "subprocess", "_posixsubprocess", "_winapi",
    "multiprocessing", "ctypes", "_ctypes", "cffi", "pty", "fcntl", "webbrowser",
    "selectors", "select", "socketserver", "imaplib", "poplib", "nntplib",
})

class _BurgQImportGuard(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        root = fullname.split(".", 1)[0]
        if root in _BLOCKED_PREFIXES or fullname in _BLOCKED_PREFIXES:
            raise PermissionError(f"Module '{fullname}' is disabled in BURG Q verifier sandbox")
        return None

for _bad in ("system", "popen", "spawnl", "spawnle", "spawnlp", "spawnlpe",
             "spawnv", "spawnve", "spawnvp", "spawnvpe", "execl", "execle",
             "execlp", "execlpe", "execv", "execve", "execvp", "execvpe",
             "fork", "forkpty", "kill", "killpg"):
    if hasattr(os, _bad):
        def _deny(*a, _name=_bad, **kw):
            raise PermissionError(f"os.{_name} is disabled in BURG Q verifier sandbox")
        setattr(os, _bad, _deny)

try:
    import resource
    resource.setrlimit(resource.RLIMIT_NOFILE, (32, 32))
except Exception:
    pass

_target = sys.argv[1]
with open(_target, "r", encoding="utf-8") as _f:
    _src = _f.read()
_code = compile(_src, _target, "exec")

sys.meta_path.insert(0, _BurgQImportGuard())
_orig_import = builtins.__import__

def _guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
    root = str(name).split(".", 1)[0]
    if root in _BLOCKED_PREFIXES or name in _BLOCKED_PREFIXES:
        raise PermissionError(f"Module '{name}' is disabled in BURG Q verifier sandbox")
    return _orig_import(name, globals, locals, fromlist, level)

builtins.__import__ = _guarded_import
_ns = {"__name__": "__main__", "__file__": _target}
exec(_code, _ns)
"""


def _kill_process_tree(proc: subprocess.Popen[Any]) -> None:
    """Terminate subprocess and any descendant child processes across POSIX and Windows."""
    try:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                capture_output=True,
                timeout=5,
                check=False,
            )
        else:
            os.killpg(proc.pid, signal.SIGKILL)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


class SandboxedPythonVerifier:
    """Executes Python code checks in a hardened isolated subprocess.

    Provides defense-in-depth (temporary working directory, import-hook blocking of
    network/FFI/subprocess modules, output byte cap, and process-tree termination on timeout).
    For untrusted multi-tenant code in production, run inside an OS container / microVM.
    """

    def __init__(self, timeout_s: float = 2.0, max_output_bytes: int = 65536) -> None:
        if timeout_s <= 0 or not math.isfinite(timeout_s):
            raise ValueError(f"timeout_s must be finite and > 0, got {timeout_s}")
        self.timeout_s = float(timeout_s)
        self.max_output_bytes = max(1024, int(max_output_bytes))

    def run_and_score(self, code: str, expected_stdout: str | None = None) -> dict[str, Any]:
        safe_env = {
            "PATH": os.environ.get("PATH", ""),
            "PYTHONNOUSERSITE": "1",
            "PYTHONIOENCODING": "utf-8",
        }
        if os.name == "nt":
            for k in ("SYSTEMROOT", "COMSPEC", "WINDIR"):
                if k in os.environ:
                    safe_env[k] = os.environ[k]

        with tempfile.TemporaryDirectory(prefix="burgq_sandbox_") as tmp_dir:
            runner_path = Path(tmp_dir) / "_runner.py"
            code_path = Path(tmp_dir) / "solution.py"
            runner_path.write_text(_SANDBOX_RUNNER, encoding="utf-8")
            code_path.write_text(code, encoding="utf-8")

            popen_kwargs: dict[str, Any] = {
                "cwd": tmp_dir,
                "stdout": subprocess.PIPE,
                "stderr": subprocess.PIPE,
                "env": safe_env,
            }
            if os.name == "nt":
                popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
            else:
                popen_kwargs["start_new_session"] = True

            proc = subprocess.Popen([sys.executable, "-I", str(runner_path), str(code_path)], **popen_kwargs)
            try:
                raw_out, raw_err = proc.communicate(timeout=self.timeout_s)
            except subprocess.TimeoutExpired:
                _kill_process_tree(proc)
                try:
                    proc.communicate(timeout=1.0)
                except Exception:
                    pass
                return {"reward": 0.0, "returncode": -1, "stdout": "", "stderr": "TimeoutExpired"}

            stdout = (raw_out or b"")[: self.max_output_bytes].decode("utf-8", errors="replace")
            stderr = (raw_err or b"")[: self.max_output_bytes].decode("utf-8", errors="replace")
            ok = proc.returncode == 0
            if ok and expected_stdout is not None:
                ok = stdout.strip() == expected_stdout.strip()
            return {
                "reward": 1.0 if ok else 0.0,
                "returncode": int(proc.returncode or 0),
                "stdout": stdout,
                "stderr": stderr,
            }


class JsonToolSchemaVerifier:
    """Verify that a `<|tool_call|>` JSON payload parses cleanly and matches required schema keys."""

    def score(self, payload_text: str, required_keys: list[str]) -> float:
        decoder = json.JSONDecoder()
        pos = 0
        n = len(payload_text)
        best = 0.0
        while pos < n:
            idx = payload_text.find("{", pos)
            if idx < 0:
                break
            try:
                obj, end_idx = decoder.raw_decode(payload_text, idx)
                if isinstance(obj, dict) and all(k in obj for k in required_keys):
                    return 1.0
                pos = max(idx + 1, end_idx)
            except json.JSONDecodeError:
                pos = idx + 1
        return best


class UIBoundingBoxIoUVerifier:
    """Exact Intersection-over-Union reward for `[0..1000]` UI element bounding boxes."""

    def score(self, pred_box: list[float], target_box: list[float]) -> float:
        if len(pred_box) != 4 or len(target_box) != 4:
            return 0.0
        try:
            px1, py1, px2, py2 = [float(v) for v in pred_box]
            tx1, ty1, tx2, ty2 = [float(v) for v in target_box]
        except (TypeError, ValueError):
            return 0.0
        if not all(math.isfinite(v) for v in (px1, py1, px2, py2, tx1, ty1, tx2, ty2)):
            return 0.0
        ix1, iy1 = max(px1, tx1), max(py1, ty1)
        ix2, iy2 = min(px2, tx2), min(py2, ty2)
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        pa = max(0.0, px2 - px1) * max(0.0, py2 - py1)
        ta = max(0.0, tx2 - tx1) * max(0.0, ty2 - ty1)
        union = pa + ta - inter
        return float(inter / union) if union > 1e-9 else 0.0


class QuantumCircuitFidelityVerifier:
    """Verify generated OpenQASM 3.0 circuits compile cleanly & match target expectations."""

    def score(self, qasm3_src: str, target_expectations: list[float], *, tol: float = 1e-2) -> float:
        try:
            from burgq import _burgq_core
            from burgq.backends import RustSimulatorBackend

            spec = _burgq_core.CircuitSpec.from_openqasm3(qasm3_src)
            res = RustSimulatorBackend().execute_batch_forward(spec, [[]], [])
            got = res.expectations[0]
            if len(got) != len(target_expectations):
                return 0.0
            max_err = max(abs(a - b) for a, b in zip(got, target_expectations))
            return 1.0 if max_err <= tol else max(0.0, 1.0 - max_err)
        except Exception:
            return 0.0


__all__ = [
    "JsonToolSchemaVerifier",
    "MathVerifier",
    "QuantumCircuitFidelityVerifier",
    "SandboxedPythonVerifier",
    "UIBoundingBoxIoUVerifier",
]
