"""Deterministic RLVR verifiers (`burgq.verifiers`) for `GRPOTrainer` / `GSPOTrainer`:
- `MathVerifier` (SymPy exact equivalence with numeric fallback)
- `SandboxedPythonVerifier` (isolated subprocess, timeout, stripped env, blocked network)
- `JsonToolSchemaVerifier`
- `UIBoundingBoxIoUVerifier` (`[0..1000]` ScreenSpot / browser grounding)
- `QuantumCircuitFidelityVerifier`
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from typing import Any


def _extract_final_answer(text: str) -> str:
    m = re.search(r"\\boxed\{([^}]+)\}", text)
    if m:
        return m.group(1).strip()
    m2 = re.search(r"####\s*([^\n]+)", text)
    if m2:
        return m2.group(1).strip()
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    return lines[-1] if lines else text.strip()


class MathVerifier:
    """Deterministic mathematical equivalence verifier (SymPy when installed + float fallback)."""

    def score(self, response: str, expected: str, *, tol: float = 1e-6) -> float:
        cand = _extract_final_answer(response).replace(",", "")
        exp = str(expected).strip().replace(",", "")
        if cand == exp:
            return 1.0
        try:
            import sympy as sp

            diff = sp.simplify(sp.sympify(cand) - sp.sympify(exp))
            if diff == 0:
                return 1.0
            if abs(complex(diff.evalf())) <= tol:
                return 1.0
        except Exception:
            pass
        try:
            return 1.0 if abs(float(cand) - float(exp)) <= tol else 0.0
        except Exception:
            return 0.0


class SandboxedPythonVerifier:
    """Executes Python code checks in an isolated subprocess with network blocked & timeout."""

    def __init__(self, timeout_s: float = 2.0) -> None:
        self.timeout_s = float(timeout_s)

    def run_and_score(self, code: str, expected_stdout: str | None = None) -> dict[str, Any]:
        guard_preamble = (
            "import socket, sys\n"
            "def _blocked(*a, **kw): raise PermissionError('Network disabled in BURG Q verifier sandbox')\n"
            "socket.socket = _blocked\n"
            "socket.create_connection = _blocked\n"
        )
        safe_env = {"PATH": os.environ.get("PATH", ""), "PYTHONNOUSERSITE": "1"}
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", guard_preamble + "\n" + code],
                capture_output=True,
                text=True,
                timeout=self.timeout_s,
                env=safe_env,
                check=False,
            )
            ok = proc.returncode == 0
            if ok and expected_stdout is not None:
                ok = proc.stdout.strip() == expected_stdout.strip()
            return {"reward": 1.0 if ok else 0.0, "returncode": proc.returncode, "stdout": proc.stdout, "stderr": proc.stderr}
        except subprocess.TimeoutExpired:
            return {"reward": 0.0, "returncode": -1, "stdout": "", "stderr": "TimeoutExpired"}


class JsonToolSchemaVerifier:
    """Verify that a `<|tool_call|>` JSON payload parses cleanly and matches required schema keys."""

    def score(self, payload_text: str, required_keys: list[str]) -> float:
        m = re.search(r"\{.*\}", payload_text, flags=re.DOTALL)
        if not m:
            return 0.0
        try:
            obj = json.loads(m.group(0))
        except Exception:
            return 0.0
        if not isinstance(obj, dict):
            return 0.0
        return 1.0 if all(k in obj for k in required_keys) else 0.0


class UIBoundingBoxIoUVerifier:
    """Exact Intersection-over-Union reward for `[0..1000]` UI element bounding boxes."""

    def score(self, pred_box: list[float], target_box: list[float]) -> float:
        px1, py1, px2, py2 = [float(v) for v in pred_box]
        tx1, ty1, tx2, ty2 = [float(v) for v in target_box]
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
