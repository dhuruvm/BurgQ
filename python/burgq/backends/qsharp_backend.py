"""Microsoft Q# execution backend and authentic QIR LLVM IR compiler bridge."""

from __future__ import annotations

import math
import threading
import time
from typing import Any

import numpy as np

from burgq import _burgq_core
from burgq.backends.base import BackendCapabilities, ExecutionResult, QuantumBackend
from burgq.config import find_qsharp_project_root
from burgq.errors import BackendError, BackendUnavailableError, CompilerError

_QSHARP_LOCK = threading.Lock()
_QSHARP_INITIALIZED_ROOT: str | None = None
_QSHARP_INITIALIZED_THREAD: int | None = None
_QSHARP_LIVE_REGISTERS: set[int] = set()


def _is_valid_qsharp_module(mod: Any) -> bool:
    """Verify the imported module is the real Microsoft Q# runtime, not an implicit namespace dir."""
    if getattr(mod, "__file__", None) is None:
        return False
    return all(hasattr(mod, attr) for attr in ("TargetProfile", "init", "eval", "compile", "run"))


def _import_qsharp() -> Any:
    try:
        from qdk import qsharp

        if _is_valid_qsharp_module(qsharp):
            return qsharp
    except ImportError:
        pass
    try:
        import qsharp

        if _is_valid_qsharp_module(qsharp):
            return qsharp
    except ImportError as exc:
        raise BackendUnavailableError(
            "Microsoft 'qdk' / 'qsharp' package is not installed. Install with: pip install \"burgq[qsharp]\""
        ) from exc
    raise BackendUnavailableError(
        "Imported 'qsharp' module is missing required Microsoft Q# runtime symbols (TargetProfile/init/eval/compile/run) "
        "or resolved to a namespace directory. Install the official package with: pip install \"burgq[qsharp]\""
    )


def _ensure_qsharp_initialized(qsharp_mod: Any, target_profile: str = "unrestricted") -> None:
    global _QSHARP_INITIALIZED_ROOT, _QSHARP_INITIALIZED_THREAD
    root = str(find_qsharp_project_root())
    profile_map = {
        "unrestricted": qsharp_mod.TargetProfile.Unrestricted,
        "base": qsharp_mod.TargetProfile.Base,
        "adaptive_ri": qsharp_mod.TargetProfile.Adaptive_RI,
        "adaptive_rif": qsharp_mod.TargetProfile.Adaptive_RIF,
    }
    target = profile_map.get(target_profile.lower(), qsharp_mod.TargetProfile.Unrestricted)
    key = f"{root}::{target_profile.lower()}"
    tid = threading.get_ident()
    if _QSHARP_INITIALIZED_ROOT != key or _QSHARP_INITIALIZED_THREAD != tid:
        qsharp_mod.init(project_root=root, target_profile=target)
        _QSHARP_INITIALIZED_ROOT = key
        _QSHARP_INITIALIZED_THREAD = tid
        _QSHARP_LIVE_REGISTERS.clear()


def _fmt_double(val: float) -> str:
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(f"Non-finite Q# gate angle: {val}")
    return repr(fval)


def _fmt_list_int(vals: list[int]) -> str:
    return "[" + ", ".join(str(int(v)) for v in vals) + "]"


def _fmt_list_double(vals: list[float]) -> str:
    return "[" + ", ".join(_fmt_double(v) for v in vals) + "]"


def _result_bit(val: Any) -> int:
    # Q# Python runtime returns qsharp.Result.Zero / qsharp.Result.One (or int 0/1)
    s = str(val).strip()
    if s in ("Zero", "Result.Zero", "0", "False"):
        return 0
    if s in ("One", "Result.One", "1", "True"):
        return 1
    try:
        iv = int(val)
        if iv in (0, 1):
            return iv
    except Exception:
        pass
    raise BackendError(f"Unrecognized Q# measurement result value: {val!r}")


def _state_dump_to_vector(dump: Any, num_qubits: int) -> np.ndarray:
    """Convert qsharp DumpMachine() state dictionary into a little-endian numpy statevector.

    Q# `as_dense_state()` returns `2**num_qubits` amplitudes in big-endian Q# ordering
    (`qs[0]` is the MSB bit `1 << (num_qubits - 1)`). We reverse bits into little-endian
    ordering where qubit `q` corresponds to bit `(idx >> q) & 1`.
    """
    dim = 1 << num_qubits
    vec = np.zeros(dim, dtype=np.complex128)
    if hasattr(dump, "as_dense_state"):
        raw = dump.as_dense_state()
        arr = np.asarray(raw, dtype=np.complex128)
        n = min(dim, len(arr))
        if n == dim and num_qubits > 0:
            # Vectorized O(2^n) bit-reversal permutation (big-endian Q# -> little-endian BURG Q)
            be_idx = np.arange(dim, dtype=np.int64)
            le_idx = np.zeros(dim, dtype=np.int64)
            for q in range(num_qubits):
                le_idx |= ((be_idx >> (num_qubits - 1 - q)) & 1) << q
            vec[le_idx] = arr
            return vec
        for be_i in range(n):
            le_i = 0
            for q in range(num_qubits):
                if (be_i >> (num_qubits - 1 - q)) & 1:
                    le_i |= 1 << q
            vec[le_i] = arr[be_i]
        return vec
    items = dump.items() if hasattr(dump, "items") else (dump.state_dict.items() if hasattr(dump, "state_dict") else None)
    if items is not None:
        for key, amp in items:
            c = complex(amp)
            if isinstance(key, str):
                bits = key.strip().strip("|⟩>")
                le_idx = 0
                for q, ch in enumerate(bits):
                    if ch == "1":
                        le_idx |= 1 << q
                vec[le_idx] = c
            else:
                k_int = int(key)
                le_idx = 0
                for q in range(num_qubits):
                    if (k_int >> (num_qubits - 1 - q)) & 1:
                        le_idx |= 1 << q
                vec[le_idx] = c
        return vec
    raise BackendError(f"Unsupported qsharp DumpMachine output type: {type(dump)}")


def _exact_expectation_from_sv(sv: np.ndarray, obs_dict: dict[str, Any]) -> float:
    """Compute exact <psi|O|psi> on a little-endian numpy statevector."""
    total = 0.0
    dim = len(sv)
    indices = np.arange(dim, dtype=np.int64)
    for term in obs_dict["terms"]:
        coeff = float(term["coeff"])
        ops = term["ops"]
        if not ops:
            total += coeff * float(np.vdot(sv, sv).real)
            continue
        x_mask = 0
        z_mask = 0
        y_mask = 0
        y_count = 0
        for q, p in ops:
            bit = 1 << int(q)
            if p == "X":
                x_mask |= bit
            elif p == "Y":
                x_mask |= bit
                y_mask |= bit
                y_count += 1
            elif p == "Z":
                z_mask |= bit
        flipped = indices ^ x_mask
        # Count parity of Z and Y bits
        zy_mask = z_mask | y_mask
        parity = np.zeros(dim, dtype=np.int64)
        temp = indices & zy_mask
        while np.any(temp):
            parity ^= temp & 1
            temp >>= 1
        phases = np.where(parity == 0, 1.0, -1.0).astype(np.complex128)
        phases *= (1j) ** (y_count & 3)
        val = np.sum(np.conj(sv[flipped]) * phases * sv)
        total += coeff * float(val.real)
    return total


class QSharpBackend(QuantumBackend):
    """Executes BURG Q circuits through Microsoft's Q# simulator and compiles QIR."""

    def __init__(self, name: str = "qsharp") -> None:
        self._name = name
        self._caps = BackendCapabilities(
            name=name,
            provider="microsoft_qsharp",
            max_qubits=20,
            supports_statevector=True,
            supports_shots=True,
            supports_noise=False,
            supports_adjoint=False,
            supports_parameter_shift=True,
            supports_spsa=True,
            is_hardware=False,
            is_noisy_simulator=False,
            target_profile="unrestricted_and_base_qir",
        )

    @property
    def name(self) -> str:
        return self._name

    @property
    def capabilities(self) -> BackendCapabilities:
        return self._caps

    def run_expression(
        self,
        expr: str,
        shots: int = 1,
        seed: int | None = None,
    ) -> Any:
        """Execute an arbitrary Q# library expression against `qsharp/` operations."""
        qsharp = _import_qsharp()
        with _QSHARP_LOCK:
            _ensure_qsharp_initialized(qsharp, "unrestricted")
            return qsharp.run(expr, shots=shots, seed=seed)

    def execute_batch_forward(
        self,
        circuit: _burgq_core.CircuitSpec,
        batch_inputs: list[list[float]],
        weights: list[float],
        shots: int | None = None,
        seed: int = 42,
    ) -> ExecutionResult:
        qsharp = _import_qsharp()
        if circuit.num_qubits > self._caps.max_qubits:
            raise BackendError(
                f"QSharpBackend supports at most {self._caps.max_qubits} qubits, got {circuit.num_qubits}."
            )
        if shots is not None and int(shots) < 1:
            raise ValueError(f"shots must be >= 1 when specified, got {shots}")
        t0 = time.perf_counter()
        n_obs = circuit.num_observables
        obs_dicts = circuit.observables_as_dicts()
        qwc_groups = circuit.qwc_groups()
        batch_exps: list[list[float]] = []
        forward_circuits = 0
        total_shots = 0

        with _QSHARP_LOCK:
            _ensure_qsharp_initialized(qsharp, "unrestricted")
            for bi, inputs in enumerate(batch_inputs):
                tape = circuit.to_qsharp_tape(inputs, weights)
                n_q = int(tape["num_qubits"])
                gate_codes = tape["gate_codes"]
                q0s = tape["q0s"]
                q1s = tape["q1s"]
                angles = tape["angles"]

                if shots is None:
                    # Reuse one allocated register per qubit count inside the session so we don't
                    # reload the Q# project on every sample/parameter-shift evaluation.
                    # Only ONE register may be live at a time so DumpMachine() reflects exact dimension 2^n_q.
                    global _QSHARP_INITIALIZED_ROOT, _QSHARP_INITIALIZED_THREAD
                    if _QSHARP_LIVE_REGISTERS != {n_q}:
                        if _QSHARP_LIVE_REGISTERS:
                            root = str(find_qsharp_project_root())
                            qsharp.init(project_root=root, target_profile=qsharp.TargetProfile.Unrestricted)
                            _QSHARP_INITIALIZED_ROOT = f"{root}::unrestricted"
                            _QSHARP_INITIALIZED_THREAD = threading.get_ident()
                            _QSHARP_LIVE_REGISTERS.clear()
                        qsharp.eval(f"use qs = Qubit[{n_q}];")
                        _QSHARP_LIVE_REGISTERS.add(n_q)
                    qsharp.eval(
                        f"ResetAll(qs); "
                        f"BurgQ.Circuits.ApplyGateTape("
                        f"{_fmt_list_int(gate_codes)}, {_fmt_list_int(q0s)}, "
                        f"{_fmt_list_int(q1s)}, {_fmt_list_double(angles)}, qs);"
                    )
                    dump = qsharp.dump_machine()
                    qsharp.eval("ResetAll(qs);")
                    sv = _state_dump_to_vector(dump, n_q)
                    exps = [_exact_expectation_from_sv(sv, od) for od in obs_dicts]
                    batch_exps.append(exps)
                    forward_circuits += 1
                else:
                    exps = [0.0] * n_obs
                    for oi, od in enumerate(obs_dicts):
                        for term in od["terms"]:
                            if not term["ops"]:
                                exps[oi] += float(term["coeff"])
                    for gi, grp in enumerate(qwc_groups):
                        basis_codes = grp["basis_codes"]
                        members = grp["members"]
                        expr = (
                            f"BurgQ.Circuits.ExecuteGateTape("
                            f"{n_q}, {_fmt_list_int(gate_codes)}, "
                            f"{_fmt_list_int(q0s)}, {_fmt_list_int(q1s)}, "
                            f"{_fmt_list_double(angles)}, {_fmt_list_int(basis_codes)})"
                        )
                        raw_results = qsharp.run(
                            expr,
                            shots=int(shots),
                            seed=int(seed + bi * 1009 + gi * 37),
                        )
                        if shots == 1 and not (
                            isinstance(raw_results, list)
                            and raw_results
                            and isinstance(raw_results[0], (list, tuple))
                        ):
                            rows = [raw_results]
                        else:
                            rows = raw_results
                        bit_rows = [[_result_bit(v) for v in row] for row in rows]
                        agg = _burgq_core.aggregate_qsharp_shots(
                            circuit,
                            [(int(oi), int(ti)) for oi, ti in members],
                            bit_rows,
                        )
                        for oi, val in agg:
                            exps[int(oi)] += float(val)
                        forward_circuits += 1
                        total_shots += int(shots)
                    batch_exps.append(exps)

        elapsed_us = int((time.perf_counter() - t0) * 1_000_000)
        return ExecutionResult(
            expectations=batch_exps,
            forward_circuits=forward_circuits,
            backward_circuits=0,
            total_shots=total_shots,
            circuit_depth=circuit.depth,
            two_qubit_gates=circuit.two_qubit_gates,
            execution_time_us=elapsed_us,
            backend_name=self._name,
            is_hardware=False,
            noise_active=False,
            qwc_groups=max(1, len(qwc_groups)),
        )

    def compile_qir(
        self,
        circuit: _burgq_core.CircuitSpec,
        inputs: list[float],
        weights: list[float],
        *,
        measure_basis: list[str] | None = None,
        target_profile: str = "base",
    ) -> str:
        """Compile a circuit into authentic QIR LLVM IR via Microsoft's Q# compiler."""
        qsharp = _import_qsharp()
        qsharp_source = circuit.to_qsharp_qir_source(inputs, weights, measure_basis)
        profile_map = {
            "base": qsharp.TargetProfile.Base,
            "adaptive_ri": qsharp.TargetProfile.Adaptive_RI,
            "adaptive_rif": qsharp.TargetProfile.Adaptive_RIF,
            "unrestricted": qsharp.TargetProfile.Unrestricted,
        }
        profile = profile_map.get(target_profile.lower())
        if profile is None:
            raise CompilerError(
                f"Unsupported QIR target profile '{target_profile}'. "
                "Expected: base, adaptive_ri, adaptive_rif, unrestricted."
            )
        try:
            with _QSHARP_LOCK:
                global _QSHARP_INITIALIZED_ROOT
                prev_root = _QSHARP_INITIALIZED_ROOT
                try:
                    qsharp.init(target_profile=profile)
                    _QSHARP_INITIALIZED_ROOT = None
                    _QSHARP_LIVE_REGISTERS.clear()
                    qsharp.eval(qsharp_source)
                    qir_obj = qsharp.compile("BurgQEntry()")
                    return str(qir_obj)
                finally:
                    if prev_root is not None:
                        try:
                            _ensure_qsharp_initialized(qsharp, "unrestricted")
                        except Exception:
                            _QSHARP_INITIALIZED_ROOT = None
                            _QSHARP_LIVE_REGISTERS.clear()
        except Exception as exc:
            raise CompilerError(f"QIR compilation failed for profile '{target_profile}': {exc}") from exc
