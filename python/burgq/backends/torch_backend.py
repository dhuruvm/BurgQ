"""Native GPU & CPU differentiable PyTorch quantum simulators and Rust MPS wrapper.

Enables end-to-end hybrid training directly on **NVIDIA CUDA GPUs**, **Apple Silicon MPS**,
and **CPUs** without requiring quantum hardware — with:
- Zero `.cpu()` or `.tolist()` copies inside `forward_tensor()`
- 100% out-of-place functional tensor ops compatible with `torch.compile(fullgraph=True)`
- Exact first- and higher-order derivatives (`create_graph=True`) via PyTorch Autograd
- Exact parity with `rust_simulator`, `qsharp`, and Qiskit `Statevector` across all 20 gates
"""

from __future__ import annotations

from collections import OrderedDict
import math
import time
from typing import Any

import torch

from burgq import _burgq_core
from burgq.backends.base import BackendCapabilities, ExecutionResult, QuantumBackend, VJPResult
from burgq.backends.simulator import RustMPSBackend

_MAX_MASK_CACHE = 128


def _observable_l1_bounds(obs_dicts: list[dict[str, Any]], device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Compute per-observable Hamiltonian L1 norm bound sum(|c_i|) for shot-noise scaling."""
    bounds = [
        max(1e-12, sum(abs(float(t["coeff"])) for t in obs["terms"]))
        for obs in obs_dicts
    ]
    return torch.tensor(bounds, dtype=dtype, device=device)


def resolve_torch_device(device: str | torch.device | None = "auto") -> torch.device:
    """Resolve `'auto'` to CUDA > Apple MPS > CPU honestly without faking unavailable GPUs."""
    if device is None or (isinstance(device, str) and device.lower() == "auto"):
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device)


def _complex_dtype(precision: str, device: torch.device) -> tuple[torch.dtype, torch.dtype]:
    p = precision.lower()
    if p in ("fp32", "f32", "float32", "complex64") or device.type == "mps":
        # Apple MPS does not support float64/complex128
        return torch.float32, torch.complex64
    return torch.float64, torch.complex128


def _eval_param_tensor(
    param: dict[str, Any] | None,
    x_2d: torch.Tensor,
    weights: torch.Tensor,
    real_dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """Evaluate an affine ParamExpr onto a tensor of shape `(B,)` or `()` on `device`."""
    if param is None:
        return torch.zeros((), dtype=real_dtype, device=device)
    p_type = param["type"]
    if p_type == "constant":
        return torch.tensor(float(param["value"]), dtype=real_dtype, device=device)
    idx = int(param["index"])
    scale = float(param["scale"])
    offset = float(param["offset"])
    if p_type == "input":
        return x_2d[:, idx].to(dtype=real_dtype) * scale + offset
    return weights[idx].to(dtype=real_dtype) * scale + offset


def _apply_1q_sv(
    psi: torch.Tensor,
    n_q: int,
    q: int,
    m00: torch.Tensor,
    m01: torch.Tensor,
    m10: torch.Tensor,
    m11: torch.Tensor,
) -> torch.Tensor:
    """Out-of-place 1-qubit gate application on shape `(B, 2, ..., 2)` (little-endian: axis = n_q - q)."""
    ax = n_q - q
    a = psi.select(ax, 0)
    b = psi.select(ax, 1)
    # Broadcast scalar or `(B,)` matrix entries over the remaining (n_q - 1) qubit axes
    if m00.ndim == 1:
        b_shape = (-1,) + (1,) * (n_q - 1)
        m00 = m00.view(b_shape)
        m01 = m01.view(b_shape)
        m10 = m10.view(b_shape)
        m11 = m11.view(b_shape)
    out0 = m00 * a + m01 * b
    out1 = m10 * a + m11 * b
    return torch.stack((out0, out1), dim=ax)


def _gate_1q_entries(
    kind: str,
    theta: torch.Tensor,
    c_dtype: torch.dtype,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    z = torch.zeros_like(theta, dtype=c_dtype)
    o = torch.ones_like(theta, dtype=c_dtype)
    if kind == "H":
        s = torch.full((), 1.0 / math.sqrt(2.0), dtype=c_dtype, device=device)
        return s, s, s, -s
    if kind == "X":
        return z, o, o, z
    if kind == "Y":
        ii = torch.tensor(1j, dtype=c_dtype, device=device)
        return z, -ii, ii, z
    if kind == "Z":
        return o, z, z, -o
    if kind == "S":
        return o, z, z, torch.tensor(1j, dtype=c_dtype, device=device)
    if kind == "Sdg":
        return o, z, z, torch.tensor(-1j, dtype=c_dtype, device=device)
    if kind == "T":
        ph = torch.tensor(complex(1.0 / math.sqrt(2.0), 1.0 / math.sqrt(2.0)), dtype=c_dtype, device=device)
        return o, z, z, ph
    if kind == "Tdg":
        ph = torch.tensor(complex(1.0 / math.sqrt(2.0), -1.0 / math.sqrt(2.0)), dtype=c_dtype, device=device)
        return o, z, z, ph
    half = theta * 0.5
    c = torch.cos(half).to(c_dtype)
    s = torch.sin(half).to(c_dtype)
    if kind in ("Rx", "CRx"):
        neg_is = -1j * s
        return c, neg_is, neg_is, c
    if kind in ("Ry", "CRy"):
        return c, -s, s, c
    # Rz / CRz
    e_neg = torch.complex(torch.cos(half), -torch.sin(half)).to(c_dtype)
    e_pos = torch.complex(torch.cos(half), torch.sin(half)).to(c_dtype)
    return e_neg, z, z, e_pos


def _apply_controlled_1q_sv(
    psi: torch.Tensor,
    n_q: int,
    ctrl: int,
    targ: int,
    m00: torch.Tensor,
    m01: torch.Tensor,
    m10: torch.Tensor,
    m11: torch.Tensor,
) -> torch.Tensor:
    """Out-of-place controlled 1-qubit gate on `(B, 2, ..., 2)`."""
    c_ax = n_q - ctrl
    t_ax = n_q - targ
    # Adjust target axis index after selecting out control axis
    t_sub = t_ax - 1 if t_ax > c_ax else t_ax
    p0 = psi.select(c_ax, 0)
    p1 = psi.select(c_ax, 1)
    a = p1.select(t_sub, 0)
    b = p1.select(t_sub, 1)
    if m00.ndim == 1:
        b_shape = (-1,) + (1,) * (n_q - 2)
        m00 = m00.view(b_shape)
        m01 = m01.view(b_shape)
        m10 = m10.view(b_shape)
        m11 = m11.view(b_shape)
    out0 = m00 * a + m01 * b
    out1 = m10 * a + m11 * b
    p1_new = torch.stack((out0, out1), dim=t_sub)
    return torch.stack((p0, p1_new), dim=c_ax)


def _apply_gate_sv(
    psi: torch.Tensor,
    n_q: int,
    kind: str,
    qs: list[int],
    theta: torch.Tensor,
    c_dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    if len(qs) == 1:
        m00, m01, m10, m11 = _gate_1q_entries(kind, theta, c_dtype, device)
        return _apply_1q_sv(psi, n_q, qs[0], m00, m01, m10, m11)

    q0, q1 = qs[0], qs[1]
    if kind == "CNOT":
        c_ax = n_q - q0
        t_ax = n_q - q1
        t_sub = t_ax - 1 if t_ax > c_ax else t_ax
        p0 = psi.select(c_ax, 0)
        p1 = psi.select(c_ax, 1).flip(t_sub)
        return torch.stack((p0, p1), dim=c_ax)
    if kind == "CZ":
        ax0 = n_q - q0
        ax1 = n_q - q1
        ax1_sub = ax1 - 1 if ax1 > ax0 else ax1
        p0 = psi.select(ax0, 0)
        p1 = psi.select(ax0, 1)
        p10 = p1.select(ax1_sub, 0)
        p11 = -p1.select(ax1_sub, 1)
        return torch.stack((p0, torch.stack((p10, p11), dim=ax1_sub)), dim=ax0)
    if kind == "SWAP":
        ax0 = n_q - q0
        ax1 = n_q - q1
        return psi.transpose(ax0, ax1).contiguous()
    if kind in ("CRx", "CRy", "CRz"):
        m00, m01, m10, m11 = _gate_1q_entries(kind, theta, c_dtype, device)
        return _apply_controlled_1q_sv(psi, n_q, q0, q1, m00, m01, m10, m11)
    if kind in ("Rxx", "Ryy", "Rzz"):
        half = theta * 0.5
        if kind == "Rzz":
            e_neg = torch.complex(torch.cos(half), -torch.sin(half)).to(c_dtype)
            e_pos = torch.complex(torch.cos(half), torch.sin(half)).to(c_dtype)
            ax0 = n_q - q0
            ax1 = n_q - q1
            ax1_sub = ax1 - 1 if ax1 > ax0 else ax1
            if e_neg.ndim == 1:
                bs = (-1,) + (1,) * (n_q - 2)
                e_neg = e_neg.view(bs)
                e_pos = e_pos.view(bs)
            p0 = psi.select(ax0, 0)
            p1 = psi.select(ax0, 1)
            p00 = p0.select(ax1_sub, 0) * e_neg
            p01 = p0.select(ax1_sub, 1) * e_pos
            p10 = p1.select(ax1_sub, 0) * e_pos
            p11 = p1.select(ax1_sub, 1) * e_neg
            return torch.stack(
                (torch.stack((p00, p01), dim=ax1_sub), torch.stack((p10, p11), dim=ax1_sub)),
                dim=ax0,
            )
        # Rxx / Ryy via exact basis conjugation around Rzz (zero branching, exact autograd)
        c = torch.cos(half).to(c_dtype)
        neg_is = -1j * torch.sin(half).to(c_dtype)
        diag_s = -neg_is if kind == "Ryy" else neg_is
        ax0 = n_q - q0
        ax1 = n_q - q1
        ax1_sub = ax1 - 1 if ax1 > ax0 else ax1
        if c.ndim == 1:
            bs = (-1,) + (1,) * (n_q - 2)
            c = c.view(bs)
            neg_is = neg_is.view(bs)
            diag_s = diag_s.view(bs)
        p0 = psi.select(ax0, 0)
        p1 = psi.select(ax0, 1)
        a00 = p0.select(ax1_sub, 0)
        a01 = p0.select(ax1_sub, 1)
        a10 = p1.select(ax1_sub, 0)
        a11 = p1.select(ax1_sub, 1)
        o00 = c * a00 + diag_s * a11
        o11 = diag_s * a00 + c * a11
        o01 = c * a01 + neg_is * a10
        o10 = neg_is * a01 + c * a10
        return torch.stack(
            (torch.stack((o00, o01), dim=ax1_sub), torch.stack((o10, o11), dim=ax1_sub)),
            dim=ax0,
        )
    raise ValueError(f"Unsupported gate '{kind}' in TorchStatevectorBackend")


def _build_pauli_masks(
    obs_dicts: list[dict[str, Any]],
    n_q: int,
    c_dtype: torch.dtype,
    device: torch.device,
) -> list[list[tuple[float, torch.Tensor, torch.Tensor]]]:
    """Precompute `(coeff, flipped_indices, phase_vec)` tensors on `device` for exact Pauli eval."""
    dim = 1 << n_q
    idx = torch.arange(dim, dtype=torch.long, device=device)
    compiled: list[list[tuple[float, torch.Tensor, torch.Tensor]]] = []
    for obs in obs_dicts:
        terms = []
        for term in obs["terms"]:
            coeff = float(term["coeff"])
            ops = term["ops"]
            x_mask = 0
            zy_mask = 0
            y_count = 0
            for q, p in ops:
                bit = 1 << int(q)
                if p == "X":
                    x_mask |= bit
                elif p == "Y":
                    x_mask |= bit
                    zy_mask |= bit
                    y_count += 1
                elif p == "Z":
                    zy_mask |= bit
            flipped = idx ^ x_mask
            if zy_mask == 0:
                parity = torch.zeros(dim, dtype=torch.long, device=device)
            else:
                temp = idx & zy_mask
                parity = torch.zeros(dim, dtype=torch.long, device=device)
                for q in range(n_q):
                    if (zy_mask >> q) & 1:
                        parity = parity ^ ((temp >> q) & 1)
            base_ph = (1j) ** (y_count & 3)
            signs = torch.where(parity == 0, 1.0, -1.0).to(c_dtype) * base_ph
            terms.append((coeff, flipped, signs))
        compiled.append(terms)
    return compiled


class TorchStatevectorBackend(QuantumBackend):
    """Native GPU (CUDA / Apple MPS) & CPU differentiable statevector simulator."""

    supports_torch_autograd = True

    def __init__(
        self,
        *,
        name: str = "torch_simulator",
        device: str | torch.device | None = "auto",
        precision: str = "fp64",
        max_qubits: int = 20,
    ) -> None:
        self._name = name
        self.device = resolve_torch_device(device)
        self.precision = precision
        self._mask_cache: OrderedDict[tuple[Any, ...], list[list[tuple[float, torch.Tensor, torch.Tensor]]]] = OrderedDict()
        self._caps = BackendCapabilities(
            name=name,
            provider="burgq_torch",
            max_qubits=int(max_qubits),
            supports_statevector=True,
            supports_shots=True,
            supports_noise=False,
            supports_adjoint=True,
            supports_parameter_shift=True,
            supports_spsa=True,
            is_hardware=False,
            is_noisy_simulator=False,
            target_profile=f"torch_{self.device.type}_{precision}",
        )

    @property
    def name(self) -> str:
        return self._name

    @property
    def capabilities(self) -> BackendCapabilities:
        return self._caps

    def _get_masks(
        self,
        n_q: int,
        obs_dicts: Any,
        c_dtype: torch.dtype,
        device: torch.device,
    ) -> list[list[tuple[float, torch.Tensor, torch.Tensor]]]:
        key = (
            n_q,
            tuple((o["name"], tuple((t["coeff"], tuple(t["ops"])) for t in o["terms"])) for o in obs_dicts),
            c_dtype,
            str(device),
        )
        if key in self._mask_cache:
            self._mask_cache.move_to_end(key)
            return self._mask_cache[key]
        masks = _build_pauli_masks(obs_dicts, n_q, c_dtype, device)
        self._mask_cache[key] = masks
        while len(self._mask_cache) > _MAX_MASK_CACHE:
            self._mask_cache.popitem(last=False)
        return masks

    def forward_tensor(
        self,
        circuit: _burgq_core.CircuitSpec,
        x_2d: torch.Tensor,
        weights: torch.Tensor,
        *,
        gates: Any = None,
        obs_dicts: Any = None,
        num_qubits: int | None = None,
    ) -> torch.Tensor:
        """Pure differentiable forward running natively on `x_2d.device` (CUDA / MPS / CPU)."""
        device = x_2d.device
        real_dtype, c_dtype = _complex_dtype(self.precision, device)
        n_q = circuit.num_qubits if num_qubits is None else num_qubits
        if n_q < 1 or n_q > self._caps.max_qubits:
            raise ValueError(
                f"TorchStatevectorBackend supports 1..={self._caps.max_qubits} qubits, got {n_q}"
            )
        gate_list = circuit.gates_as_dicts() if gates is None else gates
        obs_list = circuit.observables_as_dicts() if obs_dicts is None else obs_dicts
        bsz = x_2d.shape[0]
        if bsz == 0:
            return torch.zeros((0, len(obs_list)), dtype=x_2d.dtype, device=device)
        dim = 1 << n_q

        # Initialize |0...0> cleanly with 100% out-of-place functional ops (Dynamo / vmap safe)
        basis0 = torch.nn.functional.one_hot(
            torch.zeros((), dtype=torch.long, device=device), num_classes=dim
        ).to(c_dtype)
        psi = basis0.unsqueeze(0).expand(bsz, dim).reshape((bsz,) + (2,) * n_q)

        for g in gate_list:
            theta = _eval_param_tensor(g["param"], x_2d, weights, real_dtype, device)
            psi = _apply_gate_sv(psi, n_q, g["kind"], g["qubits"], theta, c_dtype, device)

        flat = psi.reshape(bsz, dim)
        flat_conj = flat.conj()
        masks = self._get_masks(n_q, obs_list, c_dtype, device)
        cols: list[torch.Tensor] = []
        for obs_terms in masks:
            acc = torch.zeros(bsz, dtype=real_dtype, device=device)
            for coeff, flipped, signs in obs_terms:
                val = (flat_conj.index_select(1, flipped) * signs.unsqueeze(0) * flat).sum(dim=1).real
                acc = acc + coeff * val
            cols.append(acc)
        if not cols:
            return torch.zeros((bsz, 0), dtype=x_2d.dtype, device=device)
        return torch.stack(cols, dim=1).to(dtype=x_2d.dtype)

    def execute_batch_forward(
        self,
        circuit: _burgq_core.CircuitSpec,
        batch_inputs: list[list[float]],
        weights: list[float],
        shots: int | None = None,
        seed: int = 42,
    ) -> ExecutionResult:
        if shots is not None and int(shots) < 1:
            raise ValueError(f"shots must be >= 1 when specified, got {shots}")
        if not batch_inputs:
            return ExecutionResult(
                expectations=[],
                forward_circuits=0,
                backward_circuits=0,
                total_shots=0,
                circuit_depth=circuit.depth,
                two_qubit_gates=circuit.two_qubit_gates,
                execution_time_us=0,
                backend_name=self._name,
                is_hardware=False,
                noise_active=False,
                qwc_groups=max(1, len(circuit.qwc_groups())),
            )
        t0 = time.perf_counter()
        real_dtype, _ = _complex_dtype(self.precision, self.device)
        with torch.no_grad():
            x_t = torch.tensor(batch_inputs, dtype=real_dtype, device=self.device)
            w_t = torch.tensor(weights, dtype=real_dtype, device=self.device)
            out = self.forward_tensor(circuit, x_t, w_t)
            if shots is not None and out.shape[1] > 0:
                gen = torch.Generator(device=self.device).manual_seed(int(seed))
                bounds = _observable_l1_bounds(circuit.observables_as_dicts(), self.device, out.dtype).unsqueeze(0)
                clamped = torch.maximum(torch.minimum(out, bounds), -bounds)
                std = torch.sqrt((bounds.pow(2) - clamped.pow(2)).clamp(min=0.0) / max(1, int(shots)))
                noisy = clamped + torch.randn(out.shape, generator=gen, device=self.device, dtype=out.dtype) * std
                out = torch.maximum(torch.minimum(noisy, bounds), -bounds)
            exps = out.detach().cpu().double().tolist()
        elapsed_us = int((time.perf_counter() - t0) * 1_000_000)
        return ExecutionResult(
            expectations=exps,
            forward_circuits=len(batch_inputs) * max(1, len(circuit.qwc_groups())),
            backward_circuits=0,
            total_shots=(shots or 0) * len(batch_inputs),
            circuit_depth=circuit.depth,
            two_qubit_gates=circuit.two_qubit_gates,
            execution_time_us=elapsed_us,
            backend_name=self._name,
            is_hardware=False,
            noise_active=False,
            qwc_groups=max(1, len(circuit.qwc_groups())),
        )

    def execute_batch_vjp(
        self,
        circuit: _burgq_core.CircuitSpec,
        batch_inputs: list[list[float]],
        weights: list[float],
        grad_outputs: list[list[float]],
        method: str = "backprop",
        compute_input_grad: bool = True,
        shots: int | None = None,
        seed: int = 42,
        epsilon: float = 1e-6,
        perturbation: float = 0.05,
        spsa_samples: int = 4,
    ) -> VJPResult:
        if shots is not None or method.lower() not in ("auto", "backprop", "adjoint"):
            return super().execute_batch_vjp(
                circuit, batch_inputs, weights, grad_outputs,
                method="parameter_shift" if method.lower() == "auto" else method,
                compute_input_grad=compute_input_grad, shots=shots, seed=seed,
                epsilon=epsilon, perturbation=perturbation, spsa_samples=spsa_samples,
            )
        t0 = time.perf_counter()
        real_dtype, _ = _complex_dtype(self.precision, self.device)
        x_t = torch.tensor(batch_inputs, dtype=real_dtype, device=self.device, requires_grad=compute_input_grad)
        w_t = torch.tensor(weights, dtype=real_dtype, device=self.device, requires_grad=True)
        go_t = torch.tensor(grad_outputs, dtype=real_dtype, device=self.device)
        out = self.forward_tensor(circuit, x_t, w_t)
        loss = (out * go_t).sum()
        inputs_req: list[torch.Tensor] = [w_t] + ([x_t] if compute_input_grad else [])
        grads = torch.autograd.grad(loss, inputs_req, allow_unused=True)
        gw = grads[0].detach().cpu().double().tolist() if grads[0] is not None else [0.0] * circuit.num_weights
        gx = (
            grads[1].detach().cpu().double().tolist()
            if compute_input_grad and len(grads) > 1 and grads[1] is not None
            else ([[0.0] * circuit.num_inputs for _ in batch_inputs] if compute_input_grad else None)
        )
        return VJPResult(
            grad_weights=gw,
            grad_inputs=gx,
            backward_circuits=len(batch_inputs),
            total_shots=0,
            execution_time_us=int((time.perf_counter() - t0) * 1_000_000),
            backend_name=self._name,
        )


class TorchNoisyBackend(QuantumBackend):
    """Differentiable GPU & CPU batched Kraus density-matrix simulator (backprop through noise)."""

    supports_torch_autograd = True

    def __init__(
        self,
        *,
        depolarizing_1q: float = 1e-3,
        depolarizing_2q: float = 1e-2,
        phase_damping: float = 2e-3,
        amplitude_damping: float = 1e-3,
        readout_error: float = 1.5e-2,
        device: str | torch.device | None = "auto",
        precision: str = "fp64",
        max_qubits: int = 8,
        name: str = "torch_noisy_simulator",
    ) -> None:
        self._name = name
        self.device = resolve_torch_device(device)
        self.precision = precision
        self.depolarizing_1q = float(depolarizing_1q)
        self.depolarizing_2q = float(depolarizing_2q)
        self.phase_damping = float(phase_damping)
        self.amplitude_damping = float(amplitude_damping)
        self.readout_error = float(readout_error)
        self._mask_cache: OrderedDict[tuple[Any, ...], list[list[tuple[float, torch.Tensor, torch.Tensor]]]] = OrderedDict()
        self._caps = BackendCapabilities(
            name=name,
            provider="burgq_torch_kraus",
            max_qubits=int(max_qubits),
            supports_statevector=False,
            supports_shots=True,
            supports_noise=True,
            supports_adjoint=False,
            supports_parameter_shift=True,
            supports_spsa=True,
            is_hardware=False,
            is_noisy_simulator=True,
            target_profile=f"torch_kraus_{self.device.type}_{precision}",
        )

    @property
    def name(self) -> str:
        return self._name

    @property
    def capabilities(self) -> BackendCapabilities:
        return self._caps

    def _apply_unitary_dm(
        self,
        rho: torch.Tensor,
        n_q: int,
        kind: str,
        qs: list[int],
        theta: torch.Tensor,
        c_dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        bsz = rho.shape[0]
        dim = 1 << n_q
        # Apply U on ket axes (1..n_q), then U* on bra axes (n_q+1..2*n_q)
        psi_ket = rho.reshape((bsz,) + (2,) * n_q + (dim,))
        # Move dim to batch so _apply_gate_sv acts cleanly on (B * dim, 2, ..., 2)
        u_ket = _apply_gate_sv(
            psi_ket.permute(0, n_q + 1, *range(1, n_q + 1)).reshape((bsz * dim,) + (2,) * n_q),
            n_q,
            kind,
            qs,
            theta.repeat_interleave(dim) if theta.ndim == 1 else theta,
            c_dtype,
            device,
        ).reshape((bsz, dim) + (2,) * n_q)
        # Apply conj(U) on bra axes: transpose to (B, dim, bra_axes), run conjugate gate
        rho_mid = u_ket.permute(0, *range(2, n_q + 2), 1).reshape(bsz, dim, dim)
        u_bra = _apply_gate_sv(
            rho_mid.conj().reshape((bsz * dim,) + (2,) * n_q),
            n_q,
            kind,
            qs,
            theta.repeat_interleave(dim) if theta.ndim == 1 else theta,
            c_dtype,
            device,
        ).reshape(bsz, dim, dim).conj()
        return u_bra

    def _apply_1q_kraus_dm(
        self,
        rho: torch.Tensor,
        n_q: int,
        q: int,
        c_dtype: torch.dtype,
        device: torch.device,
        *,
        apply_depol_1q: bool = True,
    ) -> torch.Tensor:
        bsz, dim, _ = rho.shape
        r_ax = n_q - q
        c_ax = 2 * n_q - q
        # Phase damping: off-diagonals *= sqrt(1 - gamma)
        if self.phase_damping > 0.0:
            damp = math.sqrt(max(0.0, 1.0 - self.phase_damping))
            idx = torch.arange(dim, device=device)
            bits = (idx >> q) & 1
            mask = (bits.unsqueeze(1) != bits.unsqueeze(0))
            scale = torch.where(mask, damp, 1.0).to(c_dtype)
            rho = rho * scale.unsqueeze(0)
        # 1Q Depolarizing
        if apply_depol_1q and self.depolarizing_1q > 0.0:
            p = self.depolarizing_1q
            rt = rho.reshape((bsz,) + (2,) * n_q + (2,) * n_q)
            c_sub = c_ax - 1
            r0 = rt.select(r_ax, 0)
            r1 = rt.select(r_ax, 1)
            a00 = r0.select(c_sub, 0)
            a01 = r0.select(c_sub, 1)
            a10 = r1.select(c_sub, 0)
            a11 = r1.select(c_sub, 1)
            o00 = (1.0 - 0.5 * p) * a00 + 0.5 * p * a11
            o11 = (1.0 - 0.5 * p) * a11 + 0.5 * p * a00
            o01 = (1.0 - p) * a01
            o10 = (1.0 - p) * a10
            rho = torch.stack((torch.stack((o00, o01), dim=c_sub), torch.stack((o10, o11), dim=c_sub)), dim=r_ax).reshape(bsz, dim, dim)
            del r_ax, c_ax
        # Amplitude damping (T1)
        if self.amplitude_damping > 0.0:
            g = self.amplitude_damping
            s = math.sqrt(max(0.0, 1.0 - g))
            r_ax = n_q - q
            c_ax = 2 * n_q - q
            c_sub = c_ax - 1
            rt = rho.reshape((bsz,) + (2,) * (2 * n_q))
            r0 = rt.select(r_ax, 0)
            r1 = rt.select(r_ax, 1)
            a00 = r0.select(c_sub, 0)
            a01 = r0.select(c_sub, 1)
            a10 = r1.select(c_sub, 0)
            a11 = r1.select(c_sub, 1)
            o00 = a00 + g * a11
            o01 = s * a01
            o10 = s * a10
            o11 = (1.0 - g) * a11
            rho = torch.stack((torch.stack((o00, o01), dim=c_sub), torch.stack((o10, o11), dim=c_sub)), dim=r_ax).reshape(bsz, dim, dim)
        return rho

    def _apply_2q_depol_dm(self, rho: torch.Tensor, n_q: int, q0: int, q1: int) -> torch.Tensor:
        if self.depolarizing_2q <= 0.0:
            return rho
        p = self.depolarizing_2q
        bsz, dim, _ = rho.shape
        # Exact Pauli twirl: (1 - p)*rho + (p/4)*Tr_{q0,q1}(rho) \otimes I_4
        idx = torch.arange(dim, device=rho.device)
        m0, m1 = 1 << q0, 1 << q1
        both = m0 | m1
        base = idx & (~both)
        diag_acc = torch.zeros_like(rho)
        for off in (0, m0, m1, both):
            # Shift indices so both (q0, q1) equal off
            row_idx = base | off
            diag_acc = diag_acc + rho.index_select(1, row_idx).index_select(2, row_idx)
        # Keep only block-diagonal entries matching the same (q0, q1) state on row and col
        state_r = (((idx >> q0) & 1) << 1) | ((idx >> q1) & 1)
        same_mask = (state_r.unsqueeze(1) == state_r.unsqueeze(0)).to(rho.dtype)
        return (1.0 - p) * rho + (0.25 * p) * diag_acc * same_mask.unsqueeze(0)

    def forward_tensor(
        self,
        circuit: _burgq_core.CircuitSpec,
        x_2d: torch.Tensor,
        weights: torch.Tensor,
        *,
        gates: Any = None,
        obs_dicts: Any = None,
        num_qubits: int | None = None,
    ) -> torch.Tensor:
        device = x_2d.device
        real_dtype, c_dtype = _complex_dtype(self.precision, device)
        n_q = circuit.num_qubits if num_qubits is None else num_qubits
        if n_q < 1 or n_q > self._caps.max_qubits:
            raise ValueError(
                f"TorchNoisyBackend supports 1..={self._caps.max_qubits} qubits, got {n_q}"
            )
        gate_list = circuit.gates_as_dicts() if gates is None else gates
        obs_list = circuit.observables_as_dicts() if obs_dicts is None else obs_dicts
        bsz = x_2d.shape[0]
        if bsz == 0:
            return torch.zeros((0, len(obs_list)), dtype=x_2d.dtype, device=device)
        dim = 1 << n_q
        rho0 = torch.nn.functional.one_hot(
            torch.zeros((), dtype=torch.long, device=device), num_classes=dim * dim
        ).reshape(dim, dim).to(c_dtype)
        rho = rho0.unsqueeze(0).expand(bsz, dim, dim).contiguous()

        for g in gate_list:
            theta = _eval_param_tensor(g["param"], x_2d, weights, real_dtype, device)
            qs = g["qubits"]
            rho = self._apply_unitary_dm(rho, n_q, g["kind"], qs, theta, c_dtype, device)
            if len(qs) == 2 and self.depolarizing_2q > 0.0:
                rho = self._apply_2q_depol_dm(rho, n_q, qs[0], qs[1])
            for q in qs:
                rho = self._apply_1q_kraus_dm(
                    rho, n_q, q, c_dtype, device, apply_depol_1q=(len(qs) == 1)
                )

        mkey = (
            n_q,
            tuple((o["name"], tuple((t["coeff"], tuple(t["ops"])) for t in o["terms"])) for o in obs_list),
            c_dtype,
            str(device),
        )
        if mkey in self._mask_cache:
            self._mask_cache.move_to_end(mkey)
        else:
            self._mask_cache[mkey] = _build_pauli_masks(obs_list, n_q, c_dtype, device)
            while len(self._mask_cache) > _MAX_MASK_CACHE:
                self._mask_cache.popitem(last=False)
        masks = self._mask_cache[mkey]
        idx = torch.arange(dim, device=device)
        cols = []
        for obs, obs_terms in zip(obs_list, masks):
            acc = torch.zeros(bsz, dtype=real_dtype, device=device)
            for term, (coeff, flipped, signs) in zip(obs["terms"], obs_terms):
                # Tr(P * rho) = sum_i signs[i] * rho[i, flipped[i]]
                elems = rho[:, idx, flipped]
                val = (elems * signs.unsqueeze(0)).sum(dim=1).real
                atten = (1.0 - 2.0 * self.readout_error) ** len(term["ops"])
                acc = acc + coeff * atten * val
            cols.append(acc)
        if not cols:
            return torch.zeros((bsz, 0), dtype=x_2d.dtype, device=device)
        return torch.stack(cols, dim=1).to(dtype=x_2d.dtype)

    def execute_batch_forward(
        self,
        circuit: _burgq_core.CircuitSpec,
        batch_inputs: list[list[float]],
        weights: list[float],
        shots: int | None = None,
        seed: int = 42,
    ) -> ExecutionResult:
        if shots is not None and int(shots) < 1:
            raise ValueError(f"shots must be >= 1 when specified, got {shots}")
        if not batch_inputs:
            return ExecutionResult(
                expectations=[],
                forward_circuits=0,
                backward_circuits=0,
                total_shots=0,
                circuit_depth=circuit.depth,
                two_qubit_gates=circuit.two_qubit_gates,
                execution_time_us=0,
                backend_name=self._name,
                is_hardware=False,
                noise_active=True,
                qwc_groups=max(1, len(circuit.qwc_groups())),
            )
        t0 = time.perf_counter()
        real_dtype, _ = _complex_dtype(self.precision, self.device)
        with torch.no_grad():
            x_t = torch.tensor(batch_inputs, dtype=real_dtype, device=self.device)
            w_t = torch.tensor(weights, dtype=real_dtype, device=self.device)
            out = self.forward_tensor(circuit, x_t, w_t)
            if shots is not None and out.shape[1] > 0:
                gen = torch.Generator(device=self.device).manual_seed(int(seed))
                bounds = _observable_l1_bounds(circuit.observables_as_dicts(), self.device, out.dtype).unsqueeze(0)
                clamped = torch.maximum(torch.minimum(out, bounds), -bounds)
                std = torch.sqrt((bounds.pow(2) - clamped.pow(2)).clamp(min=0.0) / max(1, int(shots)))
                noisy = clamped + torch.randn(out.shape, generator=gen, device=self.device, dtype=out.dtype) * std
                out = torch.maximum(torch.minimum(noisy, bounds), -bounds)
        return ExecutionResult(
            expectations=out.cpu().double().tolist(),
            forward_circuits=len(batch_inputs) * max(1, len(circuit.qwc_groups())),
            backward_circuits=0,
            total_shots=(int(shots) * len(batch_inputs)) if shots is not None else 0,
            circuit_depth=circuit.depth,
            two_qubit_gates=circuit.two_qubit_gates,
            execution_time_us=int((time.perf_counter() - t0) * 1_000_000),
            backend_name=self._name,
            is_hardware=False,
            noise_active=True,
            qwc_groups=max(1, len(circuit.qwc_groups())),
        )

    def execute_batch_vjp(
        self,
        circuit: _burgq_core.CircuitSpec,
        batch_inputs: list[list[float]],
        weights: list[float],
        grad_outputs: list[list[float]],
        method: str = "backprop",
        compute_input_grad: bool = True,
        shots: int | None = None,
        seed: int = 42,
        epsilon: float = 1e-6,
        perturbation: float = 0.05,
        spsa_samples: int = 4,
    ) -> VJPResult:
        if shots is not None or method.lower() not in ("auto", "backprop"):
            return super().execute_batch_vjp(
                circuit, batch_inputs, weights, grad_outputs,
                method="parameter_shift" if method.lower() == "auto" else method,
                compute_input_grad=compute_input_grad, shots=shots, seed=seed,
                epsilon=epsilon, perturbation=perturbation, spsa_samples=spsa_samples,
            )
        t0 = time.perf_counter()
        if not batch_inputs:
            return VJPResult(
                grad_weights=[0.0] * circuit.num_weights,
                grad_inputs=[] if compute_input_grad else None,
                backward_circuits=0,
                total_shots=0,
                execution_time_us=0,
                backend_name=self._name,
            )
        real_dtype, _ = _complex_dtype(self.precision, self.device)
        x_t = torch.tensor(batch_inputs, dtype=real_dtype, device=self.device, requires_grad=compute_input_grad)
        w_t = torch.tensor(weights, dtype=real_dtype, device=self.device, requires_grad=True)
        go_t = torch.tensor(grad_outputs, dtype=real_dtype, device=self.device)
        out = self.forward_tensor(circuit, x_t, w_t)
        loss = (out * go_t).sum()
        inputs_req: list[torch.Tensor] = [w_t] + ([x_t] if compute_input_grad else [])
        grads = torch.autograd.grad(loss, inputs_req, allow_unused=True)
        gw = grads[0].detach().cpu().double().tolist() if grads[0] is not None else [0.0] * circuit.num_weights
        gx = (
            grads[1].detach().cpu().double().tolist()
            if compute_input_grad and len(grads) > 1 and grads[1] is not None
            else ([[0.0] * circuit.num_inputs for _ in batch_inputs] if compute_input_grad else None)
        )
        return VJPResult(
            grad_weights=gw,
            grad_inputs=gx,
            backward_circuits=len(batch_inputs),
            total_shots=0,
            execution_time_us=int((time.perf_counter() - t0) * 1_000_000),
            backend_name=self._name,
        )


class TorchMPSBackend(QuantumBackend):
    """Differentiable GPU & CPU Matrix Product State simulator (`torch.linalg.svd`)."""

    supports_torch_autograd = True

    def __init__(
        self,
        *,
        max_bond_dim: int = 16,
        device: str | torch.device | None = "auto",
        precision: str = "fp64",
        name: str = "torch_mps",
    ) -> None:
        if int(max_bond_dim) < 1:
            raise ValueError(f"max_bond_dim must be >= 1, got {max_bond_dim}")
        self._name = name
        self.max_bond_dim = int(max_bond_dim)
        self.device = resolve_torch_device(device)
        self.precision = precision
        self._caps = BackendCapabilities(
            name=name,
            provider="burgq_torch_mps",
            max_qubits=64,
            supports_statevector=False,
            supports_shots=False,
            supports_noise=False,
            supports_adjoint=False,
            supports_parameter_shift=True,
            supports_spsa=True,
            is_hardware=False,
            is_noisy_simulator=False,
            target_profile=f"torch_mps_chi{self.max_bond_dim}_{self.device.type}",
        )

    @property
    def name(self) -> str:
        return self._name

    @property
    def capabilities(self) -> BackendCapabilities:
        return self._caps

    def _u4_matrix(self, kind: str, swapped: bool, theta: torch.Tensor, c_dtype: torch.dtype, device: torch.device) -> torch.Tensor:
        z = torch.zeros((), dtype=c_dtype, device=device)
        o = torch.ones((), dtype=c_dtype, device=device)
        if kind == "CNOT":
            if not swapped:
                return torch.stack([
                    torch.stack([o, z, z, z]),
                    torch.stack([z, o, z, z]),
                    torch.stack([z, z, z, o]),
                    torch.stack([z, z, o, z]),
                ])
            return torch.stack([
                torch.stack([o, z, z, z]),
                torch.stack([z, z, z, o]),
                torch.stack([z, z, o, z]),
                torch.stack([z, o, z, z]),
            ])
        if kind == "CZ":
            return torch.diag(torch.stack([o, o, o, -o]))
        if kind == "SWAP":
            return torch.stack([
                torch.stack([o, z, z, z]),
                torch.stack([z, z, o, z]),
                torch.stack([z, o, z, z]),
                torch.stack([z, z, z, o]),
            ])
        half = theta * 0.5
        c = torch.cos(half).to(c_dtype)
        s = torch.sin(half).to(c_dtype)
        if kind == "Rzz":
            e_neg = torch.complex(torch.cos(half), -torch.sin(half)).to(c_dtype)
            e_pos = torch.complex(torch.cos(half), torch.sin(half)).to(c_dtype)
            return torch.diag(torch.stack([e_neg, e_pos, e_pos, e_neg]))
        if kind in ("Rxx", "Ryy"):
            neg_is = -1j * s
            ds = -neg_is if kind == "Ryy" else neg_is
            return torch.stack([
                torch.stack([c, z, z, ds]),
                torch.stack([z, c, neg_is, z]),
                torch.stack([z, neg_is, c, z]),
                torch.stack([ds, z, z, c]),
            ])
        m00, m01, m10, m11 = _gate_1q_entries(kind, theta, c_dtype, device)
        if not swapped:
            return torch.stack([
                torch.stack([o, z, z, z]),
                torch.stack([z, o, z, z]),
                torch.stack([z, z, m00, m01]),
                torch.stack([z, z, m10, m11]),
            ])
        return torch.stack([
            torch.stack([o, z, z, z]),
            torch.stack([z, m00, z, m01]),
            torch.stack([z, z, o, z]),
            torch.stack([z, m10, z, m11]),
        ])

    def _apply_adj_2q(self, sites: list[torch.Tensor], q_left: int, u4: torch.Tensor) -> None:
        a = sites[q_left]      # (l, 2, m)
        b = sites[q_left + 1]  # (m, 2, r)
        l_d, _, m_d = a.shape
        _, _, r_d = b.shape
        theta = torch.einsum("lsm,mtr->lstr", a, b)
        theta = torch.einsum("pqst,lstr->lpqr", u4.reshape(2, 2, 2, 2), theta)
        mat = theta.reshape(l_d * 2, 2 * r_d)
        u, s, vh = torch.linalg.svd(mat, full_matrices=False)
        k = min(self.max_bond_dim, s.shape[0])
        u = u[:, :k]
        s = s[:k]
        vh = vh[:k, :]
        sq = torch.sqrt(s.clamp(min=1e-12)).to(u.dtype)
        sites[q_left] = (u * sq.unsqueeze(0)).reshape(l_d, 2, k)
        sites[q_left + 1] = (sq.unsqueeze(1) * vh).reshape(k, 2, r_d)

    def _forward_single(
        self,
        gates: list[dict[str, Any]],
        obs_dicts: list[dict[str, Any]],
        n_q: int,
        x_row: torch.Tensor,
        weights: torch.Tensor,
        real_dtype: torch.dtype,
        c_dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        s0 = torch.tensor([[[1.0 + 0.0j], [0.0 + 0.0j]]], dtype=c_dtype, device=device)
        sites = [s0 for _ in range(n_q)]
        x_b = x_row.unsqueeze(0)
        swap_u = self._u4_matrix("SWAP", False, torch.zeros((), dtype=real_dtype, device=device), c_dtype, device)
        for g in gates:
            theta = _eval_param_tensor(g["param"], x_b, weights, real_dtype, device).squeeze()
            qs = g["qubits"]
            if len(qs) == 1:
                m00, m01, m10, m11 = _gate_1q_entries(g["kind"], theta, c_dtype, device)
                mat = torch.stack([torch.stack([m00, m01]), torch.stack([m10, m11])])
                sites[qs[0]] = torch.einsum("ps,lsr->lpr", mat, sites[qs[0]])
            else:
                q0, q1 = qs[0], qs[1]
                lo, hi = min(q0, q1), max(q0, q1)
                u4 = self._u4_matrix(g["kind"], q0 > q1, theta, c_dtype, device)
                for p in range(hi - 1, lo, -1):
                    self._apply_adj_2q(sites, p, swap_u)
                self._apply_adj_2q(sites, lo, u4)
                for p in range(lo + 1, hi):
                    self._apply_adj_2q(sites, p, swap_u)

        paulis = {
            "I": torch.eye(2, dtype=c_dtype, device=device),
            "X": torch.tensor([[0, 1], [1, 0]], dtype=c_dtype, device=device),
            "Y": torch.tensor([[0, -1j], [1j, 0]], dtype=c_dtype, device=device),
            "Z": torch.tensor([[1, 0], [0, -1]], dtype=c_dtype, device=device),
        }
        outs = []
        for obs in obs_dicts:
            val = torch.zeros((), dtype=real_dtype, device=device)
            for term in obs["terms"]:
                ops_map = {int(q): str(p) for q, p in term["ops"]}
                env = torch.ones((1, 1), dtype=c_dtype, device=device)
                nenv = torch.ones((1, 1), dtype=c_dtype, device=device)
                for q in range(n_q):
                    a = sites[q]
                    op = paulis[ops_map.get(q, "I")]
                    env = torch.einsum("ab,asp,ps,bsq->pq", env, a.conj(), op, a)
                    nenv = torch.einsum("ab,asp,bsq->pq", nenv, a.conj(), a)
                val = val + float(term["coeff"]) * (env[0, 0].real / nenv[0, 0].real.clamp(min=1e-12))
            outs.append(val)
        if not outs:
            return torch.zeros((0,), dtype=real_dtype, device=device)
        return torch.stack(outs)

    def forward_tensor(
        self,
        circuit: _burgq_core.CircuitSpec,
        x_2d: torch.Tensor,
        weights: torch.Tensor,
        *,
        gates: Any = None,
        obs_dicts: Any = None,
        num_qubits: int | None = None,
    ) -> torch.Tensor:
        device = x_2d.device
        real_dtype, c_dtype = _complex_dtype(self.precision, device)
        n_q = circuit.num_qubits if num_qubits is None else num_qubits
        if n_q < 1 or n_q > self._caps.max_qubits:
            raise ValueError(
                f"TorchMPSBackend supports 1..={self._caps.max_qubits} qubits, got {n_q}"
            )
        gate_list = circuit.gates_as_dicts() if gates is None else gates
        obs_list = circuit.observables_as_dicts() if obs_dicts is None else obs_dicts
        if x_2d.shape[0] == 0:
            return torch.zeros((0, len(obs_list)), dtype=x_2d.dtype, device=device)
        rows = [
            self._forward_single(gate_list, obs_list, n_q, x_2d[b], weights, real_dtype, c_dtype, device)
            for b in range(x_2d.shape[0])
        ]
        return torch.stack(rows, dim=0).to(dtype=x_2d.dtype)

    def execute_batch_forward(
        self,
        circuit: _burgq_core.CircuitSpec,
        batch_inputs: list[list[float]],
        weights: list[float],
        shots: int | None = None,
        seed: int = 42,
    ) -> ExecutionResult:
        del shots, seed
        if not batch_inputs:
            return ExecutionResult(
                expectations=[],
                forward_circuits=0,
                backward_circuits=0,
                total_shots=0,
                circuit_depth=circuit.depth,
                two_qubit_gates=circuit.two_qubit_gates,
                execution_time_us=0,
                backend_name=self._name,
                is_hardware=False,
                noise_active=False,
                qwc_groups=max(1, len(circuit.qwc_groups())),
            )
        t0 = time.perf_counter()
        real_dtype, _ = _complex_dtype(self.precision, self.device)
        with torch.no_grad():
            x_t = torch.tensor(batch_inputs, dtype=real_dtype, device=self.device)
            w_t = torch.tensor(weights, dtype=real_dtype, device=self.device)
            out = self.forward_tensor(circuit, x_t, w_t)
        return ExecutionResult(
            expectations=out.cpu().double().tolist(),
            forward_circuits=len(batch_inputs),
            backward_circuits=0,
            total_shots=0,
            circuit_depth=circuit.depth,
            two_qubit_gates=circuit.two_qubit_gates,
            execution_time_us=int((time.perf_counter() - t0) * 1_000_000),
            backend_name=self._name,
            is_hardware=False,
            noise_active=False,
            qwc_groups=max(1, len(circuit.qwc_groups())),
        )

    def execute_batch_vjp(
        self,
        circuit: _burgq_core.CircuitSpec,
        batch_inputs: list[list[float]],
        weights: list[float],
        grad_outputs: list[list[float]],
        method: str = "backprop",
        compute_input_grad: bool = True,
        shots: int | None = None,
        seed: int = 42,
        epsilon: float = 1e-6,
        perturbation: float = 0.05,
        spsa_samples: int = 4,
    ) -> VJPResult:
        if shots is not None or method.lower() not in ("auto", "backprop"):
            return super().execute_batch_vjp(
                circuit, batch_inputs, weights, grad_outputs,
                method="parameter_shift" if method.lower() == "auto" else method,
                compute_input_grad=compute_input_grad, shots=shots, seed=seed,
                epsilon=epsilon, perturbation=perturbation, spsa_samples=spsa_samples,
            )
        t0 = time.perf_counter()
        if not batch_inputs:
            return VJPResult(
                grad_weights=[0.0] * circuit.num_weights,
                grad_inputs=[] if compute_input_grad else None,
                backward_circuits=0,
                total_shots=0,
                execution_time_us=0,
                backend_name=self._name,
            )
        real_dtype, _ = _complex_dtype(self.precision, self.device)
        x_t = torch.tensor(batch_inputs, dtype=real_dtype, device=self.device, requires_grad=compute_input_grad)
        w_t = torch.tensor(weights, dtype=real_dtype, device=self.device, requires_grad=True)
        go_t = torch.tensor(grad_outputs, dtype=real_dtype, device=self.device)
        out = self.forward_tensor(circuit, x_t, w_t)
        loss = (out * go_t).sum()
        inputs_req: list[torch.Tensor] = [w_t] + ([x_t] if compute_input_grad else [])
        grads = torch.autograd.grad(loss, inputs_req, allow_unused=True)
        gw = grads[0].detach().cpu().double().tolist() if grads[0] is not None else [0.0] * circuit.num_weights
        gx = (
            grads[1].detach().cpu().double().tolist()
            if compute_input_grad and len(grads) > 1 and grads[1] is not None
            else ([[0.0] * circuit.num_inputs for _ in batch_inputs] if compute_input_grad else None)
        )
        return VJPResult(
            grad_weights=gw,
            grad_inputs=gx,
            backward_circuits=len(batch_inputs),
            total_shots=0,
            execution_time_us=int((time.perf_counter() - t0) * 1_000_000),
            backend_name=self._name,
        )


__all__ = [
    "RustMPSBackend",
    "TorchMPSBackend",
    "TorchNoisyBackend",
    "TorchStatevectorBackend",
    "resolve_torch_device",
]
