"""Differentiable PyTorch QuantumLayer backed by BURG Q Rust/Q#/Hardware runtimes."""

from __future__ import annotations

import math
import threading
import weakref
from typing import Any

import torch
import torch.nn as nn

from burgq import _burgq_core
from burgq.backends import QuantumBackend, get_backend
from burgq.compiler import CompiledCircuitArtifact, build_circuit_spec, compile_circuit
from burgq.errors import IncompatibleGradientError
from burgq.layers.encodings import AngleEncoding, AngleScaling

_LAYER_REGISTRY: weakref.WeakValueDictionary[int, QuantumLayer] = weakref.WeakValueDictionary()
_LAYER_REGISTRY_LOCK = threading.Lock()
_LAYER_ID_COUNTER = 0
_CUSTOM_OP_REGISTERED = False


def _register_layer_handle(layer: QuantumLayer) -> int:
    global _LAYER_ID_COUNTER
    with _LAYER_REGISTRY_LOCK:
        _LAYER_ID_COUNTER += 1
        hid = _LAYER_ID_COUNTER
        _LAYER_REGISTRY[hid] = layer
        return hid


def _exec_forward_numpy_or_backend(
    layer_ref: QuantumLayer,
    x_cpu: torch.Tensor,
    w_cpu: torch.Tensor,
    seed: int,
) -> tuple[torch.Tensor, int, int, int, int, int]:
    """Run forward pass using zero-`.tolist()` Rust bytes fast-path when possible."""
    bsz = int(x_cpu.shape[0])
    n_obs = layer_ref.out_features
    if bsz == 0:
        return (
            torch.empty((0, n_obs), dtype=torch.float64),
            0,
            0,
            0,
            int(layer_ref.circuit.depth),
            int(layer_ref.circuit.two_qubit_gates),
        )
    chunk_size = layer_ref.micro_batch_size or max(1, bsz)

    # Zero-`.tolist()` flat bytes path for RustSimulatorBackend / NoisySimulatorBackend (unmitigated)
    from burgq.backends.simulator import NoisySimulatorBackend, RustSimulatorBackend

    if layer_ref.mitigator is None and isinstance(layer_ref.backend, (RustSimulatorBackend, NoisySimulatorBackend)):
        noise = layer_ref.backend.noise_config if isinstance(layer_ref.backend, NoisySimulatorBackend) else None
        eff_shots = layer_ref.shots if isinstance(layer_ref.backend, RustSimulatorBackend) else (
            layer_ref.backend.default_shots if layer_ref.shots is None and isinstance(layer_ref.backend, NoisySimulatorBackend) and layer_ref._explicit_shots_unset else layer_ref.shots
        )
        w_bytes = w_cpu.numpy().tobytes()
        chunks_out: list[torch.Tensor] = []
        fwd_circs = 0
        tot_shots = 0
        t_us = 0
        depth = layer_ref.circuit.depth
        two_q = layer_ref.circuit.two_qubit_gates
        for start in range(0, bsz, chunk_size):
            end = min(bsz, start + chunk_size)
            c_sz = end - start
            x_bytes = x_cpu[start:end].numpy().tobytes()
            raw_out, meta = _burgq_core.run_batch_forward_bytes(
                layer_ref.circuit,
                x_bytes,
                c_sz,
                w_bytes,
                shots=eff_shots,
                noise=noise,
                seed=seed + start,
            )
            t_chunk = torch.frombuffer(bytearray(raw_out), dtype=torch.float64).reshape(c_sz, n_obs)
            chunks_out.append(t_chunk)
            fwd_circs += int(meta.forward_circuits)
            tot_shots += int(meta.total_shots)
            t_us += int(meta.execution_time_us)
            depth = max(depth, int(meta.circuit_depth))
            two_q = max(two_q, int(meta.two_qubit_gates))
        return torch.cat(chunks_out, dim=0), fwd_circs, tot_shots, t_us, depth, two_q

    batch_inputs = x_cpu.tolist()
    weight_list = w_cpu.tolist()
    expectations: list[list[float]] = []
    fwd_circs = 0
    tot_shots = 0
    t_us = 0
    depth = layer_ref.circuit.depth
    two_q = layer_ref.circuit.two_qubit_gates
    exec_backend: Any = layer_ref._effective_backend
    for start in range(0, len(batch_inputs), chunk_size):
        chunk = batch_inputs[start : start + chunk_size]
        res = exec_backend.execute_batch_forward(
            layer_ref.circuit,
            chunk,
            weight_list,
            shots=layer_ref.shots,
            seed=seed + start,
        )
        expectations.extend(res.expectations)
        fwd_circs += int(res.forward_circuits)
        tot_shots += int(res.total_shots)
        t_us += int(res.execution_time_us)
        depth = max(depth, int(res.circuit_depth))
        two_q = max(two_q, int(res.two_qubit_gates))
    return torch.tensor(expectations, dtype=torch.float64), fwd_circs, tot_shots, t_us, depth, two_q


def _exec_vjp_numpy_or_backend(
    layer_ref: QuantumLayer,
    x_cpu: torch.Tensor,
    w_cpu: torch.Tensor,
    go_cpu: torch.Tensor,
    compute_input_grad: bool,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor | None, int, int, int]:
    """Run chunked VJP using zero-`.tolist()` Rust bytes fast-path when possible."""
    bsz = int(x_cpu.shape[0])
    n_w = layer_ref.num_weights
    n_x = layer_ref.num_inputs
    if bsz == 0:
        grad_x_empty = torch.empty((0, n_x), dtype=torch.float64) if compute_input_grad else None
        return torch.zeros(n_w, dtype=torch.float64), grad_x_empty, 0, 0, 0
    chunk_size = layer_ref.micro_batch_size or max(1, bsz)

    from burgq.backends.simulator import NoisySimulatorBackend, RustSimulatorBackend

    if layer_ref.mitigator is None and isinstance(layer_ref.backend, (RustSimulatorBackend, NoisySimulatorBackend)):
        noise = layer_ref.backend.noise_config if isinstance(layer_ref.backend, NoisySimulatorBackend) else None
        eff_shots = (
            layer_ref.shots
            if isinstance(layer_ref.backend, RustSimulatorBackend)
            else (
                layer_ref.backend.default_shots
                if layer_ref.shots is None
                and isinstance(layer_ref.backend, NoisySimulatorBackend)
                and layer_ref._explicit_shots_unset
                else layer_ref.shots
            )
        )
        resolved = layer_ref.gradient_method
        w_bytes = w_cpu.numpy().tobytes()
        grad_w_acc = torch.zeros(n_w, dtype=torch.float64)
        grad_x_chunks: list[torch.Tensor] = []
        bwd_circs = 0
        tot_shots = 0
        t_us = 0
        for start in range(0, bsz, chunk_size):
            end = min(bsz, start + chunk_size)
            c_sz = end - start
            x_bytes = x_cpu[start:end].numpy().tobytes()
            go_bytes = go_cpu[start:end].numpy().tobytes()
            gw_b, gx_b, meta = _burgq_core.run_batch_vjp_bytes(
                layer_ref.circuit,
                x_bytes,
                c_sz,
                w_bytes,
                go_bytes,
                method=resolved,
                compute_input_grad=compute_input_grad,
                shots=eff_shots,
                noise=noise,
                seed=seed + start,
                epsilon=layer_ref.fd_epsilon,
                perturbation=layer_ref.spsa_perturbation,
                spsa_samples=layer_ref.spsa_samples,
            )
            grad_w_acc += torch.frombuffer(bytearray(gw_b), dtype=torch.float64)
            if compute_input_grad and gx_b is not None:
                grad_x_chunks.append(torch.frombuffer(bytearray(gx_b), dtype=torch.float64).reshape(c_sz, n_x))
            bwd_circs += int(meta.backward_circuits)
            tot_shots += int(meta.total_shots)
            t_us += int(meta.execution_time_us)
        grad_x = torch.cat(grad_x_chunks, dim=0) if (compute_input_grad and grad_x_chunks) else None
        return grad_w_acc, grad_x, bwd_circs, tot_shots, t_us

    # Chunked fallback for mitigated wrapper, Q#, hardware twin, and live QPUs
    exec_backend: Any = layer_ref._effective_backend
    x_list = x_cpu.tolist()
    w_list = w_cpu.tolist()
    go_list = go_cpu.tolist()
    grad_w_acc = torch.zeros(n_w, dtype=torch.float64)
    grad_x_rows: list[list[float]] = []
    bwd_circs = 0
    tot_shots = 0
    t_us = 0
    for start in range(0, bsz, chunk_size):
        end = min(bsz, start + chunk_size)
        vjp = exec_backend.execute_batch_vjp(
            layer_ref.circuit,
            x_list[start:end],
            w_list,
            go_list[start:end],
            method=layer_ref.gradient_method,
            compute_input_grad=compute_input_grad,
            shots=layer_ref.shots,
            seed=seed + start,
            epsilon=layer_ref.fd_epsilon,
            perturbation=layer_ref.spsa_perturbation,
            spsa_samples=layer_ref.spsa_samples,
        )
        grad_w_acc += torch.tensor(vjp.grad_weights, dtype=torch.float64)
        if compute_input_grad and vjp.grad_inputs is not None:
            grad_x_rows.extend(vjp.grad_inputs)
        bwd_circs += int(vjp.backward_circuits)
        tot_shots += int(vjp.total_shots)
        t_us += int(vjp.execution_time_us)
    grad_x = torch.tensor(grad_x_rows, dtype=torch.float64) if (compute_input_grad and grad_x_rows) else None
    return grad_w_acc, grad_x, bwd_circs, tot_shots, t_us


def _ensure_custom_op_registered() -> bool:
    global _CUSTOM_OP_REGISTERED
    if _CUSTOM_OP_REGISTERED:
        return True
    if not hasattr(torch, "library") or not hasattr(torch.library, "custom_op"):
        return False

    @torch.library.custom_op("burgq::quantum_layer_exec", mutates_args=())
    def _quantum_layer_exec(
        x_2d: torch.Tensor,
        weights: torch.Tensor,
        layer_handle: int,
        seed: int,
    ) -> torch.Tensor:
        layer_ref = _LAYER_REGISTRY[layer_handle]
        x_cpu = x_2d.detach().cpu().to(dtype=torch.float64).contiguous()
        w_cpu = weights.detach().cpu().to(dtype=torch.float64).contiguous()
        layer_ref._last_x_angles = x_cpu.detach().clone()
        out_cpu, fwd_circs, tot_shots, t_us, depth, two_q = _exec_forward_numpy_or_backend(
            layer_ref, x_cpu, w_cpu, seed
        )
        layer_ref.execution_tracker.record_forward(
            circuits=fwd_circs, shots=tot_shots, time_us=t_us, depth=depth, two_qubit_gates=two_q
        )
        return out_cpu.to(dtype=x_2d.dtype, device=x_2d.device)

    @_quantum_layer_exec.register_fake
    def _quantum_layer_exec_fake(
        x_2d: torch.Tensor,
        weights: torch.Tensor,
        layer_handle: int,
        seed: int,
    ) -> torch.Tensor:
        del weights, seed
        layer_ref = _LAYER_REGISTRY[layer_handle]
        return x_2d.new_empty((x_2d.shape[0], layer_ref.out_features))

    @torch.library.custom_op("burgq::quantum_layer_bwd", mutates_args=())
    def _quantum_layer_bwd(
        grad_output: torch.Tensor,
        x_2d: torch.Tensor,
        weights: torch.Tensor,
        layer_handle: int,
        seed: int,
        compute_input_grad: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        layer_ref = _LAYER_REGISTRY[layer_handle]
        x_cpu = x_2d.detach().cpu().to(dtype=torch.float64).contiguous()
        w_cpu = weights.detach().cpu().to(dtype=torch.float64).contiguous()
        go_cpu = grad_output.detach().cpu().to(dtype=torch.float64).contiguous()
        grad_w_cpu, grad_x_cpu, bwd_circs, tot_shots, t_us = _exec_vjp_numpy_or_backend(
            layer_ref, x_cpu, w_cpu, go_cpu, compute_input_grad, seed
        )
        layer_ref.execution_tracker.record_backward(circuits=bwd_circs, shots=tot_shots, time_us=t_us)
        grad_w = grad_w_cpu.to(dtype=weights.dtype, device=weights.device)
        if compute_input_grad and grad_x_cpu is not None:
            grad_x = grad_x_cpu.to(dtype=x_2d.dtype, device=x_2d.device)
        else:
            grad_x = x_2d.new_zeros(x_2d.shape)
        return grad_x, grad_w

    @_quantum_layer_bwd.register_fake
    def _quantum_layer_bwd_fake(
        grad_output: torch.Tensor,
        x_2d: torch.Tensor,
        weights: torch.Tensor,
        layer_handle: int,
        seed: int,
        compute_input_grad: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del grad_output, layer_handle, seed, compute_input_grad
        return x_2d.new_empty(x_2d.shape), weights.new_empty(weights.shape)

    def _setup_context(ctx: Any, inputs: tuple[Any, ...], output: torch.Tensor) -> None:
        del output
        x_2d, weights, layer_handle, seed = inputs
        ctx.save_for_backward(x_2d, weights)
        ctx.layer_handle = layer_handle
        ctx.seed = seed

    def _backward(ctx: Any, grad_output: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor | None, None, None]:
        x_2d, weights = ctx.saved_tensors
        compute_input_grad = bool(ctx.needs_input_grad[0])
        grad_x, grad_w = _quantum_layer_bwd(
            grad_output, x_2d, weights, ctx.layer_handle, ctx.seed, compute_input_grad
        )
        return (grad_x if compute_input_grad else None), grad_w, None, None

    torch.library.register_autograd(_quantum_layer_exec, _backward, setup_context=_setup_context)
    _CUSTOM_OP_REGISTERED = True
    return True


_HAS_CUSTOM_OP: bool = _ensure_custom_op_registered()


class _QuantumAutogradFunction(torch.autograd.Function):
    """Fallback autograd bridge when torch.library.custom_op is unavailable."""

    @staticmethod
    def forward(
        ctx: Any,
        x_2d: torch.Tensor,
        weights: torch.Tensor,
        layer_ref: QuantumLayer,
    ) -> torch.Tensor:
        orig_dtype = x_2d.dtype
        orig_device = x_2d.device
        x_cpu = x_2d.detach().cpu().to(dtype=torch.float64).contiguous()
        w_cpu = weights.detach().cpu().to(dtype=torch.float64).contiguous()
        seed = layer_ref._next_seed()
        layer_ref._last_x_angles = x_cpu.detach().clone()

        out_cpu, fwd_circs, tot_shots, t_us, depth, two_q = _exec_forward_numpy_or_backend(
            layer_ref, x_cpu, w_cpu, seed
        )
        layer_ref.execution_tracker.record_forward(
            circuits=fwd_circs, shots=tot_shots, time_us=t_us, depth=depth, two_qubit_gates=two_q
        )
        ctx.save_for_backward(x_cpu, w_cpu)
        ctx.layer_ref = layer_ref
        ctx.orig_dtype = orig_dtype
        ctx.orig_device = orig_device
        ctx.seed = seed
        return out_cpu.to(dtype=orig_dtype, device=orig_device)

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor | None, None]:
        x_cpu, w_cpu = ctx.saved_tensors
        layer_ref: QuantumLayer = ctx.layer_ref
        compute_input_grad = bool(ctx.needs_input_grad[0])
        go_cpu = grad_output.detach().cpu().to(dtype=torch.float64).contiguous()
        grad_w_cpu, grad_x_cpu, bwd_circs, tot_shots, t_us = _exec_vjp_numpy_or_backend(
            layer_ref, x_cpu, w_cpu, go_cpu, compute_input_grad, ctx.seed
        )
        layer_ref.execution_tracker.record_backward(circuits=bwd_circs, shots=tot_shots, time_us=t_us)
        grad_w = grad_w_cpu.to(dtype=layer_ref.weights.dtype, device=layer_ref.weights.device)
        grad_x = grad_x_cpu.to(dtype=ctx.orig_dtype, device=ctx.orig_device) if (compute_input_grad and grad_x_cpu is not None) else None
        return grad_x, grad_w, None


class QuantumLayer(nn.Module):
    """Differentiable parameterized quantum circuit layer for hybrid neural networks.

    Supports arbitrary leading batch/sequence shapes `(B, ..., D) -> (B, ..., M)`.
    When `D != circuit.num_inputs` and `auto_project_inputs=True`, a registered linear
    adapter + angle scaling maps features cleanly into the qubit rotation angles.
    """

    def __init__(
        self,
        qubits: int = 4,
        circuit: str | _burgq_core.CircuitSpec = "variational",
        *,
        n_layers: int = 2,
        encoding: str | AngleEncoding = "angle_ry",
        entangler: str = "linear",
        measurements: str | list[str] = "expectation",
        shots: int | None = None,
        backend: str | QuantumBackend = "rust_simulator",
        gradient: str = "auto",
        in_features: int | None = None,
        auto_project_inputs: bool = True,
        scale_inputs: bool = False,
        optimize_circuit: bool = True,
        fd_epsilon: float = 1e-6,
        spsa_perturbation: float = 0.05,
        spsa_samples: int = 4,
        init_strategy: str = "uniform",
        trainable_scaling: bool = False,
        trainable_output_scale: bool = False,
        micro_batch_size: int | None = 256,
        mitigator: Any | None = None,
        seed: int = 42,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.num_qubits = int(qubits)
        self.n_layers = int(n_layers)
        if shots is not None and int(shots) < 1:
            raise ValueError(f"shots must be >= 1 when specified, got {shots}")
        if not math.isfinite(fd_epsilon) or float(fd_epsilon) <= 0.0:
            raise ValueError(f"fd_epsilon must be finite and > 0, got {fd_epsilon}")
        if not math.isfinite(spsa_perturbation) or float(spsa_perturbation) <= 0.0:
            raise ValueError(f"spsa_perturbation must be finite and > 0, got {spsa_perturbation}")
        if int(spsa_samples) < 1:
            raise ValueError(f"spsa_samples must be >= 1, got {spsa_samples}")
        if micro_batch_size is not None and int(micro_batch_size) < 1:
            raise ValueError(f"micro_batch_size must be >= 1 when specified, got {micro_batch_size}")
        self.shots = int(shots) if shots is not None else None
        self.fd_epsilon = float(fd_epsilon)
        self.spsa_perturbation = float(spsa_perturbation)
        self.spsa_samples = int(spsa_samples)
        self.auto_project_inputs = bool(auto_project_inputs)
        self.init_strategy = str(init_strategy).lower()
        self.micro_batch_size = int(micro_batch_size) if micro_batch_size is not None else None
        self.mitigator = mitigator
        self._last_x_angles: torch.Tensor | None = None
        self._base_seed = int(seed)
        self._call_counter = 0

        self.backend: QuantumBackend = get_backend(backend)
        self._explicit_shots_unset = shots is None
        self._effective_backend: Any = self.backend
        if self.mitigator is not None:
            from burgq.mitigation import MitigatedBackendWrapper

            self._effective_backend = MitigatedBackendWrapper(self.backend, self.mitigator)
        self._layer_handle: int = _register_layer_handle(self)
        enc_name = encoding.name if isinstance(encoding, AngleEncoding) else str(encoding)

        # Build or validate CircuitSpec
        if isinstance(circuit, _burgq_core.CircuitSpec):
            spec = circuit
            self.circuit_name = spec.name
            self.num_qubits = spec.num_qubits
        else:
            self.circuit_name = str(circuit)
            obs_specs = self._resolve_observables(measurements, self.num_qubits)
            spec = build_circuit_spec(
                template=self.circuit_name,
                qubits=self.num_qubits,
                n_layers=self.n_layers,
                encoding=enc_name,
                entangler=entangler,
                observables=obs_specs,
            )

        # Compile and validate compatibility before training begins
        has_noise = self.backend.capabilities.is_noisy_simulator
        supports_torch_ag = bool(
            self.mitigator is None and getattr(self.backend, "supports_torch_autograd", False)
        )
        try:
            self.compiled_artifact: CompiledCircuitArtifact = compile_circuit(
                spec,
                gradient_method=gradient,
                shots=self.shots,
                has_noise=has_noise,
                backend_name=self.backend.name,
                supports_torch_autograd=supports_torch_ag,
                max_qubits=self.backend.capabilities.max_qubits,
                optimize=optimize_circuit,
            )
        except IncompatibleGradientError:
            raise
        self.circuit: _burgq_core.CircuitSpec = self.compiled_artifact.circuit
        self.gradient_method: str = self.compiled_artifact.gradient_method
        self.num_inputs: int = self.circuit.num_inputs
        self.num_weights: int = self.circuit.num_weights
        self.out_features: int = self.circuit.num_observables
        # Pre-extract pure-Python circuit metadata so `torch.compile(fullgraph=True)` never touches PyO3
        self._compiled_gates: tuple[dict[str, Any], ...] = tuple(self.circuit.gates_as_dicts())
        self._compiled_obs: tuple[dict[str, Any], ...] = tuple(self.circuit.observables_as_dicts())
        self._circuit_depth: int = int(self.circuit.depth)
        self._circuit_2q: int = int(self.circuit.two_qubit_gates)

        # Initialize trainable circuit parameters reproducibly
        gen = torch.Generator()
        gen.manual_seed(self._base_seed)
        if self.init_strategy == "uniform":
            init_w = (torch.rand(self.num_weights, generator=gen, dtype=dtype) * 2.0 - 1.0) * (math.pi / 4.0)
        elif self.init_strategy in ("identity_block", "small_normal"):
            init_w = torch.randn(self.num_weights, generator=gen, dtype=dtype) * 0.05
        elif self.init_strategy == "zeros":
            init_w = torch.zeros(self.num_weights, dtype=dtype)
        else:
            raise ValueError(
                f"Unknown init_strategy '{init_strategy}'. "
                "Supported: uniform, identity_block, small_normal, zeros."
            )
        self.weights = nn.Parameter(init_w)
        self.input_freq: nn.Parameter | None = (
            nn.Parameter(torch.ones(self.num_inputs, dtype=dtype)) if trainable_scaling else None
        )
        self.output_scale: nn.Parameter | None = (
            nn.Parameter(torch.ones(self.out_features, dtype=dtype)) if trainable_output_scale else None
        )
        self.output_bias: nn.Parameter | None = (
            nn.Parameter(torch.zeros(self.out_features, dtype=dtype)) if trainable_output_scale else None
        )

        # Optional input adapter (supports explicit in_features or lazy projection when D != num_inputs)
        self.in_features = in_features
        self.input_proj: nn.Module | None = None
        if in_features is not None and int(in_features) != self.num_inputs:
            if not auto_project_inputs:
                raise ValueError(
                    f"in_features ({in_features}) != circuit.num_inputs ({self.num_inputs}) "
                    "with auto_project_inputs=False"
                )
            self.input_proj = nn.Linear(int(in_features), self.num_inputs)
        self.input_scaler: AngleScaling | None = AngleScaling(scale=1.0) if scale_inputs else None

        from burgq.training.metrics import QuantumExecutionTracker

        self.execution_tracker = QuantumExecutionTracker()

    @staticmethod
    def _resolve_observables(measurements: str | list[str], num_qubits: int) -> list[str]:
        if isinstance(measurements, list):
            return [str(m) for m in measurements]
        m = measurements.lower()
        if m in ("expectation", "pauli_z", "z"):
            return [f"Z{q}" for q in range(num_qubits)]
        if m in ("pauli_x", "x"):
            return [f"X{q}" for q in range(num_qubits)]
        if m in ("pauli_y", "y"):
            return [f"Y{q}" for q in range(num_qubits)]
        if m in ("zz_corr", "z_and_zz"):
            obs = [f"Z{q}" for q in range(num_qubits)]
            for q in range(num_qubits - 1):
                obs.append(f"Z{q} Z{q + 1}")
            return obs
        if m in ("xyz", "multi_pauli"):
            obs = []
            for q in range(num_qubits):
                obs.append(f"Z{q}")
                obs.append(f"X{q}")
            return obs
        raise ValueError(
            f"Unknown measurements preset '{measurements}'. "
            "Pass a list like ['Z0', 'Z0 Z1'] or one of: expectation, pauli_x, pauli_y, zz_corr, xyz."
        )

    def _next_seed(self) -> int:
        self._call_counter += 1
        return self._base_seed + self._call_counter * 1009

    def reset_seed(self, seed: int | None = None) -> None:
        if seed is not None:
            self._base_seed = int(seed)
        self._call_counter = 0

    def _ensure_input_proj(self, last_dim: int, device: torch.device, dtype: torch.dtype) -> None:
        if last_dim == self.num_inputs and self.input_proj is None:
            return
        if self.input_proj is None:
            if not self.auto_project_inputs:
                raise ValueError(
                    f"QuantumLayer '{self.circuit_name}' expects {self.num_inputs} input features, "
                    f"got {last_dim}"
                )
            gen = torch.Generator()
            gen.manual_seed(self._base_seed + 7)
            proj = nn.Linear(last_dim, self.num_inputs)
            with torch.no_grad():
                proj.weight.copy_(
                    torch.randn(self.num_inputs, last_dim, generator=gen) * (1.0 / math.sqrt(last_dim))
                )
                proj.bias.zero_()
            self.input_proj = proj.to(device=device, dtype=dtype)
            self.in_features = last_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 1:
            x_in = x.unsqueeze(0)
            squeeze = True
        else:
            x_in = x
            squeeze = False

        lead_shape = x_in.shape[:-1]
        last_dim = x_in.shape[-1]
        self._ensure_input_proj(last_dim, x_in.device, x_in.dtype)

        x_flat = x_in.reshape(-1, last_dim)
        if self.input_proj is not None:
            x_angles = self.input_proj(x_flat)
            x_angles = torch.tanh(x_angles) * math.pi
        elif self.input_scaler is not None:
            x_angles = self.input_scaler(x_flat)
        else:
            x_angles = x_flat

        if self.input_freq is not None:
            x_angles = x_angles * self.input_freq.to(dtype=x_angles.dtype, device=x_angles.device)

        if (
            self.gradient_method == "backprop"
            and self.mitigator is None
            and getattr(self.backend, "supports_torch_autograd", False)
        ):
            # Native GPU / MPS / CPU differentiable execution — zero `.cpu()` / `.tolist()` copies,
            # supports `create_graph=True` and `torch.compile(fullgraph=True)`!
            y_flat = self.backend.forward_tensor(
                self.circuit,
                x_angles,
                self.weights,
                gates=self._compiled_gates,
                obs_dicts=self._compiled_obs,
                num_qubits=self.num_qubits,
            )  # type: ignore[attr-defined]
            if not torch.compiler.is_compiling():
                if self.training:
                    self._last_x_angles = x_angles.detach().cpu().to(dtype=torch.float64)
                self.execution_tracker.record_forward(
                    circuits=int(x_angles.shape[0]),
                    shots=0,
                    time_us=0,
                    depth=self._circuit_depth,
                    two_qubit_gates=self._circuit_2q,
                )
        elif _HAS_CUSTOM_OP and self.mitigator is None:
            seed = (self._base_seed + 1009) if torch.compiler.is_compiling() else self._next_seed()
            y_flat = torch.ops.burgq.quantum_layer_exec(x_angles, self.weights, self._layer_handle, seed)
        else:
            y_flat = _QuantumAutogradFunction.apply(x_angles, self.weights, self)
        if self.output_scale is not None and self.output_bias is not None:
            y_flat = y_flat * self.output_scale.to(dtype=y_flat.dtype, device=y_flat.device) + self.output_bias.to(
                dtype=y_flat.dtype, device=y_flat.device
            )
        y = y_flat.reshape(*lead_shape, self.out_features)
        return y.squeeze(0) if squeeze else y

    def export_mlir(self) -> str:
        return self.compiled_artifact.mlir_text

    def export_openqasm3(
        self,
        inputs: list[float] | None = None,
        weights: list[float] | None = None,
    ) -> str:
        xs = inputs if inputs is not None else [0.0] * self.num_inputs
        ws = weights if weights is not None else self.weights.detach().cpu().double().tolist()
        return self.compiled_artifact.to_openqasm3(xs, ws)

    def export_qir(
        self,
        inputs: list[float] | None = None,
        weights: list[float] | None = None,
        target_profile: str = "base",
    ) -> str:
        from burgq.backends.qsharp_backend import QSharpBackend

        xs = inputs if inputs is not None else [0.0] * self.num_inputs
        ws = weights if weights is not None else self.weights.detach().cpu().double().tolist()
        return QSharpBackend().compile_qir(
            self.circuit, xs, ws, target_profile=target_profile
        )

    def extra_repr(self) -> str:
        return (
            f"qubits={self.num_qubits}, circuit='{self.circuit_name}', "
            f"layers={self.n_layers}, inputs={self.num_inputs}, "
            f"weights={self.num_weights}, obs={self.out_features}, "
            f"backend='{self.backend.name}', gradient='{self.gradient_method}', shots={self.shots}"
        )
