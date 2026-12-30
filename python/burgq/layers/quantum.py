"""Differentiable PyTorch QuantumLayer backed by BURG Q Rust/Q#/Hardware runtimes."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn

from burgq import _burgq_core
from burgq.backends import QuantumBackend, get_backend
from burgq.compiler import CompiledCircuitArtifact, build_circuit_spec, compile_circuit
from burgq.errors import IncompatibleGradientError
from burgq.layers.encodings import AngleEncoding, AngleScaling


class _QuantumAutogradFunction(torch.autograd.Function):
    """Bridges PyTorch autograd to BURG Q's Rust/Q#/Hardware batch forward & VJP engines."""

    @staticmethod
    def forward(
        ctx: Any,
        x_2d: torch.Tensor,
        weights: torch.Tensor,
        layer_ref: QuantumLayer,
    ) -> torch.Tensor:
        orig_dtype = x_2d.dtype
        orig_device = x_2d.device
        x_cpu = x_2d.detach().to(device="cpu", dtype=torch.float64).contiguous()
        w_cpu = weights.detach().to(device="cpu", dtype=torch.float64).contiguous()

        batch_inputs = x_cpu.tolist()
        weight_list = w_cpu.tolist()
        seed = layer_ref._next_seed()
        layer_ref._last_x_angles = x_cpu.detach().clone()

        chunk_size = layer_ref.micro_batch_size or max(1, len(batch_inputs))
        if layer_ref.mitigator is not None:
            expectations: list[list[float]] = []
            fwd_circs = 0
            tot_shots = 0
            depth = layer_ref.circuit.depth
            two_q = layer_ref.circuit.two_qubit_gates
            t_us = 0
            import time as _time

            t0 = _time.perf_counter()
            for start in range(0, len(batch_inputs), chunk_size):
                chunk = batch_inputs[start : start + chunk_size]
                exps_c, circs_c, shots_c = layer_ref.mitigator.execute_forward(
                    layer_ref.backend,
                    layer_ref.circuit,
                    chunk,
                    weight_list,
                    shots=layer_ref.shots,
                    seed=seed + start,
                )
                expectations.extend(exps_c)
                fwd_circs += circs_c
                tot_shots += shots_c
            t_us = int((_time.perf_counter() - t0) * 1_000_000)
            layer_ref.execution_tracker.record_forward(
                circuits=fwd_circs,
                shots=tot_shots,
                time_us=t_us,
                depth=depth,
                two_qubit_gates=two_q,
            )
        else:
            expectations = []
            for start in range(0, len(batch_inputs), chunk_size):
                chunk = batch_inputs[start : start + chunk_size]
                res = layer_ref.backend.execute_batch_forward(
                    layer_ref.circuit,
                    chunk,
                    weight_list,
                    shots=layer_ref.shots,
                    seed=seed + start,
                )
                expectations.extend(res.expectations)
                layer_ref.execution_tracker.record_forward(
                    circuits=res.forward_circuits,
                    shots=res.total_shots,
                    time_us=res.execution_time_us,
                    depth=res.circuit_depth,
                    two_qubit_gates=res.two_qubit_gates,
                )
        ctx.save_for_backward(x_cpu, w_cpu)
        ctx.layer_ref = layer_ref
        ctx.orig_dtype = orig_dtype
        ctx.orig_device = orig_device
        ctx.seed = seed

        out = torch.tensor(expectations, dtype=orig_dtype, device=orig_device)
        return out

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor | None, None]:
        x_cpu, w_cpu = ctx.saved_tensors
        layer_ref: QuantumLayer = ctx.layer_ref
        compute_input_grad = bool(ctx.needs_input_grad[0])
        go_cpu = grad_output.detach().to(device="cpu", dtype=torch.float64).contiguous()

        vjp = layer_ref.backend.execute_batch_vjp(
            layer_ref.circuit,
            x_cpu.tolist(),
            w_cpu.tolist(),
            go_cpu.tolist(),
            method=layer_ref.gradient_method,
            compute_input_grad=compute_input_grad,
            shots=layer_ref.shots,
            seed=ctx.seed,
            epsilon=layer_ref.fd_epsilon,
            perturbation=layer_ref.spsa_perturbation,
            spsa_samples=layer_ref.spsa_samples,
        )
        layer_ref.execution_tracker.record_backward(
            circuits=vjp.backward_circuits,
            shots=vjp.total_shots,
            time_us=vjp.execution_time_us,
        )

        grad_w = torch.tensor(vjp.grad_weights, dtype=layer_ref.weights.dtype, device=ctx.orig_device)

        grad_x: torch.Tensor | None = None
        if compute_input_grad and vjp.grad_inputs is not None:
            grad_x = torch.tensor(vjp.grad_inputs, dtype=ctx.orig_dtype, device=ctx.orig_device)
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
        self.shots = shots
        self.fd_epsilon = float(fd_epsilon)
        self.spsa_perturbation = float(spsa_perturbation)
        self.spsa_samples = int(spsa_samples)
        self.auto_project_inputs = bool(auto_project_inputs)
        self.init_strategy = str(init_strategy).lower()
        self.micro_batch_size = micro_batch_size
        self.mitigator = mitigator
        self._last_x_angles: torch.Tensor | None = None
        self._base_seed = int(seed)
        self._call_counter = 0

        self.backend: QuantumBackend = get_backend(backend)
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
        try:
            self.compiled_artifact: CompiledCircuitArtifact = compile_circuit(
                spec,
                gradient_method=gradient,
                shots=self.shots,
                has_noise=has_noise,
                backend_name=self.backend.name,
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
