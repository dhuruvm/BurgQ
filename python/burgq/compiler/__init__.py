"""BURG Q compiler pipeline wrapping Rust BHIR/MLIR/OpenQASM3 and Q# QIR compilation."""

from __future__ import annotations

import dataclasses
import json
from typing import Any

from burgq import _burgq_core
from burgq.errors import CompilerError, IncompatibleGradientError


@dataclasses.dataclass
class CompiledCircuitArtifact:
    """Result of validating, optimizing, and lowering a circuit specification."""

    circuit: _burgq_core.CircuitSpec
    validation: dict[str, Any]
    optimization_stats: dict[str, Any]
    bhir_json: str
    mlir_text: str
    gradient_method: str
    backend_name: str

    def to_openqasm3(
        self,
        inputs: list[float],
        weights: list[float],
        measure_basis: list[str] | None = None,
    ) -> str:
        return self.circuit.to_openqasm3(inputs, weights, measure_basis)

    def to_qsharp_tape(self, inputs: list[float], weights: list[float]) -> dict[str, Any]:
        return dict(self.circuit.to_qsharp_tape(inputs, weights))

    def to_qsharp_qir_source(
        self,
        inputs: list[float],
        weights: list[float],
        measure_basis: list[str] | None = None,
    ) -> str:
        return self.circuit.to_qsharp_qir_source(inputs, weights, measure_basis)


def compile_circuit(
    circuit: _burgq_core.CircuitSpec,
    *,
    gradient_method: str = "auto",
    shots: int | None = None,
    has_noise: bool = False,
    backend_name: str = "rust_simulator",
    supports_torch_autograd: bool = False,
    max_qubits: int = 26,
    optimize: bool = True,
) -> CompiledCircuitArtifact:
    """Validate, optionally optimize, and emit BHIR/MLIR artifacts for a circuit."""
    if shots is not None and int(shots) < 1:
        raise CompilerError(f"shots must be >= 1 when specified, got {shots}")
    resolved_grad = gradient_method.lower()
    if resolved_grad == "auto":
        if supports_torch_autograd and shots is None:
            resolved_grad = "backprop"
        elif backend_name == "rust_simulator" and shots is None and not has_noise:
            resolved_grad = "adjoint"
        else:
            resolved_grad = "parameter_shift"

    val_grad = "adjoint" if (resolved_grad == "backprop" and supports_torch_autograd and not has_noise) else (
        "parameter_shift" if resolved_grad == "backprop" else resolved_grad
    )
    if resolved_grad == "backprop" and not supports_torch_autograd:
        raise IncompatibleGradientError(
            f"gradient='backprop' requires a PyTorch-native backend (torch_simulator, gpu_simulator, "
            f"auto_device, torch_noisy_simulator, torch_mps), got '{backend_name}'."
        )
    if resolved_grad == "backprop" and shots is not None:
        raise IncompatibleGradientError(
            "gradient='backprop' requires analytic execution (shots=None). Use 'parameter_shift' or 'spsa' with shots."
        )

    # Validate against Rust compiler rules; allow PyTorch-native autograd & MPS backends up to 128q
    val_max_qubits = max(max_qubits, 128) if "mps" in backend_name.lower() else max_qubits
    val_backend = "rust_simulator" if (supports_torch_autograd and val_grad == "adjoint") else backend_name
    try:
        validation = dict(
            circuit.validate_for(
                val_grad,
                shots,
                has_noise if not supports_torch_autograd else False,
                val_backend,
                val_max_qubits,
            )
        )
    except ValueError as exc:
        msg = str(exc)
        if "Adjoint" in msg or "gradient" in msg.lower() or "parameter-shift" in msg.lower():
            raise IncompatibleGradientError(msg) from exc
        raise CompilerError(msg) from exc

    if optimize:
        opt_circuit, stats_json = circuit.optimize()
        opt_stats = json.loads(stats_json)
    else:
        opt_circuit = circuit
        opt_stats = {
            "original_gates": circuit.num_gates,
            "optimized_gates": circuit.num_gates,
            "cancelled_gates": 0,
            "merged_rotations": 0,
            "dropped_identity_rotations": 0,
            "original_depth": circuit.depth,
            "optimized_depth": circuit.depth,
        }

    bhir_json = opt_circuit.to_bhir_json(val_grad, backend_name)
    mlir_text = opt_circuit.to_mlir(val_grad, backend_name)

    return CompiledCircuitArtifact(
        circuit=opt_circuit,
        validation=validation,
        optimization_stats=opt_stats,
        bhir_json=bhir_json,
        mlir_text=mlir_text,
        gradient_method=resolved_grad,
        backend_name=backend_name,
    )


def export_torch_graph(
    layer: Any,
    example_inputs: Any,
) -> Any:
    """Trace a PyTorch-native QuantumLayer or hybrid model into a `torch.fx.GraphModule`."""
    import torch.fx

    return torch.fx.symbolic_trace(layer)


def build_circuit_spec(
    template: str = "variational",
    qubits: int = 4,
    n_layers: int = 2,
    encoding: str = "angle_ry",
    entangler: str = "linear",
    observables: list[str] | None = None,
) -> _burgq_core.CircuitSpec:
    """Construct a validated Rust CircuitSpec from a named template."""
    return _burgq_core.CircuitSpec.from_template(
        template,
        qubits,
        n_layers,
        encoding,
        entangler,
        observables,
    )
