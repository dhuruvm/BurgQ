"""Example 1: Basic Quantum Circuit Execution across Rust, Q#, OpenQASM 3.0, and QIR."""

from __future__ import annotations

import burgq as bq
from burgq.backends import QSharpBackend, get_backend
from burgq.compiler import build_circuit_spec, compile_circuit


def main() -> None:
    print("=== BURG Q: Basic Quantum Circuit Example ===")
    spec = build_circuit_spec(
        template="variational",
        qubits=3,
        n_layers=1,
        encoding="angle_ry",
        entangler="linear",
        observables=["Z0", "Z1", "Z2", "Z0 Z1", "X0 X1"],
    )
    compiled = compile_circuit(spec, gradient_method="adjoint", backend_name="rust_simulator")
    print("Optimization stats:", compiled.optimization_stats)
    print("Validation report:", compiled.validation)

    inputs = [[0.4, -0.7, 1.1]]
    weights = [0.25 * (i + 1) for i in range(spec.num_weights)]

    rust_res = get_backend("rust_simulator").execute_batch_forward(compiled.circuit, inputs, weights)
    qsharp_res = QSharpBackend().execute_batch_forward(compiled.circuit, inputs, weights, shots=None)
    noisy_res = get_backend("noisy_superconducting").execute_batch_forward(
        compiled.circuit, inputs, weights, shots=2048, seed=42
    )

    print("\nObservable   | Rust Exact | Q# Exact   | Noisy (2048 shots)")
    print("-" * 62)
    for name, r_v, q_v, n_v in zip(
        compiled.circuit.observable_names(),
        rust_res.expectations[0],
        qsharp_res.expectations[0],
        noisy_res.expectations[0],
    ):
        print(f"{name:<12} | {r_v:+10.6f} | {q_v:+10.6f} | {n_v:+10.6f}")

    qir_ir = QSharpBackend().compile_qir(compiled.circuit, inputs[0], weights, target_profile="base")
    print(f"\nCompiled QIR Base Profile LLVM IR: {len(qir_ir.encode('utf-8'))} bytes")
    print("OpenQASM 3.0 preview (first 6 lines):")
    for line in compiled.to_openqasm3(inputs[0], weights).splitlines()[:6]:
        print(" ", line)


if __name__ == "__main__":
    main()
