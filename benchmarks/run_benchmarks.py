"""Reproducible BURG Q benchmark suite covering all 7 categories of Section 10."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from qiskit.providers.fake_provider import GenericBackendV2
from qiskit.quantum_info import Statevector

import burgq as bq
from burgq.backends import (
    IBMQuantumBackend,
    NoisySimulatorBackend,
    QSharpBackend,
    circuit_spec_to_qiskit,
    get_backend,
)
from burgq.compiler import build_circuit_spec, compile_circuit
from burgq.config import ProvenanceRecord
from burgq.models import VALID_PLACEMENTS, ClassicalMLPBaseline, HybridQuantumTransformer, LongContextQuantumTransformer
from burgq.memory import EpisodicContextStore, clear_memory_pool, get_memory_stats, reset_memory_stats
from burgq.mitigation import CompositeMitigator, ReadoutErrorMitigator, ZeroNoiseExtrapolator
from burgq.adapters import adapter_summary, inject_quantum_lora
from burgq.training.gradients import verify_layer_gradients


def _bench_correctness() -> dict[str, Any]:
    spec = bq._burgq_core.CircuitSpec("cross_bench", 3, 3, 4)
    spec.add_gate("Ry", [0], "input", param_index=0)
    spec.add_gate("Rx", [1], "input", param_index=1)
    spec.add_gate("Rz", [2], "input", param_index=2)
    spec.add_gate("CNOT", [0, 1])
    spec.add_gate("Rzz", [1, 2], "weight", param_index=0)
    spec.add_gate("CRy", [0, 2], "weight", param_index=1)
    spec.add_gate("Rxx", [0, 1], "weight", param_index=2)
    spec.add_gate("CRz", [2, 1], "weight", param_index=3)
    for obs in ["Z0", "Z1", "Z2", "Z0 Z1", "X0 Y1", "Y0 Z2"]:
        spec.add_observable(obs)

    inputs = [0.45, -0.82, 1.13]
    weights = [0.33, -0.71, 0.92, -0.28]

    rust_exp = np.array(
        get_backend("rust_simulator").execute_batch_forward(spec, [inputs], weights).expectations[0]
    )
    qsharp_exp = np.array(
        QSharpBackend().execute_batch_forward(spec, [inputs], weights, shots=None).expectations[0]
    )
    qc, qiskit_obs = circuit_spec_to_qiskit(spec, inputs, weights)
    sv = Statevector.from_instruction(qc)
    qiskit_exp = np.array([float(sv.expectation_value(op).real) for op in qiskit_obs])

    q_adj = bq.layers.QuantumLayer(
        qubits=3, circuit="strongly_entangling", n_layers=1, gradient="adjoint", auto_project_inputs=False
    )
    q_ps = bq.layers.QuantumLayer(
        qubits=3, circuit="strongly_entangling", n_layers=1, gradient="parameter_shift", auto_project_inputs=False
    )
    g_adj = verify_layer_gradients(q_adj)
    g_ps = verify_layer_gradients(q_ps)

    return {
        "rust_vs_qsharp_max_abs_diff": float(np.max(np.abs(rust_exp - qsharp_exp))),
        "rust_vs_qiskit_max_abs_diff": float(np.max(np.abs(rust_exp - qiskit_exp))),
        "qsharp_vs_qiskit_max_abs_diff": float(np.max(np.abs(qsharp_exp - qiskit_exp))),
        "adjoint_grad_check": g_adj,
        "parameter_shift_grad_check": g_ps,
    }


def _bench_training(quick: bool) -> dict[str, Any]:
    epochs = 10 if quick else 20
    (X_tr, y_tr), (X_te, y_te) = bq.data.make_quantum_moons(n_samples=220, noise=0.15, seed=42)
    results: dict[str, Any] = {}

    # 1. Classical MLP (small)
    c_small = ClassicalMLPBaseline(in_features=2, hidden_dim=8, out_features=2, n_hidden_layers=1)
    t0 = time.perf_counter()
    tr_c = bq.Trainer(c_small, optimizer="adam", learning_rate=0.03, seed=42, verbose=False)
    tr_c.fit((X_tr, y_tr), val_data=(X_te, y_te), epochs=epochs, batch_size=32)
    results["classical_mlp_small"] = {
        "params": c_small.parameter_summary(),
        "test_metrics": tr_c.evaluate((X_te, y_te)),
        "wall_time_s": time.perf_counter() - t0,
        "total_circuits": 0,
    }

    # 2. Hybrid MLP + 4-qubit QuantumLayer
    hybrid = bq.HybridModel(
        classical=bq.layers.Dense(8, activation="tanh"),
        quantum=bq.layers.QuantumLayer(qubits=4, circuit="variational", n_layers=2, seed=42),
        output=bq.layers.Dense(2),
    )
    t0 = time.perf_counter()
    tr_h = bq.Trainer(hybrid, optimizer="adam", learning_rate=0.03, quantum_learning_rate=0.05, seed=42, verbose=False)
    hist_h = tr_h.fit((X_tr, y_tr), val_data=(X_te, y_te), epochs=epochs, batch_size=32)
    results["hybrid_moons_4q"] = {
        "params": hybrid.parameter_summary(),
        "test_metrics": tr_h.evaluate((X_te, y_te)),
        "wall_time_s": time.perf_counter() - t0,
        "total_circuits": sum(m.forward_circuits + m.backward_circuits for m in hist_h),
    }

    # 3. Parameter-matched Classical MLP
    target_params = hybrid.parameter_summary()["total_params"]
    best_h = max(4, (target_params - 2) // 5)
    c_matched = ClassicalMLPBaseline(in_features=2, hidden_dim=best_h, out_features=2, n_hidden_layers=1)
    t0 = time.perf_counter()
    tr_m = bq.Trainer(c_matched, optimizer="adam", learning_rate=0.03, seed=42, verbose=False)
    tr_m.fit((X_tr, y_tr), val_data=(X_te, y_te), epochs=epochs, batch_size=32)
    results["classical_mlp_matched"] = {
        "params": c_matched.parameter_summary(),
        "test_metrics": tr_m.evaluate((X_te, y_te)),
        "wall_time_s": time.perf_counter() - t0,
        "total_circuits": 0,
    }
    return results


def _bench_scaling(quick: bool) -> list[dict[str, Any]]:
    qubit_list = [2, 4, 6, 8] if quick else [2, 4, 6, 8, 10, 12]
    rows = []
    bk = get_backend("rust_simulator")
    for nq in qubit_list:
        spec = build_circuit_spec("variational", qubits=nq, n_layers=1)
        inputs = [[0.2 * (i + 1) for i in range(spec.num_inputs)] for _ in range(4)]
        weights = [0.1 * (i + 1) for i in range(spec.num_weights)]
        go = [[1.0] * spec.num_observables for _ in range(4)]

        t0 = time.perf_counter()
        fwd = bk.execute_batch_forward(spec, inputs, weights)
        fwd_ms = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        adj = bk.execute_batch_vjp(spec, inputs, weights, go, method="adjoint")
        adj_ms = (time.perf_counter() - t0) * 1000.0

        ps_ms = None
        ps_circs = None
        if nq <= 8:
            t0 = time.perf_counter()
            ps = bk.execute_batch_vjp(spec, inputs, weights, go, method="parameter_shift")
            ps_ms = (time.perf_counter() - t0) * 1000.0
            ps_circs = ps.backward_circuits

        rows.append(
            {
                "qubits": nq,
                "weights": spec.num_weights,
                "depth": fwd.circuit_depth,
                "forward_batch4_ms": fwd_ms,
                "adjoint_vjp_ms": adj_ms,
                "adjoint_circuits": adj.backward_circuits,
                "parameter_shift_vjp_ms": ps_ms,
                "parameter_shift_circuits": ps_circs,
            }
        )
    return rows


def _bench_shot_and_noise() -> dict[str, Any]:
    spec = build_circuit_spec("variational", qubits=4, n_layers=2)
    inputs = [[0.3, -0.5, 0.8, -0.2]]
    weights = [0.15 * (i + 1) for i in range(spec.num_weights)]
    exact = np.array(
        get_backend("rust_simulator").execute_batch_forward(spec, inputs, weights, shots=None).expectations[0]
    )

    shot_rows = []
    for s in [4096, 1024, 256, 64]:
        errs = []
        for trial in range(5):
            est = np.array(
                get_backend("rust_simulator")
                .execute_batch_forward(spec, inputs, weights, shots=s, seed=100 + trial)
                .expectations[0]
            )
            errs.append(float(np.sqrt(np.mean((est - exact) ** 2))))
        shot_rows.append({"shots": s, "mean_rmse": float(np.mean(errs)), "std_rmse": float(np.std(errs))})

    noisy_sc = np.array(
        NoisySimulatorBackend.superconducting_preset(shots=None)
        .execute_batch_forward(spec, inputs, weights)
        .expectations[0]
    )
    noisy_ion = np.array(
        NoisySimulatorBackend.trapped_ion_preset(shots=None)
        .execute_batch_forward(spec, inputs, weights)
        .expectations[0]
    )

    # IBM ISA transpilation overhead on offline GenericBackendV2
    ibm = IBMQuantumBackend()
    fake_backend = GenericBackendV2(num_qubits=5)
    t_res = ibm.transpile_for_target(spec, inputs[0], weights, target_backend=fake_backend, optimization_level=2)

    # QIR compilation latency
    t0 = time.perf_counter()
    ir = QSharpBackend().compile_qir(spec, inputs[0], weights, target_profile="base")
    qir_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "shot_noise_rmse": shot_rows,
        "superconducting_noisy_rmse": float(np.sqrt(np.mean((noisy_sc - exact) ** 2))),
        "trapped_ion_noisy_rmse": float(np.sqrt(np.mean((noisy_ion - exact) ** 2))),
        "ibm_isa_transpilation": {
            "original_depth": int(t_res["original_depth"]),
            "isa_depth": int(t_res["isa_depth"]),
            "original_gates": int(t_res["original_gates"]),
            "isa_gates": int(t_res["isa_gates"]),
            "isa_two_qubit_gates": int(t_res["isa_two_qubit_gates"]),
        },
        "qir_compilation": {
            "compile_time_ms": qir_ms,
            "llvm_ir_bytes": len(ir.encode("utf-8")),
            "contains_qis_calls": "__quantum__qis__" in ir,
        },
    }


def _bench_transformer_ablation(quick: bool) -> list[dict[str, Any]]:
    epochs = 6 if quick else 10
    n_samples = 240 if quick else 320
    tr, te = bq.data.make_symbolic_sequence_dataset(n_samples=n_samples, seq_len=8, vocab_size=12, seed=42)
    rows = []
    for placement in VALID_PLACEMENTS:
        t0 = time.perf_counter()
        model = HybridQuantumTransformer(
            placement=placement,
            vocab_size=12,
            d_model=16,
            n_heads=2,
            n_layers=2,
            d_ff=32,
            max_seq_len=16,
            num_classes=2,
            qubits=4,
            q_layers=1,
            seed=42,
        )
        trainer = bq.Trainer(
            model, optimizer="adam", learning_rate=0.015, quantum_learning_rate=0.03, seed=42, verbose=False
        )
        hist = trainer.fit(tr, val_data=te, epochs=epochs, batch_size=32)
        ev = trainer.evaluate(te)
        elapsed = time.perf_counter() - t0
        rows.append(
            {
                "placement": placement,
                "params": model.parameter_summary(),
                "test_accuracy": float(ev["accuracy"]),
                "test_macro_f1": float(ev["macro_f1"]),
                "test_loss": float(ev["loss"]),
                "total_circuits": sum(m.forward_circuits + m.backward_circuits for m in hist),
                "wall_time_s": elapsed,
            }
        )
    return rows


def _bench_reproducibility() -> dict[str, Any]:
    tr, te = bq.data.make_quantum_moons(n_samples=80, seed=7)
    losses = []
    for _ in range(2):
        m = bq.HybridModel(
            classical=bq.layers.Dense(4, activation="tanh"),
            quantum=bq.layers.QuantumLayer(qubits=2, circuit="variational", n_layers=1, seed=99),
            output=bq.layers.Dense(2),
        )
        t = bq.Trainer(m, optimizer="adam", learning_rate=0.05, seed=99, verbose=False)
        hist = t.fit(tr, epochs=3, batch_size=16)
        losses.append([h.train_loss for h in hist])
    max_diff = float(np.max(np.abs(np.array(losses[0]) - np.array(losses[1]))))
    return {"replay_losses_run1": losses[0], "replay_losses_run2": losses[1], "max_abs_diff": max_diff}


def _bench_memory_and_long_context(quick: bool) -> dict[str, Any]:
    clear_memory_pool()
    reset_memory_stats()
    spec = build_circuit_spec("variational", qubits=6, n_layers=2)
    bk = get_backend("rust_simulator")
    xs = [[0.2 * (i + 1) for i in range(6)]]
    ws = [0.1 * (i + 1) for i in range(spec.num_weights)]
    go = [[1.0] * 6]

    t0 = time.perf_counter()
    _ = bk.execute_batch_forward(spec, xs, ws)
    miss_ms = (time.perf_counter() - t0) * 1000.0
    t0 = time.perf_counter()
    _ = bk.execute_batch_forward(spec, xs, ws)
    hit_ms = (time.perf_counter() - t0) * 1000.0
    for _ in range(5):
        _ = bk.execute_batch_vjp(spec, xs, ws, go, method="adjoint")
    mstats = get_memory_stats()

    # Long-context recall (seq_len=128, window=16 -> 8 segments)
    epochs = 16 if quick else 24
    tr, te = bq.data.make_long_context_recall_dataset(
        n_samples=160 if quick else 240, seq_len=128, vocab_size=16, signal_tokens=4, seed=42
    )
    lc_model = LongContextQuantumTransformer(
        vocab_size=16,
        d_model=16,
        n_heads=2,
        n_layers=1,
        d_ff=32,
        window_size=16,
        num_memory_tokens=4,
        num_classes=2,
        qubits=4,
        q_layers=1,
        episodic_store=EpisodicContextStore(key_dim=16, value_dim=16, capacity=256),
        seed=42,
    )
    t0 = time.perf_counter()
    lc_tr = bq.Trainer(lc_model, optimizer="adam", learning_rate=0.03, seed=42, verbose=False)
    lc_hist = lc_tr.fit(tr, val_data=te, epochs=epochs, batch_size=32)
    lc_time = time.perf_counter() - t0
    lc_ev = lc_tr.evaluate(te)

    # Throughput check at T=128, 256, 512 (no O(T^2) memory blowup)
    scaling_rows = []
    lc_model.eval()
    lc_dev = next(lc_model.parameters()).device
    for seq_len in (128, 256, 512):
        dummy = torch.randint(0, 16, (2, seq_len), device=lc_dev)
        t0 = time.perf_counter()
        with torch.no_grad():
            _ = lc_model(dummy)
        if lc_dev.type == "cuda":
            torch.cuda.synchronize(lc_dev)
        scaling_rows.append({"seq_len": seq_len, "forward_ms": (time.perf_counter() - t0) * 1000.0})

    return {
        "cache_miss_ms": miss_ms,
        "cache_hit_ms": hit_ms,
        "pooled_reuses": int(mstats["pooled_reuses"]),
        "cache_hits": int(mstats["cache_hits"]),
        "peak_rust_mb": float(mstats["peak_mb"]),
        "recall_accuracy": float(lc_ev["accuracy"]),
        "recall_train_time_s": lc_time,
        "recall_circuits": sum(m.forward_circuits + m.backward_circuits for m in lc_hist),
        "seq_scaling": scaling_rows,
    }


def _bench_qng_mitigation_and_qlora(quick: bool) -> dict[str, Any]:
    epochs = 8 if quick else 12
    (X_tr, y_tr), (X_te, y_te) = bq.data.make_quantum_moons(n_samples=160, noise=0.12, seed=42)

    # QNG vs Adam on identity-block trainable-scaling model
    def make_m():
        return bq.HybridModel(
            classical=bq.layers.Dense(4, activation="tanh"),
            quantum=bq.layers.QuantumLayer(
                qubits=4,
                circuit="variational",
                n_layers=1,
                init_strategy="identity_block",
                trainable_scaling=True,
                trainable_output_scale=True,
                seed=42,
            ),
            output=bq.layers.Dense(2),
        )

    m_adam = make_m()
    t_adam = bq.Trainer(m_adam, optimizer="adam", learning_rate=0.04, quantum_learning_rate=0.05, seed=42, verbose=False)
    t_adam.fit((X_tr, y_tr), val_data=(X_te, y_te), epochs=epochs, batch_size=32)

    m_qng = make_m()
    t_qng = bq.Trainer(m_qng, optimizer="qng", learning_rate=0.04, quantum_learning_rate=0.06, seed=42, verbose=False)
    t_qng.fit((X_tr, y_tr), val_data=(X_te, y_te), epochs=epochs, batch_size=32)

    # Error Mitigation RMSE improvement
    spec = build_circuit_spec("variational", qubits=3, n_layers=1, entangler="linear")
    xs = [[0.4, -0.6, 0.9]]
    ws = [0.25 * (i + 1) for i in range(spec.num_weights)]
    exact = np.array(get_backend("rust_simulator").execute_batch_forward(spec, xs, ws).expectations[0])
    noisy = NoisySimulatorBackend(
        depolarizing_1q=2e-3, depolarizing_2q=2e-2, phase_damping=2e-3, amplitude_damping=0.0, readout_error=3e-2, default_shots=None
    )
    raw = np.array(noisy.execute_batch_forward(spec, xs, ws, shots=None).expectations[0])
    mit = CompositeMitigator(
        zne=ZeroNoiseExtrapolator(scale_factors=(1, 3, 5), method="richardson"),
        readout=ReadoutErrorMitigator(readout_error=3e-2),
    )
    mit_out, _, _ = mit.execute_forward(noisy, spec, xs, ws, shots=None)
    rmse_raw = float(np.sqrt(np.mean((raw - exact) ** 2)))
    rmse_mit = float(np.sqrt(np.mean((np.array(mit_out[0]) - exact) ** 2)))

    # QuantumLoRA adaptation
    backbone = torch.nn.Sequential(
        torch.nn.Linear(2, 32), torch.nn.Tanh(), torch.nn.Linear(32, 32), torch.nn.Tanh(), torch.nn.Linear(32, 2)
    )
    inject_quantum_lora(backbone, target_modules=["2"], qubits=4, q_layers=1, seed=42)
    l_tr = bq.Trainer(backbone, optimizer="adam", learning_rate=0.04, seed=42, verbose=False)
    l_tr.fit((X_tr, y_tr), val_data=(X_te, y_te), epochs=epochs, batch_size=32)

    return {
        "adam_test_acc": float(t_adam.evaluate((X_te, y_te))["accuracy"]),
        "qng_test_acc": float(t_qng.evaluate((X_te, y_te))["accuracy"]),
        "unmitigated_rmse": rmse_raw,
        "zne_readout_mitigated_rmse": rmse_mit,
        "qlora_summary": adapter_summary(backbone),
        "qlora_test_acc": float(l_tr.evaluate((X_te, y_te))["accuracy"]),
    }


def _render_markdown(report: dict[str, Any]) -> str:
    c = report["correctness"]
    tr = report["training"]
    hn = report["hardware_and_noise"]
    lines = [
        "# BURG Q Empirical Benchmark Report",
        "",
        f"- **Timestamp (UTC):** {report['provenance']['timestamp_utc']}",
        f"- **Python:** {report['provenance']['python_version']} | **Platform:** {report['provenance']['platform']}",
        f"- **Rust Core:** v{report['provenance']['rust_core'].get('crate_version')} ({report['provenance']['rust_core'].get('rayon_threads')} Rayon threads)",
        "",
        "## 1. Correctness & Cross-Backend Equivalence",
        "",
        f"- Rust vs Q# exact max |diff|: `{c['rust_vs_qsharp_max_abs_diff']:.3e}`",
        f"- Rust vs Qiskit exact max |diff|: `{c['rust_vs_qiskit_max_abs_diff']:.3e}`",
        f"- Q# vs Qiskit exact max |diff|: `{c['qsharp_vs_qiskit_max_abs_diff']:.3e}`",
        f"- Adjoint gradient max error (weight / input): `{c['adjoint_grad_check']['max_weight_error']:.3e}` / `{c['adjoint_grad_check']['max_input_error']:.3e}`",
        f"- Parameter-Shift gradient max error (weight / input): `{c['parameter_shift_grad_check']['max_weight_error']:.3e}` / `{c['parameter_shift_grad_check']['max_input_error']:.3e}`",
        "",
        "## 2. Hybrid vs Classical Training (Two Moons)",
        "",
        "| Model | Total Params | Quantum Params | Test Acc | Macro F1 | Circuits | Time (s) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, row in tr.items():
        lines.append(
            f"| {name} | {row['params']['total_params']} | {row['params']['quantum_params']} | "
            f"{row['test_metrics']['accuracy']:.3f} | {row['test_metrics']['macro_f1']:.3f} | "
            f"{row['total_circuits']} | {row['wall_time_s']:.2f} |"
        )
    lines.extend(
        [
            "",
            "## 3. Qubit Scaling Performance (Batch Size = 4)",
            "",
            "| Qubits | Weights | Depth | Forward (ms) | Adjoint VJP (ms) | Param-Shift VJP (ms) | PS Circuits |",
            "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in report["scaling"]:
        ps_ms = f"{row['parameter_shift_vjp_ms']:.2f}" if row["parameter_shift_vjp_ms"] is not None else "n/a"
        ps_c = str(row["parameter_shift_circuits"]) if row["parameter_shift_circuits"] is not None else "n/a"
        lines.append(
            f"| {row['qubits']} | {row['weights']} | {row['depth']} | "
            f"{row['forward_batch4_ms']:.2f} | {row['adjoint_vjp_ms']:.2f} | {ps_ms} | {ps_c} |"
        )
    lines.extend(
        [
            "",
            "## 4. Shot Noise, Kraus Noise, IBM Transpilation & QIR",
            "",
            "| Shots | Mean RMSE vs Exact | Std RMSE |",
            "| ---: | ---: | ---: |",
        ]
    )
    for row in hn["shot_noise_rmse"]:
        lines.append(f"| {row['shots']} | {row['mean_rmse']:.4f} | {row['std_rmse']:.4f} |")
    lines.extend(
        [
            "",
            f"- Superconducting Kraus preset RMSE vs exact: `{hn['superconducting_noisy_rmse']:.4f}`",
            f"- Trapped-ion Kraus preset RMSE vs exact: `{hn['trapped_ion_noisy_rmse']:.4f}`",
            f"- IBM ISA transpilation (GenericBackendV2, opt=2): depth `{hn['ibm_isa_transpilation']['original_depth']} -> {hn['ibm_isa_transpilation']['isa_depth']}`, 2Q gates `{hn['ibm_isa_transpilation']['isa_two_qubit_gates']}`",
            f"- QIR Base Profile compile: `{hn['qir_compilation']['compile_time_ms']:.1f} ms`, `{hn['qir_compilation']['llvm_ir_bytes']} bytes`, `__quantum__qis__` present: `{hn['qir_compilation']['contains_qis_calls']}`",
            "",
            "## 5. Experimental Quantum Transformer Ablation",
            "",
            "| Placement | Params | Quantum Params | Test Acc | Macro F1 | Circuits | Time (s) |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in report["transformer_ablation"]:
        lines.append(
            f"| {row['placement']} | {row['params']['total_params']} | {row['params']['quantum_params']} | "
            f"{row['test_accuracy']:.3f} | {row['test_macro_f1']:.3f} | {row['total_circuits']} | {row['wall_time_s']:.2f} |"
        )
    lines.extend(
        [
            "",
            "## 6. Memory Arena, Long-Context Recall & Zero-GPU Scaling",
            "",
            f"- Cache miss vs hit latency (6q): `{report['memory_and_long_context']['cache_miss_ms']:.3f} ms` -> `{report['memory_and_long_context']['cache_hit_ms']:.3f} ms` (hits={report['memory_and_long_context']['cache_hits']})",
            f"- Rust thread-local scratch pool reuses: `{report['memory_and_long_context']['pooled_reuses']}` | Peak Rust buffer: `{report['memory_and_long_context']['peak_rust_mb']:.4f} MB`",
            f"- Long-context recall (`T=128`, `window=16`, 8 segments, CPU only): accuracy `{report['memory_and_long_context']['recall_accuracy']:.3f}` in `{report['memory_and_long_context']['recall_train_time_s']:.2f} s` (`{report['memory_and_long_context']['recall_circuits']}` circuits)",
            "- Forward latency scaling (batch=2, CPU): " + ", ".join(f"`T={r['seq_len']}: {r['forward_ms']:.1f} ms`" for r in report["memory_and_long_context"]["seq_scaling"]),
            "",
            "## 7. Qubit Training Quality (QNG), Error Mitigation & QuantumLoRA",
            "",
            f"- Two Moons (`identity_block` + trainable scaling): Adam acc `{report['qng_and_qlora']['adam_test_acc']:.3f}` vs **QNG** acc `{report['qng_and_qlora']['qng_test_acc']:.3f}`",
            f"- Kraus noise error mitigation: unmitigated RMSE `{report['qng_and_qlora']['unmitigated_rmse']:.4f}` -> **ZNE + Readout Mitigated** RMSE `{report['qng_and_qlora']['zne_readout_mitigated_rmse']:.4f}`",
            f"- QuantumLoRA frozen backbone adaptation: `{report['qng_and_qlora']['qlora_summary']['trainable_params']}/{report['qng_and_qlora']['qlora_summary']['total_params']}` trainable (`{report['qng_and_qlora']['qlora_summary']['trainable_pct']:.1f}%`), test acc `{report['qng_and_qlora']['qlora_test_acc']:.3f}`",
            "",
            "## 8. Reproducibility",
            "",
            f"- Deterministic replay max loss diff (2 independent runs, seed=99): `{report['reproducibility']['max_abs_diff']:.3e}`",
            "",
            "> Note: Live QPU execution benchmarks are omitted when cloud credentials are unconfigured; no hardware results are simulated or fabricated.",
            "",
        ]
    )
    return "\n".join(lines)


def run_all_benchmarks(output_dir: Path | str = Path("benchmarks/results"), quick: bool = False) -> dict[str, Any]:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "provenance": ProvenanceRecord.capture(seed=42).to_dict(),
        "correctness": _bench_correctness(),
        "training": _bench_training(quick=quick),
        "scaling": _bench_scaling(quick=quick),
        "hardware_and_noise": _bench_shot_and_noise(),
        "transformer_ablation": _bench_transformer_ablation(quick=quick),
        "memory_and_long_context": _bench_memory_and_long_context(quick=quick),
        "qng_and_qlora": _bench_qng_mitigation_and_qlora(quick=quick),
        "reproducibility": _bench_reproducibility(),
    }
    report["summary"] = {
        "rust_vs_qsharp_max_diff": report["correctness"]["rust_vs_qsharp_max_abs_diff"],
        "rust_vs_qiskit_max_diff": report["correctness"]["rust_vs_qiskit_max_abs_diff"],
        "adjoint_grad_passed": report["correctness"]["adjoint_grad_check"]["passed"],
        "long_context_recall_acc": report["memory_and_long_context"]["recall_accuracy"],
        "zne_mitigated_rmse": report["qng_and_qlora"]["zne_readout_mitigated_rmse"],
        "qng_test_acc": report["qng_and_qlora"]["qng_test_acc"],
        "replay_max_diff": report["reproducibility"]["max_abs_diff"],
        "qir_valid": report["hardware_and_noise"]["qir_compilation"]["contains_qis_calls"],
    }
    (out_dir / "latest_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out_dir / "latest_report.md").write_text(_render_markdown(report), encoding="utf-8")
    return report


if __name__ == "__main__":
    run_all_benchmarks()
