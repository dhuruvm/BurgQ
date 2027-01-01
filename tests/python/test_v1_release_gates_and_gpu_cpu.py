"""Comprehensive BURG Q v1.0.0 release-gate & native GPU/CPU training verification suite."""

from __future__ import annotations

import concurrent.futures
import math
import time
import warnings
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
from click.testing import CliRunner

import burgq as bq
from burgq import _burgq_core
from burgq.adapters import inject_quantum_lora, load_lora_adapter, save_lora_adapter
from burgq.backends import (
    AzureQuantumBackend,
    CostBudget,
    IBMQuantumBackend,
    JobLedger,
    NoisySimulatorBackend,
    QSharpBackend,
    RustMPSBackend,
    RustSimulatorBackend,
    TorchMPSBackend,
    TorchNoisyBackend,
    TorchStatevectorBackend,
    resolve_torch_device,
)
from burgq.backends.azure_hardware import parse_azure_histogram
from burgq.cli import main
from burgq.errors import (
    CheckpointIntegrityError,
    HardwareAuthenticationError,
    HardwareCapabilityError,
)
from burgq.mitigation import (
    CompositeMitigator,
    ReadoutErrorMitigator,
    ZeroNoiseExtrapolator,
)
from burgq.training.checkpoints import inspect_checkpoint, load_checkpoint, save_checkpoint


def _build_all_20_gates_circuit() -> _burgq_core.CircuitSpec:
    c = _burgq_core.CircuitSpec("all_20_gates", 3, 3, 9)
    c.add_gate("H", [0])
    c.add_gate("X", [1])
    c.add_gate("Y", [2])
    c.add_gate("Z", [0])
    c.add_gate("S", [1])
    c.add_gate("Sdg", [1])
    c.add_gate("T", [2])
    c.add_gate("Tdg", [2])
    c.add_gate("Rx", [0], "input", 0)
    c.add_gate("Ry", [1], "input", 1)
    c.add_gate("Rz", [2], "input", 2)
    c.add_gate("CNOT", [0, 1])
    c.add_gate("CZ", [1, 2])
    c.add_gate("SWAP", [0, 2])
    c.add_gate("Rxx", [0, 1], "weight", 0)
    c.add_gate("Ryy", [1, 2], "weight", 1)
    c.add_gate("Rzz", [0, 2], "weight", 2)
    c.add_gate("CRx", [0, 1], "weight", 3)
    c.add_gate("CRy", [1, 2], "weight", 4)
    c.add_gate("CRz", [2, 0], "weight", 5)
    c.add_gate("Rx", [0], "weight", 6)
    c.add_gate("Ry", [1], "weight", 7)
    c.add_gate("Rz", [2], "weight", 8)
    c.add_observable("Z0")
    c.add_observable("X1")
    c.add_observable("Y2")
    c.add_observable("Z0 Z2")
    return c


def test_v1_version_and_core_limits() -> None:
    assert bq.__version__ == "3.0.1"
    info = _burgq_core.rust_core_info()
    assert info["crate_version"].startswith("3.0.")
    assert int(info["crate_count"]) == 13
    assert int(info["max_simulator_qubits"]) == 26
    assert int(info["max_density_matrix_qubits"]) == 12
    assert int(info["max_mps_qubits"]) == 256
    assert int(info["max_clifford_qubits"]) == 4096


def test_rg2_zero_pickle_bqckpt02_and_lora_adapter(tmp_path: Path) -> None:
    ckpt_path = tmp_path / "model_v2.bqckpt"
    m1 = bq.HybridModel(
        classical=bq.layers.Dense(4, in_features=2, activation="tanh"),
        quantum=bq.layers.QuantumLayer(qubits=2, circuit="variational", n_layers=1, in_features=4, seed=42),
        output=bq.layers.Dense(2, in_features=2),
    )
    opt1 = bq.optim.HybridOptimizer(m1, optimizer="adam", learning_rate=0.05)
    x = torch.tensor([[0.25, -0.5], [0.7, 0.1]])
    y_target = torch.tensor([0, 1])
    loss = nn.CrossEntropyLoss()(m1(x), y_target)
    loss.backward()
    opt1.step()

    y1 = m1(x).detach()
    digest = save_checkpoint(ckpt_path, m1, optimizer=opt1, epoch=3, metrics={"loss": float(loss.item())})
    raw = ckpt_path.read_bytes()
    assert raw.startswith(b"BQCKPT02")
    for op in (b"\x80\x02", b"\x80\x03", b"\x80\x04", b"\x80\x05"):
        assert op not in raw[:128], f"Unexpected pickle header marker {op!r} in BQCKPT02"

    info = inspect_checkpoint(ckpt_path)
    assert info["format"] == "BQCKPT02"
    assert info["sha256"] == digest
    assert info["metadata"]["epoch"] == 3
    assert info["num_tensors"] > 0

    m2 = bq.HybridModel(
        classical=bq.layers.Dense(4, in_features=2, activation="tanh"),
        quantum=bq.layers.QuantumLayer(qubits=2, circuit="variational", n_layers=1, in_features=4, seed=99),
        output=bq.layers.Dense(2, in_features=2),
    )
    opt2 = bq.optim.HybridOptimizer(m2, optimizer="adam", learning_rate=0.05)
    load_checkpoint(ckpt_path, m2, optimizer=opt2)
    assert torch.allclose(y1, m2(x).detach(), atol=1e-7)

    # Tamper detection
    tampered = bytearray(raw)
    tampered[-1] ^= 0xFF
    bad_path = tmp_path / "tampered.bqckpt"
    bad_path.write_bytes(bytes(tampered))
    with pytest.raises(CheckpointIntegrityError):
        load_checkpoint(bad_path, m2)

    # Reject legacy BQCKPT01 by default
    legacy_path = tmp_path / "legacy.bqckpt"
    _burgq_core.save_verified_checkpoint(str(legacy_path), "{}", {"model_state_dict": b"fake"})
    with pytest.raises(CheckpointIntegrityError):
        load_checkpoint(legacy_path, m2, allow_unsafe_pickle=False)

    # Regex QuantumLoRA injection + zero-pickle save/load
    base_net = nn.Sequential()
    base_net.add_module("linear_0", nn.Linear(4, 4))
    base_net.add_module("linear_1", nn.Linear(4, 2))
    lora_net = inject_quantum_lora(base_net, target_modules=r".*linear_1$", qubits=2, q_layers=1, zero_init_head=False, seed=7)
    assert not isinstance(lora_net.linear_0, bq.QuantumLoRALayer)
    assert isinstance(lora_net.linear_1, bq.QuantumLoRALayer)

    adapter_path = tmp_path / "adapter.bqckpt"
    save_lora_adapter(adapter_path, lora_net)
    assert adapter_path.read_bytes().startswith(b"BQCKPT02")
    x_l = torch.randn(3, 4)
    out_before = lora_net(x_l).detach()
    with torch.no_grad():
        lora_net.linear_1.quantum.weights.add_(0.5)
    assert not torch.allclose(out_before, lora_net(x_l).detach())
    load_lora_adapter(adapter_path, lora_net)
    assert torch.allclose(out_before, lora_net(x_l).detach(), atol=1e-7)


def test_rg3_concurrent_memory_pool_and_budget_guard() -> None:
    c4 = _burgq_core.CircuitSpec.from_template("variational", 4, 2, "angle_ry", "linear", None)
    bk = RustSimulatorBackend()
    batch = [[0.1 * (i + j) for j in range(4)] for i in range(16)]
    weights = [0.2] * c4.num_weights

    def _worker(_idx: int) -> list[list[float]]:
        return bk.execute_batch_forward(c4, batch, weights, shots=None).expectations

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        results = list(ex.map(_worker, range(8)))
    for r in results[1:]:
        np.testing.assert_allclose(r, results[0], atol=1e-12)

    # BudgetExceeded on 14q statevector under 0.001 MB cap
    c14 = _burgq_core.CircuitSpec.from_template("variational", 14, 1, "angle_ry", "linear", None)
    with bq.memory.memory_budget(0.001):
        with pytest.raises(Exception):
            bk.execute_batch_forward(c14, [[0.0] * 14], [0.0] * c14.num_weights, shots=None)
    stats = bq.memory.get_memory_stats()
    assert int(stats["active_bytes"]) == 0


def test_rg4_noisy_dm_speed_shots_override_and_t1_jump() -> None:
    # 8q noisy DM speed + explicit shots=None override (F-07)
    c8 = _burgq_core.CircuitSpec.from_template("variational", 8, 2, "angle_ry", "linear", None)
    noisy = NoisySimulatorBackend(
        depolarizing_1q=1e-3,
        depolarizing_2q=1e-2,
        phase_damping=2e-3,
        amplitude_damping=1e-3,
        readout_error=1e-2,
        default_shots=1024,
    )
    t0 = time.perf_counter()
    res_exact = noisy.execute_batch_forward(c8, [[0.2] * 8], [0.1] * c8.num_weights, shots=None)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert res_exact.total_shots == 0, "Explicit shots=None must override default_shots=1024"
    assert elapsed_ms < 250.0, f"8q Kraus DM too slow: {elapsed_ms:.2f} ms"

    # 9q Quantum-Jump T1 amplitude damping on |1>: <Z0> = 1 - 2*(1 - gamma) = -0.60 for gamma=0.2 (F-08)
    c9 = _burgq_core.CircuitSpec("t1_9q", 9, 0, 0)
    c9.add_gate("X", [0])
    c9.add_observable("Z0")
    t1_bk = NoisySimulatorBackend(
        depolarizing_1q=0.0,
        depolarizing_2q=0.0,
        phase_damping=0.0,
        amplitude_damping=0.2,
        readout_error=0.0,
        default_shots=None,
    )
    z0 = t1_bk.execute_batch_forward(c9, [[]], [], shots=None, seed=123).expectations[0][0]
    assert -0.68 <= z0 <= -0.52, f"Expected T1 trajectory <Z0> near -0.60, got {z0}"


def test_rg5_torch_gpu_cpu_3way_parity_higher_order_and_compile() -> None:
    assert resolve_torch_device("auto").type in ("cuda", "mps", "cpu")
    spec = _build_all_20_gates_circuit()
    inputs = [0.37, -0.82, 0.51]
    weights = [0.15, -0.44, 0.62, 0.28, -0.33, 0.71, -0.19, 0.55, 0.08]

    rust_bk = RustSimulatorBackend()
    qs_bk = QSharpBackend()
    th_f64 = TorchStatevectorBackend(device="cpu", precision="fp64")
    th_f32 = TorchStatevectorBackend(device="cpu", precision="fp32")

    e_rust = np.asarray(rust_bk.execute_batch_forward(spec, [inputs], weights, shots=None).expectations[0])
    e_qs = np.asarray(qs_bk.execute_batch_forward(spec, [inputs], weights, shots=None).expectations[0])
    e_t64 = np.asarray(th_f64.execute_batch_forward(spec, [inputs], weights, shots=None).expectations[0])
    e_t32 = np.asarray(th_f32.execute_batch_forward(spec, [inputs], weights, shots=None).expectations[0])

    assert np.max(np.abs(e_t64 - e_rust)) <= 1e-12
    assert np.max(np.abs(e_t64 - e_qs)) <= 1e-12
    assert np.max(np.abs(e_t32 - e_rust)) <= 1e-5

    # Exact backprop VJP parity vs Rust adjoint
    go = [0.4, -0.7, 0.9, -0.2]
    v_rust = rust_bk.execute_batch_vjp(spec, [inputs], weights, [go], method="adjoint", compute_input_grad=True)
    x_t = torch.tensor([inputs], dtype=torch.float64, requires_grad=True)
    w_t = torch.tensor(weights, dtype=torch.float64, requires_grad=True)
    go_t = torch.tensor([go], dtype=torch.float64)
    out = th_f64.forward_tensor(spec, x_t, w_t)
    loss = (out * go_t).sum()
    gw, gx = torch.autograd.grad(loss, (w_t, x_t), create_graph=True)
    assert np.max(np.abs(gw.detach().numpy() - np.asarray(v_rust.grad_weights))) <= 1e-10
    assert v_rust.grad_inputs is not None
    assert np.max(np.abs(gx.detach().numpy() - np.asarray(v_rust.grad_inputs))) <= 1e-10

    # Second-order derivative (Hessian-vector product via create_graph=True)
    v_vec = torch.ones_like(w_t)
    hvp = torch.autograd.grad((gw * v_vec).sum(), w_t)[0]
    assert torch.isfinite(hvp).all()
    assert float(hvp.abs().sum().item()) > 1e-4

    # End-to-end Trainer(device="auto") convergence on moons using torch_simulator backprop
    tr, te = bq.data.make_quantum_moons(n_samples=200, noise=0.1, seed=42)
    model = bq.HybridModel(
        classical=bq.layers.Dense(4, in_features=2, activation="tanh"),
        quantum=bq.layers.QuantumLayer(
            qubits=4, circuit="variational", n_layers=2, backend="torch_simulator", gradient="backprop", seed=42
        ),
        output=bq.layers.Dense(2, in_features=4),
    )
    trainer = bq.Trainer(model, optimizer="adam", learning_rate=0.06, device="auto", seed=42, verbose=False)
    trainer.fit(tr, val_data=te, epochs=18, batch_size=32)
    assert trainer.evaluate(te)["accuracy"] >= 0.88

    # TorchNoisyBackend & TorchMPSBackend differentiable smoke tests
    tn_layer = bq.layers.QuantumLayer(
        qubits=3,
        circuit="variational",
        n_layers=1,
        backend=TorchNoisyBackend(device="cpu", precision="fp64"),
        gradient="backprop",
        seed=5,
    )
    x_s = torch.randn(2, 3, dtype=torch.float64, requires_grad=True)
    tn_layer(x_s).sum().backward()
    assert tn_layer.weights.grad is not None and torch.isfinite(tn_layer.weights.grad).all()

    tm_layer = bq.layers.QuantumLayer(
        qubits=3,
        circuit="variational",
        n_layers=1,
        backend=TorchMPSBackend(device="cpu", max_bond_dim=8, precision="fp64"),
        gradient="backprop",
        seed=5,
    )
    x_m = torch.randn(2, 3, dtype=torch.float64, requires_grad=True)
    tm_layer(x_m).sum().backward()
    assert tm_layer.weights.grad is not None and torch.isfinite(tm_layer.weights.grad).all()

    # torch.compile fullgraph=True (0 graph breaks) for BOTH torch_simulator and rust_simulator custom op
    for bk_name, grad_mode in (("torch_simulator", "backprop"), ("rust_simulator", "adjoint")):
        layer_c = bq.layers.QuantumLayer(
            qubits=2, circuit="variational", n_layers=1, backend=bk_name, gradient=grad_mode, seed=11, dtype=torch.float64
        )
        xc = torch.tensor([[0.2, -0.3], [0.5, 0.4]], dtype=torch.float64, requires_grad=True)
        expl = torch._dynamo.explain(layer_c)(xc)
        assert expl.graph_break_count == 0, f"{bk_name} had {expl.graph_break_count} Dynamo graph breaks"
        compiled = torch.compile(layer_c, backend="aot_eager", fullgraph=True)
        yc = compiled(xc)
        ye = layer_c(xc)
        assert torch.allclose(yc, ye, atol=1e-10)
        yc.sum().backward()
        assert layer_c.weights.grad is not None and torch.isfinite(layer_c.weights.grad).all()


def test_rg6_mitigated_vjp_matches_mitigated_finite_diff() -> None:
    noisy = NoisySimulatorBackend(
        depolarizing_1q=0.04,
        depolarizing_2q=0.04,
        phase_damping=0.0,
        amplitude_damping=0.0,
        readout_error=0.08,
        default_shots=None,
    )
    mit = CompositeMitigator(
        zne=ZeroNoiseExtrapolator((1, 3), method="linear"),
        readout=ReadoutErrorMitigator(0.08),
    )
    layer = bq.layers.QuantumLayer(
        qubits=2,
        circuit="variational",
        n_layers=1,
        backend=noisy,
        gradient="parameter_shift",
        shots=None,
        mitigator=mit,
        dtype=torch.float64,
        seed=42,
    )
    x = torch.tensor([[0.3, -0.4]], dtype=torch.float64)
    y = layer(x)
    y.sum().backward()
    assert layer.weights.grad is not None
    ana_g = layer.weights.grad.detach().clone()

    eps = 1e-5
    fd_g = torch.zeros_like(ana_g)
    with torch.no_grad():
        for j in range(len(fd_g)):
            layer.weights[j] += eps
            fp = layer(x).sum().item()
            layer.weights[j] -= 2.0 * eps
            fm = layer(x).sum().item()
            layer.weights[j] += eps
            fd_g[j] = (fp - fm) / (2.0 * eps)

    assert torch.allclose(ana_g, fd_g, atol=2e-3), f"Mitigated VJP mismatch:\nana={ana_g}\nfd={fd_g}"


def test_rg7_compiler_dag_zyz_sabre_openqasm3_and_parametric_qir() -> None:
    # Per-wire DAG cancellation: [H(0), H(1), H(0)] -> [H(1)]
    c_dag = _burgq_core.CircuitSpec("dag_test", 2, 0, 0)
    c_dag.add_gate("H", [0])
    c_dag.add_gate("H", [1])
    c_dag.add_gate("H", [0])
    opt_dag, _ = c_dag.optimize()
    assert opt_dag.num_gates == 1
    assert opt_dag.gates_as_dicts()[0]["kind"] == "H"
    assert opt_dag.gates_as_dicts()[0]["qubits"] == [1]

    # SU(2) Euler ZYZ fusion of 6 constant 1Q gates
    c_zyz = _burgq_core.CircuitSpec("zyz_test", 1, 0, 0)
    for g in ("H", "S", "T", "H", "T", "S"):
        c_zyz.add_gate(g, [0])
    c_zyz.add_observable("Z0")
    c_zyz.add_observable("X0")
    opt_zyz, _ = c_zyz.optimize()
    assert opt_zyz.num_gates <= 3
    bk = RustSimulatorBackend()
    e_orig = bk.execute_batch_forward(c_zyz, [[]], [], shots=None).expectations[0]
    e_opt = bk.execute_batch_forward(opt_zyz, [[]], [], shots=None).expectations[0]
    np.testing.assert_allclose(e_orig, e_opt, atol=1e-11)

    # Native Rust SABRE routing
    c_sb = _burgq_core.CircuitSpec("sabre_test", 4, 2, 0)
    c_sb.add_gate("Ry", [0], "input", 0)
    c_sb.add_gate("Rx", [3], "input", 1)
    c_sb.add_gate("CNOT", [0, 3])
    c_sb.add_observable("Z0")
    c_sb.add_observable("Z3")
    c_sb.add_observable("Z0 Z3")
    line_map = [(0, 1), (1, 2), (2, 3)]
    routed, _layout = c_sb.route_sabre(4, line_map)
    for g in routed.gates_as_dicts():
        if len(g["qubits"]) == 2:
            u, v = g["qubits"]
            assert abs(u - v) == 1, f"Non-adjacent 2Q gate after SABRE: {(u, v)}"
    xs = [[0.41, -0.73]]
    np.testing.assert_allclose(
        bk.execute_batch_forward(c_sb, xs, [], shots=None).expectations[0],
        bk.execute_batch_forward(routed, xs, [], shots=None).expectations[0],
        atol=1e-11,
    )

    # Symbolic OpenQASM 3.0 & Parametric QIR LLVM IR
    c_p = _burgq_core.CircuitSpec.from_template("variational", 2, 1, "angle_ry", "linear", None)
    qasm_sym = c_p.to_openqasm3_symbolic()
    assert "input array[float[64]" in qasm_sym
    qir_sym = c_p.to_parametric_qir()
    assert "@BurgQParametricEntry(double* readonly %inputs, double* readonly %weights)" in qir_sym
    assert "__quantum__qis__" in qir_sym


def test_rg8_azure_histogram_ibm_cache_ledger_and_budget(tmp_path: Path) -> None:
    az = AzureQuantumBackend(target="ionq.simulator")
    assert az.name == "azure_quantum:ionq.simulator"
    rows = parse_azure_histogram({"[0, 1]": 0.75, "[1, 0]": 0.25, "[1, 1]": 0.0}, num_qubits=2, eff_shots=100)
    assert len(rows) == 100
    assert [1, 1] not in rows

    # IBM symbolic ParameterVector ISA cache + fail-closed auth
    c = _burgq_core.CircuitSpec.from_template("variational", 2, 1, "angle_ry", "linear", None)
    ib = IBMQuantumBackend(backend_name="ibm_brisbane")
    ib.get_or_transpile_symbolic(c)
    ib.get_or_transpile_symbolic(c)
    assert len(ib._isa_cache) == 1
    with pytest.raises(HardwareAuthenticationError):
        ib.execute_batch_forward(c, [[0.1, 0.2]], [0.1] * c.num_weights, shots=16)

    # SQLite WAL JobLedger + CostBudget circuit breaker
    db = tmp_path / "jobs.db"
    ledger = JobLedger(db_path=db)
    ledger.record_submitted("job-001", "ibm_quantum", "ibm_brisbane", "var_4q", 256)
    assert ledger.get_job("job-001")["status"] == "SUBMITTED"
    ledger.record_completed("job-001", {"evs": [0.5]})
    assert ledger.get_job("job-001")["status"] == "COMPLETED"

    budget = CostBudget(max_shots_per_run=500)
    budget.check_and_consume(300)
    with pytest.raises(HardwareCapabilityError):
        budget.check_and_consume(250)

    runner = CliRunner()
    res = runner.invoke(main, ["jobs", "--db-path", str(db), "--json-out"])
    assert res.exit_code == 0, res.output
    assert "job-001" in res.output


def test_rg9_long_context_t512_associative_recall_and_causal_lm() -> None:
    (x_tr, y_tr), (x_te, y_te) = bq.data.make_associative_recall_dataset(
        n_samples=320, seq_len=512, vocab_size=32, num_pairs=4, seed=42
    )
    model = bq.LongContextQuantumTransformer(
        vocab_size=32,
        d_model=32,
        n_heads=2,
        n_layers=1,
        d_ff=64,
        window_size=32,
        num_memory_tokens=4,
        num_classes=4,
        qubits=4,
        q_layers=1,
        dropout=0.0,
        activation_checkpointing=False,
        backend="torch_simulator",
        gradient="backprop",
        seed=42,
    )
    trainer = bq.Trainer(
        model, optimizer="adamw", learning_rate=0.008, weight_decay=1e-2, device="auto", seed=42, verbose=False
    )
    trainer.fit((x_tr, y_tr), val_data=(x_te, y_te), epochs=15, batch_size=32)
    ev = trainer.evaluate((x_te, y_te))
    assert ev["accuracy"] >= 0.95, f"Expected T=512 associative recall >= 0.95, got {ev['accuracy']:.4f}"

    # Causal LM mode + O(1) streaming cache
    lm = bq.LongContextQuantumTransformer(
        vocab_size=32,
        d_model=16,
        window_size=16,
        task="causal_lm",
        qubits=2,
        backend="torch_simulator",
        gradient="backprop",
        activation_checkpointing=False,
    )
    seq = torch.randint(0, 32, (2, 48))
    lm_out = lm(seq)
    assert lm_out.shape == (2, 48, 32)
    step_out1, cache1 = lm.forward_step(seq[:, :1])
    step_out2, cache2 = lm.forward_step(seq[:, 1:2], cache1)
    assert step_out1.shape == (2, 1, 32)
    assert step_out2.shape == (2, 1, 32)
    assert cache2.delta_state.shape == cache1.delta_state.shape
    assert cache2.position == 2

    # EpisodicContextStore vectorized eviction & differentiable retrieval
    store = bq.EpisodicContextStore(key_dim=8, value_dim=8, capacity=12, decay=0.95)
    store.write(torch.randn(20, 8), torch.randn(20, 8), importance=1.0)
    assert store.count == 12
    q = torch.randn(3, 8, requires_grad=True)
    ret, w = store.retrieve(q, top_k=4)
    assert ret.shape == (3, 8) and w.shape == (3, 4)
    ret.sum().backward()
    assert q.grad is not None and torch.isfinite(q.grad).all()


def test_rg10_mps_64q_speed_5q_parity_and_qng_block_metric() -> None:
    mps = RustMPSBackend(max_bond_dim=32)
    exact = RustSimulatorBackend()
    c5 = _burgq_core.CircuitSpec.from_template("variational", 5, 2, "angle_ry", "linear", None)
    xs5 = [[0.2, -0.3, 0.4, -0.1, 0.5]]
    ws5 = [0.15 * (i + 1) for i in range(c5.num_weights)]
    np.testing.assert_allclose(
        mps.execute_batch_forward(c5, xs5, ws5, shots=None).expectations,
        exact.execute_batch_forward(c5, xs5, ws5, shots=None).expectations,
        atol=1e-10,
    )

    mps64 = RustMPSBackend(max_bond_dim=16)
    c64 = _burgq_core.CircuitSpec.from_template("variational", 64, 1, "angle_ry", "linear", ["Z0", "Z31", "Z63"])
    xs64 = [[0.1 * ((i % 5) - 2) for i in range(64)]]
    ws64 = [0.05 * ((i % 7) - 3) for i in range(c64.num_weights)]
    t0 = time.perf_counter()
    res64 = mps64.execute_batch_forward(c64, xs64, ws64, shots=None)
    ms64 = (time.perf_counter() - t0) * 1000.0
    assert len(res64.expectations[0]) == 3
    assert all(math.isfinite(v) and -1.0001 <= v <= 1.0001 for v in res64.expectations[0])
    assert ms64 < 200.0, f"64q MPS forward took {ms64:.2f} ms (> 200 ms budget)"

    # Block-diagonal Fubini-Study metric up to 18q + warning above 18q
    c14 = _burgq_core.CircuitSpec.from_template("variational", 14, 1, "angle_ry", "linear", ["Z0"])
    f_blk = _burgq_core.run_fubini_study_block_metric(c14, [[0.1] * 14], [0.2] * c14.num_weights, 16)
    assert len(f_blk) == c14.num_weights and len(f_blk[0]) == c14.num_weights

    m19 = nn.Sequential(
        bq.layers.QuantumLayer(qubits=19, circuit="variational", n_layers=1, backend="mps_simulator", gradient="parameter_shift")
    )
    qng = bq.optim.QuantumNaturalGradientOptimizer(m19, learning_rate=0.01)
    ql = m19[0]
    ql._last_x_angles = torch.zeros(1, 19, dtype=torch.float64)
    ql.weights.grad = torch.ones_like(ql.weights)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        qng.step()
    assert any("19-qubit" in str(w.message) for w in caught)
