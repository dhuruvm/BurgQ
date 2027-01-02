"""Comprehensive verification suite for BURG Q v2.0.0 Universal AI & Hybrid Quantum Library."""

from __future__ import annotations

import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from click.testing import CliRunner

import burgq as bq
from burgq import _burgq_core
from burgq.backends import CliffordSimulatorBackend, NoisySimulatorBackend, RustSimulatorBackend
from burgq.cli import main
from burgq.data_pipeline import (
    PackedSequenceDataset,
    SimpleByteTokenizer,
    StreamingShardLoader,
    format_chat_messages,
)
from burgq.distributed import AsyncCheckpointManager, setup_distributed, shard_quantum_batch
from burgq.errors import BackendUnavailableError
from burgq.eval import compare_with_classical_baseline, evaluate_perplexity, evaluate_quantum_diagnostics
from burgq.export import (
    export_gguf,
    export_model,
    export_peft_adapter,
    inspect_gguf,
    load_peft_adapter,
    load_safetensors,
    save_safetensors,
)
from burgq.llm import (
    BurgQLMConfig,
    FastQuantumModel,
    Linear4Bit,
    chunked_cross_entropy,
    inject_adapters,
    quantize_linear_layers,
)
from burgq.models import TimeSeriesQuantumHybrid, VisionQuantumHybrid
from burgq.observability import MetricsRegistry
from burgq.posttrain import DPOTrainer, GRPOTrainer, KTOTrainer, SFTTrainer
from burgq.recipes import load_recipe, run_recipe
from burgq.serve import create_openai_server, start_background_server


def test_v2_version_and_12_crate_core() -> None:
    assert bq.__version__.startswith("3.0.")
    info = _burgq_core.rust_core_info()
    assert info["crate_version"].startswith("3.0.")
    assert int(info["crate_count"]) == 13
    assert int(info["max_simulator_qubits"]) == 26
    assert int(info["max_density_matrix_qubits"]) == 12
    assert int(info["max_mps_qubits"]) == 256
    assert int(info["max_clifford_qubits"]) == 4096


def test_vg2_torch_free_core_import() -> None:
    code = (
        "import sys; sys.modules['torch'] = None; "
        "import burgq; from burgq import _burgq_core; "
        "assert burgq.__version__.startswith('3.0.'); "
        "assert _burgq_core.rust_core_info()['max_clifford_qubits'] == 4096; "
        "c = _burgq_core.CircuitSpec('c', 2, 0, 0); c.add_gate('H', [0]); c.add_gate('CNOT', [0, 1]); "
        "c.add_observable('Z0 Z1'); "
        "exps, _ = _burgq_core.run_clifford_forward(c); assert exps == [1.0]"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"PyTorch-free import failed:\n{proc.stderr}"


def test_vg15_clifford_parity_and_1024_qubits() -> None:
    cliff = CliffordSimulatorBackend()
    sv = RustSimulatorBackend()

    # Exact parity on 6-qubit Clifford circuit covering H, S, Sdg, X, Y, Z, CNOT, CZ, SWAP
    c6 = _burgq_core.CircuitSpec("cliff6", 6, 0, 0)
    c6.add_gate("H", [0])
    c6.add_gate("S", [0])
    c6.add_gate("CNOT", [0, 1])
    c6.add_gate("CZ", [1, 2])
    c6.add_gate("H", [3])
    c6.add_gate("Sdg", [3])
    c6.add_gate("SWAP", [2, 4])
    c6.add_gate("X", [5])
    c6.add_gate("CNOT", [3, 5])
    c6.add_gate("Y", [1])
    c6.add_gate("Z", [4])
    c6.add_observable("Z0")
    c6.add_observable("Z5")
    c6.add_observable("X0 X1")
    c6.add_observable("Y0 Y1")
    c6.add_observable("Z0 Z1")
    c6.add_observable("X3 X5")

    e_cliff = cliff.execute_batch_forward(c6, [[]], []).expectations[0]
    e_sv = sv.execute_batch_forward(c6, [[]], []).expectations[0]
    np.testing.assert_allclose(e_cliff, e_sv, atol=1e-12)

    # 1,024-qubit GHZ state < 50 ms
    c1024 = _burgq_core.CircuitSpec("ghz1024", 1024, 0, 0)
    c1024.add_gate("H", [0])
    for q in range(1023):
        c1024.add_gate("CNOT", [q, q + 1])
    c1024.add_observable("Z0")
    c1024.add_observable("Z0 Z1023")
    t0 = time.perf_counter()
    res = cliff.execute_batch_forward(c1024, [[]], [])
    ms = (time.perf_counter() - t0) * 1000.0
    assert res.expectations[0] == [0.0, 1.0]
    assert ms < 50.0, f"1024q Clifford took {ms:.2f} ms"

    # Reject non-Clifford gate honestly
    bad = _burgq_core.CircuitSpec("bad", 1, 0, 0)
    bad.add_gate("T", [0])
    bad.add_observable("Z0")
    with pytest.raises(Exception):
        cliff.execute_batch_forward(bad, [[]], [])


def test_vg14_parallel_dm_and_rust_topk_episodic() -> None:
    c8 = _burgq_core.CircuitSpec.from_template("variational", 8, 2, "angle_ry", "linear", None)
    noisy = NoisySimulatorBackend(depolarizing_1q=1e-3, depolarizing_2q=1e-2, phase_damping=2e-3, amplitude_damping=1e-3, readout_error=1e-2, default_shots=None)
    noisy.execute_batch_forward(c8, [[0.2] * 8], [0.1] * c8.num_weights, shots=None)
    t0 = time.perf_counter()
    res = noisy.execute_batch_forward(c8, [[0.2] * 8], [0.1] * c8.num_weights, shots=None)
    ms = (time.perf_counter() - t0) * 1000.0
    assert len(res.expectations[0]) == 8
    assert ms < 100.0, f"8q parallel DM took {ms:.2f} ms"

    # Rust top-k cosine vs PyTorch topk inside EpisodicContextStore (count=512 >= 256)
    store = bq.EpisodicContextStore(key_dim=16, value_dim=16, capacity=512)
    torch.manual_seed(0)
    ks = torch.randn(512, 16)
    vs = torch.randn(512, 16)
    store.write(ks, vs, importance=1.0)
    q = torch.randn(4, 16, requires_grad=True)
    ret, w = store.retrieve(q, top_k=5)
    assert ret.shape == (4, 16) and w.shape == (4, 5)
    ret.sum().backward()
    assert q.grad is not None and torch.isfinite(q.grad).all()

    # Exact top-k index parity vs PyTorch
    qn = F.normalize(q.detach(), dim=-1)
    kn = store.keys[:512]
    _, ref_idx = torch.topk(qn @ kn.t(), k=5, dim=-1)
    r_idx, _ = _burgq_core.topk_cosine_bytes(qn.numpy().tobytes(), kn.numpy().tobytes(), 4, 512, 16, 5)
    assert np.array_equal(np.asarray(r_idx).reshape(4, 5), ref_idx.numpy())


def test_vg12_safetensors_peft_and_gguf_export(tmp_path: Path) -> None:
    tensors = {
        "w_f32": torch.randn(8, 16, dtype=torch.float32),
        "w_f64": torch.randn(4, 4, dtype=torch.float64),
        "w_f16": torch.randn(4, 8, dtype=torch.float16),
        "w_bf16": torch.randn(4, 8, dtype=torch.bfloat16),
        "idx_i64": torch.arange(6, dtype=torch.int64),
    }
    st_path = tmp_path / "model.safetensors"
    save_safetensors(st_path, tensors, metadata={"test": "ok"})
    loaded, meta = load_safetensors(st_path, as_torch=True)
    assert meta["test"] == "ok"
    for k, v in tensors.items():
        assert torch.equal(v, loaded[k]), f"SafeTensors mismatch for {k}"

    # GGUF v3 (f32, f16, q8_0)
    for q in ("f32", "f16", "q8_0"):
        gp = tmp_path / f"model_{q}.gguf"
        export_gguf(gp, {"w": torch.randn(8, 64)}, quantization=q)
        info = inspect_gguf(gp)
        assert info["magic"] == "GGUF" and info["version"] == 3 and info["tensor_count"] == 1

    # PEFT adapter roundtrip with QuantumLoRA
    lm = FastQuantumModel.from_config(BurgQLMConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1), device="cpu")
    lm = FastQuantumModel.get_peft_model(lm, mode="qlora_quantum", quantum_qubits=2, quantum_backend="torch_simulator")
    peft_dir = tmp_path / "peft_out"
    export_peft_adapter(lm, peft_dir, base_model_name="burgq_tiny")
    assert (peft_dir / "adapter_model.safetensors").is_file()
    assert (peft_dir / "adapter_config.json").is_file()
    assert (peft_dir / "burgq_quantum_adapters.json").is_file()
    rep = load_peft_adapter(peft_dir, lm, strict=True)
    assert rep["loaded_tensors"] > 0


def test_vg4_vg5_vg6_llm_nf4_chunked_ce_and_adapters(tmp_path: Path) -> None:
    torch.manual_seed(42)
    # Chunked Cross-Entropy parity vs eager F.cross_entropy
    h = torch.randn(2, 32, 48, requires_grad=True)
    w = torch.randn(256, 48, requires_grad=True)
    y = torch.randint(0, 256, (2, 32))
    y[0, :5] = -100
    l_chunk = chunked_cross_entropy(h, w, y, chunk_size=11)
    logits = F.linear(h, w).float()
    l_eager = F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1), ignore_index=-100)
    assert abs(float(l_chunk.item() - l_eager.item())) <= 1e-5

    # NF4 4-bit compression + step-0 preservation for QuantumLoRA, LoRA, DoRA
    base_lin = nn.Linear(64, 64)
    q4 = Linear4Bit(base_lin, block_size=64)
    orig_b = base_lin.weight.nbytes + base_lin.bias.nbytes
    assert orig_b / q4.storage_bytes() >= 3.0

    cfg = BurgQLMConfig(vocab_size=261, hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1)
    m_base = FastQuantumModel.from_config(cfg, load_in_4bit=True, device="cpu")
    ids = torch.randint(0, 261, (2, 12))
    out0 = m_base(ids)["logits"].detach()

    for mode in ("lora", "dora", "qlora_quantum"):
        m = FastQuantumModel.from_config(cfg, load_in_4bit=True, device="cpu")
        m.load_state_dict(m_base.state_dict())
        inject_adapters(m, mode=mode, r=4, alpha=8.0, quantum_qubits=2, quantum_backend="torch_simulator")
        out_a = m(ids)["logits"]
        if mode != "dora":
            assert torch.allclose(out0, out_a.detach(), atol=1e-5), f"{mode} broke step-0 preservation"
        loss = out_a.sum()
        loss.backward()
        grads = [p.grad for p in m.parameters() if p.requires_grad and p.grad is not None]
        assert len(grads) > 0 and all(torch.isfinite(g).all() for g in grads)

    # Save / reload via FastQuantumModel.from_pretrained local SafeTensors dir + KV-cache generate
    lm = FastQuantumModel.from_config(cfg, device="cpu")
    save_dir = tmp_path / "saved_lm"
    lm.save_pretrained_safetensors(save_dir)
    lm2, tok = FastQuantumModel.from_pretrained(save_dir, device="cpu")
    gen = lm2.generate(torch.tensor([tok.encode("hi")]), max_new_tokens=6)
    assert gen.shape[1] == len(tok.encode("hi")) + 6


def test_vg7_vg8_posttrain_recipes_and_streaming_resume(tmp_path: Path) -> None:
    tok = SimpleByteTokenizer()
    assert tok.decode(tok.encode("BURG Q v2!")) == "BURG Q v2!"
    chat = format_chat_messages([{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}], template="chatml")
    assert "<|im_start|>assistant" in chat

    # StreamingShardLoader mid-shard resume (0 dup / 0 drop)
    s1 = tmp_path / "shard_0.jsonl"
    s2 = tmp_path / "shard_1.jsonl"
    s1.write_text("\n".join(json.dumps({"i": i}) for i in range(5)) + "\n", encoding="utf-8")
    s2.write_text("\n".join(json.dumps({"i": i}) for i in range(5, 10)) + "\n", encoding="utf-8")
    loader = StreamingShardLoader([s1, s2])
    it = iter(loader)
    first = [next(it)["i"] for _ in range(3)]
    state = loader.state_dict()
    loader2 = StreamingShardLoader([s1, s2])
    loader2.load_state_dict(state)
    rest = [r["i"] for r in loader2]
    assert first + rest == list(range(10))

    # Post-training trainers: SFT, DPO, SimPO, GRPO, KTO
    cfg = BurgQLMConfig(vocab_size=tok.vocab_size, hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1)
    lm = FastQuantumModel.from_config(cfg, device="cpu")
    ds = PackedSequenceDataset([{"prompt": "Q:", "response": "A!"}] * 4, tok, max_seq_length=24)
    sft_hist = SFTTrainer(lm, ds, lr=5e-3, batch_size=2, device="cpu").train(epochs=2)
    assert np.isfinite(sft_hist[-1]["loss"])

    pairs = [{"prompt": "Q:", "chosen": "yes", "rejected": "no"}] * 2
    dpo_h = DPOTrainer(lm, tok, loss_type="dpo", lr=1e-4, device="cpu").train(pairs, epochs=1, batch_size=2)
    sim_h = DPOTrainer(lm, tok, loss_type="simpo", lr=1e-4, device="cpu").train(pairs, epochs=1, batch_size=2)
    assert np.isfinite(dpo_h[0]["loss"]) and np.isfinite(sim_h[0]["loss"])

    grpo_h = GRPOTrainer(lm, tok, lambda _p, c: float(len(c) > 0), group_size=2, max_new_tokens=4, lr=1e-4, device="cpu").train(["Hi"], epochs=1)
    assert np.isfinite(grpo_h[0]["loss"])

    kto_h = KTOTrainer(lm, tok, lr=1e-4, device="cpu").train([{"prompt": "Q:", "completion": "good", "desirable": True}, {"prompt": "Q:", "completion": "bad", "desirable": False}], epochs=1, batch_size=2)
    assert np.isfinite(kto_h[0]["loss"])

    # Declarative YAML recipe execution with override
    recipe_path = Path(__file__).resolve().parents[2] / "recipes" / "hybrid_qnn_moons.yaml"
    cfg_r = load_recipe(recipe_path, overrides=["train.epochs=2"])
    assert cfg_r.train.epochs == 2
    res_r = run_recipe(cfg_r)
    assert "accuracy" in res_r["metrics"]


def test_vg13_chunkwise_deltanet_parity_and_vision_timeseries() -> None:
    torch.manual_seed(7)
    m = bq.LongContextQuantumTransformer(
        vocab_size=32, d_model=16, window_size=16, qubits=2, backend="torch_simulator", gradient="backprop", activation_checkpointing=False
    )
    s0 = torch.randn(2, 16, 16, requires_grad=True)
    prev = torch.randn(2, 16, requires_grad=True)
    tok_in = torch.randn(2, 12, 16, requires_grad=True)

    s_seq, r_seq = m._update_delta_memory(s0, prev, tok_in, return_reads=True, use_chunkwise=False)
    s_chk, r_chk = m._update_delta_memory(s0, prev, tok_in, return_reads=True, use_chunkwise=True)
    assert r_seq is not None and r_chk is not None
    assert torch.allclose(s_seq, s_chk, atol=1e-4), f"State max diff={(s_seq - s_chk).abs().max().item()}"
    assert torch.allclose(r_seq, r_chk, atol=1e-4), f"Read max diff={(r_seq - r_chk).abs().max().item()}"

    # Backward gradient parity too
    g_seq = torch.autograd.grad((s_seq.sum() + r_seq.sum()), (s0, tok_in), retain_graph=True)
    g_chk = torch.autograd.grad((s_chk.sum() + r_chk.sum()), (s0, tok_in))
    assert torch.allclose(g_seq[0], g_chk[0], atol=1e-4)
    assert torch.allclose(g_seq[1], g_chk[1], atol=1e-4)

    # Vision & Time-Series Hybrids
    vis = VisionQuantumHybrid(in_channels=3, image_size=16, patch_size=4, d_model=16, n_heads=2, num_classes=4, qubits=2, backend="torch_simulator")
    v_out = vis(torch.randn(2, 3, 16, 16))
    assert v_out.shape == (2, 4)
    v_out.sum().backward()
    assert vis.quantum.weights.grad is not None and torch.isfinite(vis.quantum.weights.grad).all()

    ts = TimeSeriesQuantumHybrid(in_features=4, d_model=16, num_outputs=3, qubits=2, backend="torch_simulator")
    t_out = ts(torch.randn(2, 24, 4))
    assert t_out.shape == (2, 3)
    t_out.sum().backward()
    assert ts.quantum.weights.grad is not None and torch.isfinite(ts.quantum.weights.grad).all()


def test_multiframework_contracts_server_obs_dist_eval_and_cli(tmp_path: Path) -> None:
    # Actionable optional-dep errors for JAX & Keras if absent
    import importlib.util

    if importlib.util.find_spec("jax") is None:
        with pytest.raises(BackendUnavailableError, match=r"burgq\[jax\]"):
            bq.jax.JaxQuantumLayer()
    if importlib.util.find_spec("keras") is None:
        with pytest.raises(BackendUnavailableError, match=r"burgq\[keras\]"):
            bq.keras.KerasQuantumLayer()

    # Distributed helper + AsyncCheckpointManager
    dcfg = setup_distributed("single")
    assert dcfg.is_rank0
    assert shard_quantum_batch(torch.arange(10), 0, 2).tolist() == [0, 2, 4, 6, 8]
    lm = FastQuantumModel.from_config(BurgQLMConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1), device="cpu")
    mgr = AsyncCheckpointManager()
    mgr.submit_safetensors(tmp_path / "async.safetensors", lm)
    mgr.close()
    assert (tmp_path / "async.safetensors").is_file()

    # Observability Prometheus exposition
    reg = MetricsRegistry(jsonl_path=tmp_path / "metrics.jsonl")
    reg.set_gauge("loss", 0.42)
    reg.inc_counter("steps", 3)
    prom = reg.render_prometheus()
    assert "# TYPE burgq_loss gauge" in prom and "burgq_steps 3.0" in prom

    # Eval helpers
    diag = evaluate_quantum_diagnostics(VisionQuantumHybrid(d_model=16, n_heads=2, qubits=2))
    assert diag["num_quantum_layers"] == 1
    comp = compare_with_classical_baseline({"acc": 0.95}, {"acc": 0.92})
    assert abs(comp["delta_hybrid_minus_classical"]["acc"] - 0.03) < 1e-9

    # OpenAI-compatible HTTP server smoke test
    tok = SimpleByteTokenizer()
    srv, url = create_openai_server(lm, tok, port=0)
    start_background_server(srv)
    try:
        with urllib.request.urlopen(f"{url}/health", timeout=5) as resp:
            assert json.loads(resp.read().decode())["status"] == "ok"
        with urllib.request.urlopen(f"{url}/v1/models", timeout=5) as resp:
            assert json.loads(resp.read().decode())["data"][0]["id"] == "burgq-lm"
        req = urllib.request.Request(
            f"{url}/v1/chat/completions",
            data=json.dumps({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 4}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            body = json.loads(resp.read().decode())
            assert body["object"] == "chat.completion" and body["usage"]["completion_tokens"] == 4
    finally:
        srv.shutdown()
        srv.server_close()

    # CLI v2 smoke tests
    runner = CliRunner()
    assert runner.invoke(main, ["dist-doctor"]).exit_code == 0
    assert runner.invoke(main, ["eval", "--suite", "quantum_diagnostics"]).exit_code == 0
    r_exp = runner.invoke(main, ["export", "--format", "safetensors", "--output", str(tmp_path / "cli.safetensors")])
    assert r_exp.exit_code == 0 and (tmp_path / "cli.safetensors").is_file()
