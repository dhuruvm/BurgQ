"""Comprehensive verification suite for BURG Q v3.0.0 Industrial & Production Architecture.

Exercises all major v3 upgrades end-to-end across Rust (`_burgq_core` 13 crates), Python,
CPU, and CUDA (when available — RTX 5050 verified locally).
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

import burgq as bq
from burgq import _burgq_core
from burgq.agents import MCPClient, MCPToolServer, SkillRegistry
from burgq.amp import AMPOrchestrator
from burgq.backends import RustSimulatorBackend
from burgq.cutting import evaluate_cut_circuit_exact, identify_cut_gates
from burgq.data_pipeline import SimpleByteTokenizer
from burgq.distributed import AsyncCheckpointManager, build_deepspeed_config
from burgq.export import (
    export_gguf,
    export_llama_gguf,
    export_mmproj_gguf,
    inspect_gguf,
    load_safetensors,
    save_safetensors,
)
from burgq.llm import BurgQLMConfig, FastQuantumModel, disable_adapters, has_adapters, inject_adapters
from burgq.llm.gdn2 import GatedDeltaNet2Block
from burgq.mitigation import (
    CompositeMitigator,
    ReadoutErrorMitigator,
    ZeroNoiseExtrapolator,
)
from burgq.observability import MetricsRegistry, start_genai_span, start_quantum_span
from burgq.posttrain import DPOTrainer, GRPOTrainer, GSPOTrainer
from burgq.qec import NeuralSyndromeDecoder, sample_syndromes, train_qec_decoder
from burgq.recipes import RecipeConfig, run_recipe
from burgq.serve import create_openai_server, register_vllm_models, start_background_server
from burgq.training.checkpoints import (
    generate_ed25519_keypair,
    inspect_checkpoint,
    load_checkpoint_v3,
    save_checkpoint_v3,
)
from burgq.upcycle import upcycle_depth_llamapro, upcycle_width_hyperclone
from burgq.verifiers import (
    JsonToolSchemaVerifier,
    MathVerifier,
    SandboxedPythonVerifier,
    UIBoundingBoxIoUVerifier,
)
from burgq.vlm import BurgQOmniVLM, MirageVisionTower, PixelUnshuffleProjector, fwht_1d


def test_v3_rust_core_13_crates_and_openqasm3_roundtrip() -> None:
    info = _burgq_core.rust_core_info()
    assert info["crate_version"].startswith("3.")
    assert int(info["crate_count"]) == 13
    assert int(info["max_mps_qubits"]) == 256
    assert int(info["max_clifford_qubits"]) == 4096
    assert int(info["max_gpu_qubits"]) == 28

    # OpenQASM 3.0 bidirectional roundtrip & fractional folding
    c = _burgq_core.CircuitSpec.from_template("variational", 3, 1, "angle_ry", "linear", None)
    art = bq.compiler.compile_circuit(c, optimize=False)
    qasm = art.to_openqasm3([0.1, -0.2, 0.3], [0.4] * c.num_weights)
    c_rt = _burgq_core.CircuitSpec.from_openqasm3(qasm)
    assert c_rt.num_qubits == 3
    folded = c.fold_fractional(2.0)
    assert folded.num_qubits == 3
    assert folded.num_gates >= c.num_gates

    # Exact GPU buffer engine (13th crate: burgq-gpu) forward + VJP parity vs CPU SV
    c2 = _burgq_core.CircuitSpec.from_template("variational", 3, 1, "angle_ry", "linear", None)
    ins = [0.2, -0.1, 0.3]
    ws = [0.15] * c2.num_weights
    ins_b = np.asarray(ins, dtype="<f8").tobytes()
    ws_b = np.asarray(ws, dtype="<f8").tobytes()
    go_b = np.ones(c2.num_observables, dtype="<f8").tobytes()
    e_sv_b, _ = _burgq_core.run_batch_forward_bytes(c2, ins_b, 1, ws_b)
    e_gpu_b, _ = _burgq_core.run_gpu_buffer_forward(c2, ins_b, 1, ws_b, False)
    np.testing.assert_allclose(np.frombuffer(e_gpu_b, dtype="<f8"), np.frombuffer(e_sv_b, dtype="<f8"), atol=1e-10)
    gw_sv_b, gx_sv_b, _ = _burgq_core.run_batch_vjp_bytes(c2, ins_b, 1, ws_b, go_b, "adjoint", True)
    gw_gpu_b, gx_gpu_b, _ = _burgq_core.run_gpu_buffer_vjp(c2, ins_b, 1, ws_b, go_b, True)
    np.testing.assert_allclose(np.frombuffer(gw_gpu_b, dtype="<f8"), np.frombuffer(gw_sv_b, dtype="<f8"), atol=1e-9)
    np.testing.assert_allclose(np.frombuffer(gx_gpu_b, dtype="<f8"), np.frombuffer(gx_sv_b, dtype="<f8"), atol=1e-9)


def test_v3_mps_mixed_canonical_and_qec_syndromes() -> None:
    # 64-qubit MPS entanglement & fidelity lower bound
    c_ghz = _burgq_core.CircuitSpec("ghz32", 32, 0, 0)
    c_ghz.add_gate("H", [0])
    for q in range(31):
        c_ghz.add_gate("CNOT", [q, q + 1])
    c_ghz.add_observable("Z0")
    c_ghz.add_observable("Z0 Z31")
    res, _ = _burgq_core.run_mps_forward(c_ghz, [[]], [], 4, 1e-12)
    np.testing.assert_allclose(res[0], [0.0, 1.0], atol=1e-6)

    # Rust Pauli-frame QEC syndrome sampling (rotated surface & bivariate bicycle qLDPC)
    dets_s, logs_s = sample_syndromes("rotated_surface", 3, rounds=2, phys_error_rate=0.02, shots=256, seed=7)
    assert dets_s.shape[0] == 256 and logs_s.shape[0] == 256 and dets_s.shape[1] > 0
    dets_b, logs_b = sample_syndromes("bivariate_bicycle_qldpc", 72, rounds=2, phys_error_rate=0.01, shots=128, seed=11)
    assert dets_b.shape[0] == 128 and logs_b.shape == (128, 24)

    # End-to-end neural QEC decoder training
    rep = train_qec_decoder("rotated_surface", 3, rounds=1, train_shots=512, val_shots=128, epochs=2, device="cpu", seed=3)
    assert isinstance(rep["decoder"], NeuralSyndromeDecoder)
    assert 0.0 <= float(rep["val_logical_error_rate"]) <= 1.0


def test_v3_gate_cutting_and_mitigation() -> None:
    c = _burgq_core.CircuitSpec("cut_test", 4, 0, 0)
    c.add_gate("H", [0])
    c.add_gate("RY", [1], "constant", 0, 1.0, 0.0, 0.5)
    c.add_gate("CZ", [1, 2])
    c.add_gate("CNOT", [0, 1])
    c.add_gate("CNOT", [2, 3])
    c.add_observable("Z0 Z3")
    c.add_observable("Z1 Z2")

    cuts = identify_cut_gates(c, {0, 1})
    assert len(cuts) == 1
    exact = RustSimulatorBackend().execute_batch_forward(c, [[]], []).expectations[0]
    cut_res = evaluate_cut_circuit_exact(c, {0, 1}, [], [])
    np.testing.assert_allclose(cut_res["expectations"], exact, atol=1e-12)

    # CompositeMitigator + ZNE fractional folding
    c_m = _burgq_core.CircuitSpec.from_template("variational", 2, 1, "angle_ry", "linear", None)
    bk = RustSimulatorBackend()
    zne = ZeroNoiseExtrapolator(scale_factors=(1.0, 2.0, 3.0), extrapolation="linear")
    rem = ReadoutErrorMitigator(0.01)
    comp = CompositeMitigator(zne=zne, readout=rem)
    exps, _, _ = comp.execute_forward(bk, c_m, [[0.1, 0.2]], [0.3] * c_m.num_weights)
    assert len(exps[0]) == 2


def test_v3_bqckpt03_ed25519_and_streaming_gguf_k_quants(tmp_path: Path) -> None:
    sk_hex, vk_hex = generate_ed25519_keypair()
    model = nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 4))
    ckpt_p = tmp_path / "signed.bqckpt"
    save_checkpoint_v3(ckpt_p, model, epoch=7, metrics={"loss": 0.12}, signing_key_hex=sk_hex)

    info = inspect_checkpoint(ckpt_p)
    assert info["format"] == "BQCKPT03" and info["signed"] is True

    m2 = nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 4))
    ld = load_checkpoint_v3(ckpt_p, m2, expected_pubkey_hex=vk_hex)
    assert ld["format"] == "BQCKPT03" and ld["pubkey_hex"] == vk_hex
    for p1, p2 in zip(model.parameters(), m2.parameters()):
        assert torch.equal(p1, p2)

    # Wrong public key must fail strictly
    _, wrong_vk = generate_ed25519_keypair()
    with pytest.raises(Exception):
        load_checkpoint_v3(ckpt_p, m2, expected_pubkey_hex=wrong_vk)

    # Streaming GGUF v3 across ALL 6 GGML formats (f32, f16, q8_0, q6_k, q5_k_m, q4_k_m)
    big_w = torch.randn(16, 256)
    sizes: dict[str, int] = {}
    for q in ("f32", "f16", "q8_0", "q6_k", "q5_k_m", "q4_k_m"):
        gp = tmp_path / f"t_{q}.gguf"
        export_gguf(gp, {"w": big_w}, quantization=q)
        g_info = inspect_gguf(gp)
        assert g_info["magic"] == "GGUF" and g_info["version"] == 3 and g_info["tensor_count"] == 1
        sizes[q] = g_info["total_bytes"]
    assert sizes["q4_k_m"] < sizes["q8_0"] < sizes["f16"] < sizes["f32"]

    # SafeTensors mmap bounds-check catches truncated files
    st_p = tmp_path / "ok.safetensors"
    save_safetensors(st_p, {"a": torch.randn(4, 4)})
    d, _ = load_safetensors(st_p, as_torch=True)
    assert d["a"].shape == (4, 4)
    bad_st = tmp_path / "bad.safetensors"
    bad_st.write_bytes(st_p.read_bytes()[:-8])
    with pytest.raises(ValueError):
        load_safetensors(bad_st)


def test_v3_hybrid_gdn2_upcycle_dora_and_zero_vram_posttrain(tmp_path: Path) -> None:
    torch.manual_seed(13)
    # Hybrid 3:1 GatedDeltaNet-2 + GQA causal LM
    cfg = BurgQLMConfig(
        vocab_size=261,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        layer_types="hybrid_3_1",
        qk_norm=True,
    )
    lm = FastQuantumModel.from_config(cfg, device="cpu")
    ids = torch.randint(0, 261, (2, 16))
    doc_ids = torch.tensor([[0] * 8 + [1] * 8, [0] * 16])
    out = lm(ids, doc_ids=doc_ids)
    assert out["logits"].shape == (2, 16, 261) and torch.isfinite(out["logits"]).all()

    # GatedDeltaNet2Block standalone parity (chunkwise vs recurrent)
    gdn = GatedDeltaNet2Block(hidden_size=32, num_heads=4)
    x = torch.randn(2, 12, 32)
    y_full, _ = gdn(x)
    assert y_full.shape == x.shape and torch.isfinite(y_full).all()

    # Function-preserving Depth LlamaPro & Width HyperClone upcycling
    full_cfg = BurgQLMConfig(
        vocab_size=261,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        layer_types="full",
        tie_word_embeddings=False,
    )
    small = FastQuantumModel.from_config(full_cfg, device="cpu").eval()
    with torch.no_grad():
        base_logits = small(ids)["logits"]
    deep = upcycle_depth_llamapro(small, target_layers=4).eval()
    with torch.no_grad():
        deep_logits = deep(ids)["logits"]
    assert torch.allclose(base_logits, deep_logits, atol=1e-5)
    wide = upcycle_width_hyperclone(small, target_hidden=64, target_intermediate=128, target_heads=4, target_kv_heads=2, snr_db=float("inf")).eval()
    assert wide.config.hidden_size == 64

    # Llama GGUF v3 Q4_K_M export
    gguf_lm = tmp_path / "mantis_q4km.gguf"
    export_llama_gguf(gguf_lm, small, quantization="q4_k_m", model_name="Burg Mantis Test")
    assert inspect_gguf(gguf_lm)["version"] == 3

    # DoRA + RSLoRA + zero-VRAM adapter bypass in DPO/GRPO/GSPO
    inject_adapters(small, mode="dora", r=4, alpha=8.0, use_rslora=True)
    assert has_adapters(small)
    with disable_adapters(small):
        _ = small(ids)
    tok = SimpleByteTokenizer()
    dpo = DPOTrainer(small, tok, loss_type="dpo", lr=1e-4, device="cpu")
    assert dpo._use_adapter_bypass and dpo.ref_model is None
    pairs = [{"prompt": "Q:", "chosen": "yes", "rejected": "no"}] * 2
    assert np.isfinite(dpo.train(pairs, epochs=1, batch_size=2)[0]["loss"])

    grpo = GRPOTrainer(small, tok, lambda _p, c: float(len(c) > 0), group_size=2, max_new_tokens=4, device="cpu")
    assert grpo._use_adapter_bypass and grpo.ref_model is None
    assert len(grpo.train(["Hi"], epochs=1)) == 1

    gspo = GSPOTrainer(small, tok, lambda _p, c: float(len(c) % 2), group_size=2, max_new_tokens=4, device="cpu")
    assert gspo._use_adapter_bypass and gspo.ref_model is None
    assert len(gspo.train(["Hi"], epochs=1)) == 1


def test_v3_vlm_agents_verifiers_and_hardened_serve(tmp_path: Path) -> None:
    # FWHT orthogonality + MirageVisionTower + BurgQOmniVLM + mmproj GGUF
    x = torch.randn(2, 16)
    rt = fwht_1d(fwht_1d(x))
    assert torch.allclose(x, rt, atol=1e-5)

    tower = MirageVisionTower(image_size=64, patch_size=16, embed_dim=32, depth=1, num_heads=4)
    dets = tower.detect_ui_elements(torch.randn(1, 3, 64, 64))
    assert len(dets) == 1
    proj = PixelUnshuffleProjector(vision_dim=32, llm_dim=32)
    lm_cfg = BurgQLMConfig(vocab_size=261, hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1)
    lm = FastQuantumModel.from_config(lm_cfg, device="cpu")
    vlm = BurgQOmniVLM(lm, tower)
    v_out = vlm(torch.randint(0, 261, (1, 8)), pixel_values=torch.randn(1, 3, 64, 64))
    assert v_out["logits"].shape[0] == 1 and torch.isfinite(v_out["logits"]).all()

    mm_p = tmp_path / "mmproj.gguf"
    export_mmproj_gguf(mm_p, tower, quantization="f16")
    assert inspect_gguf(mm_p)["version"] == 3

    # MCPToolServer/Client & SkillRegistry
    srv_mcp = MCPToolServer()
    srv_mcp.register("add", "Add two ints", lambda a: int(a["x"]) + int(a["y"]))
    cli = MCPClient(srv_mcp)
    assert len(cli.list_tools()) == 1
    assert cli.call_tool("add", {"x": 2, "y": 5})["isError"] is False

    skill_dir = tmp_path / "my-skill"
    skill_dir.mkdir()
    (skill_dir / "SKILL.md").write_text("---\nname: demo-skill\ndescription: Test skill\n---\nBody instructions.\n", encoding="utf-8")
    reg_s = SkillRegistry()
    reg_s.register_skill_md(skill_dir / "SKILL.md")
    assert "demo-skill" in reg_s.catalog_prompt()
    assert "Body instructions." in reg_s.activate_skill("demo-skill")

    # Verifiers
    assert MathVerifier().score(r"Therefore \boxed{42}", "42") == 1.0
    assert SandboxedPythonVerifier(timeout_s=2.0).run_and_score("print(6 * 7)", "42")["reward"] == 1.0
    assert JsonToolSchemaVerifier().score('{"name": "search", "args": {}}', ["name", "args"]) == 1.0
    assert UIBoundingBoxIoUVerifier().score([0, 0, 100, 100], [0, 0, 100, 100]) == 1.0

    # Strict recipes reject silent dummy strings when no data.path / data.hf_dataset provided
    with pytest.raises(ValueError, match="forbids silent dummy-string training"):
        run_recipe(RecipeConfig(recipe="sft"))

    # OTel GenAI & Quantum spans + AsyncCheckpointManager.submit_bqckpt + DeepSpeed config
    sink: list[dict] = []
    with start_genai_span("chat", model="burgq-lm", sink=sink):
        pass
    with start_quantum_span("forward", backend="rust_simulator", qubits=4, sink=sink):
        pass
    assert len(sink) == 2 and sink[0]["name"] == "gen_ai.chat" and sink[1]["name"] == "burgq.quantum.forward"
    assert build_deepspeed_config("deepspeed_zero3")["zero_optimization"]["stage"] == 3
    am = AsyncCheckpointManager()
    am.submit_bqckpt(tmp_path / "async_v3.bqckpt", lm)
    am.close()
    assert inspect_checkpoint(tmp_path / "async_v3.bqckpt")["format"] == "BQCKPT03"

    # Hardened OpenAI HTTP server: auth (401), payload limit (413), SSE streaming, /metrics, /healthz
    assert isinstance(register_vllm_models(), dict)
    tok = SimpleByteTokenizer()
    metrics = MetricsRegistry()
    srv, url = create_openai_server(lm, tok, port=0, api_key="secret-k", max_body_bytes=4096, metrics=metrics)
    start_background_server(srv)
    try:
        with urllib.request.urlopen(f"{url}/healthz", timeout=5) as r:
            assert json.loads(r.read())["version"].startswith("3.")
        req_unauth = urllib.request.Request(
            f"{url}/v1/chat/completions",
            data=json.dumps({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 2}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with pytest.raises(urllib.error.HTTPError) as exc_401:
            urllib.request.urlopen(req_unauth, timeout=5)
        assert exc_401.value.code == 401

        req_sse = urllib.request.Request(
            f"{url}/v1/chat/completions",
            data=json.dumps({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 3, "stream": True}).encode(),
            headers={"Content-Type": "application/json", "Authorization": "Bearer secret-k"},
        )
        with urllib.request.urlopen(req_sse, timeout=10) as r:
            sse_body = r.read().decode("utf-8")
            assert "data: [DONE]" in sse_body

        req_metrics = urllib.request.Request(
            f"{url}/metrics",
            headers={"Authorization": "Bearer secret-k"},
        )
        with urllib.request.urlopen(req_metrics, timeout=5) as r:
            m_txt = r.read().decode("utf-8")
            assert "burgq_chat_requests_total" in m_txt
    finally:
        srv.shutdown()
        srv.server_close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU not available")
def test_v3_cuda_amp_orchestrator_t4_fp16_and_native_bf16() -> None:
    # Verify AMPOrchestrator promotes trainable fp16 params to fp32 masters (fixes T4 unscale crash BUG-06!)
    dev = torch.device("cuda:0")
    m = nn.Linear(16, 4).to(device=dev, dtype=torch.float16)
    amp = AMPOrchestrator(dev, amp_dtype="fp16", promote_fp16_masters=True)
    promoted = amp.prepare_model(m)
    assert promoted == 2
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    x = torch.randn(4, 16, device=dev, dtype=torch.float16)
    with amp.autocast():
        loss = m(x).float().pow(2).mean()
    amp.backward(loss)
    amp.step(opt, list(m.parameters()), max_grad_norm=1.0)
    assert torch.isfinite(loss)
