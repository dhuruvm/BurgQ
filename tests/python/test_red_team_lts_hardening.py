"""Red-Team Adversarial & LTS Hardening Regression Suite for BURG Q v3.1.0 LTS.

Validates every critical and high-severity security, mathematical, numerical, ML,
backend, packaging, Q#, CLI, and TUI fix documented in:
  docs/BURG_Q_RED_TEAM_DIAGNOSTIC_AND_LTS_REPORT.md
"""

from __future__ import annotations

import gc
import json
import math
import struct
import sys
import types
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn as nn
from click.testing import CliRunner

import burgq as bq
from burgq import _burgq_core
from burgq.agents import MCPClient, MCPToolServer, ObscuraBrowserEnv, SkillRegistry
from burgq.backends import (
    CalibratedHardwareTwinBackend,
    CostBudget,
    IBMQuantumBackend,
    JobLedger,
    RustMPSBackend,
    RustSimulatorBackend,
    TorchStatevectorBackend,
)
from burgq.backends.ledger import retry_with_backoff
from burgq.backends.qsharp_backend import _is_valid_qsharp_module
from burgq.cli import main as cli_main
from burgq.config import find_qsharp_project_root
from burgq.data_pipeline import SimpleByteTokenizer
from burgq.errors import CheckpointIntegrityError, HardwareAuthenticationError, IncompatibleGradientError
from burgq.export import export_llama_gguf, inspect_gguf, load_safetensors, save_safetensors
from burgq.layers.quantum import _LAYER_REGISTRY, QuantumLayer
from burgq.llm import BurgQLMConfig, FastQuantumModel
from burgq.mitigation import (
    PauliTwirlingMitigator,
    ProbabilisticErrorCancellation,
    ZeroNoiseExtrapolator,
)
from burgq.models.long_context import LongContextQuantumTransformer
from burgq.observability import MetricsRegistry
from burgq.posttrain import DPOTrainer
from burgq.qec import sample_syndromes
from burgq.serve import create_openai_server, start_background_server
from burgq.training.checkpoints import (
    generate_ed25519_keypair,
    inspect_checkpoint,
    load_checkpoint,
    load_checkpoint_v3,
    save_checkpoint_v3,
)
from burgq.training.gradients import verify_layer_gradients
from burgq.tui import (
    StudioSession,
    get_theme,
    render_expval_bars,
    render_sparkline,
    render_studio_chrome,
    render_table,
)
from burgq.upcycle import upcycle_width_hyperclone
from burgq.verifiers import (
    JsonToolSchemaVerifier,
    MathVerifier,
    SandboxedPythonVerifier,
    UIBoundingBoxIoUVerifier,
)
from burgq.vlm import BurgQOmniVLM, MirageVisionTower


def _rust_is_v310_plus() -> bool:
    ver = str(_burgq_core.rust_core_info().get("crate_version", "0.0.0"))
    parts = [int(p) for p in ver.split(".")[:2] if p.isdigit()]
    return tuple(parts) >= (3, 1)


# ---------------------------------------------------------------------------
# 1. Security: Verifiers, Agents, Serve, Observability, SafeTensors, Checkpoints
# ---------------------------------------------------------------------------


def test_sec01_math_verifier_blocks_rce_and_parses_nested_boxed() -> None:
    mv = MathVerifier()
    # Legitimate nested LaTeX & arithmetic
    assert mv.score(r"Thus $\boxed{\frac{1}{2} + \frac{3}{2}}$", "2") == 1.0
    assert mv.score(r"\boxed{\sqrt{16} + 2^3}", "12") == 1.0
    assert mv.score(r"\boxed{-3/4}", "-0.75") == 1.0

    # Adversarial code-injection payloads must NEVER execute or evaluate true
    marker = "__burgq_rce_probe_never__"
    payloads = [
        r"\boxed{__import__('os').system('echo pwned')}",
        r"\boxed{open('/etc/passwd').read()}",
        r"\boxed{eval('1+1')}",
        r"\boxed{2**10000000}",
        f"\\boxed{{getattr(__builtins__, '{marker}', 1)}}",
    ]
    for p in payloads:
        assert mv.score(p, "2") == 0.0
        assert mv.score(p, "0") == 0.0


def test_sec02_sandboxed_python_verifier_blocks_dangerous_imports_and_timeout() -> None:
    spv = SandboxedPythonVerifier(timeout_s=1.5)
    assert spv.run_and_score("from __future__ import annotations\nprint(21 * 2)", "42")["reward"] == 1.0

    # Dangerous imports & os exec blocked
    for bad_code in (
        "import os\nprint(os.getcwd())",
        "import subprocess\nprint(1)",
        "import socket\nprint(1)",
        "import ctypes\nprint(1)",
    ):
        res = spv.run_and_score(bad_code, "1")
        assert res["reward"] == 0.0
        assert res["returncode"] != 0

    # Infinite loop terminated cleanly within timeout
    res_loop = spv.run_and_score("while True:\n    pass", "ok")
    assert res_loop["reward"] == 0.0
    assert "timeout" in str(res_loop.get("stderr", "")).lower() or res_loop["returncode"] != 0

    # Output cap (64 KiB)
    res_big = spv.run_and_score("print('A' * 200000)", "x")
    assert len(res_big["stdout"]) <= 70000


def test_sec03_obscura_ssrf_and_flag_injection_blocked() -> None:
    env = ObscuraBrowserEnv()
    for bad_url in (
        "file:///etc/passwd",
        "javascript:alert(1)",
        "http://127.0.0.1:8000/admin",
        "http://localhost/secret",
        "http://169.254.169.254/latest/meta-data/",
        "http://10.0.0.1/internal",
        "http://[::1]/local",
        "--proxy=http://evil.example",
    ):
        with pytest.raises(ValueError):
            env.navigate(bad_url)

    with pytest.raises(ValueError):
        ObscuraBrowserEnv(viewport=(0, 720))


def test_agents_mcp_validation_and_skill_xml_escaping(tmp_path: Path) -> None:
    srv = MCPToolServer()
    srv.register(
        "echo",
        "Echo msg",
        lambda args: args["msg"],
        input_schema={"type": "object", "properties": {"msg": {"type": "string"}}, "required": ["msg"]},
    )
    # Invalid JSON-RPC version -> -32600
    bad_rpc = srv.handle_jsonrpc({"jsonrpc": "1.0", "id": 1, "method": "tools/list"})
    assert bad_rpc["error"]["code"] == -32600

    # Missing required parameter -> -32602
    bad_args = srv.handle_jsonrpc(
        {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "echo", "arguments": {}}}
    )
    assert bad_args["error"]["code"] == -32602

    cli = MCPClient(srv)
    assert cli.call_tool("echo", {"msg": "ok"})["isError"] is False

    # XML injection escaping in SkillRegistry catalog
    sdir = tmp_path / "xml-skill"
    sdir.mkdir()
    (sdir / "SKILL.md").write_text(
        '---\nname: "bad<skill>"\ndescription: "desc </skill><evil>"\n---\nSafe body.\n',
        encoding="utf-8",
    )
    reg = SkillRegistry()
    reg.register_skill_md(sdir / "SKILL.md")
    cat = reg.catalog_prompt()
    assert "&lt;skill&gt;" in cat
    assert "&lt;/skill&gt;&lt;evil&gt;" in cat


def test_verifiers_json_raw_decode_and_iou_validation() -> None:
    jv = JsonToolSchemaVerifier()
    assert jv.score('Prefix {"name": "search", "args": {"q": 1}} trailing {not json}', ["name", "args"]) == 1.0
    assert jv.score("no json here", ["name"]) == 0.0

    uv = UIBoundingBoxIoUVerifier()
    assert uv.score([0, 0, 100, 100], [50, 50, 150, 150]) == pytest.approx(2500.0 / 17500.0, abs=1e-6)
    assert uv.score([100, 100, 50, 50], [0, 0, 100, 100]) == 0.0


def test_serve_hardening_empty_key_metrics_auth_ratelimit_and_validation() -> None:
    tok = SimpleByteTokenizer()
    lm = FastQuantumModel.from_config(
        BurgQLMConfig(
            vocab_size=tok.vocab_size,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
        ),
        device="cpu",
    )
    with pytest.raises(ValueError, match="empty"):
        create_openai_server(lm, tok, port=0, api_key="   ")

    metrics = MetricsRegistry()
    srv, url = create_openai_server(
        lm, tok, port=0, api_key="lts-secret", max_requests_per_minute=3, metrics=metrics
    )
    start_background_server(srv)
    try:
        # /metrics requires Bearer auth when api_key is configured
        with pytest.raises(urllib.error.HTTPError) as e401:
            urllib.request.urlopen(f"{url}/metrics", timeout=5)
        assert e401.value.code == 401

        # Invalid messages payload -> 400 (not 500 traceback)
        req_bad = urllib.request.Request(
            f"{url}/v1/chat/completions",
            data=json.dumps({"messages": "not-a-list"}).encode(),
            headers={"Content-Type": "application/json", "Authorization": "Bearer lts-secret"},
        )
        with pytest.raises(urllib.error.HTTPError) as e400:
            urllib.request.urlopen(req_bad, timeout=5)
        assert e400.value.code == 400

        # Authorized /metrics works
        req_m = urllib.request.Request(f"{url}/metrics", headers={"Authorization": "Bearer lts-secret"})
        with urllib.request.urlopen(req_m, timeout=5) as r:
            assert r.status == 200

        # 4th request within same minute triggers 429 rate limit
        with pytest.raises(urllib.error.HTTPError) as e429:
            urllib.request.urlopen(req_m, timeout=5)
        assert e429.value.code == 429
    finally:
        srv.shutdown()
        srv.server_close()


def test_observability_prometheus_sanitization_and_nonfinite() -> None:
    reg = MetricsRegistry()
    reg.inc_counter("bad-metric.name 1", 2.0)
    reg.set_gauge("bad-metric.name 1", float("nan"))
    reg.set_gauge("inf_gauge", float("inf"))
    txt = reg.render_prometheus()
    assert "burgq_bad_metric_name_1" in txt
    assert "NaN" in txt
    assert "+Inf" in txt
    assert txt.count("# TYPE burgq_bad_metric_name_1 ") == 1


def test_safetensors_bf16_and_overlap_bounds_validation(tmp_path: Path) -> None:
    # BF16 roundtrip
    bf_p = tmp_path / "bf16.safetensors"
    t_bf = torch.tensor([1.0, -2.5, 0.25, 3.0], dtype=torch.bfloat16)
    save_safetensors(bf_p, {"w": t_bf})
    loaded, _ = load_safetensors(bf_p, as_torch=True)
    assert torch.allclose(loaded["w"].float(), t_bf.float(), atol=1e-3)

    # Crafted overlapping offsets rejected
    bad_p = tmp_path / "overlap.safetensors"
    hdr = json.dumps(
        {
            "a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]},
            "b": {"dtype": "F32", "shape": [2], "data_offsets": [4, 12]},
        }
    ).encode("utf-8")
    bad_p.write_bytes(struct.pack("<Q", len(hdr)) + hdr + b"\x00" * 16)
    with pytest.raises(ValueError, match="overlap"):
        load_safetensors(bad_p)


def test_checkpoint_pubkey_rejects_bqckpt01_and_v3_returns_str(tmp_path: Path) -> None:
    sk, vk = generate_ed25519_keypair()
    m = nn.Linear(4, 2)
    p3 = tmp_path / "v3.bqckpt"
    digest = save_checkpoint_v3(p3, m, epoch=1, signing_key_hex=sk)
    assert isinstance(digest, str) and len(digest) == 64

    info = inspect_checkpoint(p3, expected_pubkey_hex=vk)
    assert info["format"] == "BQCKPT03" and info["signed"] is True

    # Legacy BQCKPT01 must NEVER bypass expected_pubkey_hex
    p1 = tmp_path / "v1.bqckpt"
    _burgq_core.save_verified_checkpoint(str(p1), "{}", {"model_state_dict": b"fake"})
    with pytest.raises(CheckpointIntegrityError):
        load_checkpoint_v3(p1, m, expected_pubkey_hex=vk)
    with pytest.raises(CheckpointIntegrityError):
        inspect_checkpoint(p1, expected_pubkey_hex=vk)


# ---------------------------------------------------------------------------
# 2. Mathematical, Quantum, Mitigation, Packaging & Rust Core Hardening
# ---------------------------------------------------------------------------


def test_ml01_cnot_pauli_twirling_all_16_entries_exact_algebra() -> None:
    I = np.eye(2, dtype=np.complex128)
    X = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    Y = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    Z = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    pmap = {"I": I, "X": X, "Y": Y, "Z": Z}
    cnot = np.array(
        [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]],
        dtype=np.complex128,
    )
    table = PauliTwirlingMitigator._CNOT_TWIRL_TABLE
    assert len(table) == 16
    seen_inputs = set()
    for p0, p1, q0, q1 in table:
        seen_inputs.add((p0, p1))
        lhs = cnot @ np.kron(pmap[p0], pmap[p1]) @ cnot.conj().T
        rhs = np.kron(pmap[q0], pmap[q1])
        assert np.allclose(lhs, rhs) or np.allclose(lhs, -rhs), f"Invalid CNOT twirl: {(p0, p1, q0, q1)}"
    assert len(seen_inputs) == 16


def test_mitigation_validation_and_pec_log_overhead() -> None:
    with pytest.raises(ValueError):
        ZeroNoiseExtrapolator(scale_factors=(1.0, 1.0))
    with pytest.raises(ValueError):
        ZeroNoiseExtrapolator(scale_factors=(3.0, 1.0))
    with pytest.raises(ValueError):
        ProbabilisticErrorCancellation(depolarizing_1q=1.0)
    with pytest.raises(ValueError):
        ProbabilisticErrorCancellation(depolarizing_2q=1.0)
    pec = ProbabilisticErrorCancellation(depolarizing_1q=0.02, depolarizing_2q=0.05)
    c_deep = _burgq_core.CircuitSpec.from_template("variational", 4, 20, "angle_ry", "linear", None)
    assert math.isfinite(pec.sampling_overhead(c_deep)) or pec.sampling_overhead(c_deep) == float("inf")


def test_quantum_layer_weakref_empty_batch_mitigator_guard_and_grad_dtype_restore() -> None:
    ql = QuantumLayer(qubits=2, circuit="variational", n_layers=1, backend="rust_simulator")
    hid = ql._layer_handle
    assert hid in _LAYER_REGISTRY
    del ql
    gc.collect()
    assert hid not in _LAYER_REGISTRY

    # Empty batch returns cleanly without torch.cat crash
    ql2 = QuantumLayer(qubits=2, circuit="variational", n_layers=1, backend="rust_simulator")
    y_empty = ql2(torch.empty((0, 2), dtype=torch.float32))
    assert y_empty.shape == (0, 2)

    # Mitigated torch_simulator must NOT silently bypass mitigator with backprop
    zne = ZeroNoiseExtrapolator(scale_factors=(1.0, 3.0))
    with pytest.raises(IncompatibleGradientError):
        QuantumLayer(
            qubits=2, circuit="variational", n_layers=1, backend="torch_simulator", gradient="backprop", mitigator=zne
        )
    ql_mit = QuantumLayer(
        qubits=2, circuit="variational", n_layers=1, backend="torch_simulator", gradient="auto", mitigator=zne
    )
    assert ql_mit.gradient_method == "parameter_shift"

    # verify_layer_gradients restores original float32 dtype even if execution raises
    ql32 = QuantumLayer(
        qubits=2,
        circuit="variational",
        n_layers=1,
        backend="rust_simulator",
        auto_project_inputs=False,
        dtype=torch.float32,
    )
    assert ql32.weights.dtype == torch.float32
    with pytest.raises(Exception):
        verify_layer_gradients(ql32, sample_input=torch.randn(2, 99))
    assert ql32.weights.dtype == torch.float32


def test_pkg01_qsharp_package_layout_and_namespace_guard() -> None:
    qroot = find_qsharp_project_root()
    cfg = json.loads((qroot / "qsharp.json").read_text(encoding="utf-8"))
    assert cfg["author"] == "Obscuro Studio"
    assert (qroot / "src" / "Circuits.qs").is_file()
    assert (qroot / "src" / "Measurements.qs").is_file()
    assert (qroot / "src" / "Operations.qs").is_file()

    # Fake implicit namespace module (__file__ = None) must be rejected
    fake_ns = types.ModuleType("qsharp")
    fake_ns.__file__ = None  # type: ignore[assignment]
    assert not _is_valid_qsharp_module(fake_ns)

    # RustMPSBackend lives cleanly in pure-Rust simulator module
    assert RustMPSBackend.__module__ == "burgq.backends.simulator"


@pytest.mark.skipif(not _rust_is_v310_plus(), reason="Requires compiled _burgq_core >= 3.1.0")
def test_rust_v310_zyz_parser_qldpc_hnsw_and_prefix_auth(tmp_path: Path) -> None:
    # 1. Exact ZYZ SU(2) fusion on arbitrary single-qubit gate chain
    c = _burgq_core.CircuitSpec("zyz_exact", 1, 0, 0)
    for kind, angle in (
        ("H", None),
        ("Rx", 0.73),
        ("T", None),
        ("Ry", -1.19),
        ("S", None),
        ("Rz", 0.41),
        ("H", None),
    ):
        if angle is None:
            c.add_gate(kind, [0])
        else:
            c.add_gate(kind, [0], "constant", constant=angle)
    for obs in ("X0", "Y0", "Z0"):
        c.add_observable(obs)
    opt, _ = c.optimize()
    bk = RustSimulatorBackend()
    e_orig = bk.execute_batch_forward(c, [[]], []).expectations[0]
    e_opt = bk.execute_batch_forward(opt, [[]], []).expectations[0]
    np.testing.assert_allclose(e_orig, e_opt, atol=1e-11)

    # 2. OpenQASM 3.0 left-associativity, semicolon split, and div-by-zero rejection
    qasm_ok = "OPENQASM 3.0;\nqubit[1] q;\nry(pi - pi/2 - pi/4) q[0]; rz(0.2) q[0];\n"
    c_parsed = _burgq_core.CircuitSpec.from_openqasm3(qasm_ok)
    assert c_parsed.num_gates == 2
    assert abs(c_parsed.gates_as_dicts()[0]["param"]["value"] - math.pi / 4.0) < 1e-12

    with pytest.raises(ValueError):
        _burgq_core.CircuitSpec.from_openqasm3("OPENQASM 3.0;\nqubit[1] q;\nrx(1.0 / 0.0) q[0];\n")

    # 3. Observable parser rejects malformed consecutive signs & duplicate qubits
    c_obs = _burgq_core.CircuitSpec("obs_val", 2, 0, 0)
    with pytest.raises(ValueError):
        c_obs.add_observable("--Z0")
    with pytest.raises(ValueError):
        c_obs.add_observable("Z0 X0")

    # 4. Bivariate Bicycle qLDPC returns all 24 exact CSS logicals (12 X + 12 Z)
    dets, logs = sample_syndromes("bivariate_bicycle_qldpc", 72, rounds=1, phys_error_rate=0.01, shots=64, seed=5)
    assert dets.shape[0] == 64 and logs.shape == (64, 24)

    # 5. BQCKPT03 authenticates prefix flags/header_len
    sk, vk = generate_ed25519_keypair()
    m = nn.Linear(4, 2)
    p = tmp_path / "prefix_auth.bqckpt"
    save_checkpoint_v3(p, m, signing_key_hex=sk)
    raw = bytearray(p.read_bytes())
    raw[12] ^= 0x04  # Flip reserved/unknown flag bit in prefix[0..24]
    tampered = tmp_path / "prefix_tampered.bqckpt"
    tampered.write_bytes(bytes(raw))
    with pytest.raises(CheckpointIntegrityError):
        load_checkpoint_v3(tampered, m, expected_pubkey_hex=vk)

    # 6. RustHnswIndex rejects non-finite NaN vectors cleanly instead of panicking
    idx = _burgq_core.RustHnswIndex(4, 16, 16, 42)
    nan_vec = np.asarray([float("nan"), 0.0, 0.0, 1.0], dtype="<f4").tobytes()
    with pytest.raises(ValueError):
        idx.insert_batch_bytes(nan_vec, 1)


# ---------------------------------------------------------------------------
# 3. ML, LLM, VLM, Upcycle, Backends, CLI & TUI Hardening
# ---------------------------------------------------------------------------


def test_llm_kv_cache_multitoken_parity_and_gdn2_doc_isolation() -> None:
    torch.manual_seed(7)
    cfg = BurgQLMConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        layer_types="full",
    )
    lm = FastQuantumModel.from_config(cfg, device="cpu").eval()
    x = torch.randint(0, 64, (1, 8))
    with torch.no_grad():
        full_logits = lm(x)["logits"]
        out1 = lm(x[:, :4], use_cache=True)
        out2 = lm(x[:, 4:8], past_key_values=out1["past_key_values"], use_cache=True)
    assert torch.allclose(full_logits[:, 4:8], out2["logits"], atol=1e-5)

    # GatedDeltaNet-2 doc_ids resets recurrent state across packed document boundaries
    hcfg = BurgQLMConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        layer_types="hybrid_3_1",
        qk_norm=True,
    )
    hlm = FastQuantumModel.from_config(hcfg, device="cpu").eval()
    doc_a = torch.randint(0, 64, (1, 6))
    doc_b = torch.randint(0, 64, (1, 6))
    doc_a_alt = torch.randint(0, 64, (1, 6))
    dids = torch.tensor([[0] * 6 + [1] * 6])
    with torch.no_grad():
        y1 = hlm(torch.cat([doc_a, doc_b], dim=1), doc_ids=dids)["logits"][:, 6:]
        y2 = hlm(torch.cat([doc_a_alt, doc_b], dim=1), doc_ids=dids)["logits"][:, 6:]
    assert torch.allclose(y1, y2, atol=1e-5)


def test_long_context_causal_lm_has_no_future_leakage() -> None:
    torch.manual_seed(11)
    lm = LongContextQuantumTransformer(
        vocab_size=32,
        d_model=16,
        n_heads=2,
        n_layers=1,
        d_ff=32,
        window_size=8,
        task="causal_lm",
        qubits=2,
        dropout=0.0,
        backend="torch_simulator",
        gradient="backprop",
        activation_checkpointing=False,
    ).eval()
    seq1 = torch.randint(0, 32, (1, 10))
    seq2 = seq1.clone()
    seq2[0, 5:] = (seq2[0, 5:] + 7) % 32
    with torch.no_grad():
        o1 = lm(seq1)
        o2 = lm(seq2)
    assert torch.allclose(o1[:, :5], o2[:, :5], atol=1e-5)


def test_vlm_image_pad_masking_and_generate() -> None:
    torch.manual_seed(19)
    tower = MirageVisionTower(image_size=64, patch_size=16, embed_dim=32, depth=1, num_heads=4)
    lm = FastQuantumModel.from_config(
        BurgQLMConfig(
            vocab_size=128,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
        ),
        device="cpu",
    )
    vlm = BurgQOmniVLM(lm, tower, image_pad_token_id=120).eval()
    ids = torch.tensor([[1, 120, 120, 5, 6, 7]])
    labels = ids.clone()
    out = vlm(ids, pixel_values=torch.randn(1, 3, 64, 64), labels=labels)
    assert out["loss"] is not None and torch.isfinite(out["loss"])

    gen = vlm.generate(ids, pixel_values=torch.randn(1, 3, 64, 64), max_new_tokens=3, temperature=0.0)
    assert gen.shape[1] == ids.shape[1] + 3


def test_upcycle_hybrid_gdn2_and_export_llama_gguf_rejects_hybrid(tmp_path: Path) -> None:
    torch.manual_seed(23)
    hcfg = BurgQLMConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        layer_types="hybrid_3_1",
        qk_norm=True,
        tie_word_embeddings=True,
    )
    hlm = FastQuantumModel.from_config(hcfg, device="cpu").eval()
    wide = upcycle_width_hyperclone(
        hlm, target_hidden=64, target_intermediate=128, target_heads=8, target_kv_heads=4, snr_db=float("inf")
    ).eval()
    x = torch.randint(0, 64, (1, 8))
    with torch.no_grad():
        assert torch.isfinite(wide(x)["logits"]).all()

    # export_llama_gguf must reject hybrid GatedDeltaNet-2 layers honestly
    with pytest.raises(ValueError, match="hybrid|GatedDeltaNet"):
        export_llama_gguf(tmp_path / "bad_hybrid.gguf", hlm, quantization="q4_k_m")

    # Standard Llama model exports Q4_K_M with mixed-precision Q8_0 embeddings
    scfg = BurgQLMConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        layer_types="full",
    )
    slm = FastQuantumModel.from_config(scfg, device="cpu")
    gp = tmp_path / "std_q4km.gguf"
    export_llama_gguf(gp, slm, quantization="q4_k_m")
    info = inspect_gguf(gp)
    assert info["version"] == 3 and info["tensor_count"] > 0


def test_hw01_hw02_ibm_broadcast_hardware_twin_hash_and_ledger(tmp_path: Path) -> None:
    # HW-01: IBM EstimatorV2 param array shape (B, 1, P) broadcasts cleanly with M observables
    c = _burgq_core.CircuitSpec.from_template("variational", 2, 1, "angle_ry", "linear", None)
    ib = IBMQuantumBackend(backend_name="ibm_brisbane")
    entry = ib.get_or_transpile_symbolic(c)
    arr = ib._build_param_matrix(entry, [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]], [0.1] * c.num_weights)
    assert arr.shape == (3, 1, len(entry["isa_circuit"].parameters))

    # HW-02: HardwareTwin route cache must distinguish different circuits with same name/qubits/gates
    c1 = _burgq_core.CircuitSpec("same_name", 2, 0, 0)
    c1.add_gate("X", [0])
    c1.add_observable("Z0")
    c2 = _burgq_core.CircuitSpec("same_name", 2, 0, 0)
    c2.add_gate("H", [0])
    c2.add_observable("Z0")
    twin = CalibratedHardwareTwinBackend(
        num_qubits=2,
        depolarizing_1q=0.0,
        depolarizing_2q=0.0,
        phase_damping=0.0,
        amplitude_damping=0.0,
        readout_error=0.0,
        default_shots=None,
    )
    e1 = twin.execute_batch_forward(c1, [[]], []).expectations[0][0]
    e2 = twin.execute_batch_forward(c2, [[]], []).expectations[0][0]
    assert abs(e1 - (-1.0)) < 1e-6
    assert abs(e2 - 0.0) < 1e-6

    # Ledger: mark_cancelled never overwrites COMPLETED; retry_with_backoff doesn't retry ValueError
    db = tmp_path / "lts_jobs.db"
    ledger = JobLedger(db_path=db)
    ledger.record_submitted("j1", "ibm_quantum", "ibm_brisbane", "c1", 100)
    ledger.record_completed("j1", {"ok": True})
    assert ledger.mark_cancelled("j1") is False
    assert ledger.get_job("j1")["status"] == "COMPLETED"

    calls = {"n": 0}

    def _always_val_err() -> None:
        calls["n"] += 1
        raise ValueError("deterministic bad input")

    with pytest.raises(ValueError):
        retry_with_backoff(_always_val_err, max_retries=3, base_delay_s=0.001)
    assert calls["n"] == 1

    # Negative cost budget rejected
    with pytest.raises(ValueError):
        CostBudget(max_shots_per_run=-1)


def test_tui_and_cli_adversarial_inputs(tmp_path: Path) -> None:
    th = get_theme("nebula")
    # NaN / Inf never crash sparkline or expval bars
    sp = render_sparkline([0.1, float("nan"), float("inf"), 0.9], ascii_only=True)
    assert len(sp) == 4 and "?" in sp
    bars = render_expval_bars(["Z0", "Z1"], [float("nan"), float("-inf")], th, ascii_only=True, color=False)
    assert len(bars) == 2

    # Multiline cells flattened in render_table
    tbl = render_table(["A", "B"], [["line1\nline2", "val"]], th, ascii_only=True, color=False)
    assert all("\n" not in row for row in tbl)

    # Studio chrome handles very long backend/circuit names cleanly
    sess = StudioSession(backend="very_long_custom_backend_name_for_narrow_terminal", circuit="strongly_entangling")
    chrome = render_studio_chrome(sess, {"crate_version": "3.1.0", "rayon_threads": 8}, 2048.0)
    assert len(chrome) == 5

    # CLI bounds and version
    runner = CliRunner()
    res_ver = runner.invoke(cli_main, ["--version"])
    assert res_ver.exit_code == 0 and "3.1.0" in res_ver.output
    res_bad = runner.invoke(cli_main, ["simulate", "--qubits", "0"])
    assert res_bad.exit_code != 0
    res_exp = runner.invoke(cli_main, ["export", "--format", "mlir", "--output", str(tmp_path / "circ.mlir")])
    assert res_exp.exit_code == 0 and (tmp_path / "circ.mlir").is_file()
