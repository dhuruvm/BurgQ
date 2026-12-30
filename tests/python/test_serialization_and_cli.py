"""Tests for SHA-256 verified checkpoints and the `burgq` CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from click.testing import CliRunner

import burgq as bq
from burgq.cli import main
from burgq.errors import CheckpointIntegrityError
from burgq.training.checkpoints import inspect_checkpoint, load_checkpoint, save_checkpoint


def test_checkpoint_save_restore_and_tamper_detection(tmp_path: Path) -> None:
    ckpt_path = tmp_path / "model.bqckpt"
    m1 = bq.HybridModel(
        classical=bq.layers.Dense(4, in_features=2, activation="tanh"),
        quantum=bq.layers.QuantumLayer(qubits=2, circuit="variational", n_layers=1, in_features=4, seed=42),
        output=bq.layers.Dense(2, in_features=2),
    )
    x = torch.tensor([[0.3, -0.4], [0.1, 0.8]])
    y1 = m1(x).detach()
    digest = save_checkpoint(ckpt_path, m1, epoch=5, metrics={"loss": 0.123})
    assert len(digest) == 64

    info = inspect_checkpoint(ckpt_path)
    assert info["sha256"] == digest
    assert info["metadata"]["epoch"] == 5

    m2 = bq.HybridModel(
        classical=bq.layers.Dense(4, in_features=2, activation="tanh"),
        quantum=bq.layers.QuantumLayer(qubits=2, circuit="variational", n_layers=1, in_features=4, seed=99),
        output=bq.layers.Dense(2, in_features=2),
    )
    load_checkpoint(ckpt_path, m2)
    y2 = m2(x).detach()
    assert torch.allclose(y1, y2, atol=1e-7)

    # Corrupt one byte
    raw = bytearray(ckpt_path.read_bytes())
    raw[-1] ^= 0xFF
    ckpt_path.write_bytes(bytes(raw))
    with pytest.raises(CheckpointIntegrityError):
        load_checkpoint(ckpt_path, m2)


def test_cli_core_commands() -> None:
    runner = CliRunner()
    r_info = runner.invoke(main, ["info", "--json-out"])
    assert r_info.exit_code == 0, r_info.output
    data = json.loads(r_info.output)
    assert data["framework"] == "BURG Q"

    r_doc = runner.invoke(main, ["doctor", "--json-out"])
    assert r_doc.exit_code == 0, r_doc.output
    assert json.loads(r_doc.output)["healthy"] is True

    r_cmp = runner.invoke(main, ["compile", "--qubits", "2", "--layers", "1", "--format", "mlir"])
    assert r_cmp.exit_code == 0, r_cmp.output
    assert "burgq.qalloc" in r_cmp.output

    r_vg = runner.invoke(main, ["verify-gradients", "--qubits", "2", "--circuit", "variational"])
    assert r_vg.exit_code == 0, r_vg.output
    assert json.loads(r_vg.output)["passed"] is True

    r_qir = runner.invoke(main, ["qir", "--qubits", "2", "--circuit", "variational"])
    assert r_qir.exit_code == 0, r_qir.output
    assert "__quantum__qis__" in r_qir.output
