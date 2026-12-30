"""Verify the entire Rust workspace passes `cargo test --workspace`."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path


def test_rust_workspace_cargo_tests() -> None:
    root = Path(__file__).resolve().parents[2]
    tc = Path.home() / ".rustup" / "toolchains" / "stable-x86_64-pc-windows-msvc" / "bin"
    env = os.environ.copy()
    if tc.is_dir():
        env["PATH"] = f"{tc};{env.get('PATH', '')}"
        env["RUSTC"] = str(tc / "rustc.exe")
    cargo_exe = str(tc / "cargo.exe") if (tc / "cargo.exe").is_file() else "cargo"
    cmd = [cargo_exe, "test", "--workspace"]
    if (root / "target" / "release").is_dir():
        cmd.append("--release")
    proc = subprocess.run(
        cmd,
        cwd=str(root),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"cargo test failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
