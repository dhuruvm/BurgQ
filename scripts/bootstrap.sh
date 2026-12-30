#!/usr/bin/env bash
set -euo pipefail

PROFILE="${1:-all}"
PY_VER="${PYTHON_VERSION:-3.13}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="${BURG_Q_VENV:-$REPO_ROOT/.venv}"

export UV_LINK_MODE=hardlink

if command -v uv >/dev/null 2>&1; then
  if [ ! -x "$VENV_DIR/bin/python" ]; then
    uv venv --python "$PY_VER" "$VENV_DIR"
  fi
  if [ "$PROFILE" = "minimal" ]; then
    uv pip install --python "$VENV_DIR/bin/python" --no-compile maturin pytest numpy pyyaml click torch
  else
    uv pip install --python "$VENV_DIR/bin/python" --no-compile maturin pytest numpy scipy scikit-learn pyyaml click torch qdk qsharp qiskit qiskit-ibm-runtime qiskit-qasm3-import
  fi
else
  python3 -m venv "$VENV_DIR"
  if [ "$PROFILE" = "minimal" ]; then
    "$VENV_DIR/bin/pip" install --upgrade pip maturin pytest numpy pyyaml click torch
  else
    "$VENV_DIR/bin/pip" install --upgrade pip maturin pytest numpy scipy scikit-learn pyyaml click torch qdk qsharp qiskit qiskit-ibm-runtime qiskit-qasm3-import
  fi
fi

export VIRTUAL_ENV="$VENV_DIR"
cd "$REPO_ROOT"
"$VENV_DIR/bin/maturin" develop --release
echo "[BURG Q] Ready! Run: $VENV_DIR/bin/burgq doctor"
