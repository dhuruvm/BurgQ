"""BURG Q core configuration, deterministic seeding, and provenance tracking."""

from __future__ import annotations

import dataclasses
import datetime
import json
import os
import platform
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np


def seed_everything(seed: int = 42, deterministic_torch: bool = True) -> int:
    """Seed Python, NumPy, and (when installed) PyTorch RNGs deterministically.

    Note: Rust and Q# backends accept explicit per-execution integer seeds derived
    from the model/trainer seed so parallel execution stays reproducible.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed % (2**32))
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if deterministic_torch:
            try:
                torch.use_deterministic_algorithms(True, warn_only=True)
            except Exception:
                pass
    except ImportError:
        pass
    return int(seed)


def find_qsharp_project_root() -> Path:
    """Locate the Q# project root directory in both editable and installed layouts."""
    candidates = [
        Path(__file__).resolve().parent / "_qsharp",
        Path(__file__).resolve().parents[2] / "qsharp",
        Path.cwd() / "qsharp",
    ]
    for path in candidates:
        if (path / "qsharp.json").is_file():
            return path
    raise FileNotFoundError(
        "Unable to locate BURG Q Q# project directory containing qsharp.json. "
        f"Searched: {[str(p) for p in candidates]}"
    )


@dataclasses.dataclass
class ExperimentConfig:
    """Reproducible experiment configuration saved alongside checkpoints and benchmarks."""

    name: str = "burgq_experiment"
    seed: int = 42
    backend: str = "rust_simulator"
    gradient_method: str = "auto"
    shots: int | None = None
    epochs: int = 20
    batch_size: int = 32
    learning_rate: float = 0.01
    quantum_learning_rate: float | None = None
    optimizer: str = "adam"
    weight_decay: float = 0.0
    gradient_clip: float | None = 1.0
    notes: str = ""
    extra: dict[str, Any] = dataclasses.field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ExperimentConfig:
        valid_fields = {f.name for f in dataclasses.fields(cls)}
        known = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**known)


@dataclasses.dataclass
class ProvenanceRecord:
    """Environment and library version snapshot for scientific reproducibility."""

    timestamp_utc: str
    python_version: str
    platform: str
    processor: str
    seed: int
    packages: dict[str, str]
    rust_core: dict[str, Any]

    @classmethod
    def capture(cls, seed: int = 42) -> ProvenanceRecord:
        from burgq import _burgq_core

        pkg_versions: dict[str, str] = {}
        dist_names = {
            "sklearn": "scikit-learn",
            "qiskit_ibm_runtime": "qiskit-ibm-runtime",
        }
        for mod_name in ("numpy", "scipy", "sklearn", "torch", "qdk", "qiskit", "qiskit_ibm_runtime"):
            try:
                import importlib.metadata

                pkg_versions[mod_name] = importlib.metadata.version(
                    dist_names.get(mod_name, mod_name)
                )
            except Exception:
                try:
                    mod = __import__(mod_name)
                    pkg_versions[mod_name] = str(getattr(mod, "__version__", "unknown"))
                except Exception:
                    pkg_versions[mod_name] = "not-installed"

        try:
            rust_info = dict(_burgq_core.rust_core_info())
        except Exception as exc:
            rust_info = {"error": str(exc)}

        return cls(
            timestamp_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            python_version=sys.version.split()[0],
            platform=platform.platform(),
            processor=platform.processor() or platform.machine(),
            seed=seed,
            packages=pkg_versions,
            rust_core=rust_info,
        )

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)
