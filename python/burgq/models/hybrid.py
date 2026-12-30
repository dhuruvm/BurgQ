"""Hybrid quantum-classical model containers backed by Rust HybridGraph & BHIR."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
import torch.nn as nn

from burgq import _burgq_core
from burgq.layers.quantum import QuantumLayer


class HybridModel(nn.Module):
    """Composable hybrid quantum-classical model.

    Supports both Section 3.1 named stage syntax:
        HybridModel(
            classical=bq.layers.Dense(16),
            quantum=bq.layers.QuantumLayer(qubits=4, circuit="variational_layer"),
            output=bq.layers.Dense(2),
        )
    and general ordered layer sequences:
        HybridModel(layers=[...])
    """

    def __init__(
        self,
        *,
        classical: nn.Module | None = None,
        quantum: nn.Module | None = None,
        output: nn.Module | None = None,
        layers: Sequence[nn.Module] | None = None,
        name: str = "hybrid_model",
    ) -> None:
        super().__init__()
        self.name = name
        if layers is not None:
            if any(m is not None for m in (classical, quantum, output)):
                raise ValueError("Specify either `layers=[...]` or `classical/quantum/output`, not both.")
            self.stages = nn.ModuleList(list(layers))
        else:
            stage_list: list[nn.Module] = []
            if classical is not None:
                stage_list.append(classical)
            if quantum is not None:
                stage_list.append(quantum)
            if output is not None:
                stage_list.append(output)
            if not stage_list:
                raise ValueError("HybridModel requires at least one layer.")
            self.stages = nn.ModuleList(stage_list)
        self._compiled_graph: _burgq_core.HybridGraph | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for stage in self.stages:
            h = stage(h)
        return h

    def quantum_layers(self) -> list[QuantumLayer]:
        return [m for m in self.modules() if isinstance(m, QuantumLayer)]

    def compile(self, sample_input: torch.Tensor) -> _burgq_core.HybridGraph:
        """Materialize lazy layers and build a validated Rust HybridGraph."""
        was_training = self.training
        self.eval()
        with torch.no_grad():
            h = sample_input
            graph = _burgq_core.HybridGraph(self.name)
            prev_id = graph.add_input_node("input", [-1] + list(h.shape[1:]))
            for idx, stage in enumerate(self.stages):
                h_next = stage(h)
                if isinstance(stage, QuantumLayer):
                    node_id = graph.add_quantum_node(
                        f"quantum_{idx}",
                        stage.circuit_name,
                        stage.num_qubits,
                        stage.num_inputs,
                        stage.num_weights,
                        stage.out_features,
                    )
                else:
                    n_params = sum(p.numel() for p in stage.parameters() if p.requires_grad)
                    node_id = graph.add_custom_classical_node(
                        f"classical_{idx}_{stage.__class__.__name__}",
                        stage.__class__.__name__,
                        n_params,
                        [-1] + list(h_next.shape[1:]),
                    )
                graph.add_edge(prev_id, node_id, [-1] + list(h.shape[1:]))
                prev_id = node_id
                h = h_next
            out_id = graph.add_output_node("output")
            graph.add_edge(prev_id, out_id, [-1] + list(h.shape[1:]))
            graph.validate_shapes()
            self._compiled_graph = graph
        if was_training:
            self.train()
        return graph

    def parameter_summary(self) -> dict[str, Any]:
        q_param_ids = {id(ql.weights) for ql in self.quantum_layers()}
        classical_params = 0
        quantum_params = 0
        for p in self.parameters():
            if not p.requires_grad:
                continue
            try:
                numel = int(p.numel())
            except ValueError:
                continue
            if id(p) in q_param_ids:
                quantum_params += numel
            else:
                classical_params += numel
        return {
            "classical_params": classical_params,
            "quantum_params": quantum_params,
            "total_params": classical_params + quantum_params,
            "quantum_layers": len(q_param_ids),
        }

    def export_graph_json(self) -> str:
        if self._compiled_graph is None:
            raise RuntimeError("Call model.compile(sample_input) before exporting graph JSON.")
        return self._compiled_graph.to_json()

    def export_mlir(self) -> str:
        parts = [f"// HybridModel '{self.name}' ({len(self.quantum_layers())} quantum layer(s))"]
        for i, ql in enumerate(self.quantum_layers()):
            parts.append(f"// --- QuantumLayer {i} ---")
            parts.append(ql.export_mlir())
        return "\n".join(parts)

    def export_openqasm3(self) -> list[str]:
        return [ql.export_openqasm3() for ql in self.quantum_layers()]

    def export_qir(self, target_profile: str = "base") -> list[str]:
        return [ql.export_qir(target_profile=target_profile) for ql in self.quantum_layers()]


class HybridSequential(HybridModel):
    """Sequential hybrid model convenience wrapper."""

    def __init__(self, *layers: nn.Module, name: str = "hybrid_sequential") -> None:
        super().__init__(layers=list(layers), name=name)
