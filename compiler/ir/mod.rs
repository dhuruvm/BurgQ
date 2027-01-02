use burgq_core::{CircuitSpec, ParamExpr};
use burgq_graph::{HybridGraph, NodeKind};
use serde::{Deserialize, Serialize};
use std::fmt::Write;

/// BURG Q Hybrid Intermediate Representation (BHIR).
/// Unifies classical DAG structure, quantum circuit definitions, and backend metadata.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BhirModule {
    pub version: String,
    pub name: String,
    pub graph: HybridGraph,
    pub circuits: Vec<CircuitSpec>,
    pub gradient_method: String,
    pub target_backend: String,
}

impl BhirModule {
    pub fn from_circuit(
        circuit: CircuitSpec,
        gradient_method: impl Into<String>,
        target_backend: impl Into<String>,
    ) -> Self {
        let mut graph = HybridGraph::new(&circuit.name);
        let n_in = graph.add_node(
            "input",
            NodeKind::Input {
                shape: vec![-1, circuit.num_inputs as isize],
            },
        );
        let n_q = graph.add_node(
            &circuit.name,
            NodeKind::QuantumKernel {
                circuit_name: circuit.name.clone(),
                num_qubits: circuit.num_qubits,
                num_inputs: circuit.num_inputs,
                num_weights: circuit.num_weights,
                num_observables: circuit.observables.len(),
            },
        );
        let n_out = graph.add_node("output", NodeKind::Output);
        let _ = graph.add_edge(n_in, n_q, vec![-1, circuit.num_inputs as isize]);
        let _ = graph.add_edge(n_q, n_out, vec![-1, circuit.observables.len() as isize]);
        Self {
            version: "0.1.0".into(),
            name: circuit.name.clone(),
            graph,
            circuits: vec![circuit],
            gradient_method: gradient_method.into(),
            target_backend: target_backend.into(),
        }
    }

    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(self).unwrap_or_else(|_| "{}".into())
    }
}

/// Emit a textual MLIR representation using the `burgq` hybrid dialect.
pub fn emit_mlir(module: &BhirModule) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "// BURG Q Hybrid IR (BHIR v{}) -> MLIR dialect textual form", module.version);
    let _ = writeln!(out, "builtin.module @{} attributes {{", sanitize_ident(&module.name));
    let _ = writeln!(out, "  burgq.gradient = \"{}\",", escape_mlir_string(&module.gradient_method));
    let _ = writeln!(out, "  burgq.backend = \"{}\"", escape_mlir_string(&module.target_backend));
    let _ = writeln!(out, "}} {{");

    for (ci, circuit) in module.circuits.iter().enumerate() {
        let _ = writeln!(
            out,
            "  func.func @quantum_kernel_{}_{}(%x: tensor<{}xf64>, %theta: tensor<{}xf64>) -> tensor<{}xf64> {{",
            ci,
            sanitize_ident(&circuit.name),
            circuit.num_inputs,
            circuit.num_weights,
            circuit.observables.len()
        );
        let _ = writeln!(
            out,
            "    %q = \"burgq.qalloc\"() {{num_qubits = {} : i64}} : () -> !burgq.qreg<{}>",
            circuit.num_qubits, circuit.num_qubits
        );
        for gate in &circuit.gates {
            let param_attr = match gate.param {
                None => String::new(),
                Some(ParamExpr::Constant(c)) => format!(", angle = {c:.8} : f64"),
                Some(ParamExpr::Input { index, scale, offset }) => {
                    format!(", param = \"x[{index}]*{scale:.4}+{offset:.4}\"")
                }
                Some(ParamExpr::Weight { index, scale, offset }) => {
                    format!(", param = \"theta[{index}]*{scale:.4}+{offset:.4}\"")
                }
            };
            let _ = writeln!(
                out,
                "    \"burgq.gate\"(%q) {{op = \"{}\", qubits = {:?}{}}} : (!burgq.qreg<{}>) -> ()",
                gate.kind.name(),
                gate.qubits,
                param_attr,
                circuit.num_qubits
            );
        }
        let obs_labels: Vec<String> = circuit
            .observables
            .iter()
            .map(|o| format!("\"{}\"", escape_mlir_string(&o.name)))
            .collect();
        let _ = writeln!(
            out,
            "    %z = \"burgq.measure_expval\"(%q) {{observables = [{}]}} : (!burgq.qreg<{}>) -> tensor<{}xf64>",
            obs_labels.join(", "),
            circuit.num_qubits,
            circuit.observables.len()
        );
        let _ = writeln!(out, "    return %z : tensor<{}xf64>", circuit.observables.len());
        let _ = writeln!(out, "  }}");
    }

    let summary = module.graph.parameter_summary();
    let _ = writeln!(
        out,
        "  // Graph nodes: {}, classical_params: {}, quantum_params: {}",
        module.graph.nodes.len(),
        summary.classical_params,
        summary.quantum_params
    );
    let _ = writeln!(out, "}}");
    out
}

fn sanitize_ident(s: &str) -> String {
    let cleaned: String = s
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '_' { c } else { '_' })
        .collect();
    if cleaned.is_empty() {
        "burgq_module".to_string()
    } else {
        cleaned
    }
}

fn escape_mlir_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\0' => out.push_str("\\00"),
            c if c.is_control() => {}
            c => out.push(c),
        }
    }
    out
}
