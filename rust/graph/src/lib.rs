use burgq_core::BurgQCoreError;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, VecDeque};

pub type NodeId = usize;

/// Kind of computation node in a BURG Q hybrid graph.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum NodeKind {
    Input {
        shape: Vec<isize>,
    },
    ClassicalLinear {
        in_features: usize,
        out_features: usize,
        bias: bool,
    },
    ClassicalActivation {
        activation: String,
    },
    ClassicalCustom {
        module_type: String,
        num_params: usize,
        output_shape: Vec<isize>,
    },
    QuantumKernel {
        circuit_name: String,
        num_qubits: usize,
        num_inputs: usize,
        num_weights: usize,
        num_observables: usize,
    },
    Concat {
        dim: isize,
    },
    ResidualAdd,
    Output,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GraphNode {
    pub id: NodeId,
    pub name: String,
    pub kind: NodeKind,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TensorEdge {
    pub src: NodeId,
    pub dst: NodeId,
    pub shape: Vec<isize>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ParameterSummary {
    pub classical_params: usize,
    pub quantum_params: usize,
    pub total_params: usize,
    pub quantum_nodes: usize,
    pub classical_nodes: usize,
}

/// Directed Acyclic Graph representing a hybrid quantum-classical model.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct HybridGraph {
    pub name: String,
    pub nodes: Vec<GraphNode>,
    pub edges: Vec<TensorEdge>,
}

impl HybridGraph {
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            nodes: Vec::new(),
            edges: Vec::new(),
        }
    }

    pub fn add_node(&mut self, name: impl Into<String>, kind: NodeKind) -> NodeId {
        let id = self.nodes.len();
        self.nodes.push(GraphNode {
            id,
            name: name.into(),
            kind,
        });
        id
    }

    pub fn add_edge(
        &mut self,
        src: NodeId,
        dst: NodeId,
        shape: Vec<isize>,
    ) -> Result<(), BurgQCoreError> {
        if src >= self.nodes.len() || dst >= self.nodes.len() {
            return Err(BurgQCoreError::GraphError(format!(
                "Edge ({src} -> {dst}) references non-existent node (node count = {})",
                self.nodes.len()
            )));
        }
        self.edges.push(TensorEdge { src, dst, shape });
        Ok(())
    }

    /// Compute a deterministic topological ordering using Kahn's algorithm.
    /// Returns an error if the graph contains a cycle.
    pub fn topological_order(&self) -> Result<Vec<NodeId>, BurgQCoreError> {
        let n = self.nodes.len();
        let mut indegree = vec![0usize; n];
        let mut adj: Vec<Vec<NodeId>> = vec![Vec::new(); n];
        for e in &self.edges {
            if e.src >= n || e.dst >= n {
                return Err(BurgQCoreError::GraphError(
                    "Edge references out-of-range node id".into(),
                ));
            }
            adj[e.src].push(e.dst);
            indegree[e.dst] += 1;
        }
        let mut queue: VecDeque<NodeId> = indegree
            .iter()
            .enumerate()
            .filter_map(|(id, &deg)| if deg == 0 { Some(id) } else { None })
            .collect();
        let mut order = Vec::with_capacity(n);
        while let Some(u) = queue.pop_front() {
            order.push(u);
            for &v in &adj[u] {
                indegree[v] -= 1;
                if indegree[v] == 0 {
                    queue.push_back(v);
                }
            }
        }
        if order.len() != n {
            return Err(BurgQCoreError::GraphError(
                "Hybrid computational graph contains a cycle".into(),
            ));
        }
        Ok(order)
    }

    /// Validate DAG acyclicity and last-dimension shape contracts across edges.
    pub fn validate_shapes(&self) -> Result<(), BurgQCoreError> {
        let _order = self.topological_order()?;
        let mut incoming: BTreeMap<NodeId, Vec<&TensorEdge>> = BTreeMap::new();
        for e in &self.edges {
            incoming.entry(e.dst).or_default().push(e);
        }
        for node in &self.nodes {
            let ins = incoming.get(&node.id).cloned().unwrap_or_default();
            match &node.kind {
                NodeKind::ClassicalLinear { in_features, .. } => {
                    if let Some(edge) = ins.first() {
                        if let Some(&last) = edge.shape.last() {
                            if last > 0 && last as usize != *in_features {
                                return Err(BurgQCoreError::ShapeMismatch(format!(
                                    "Node '{}' expects in_features={}, got incoming dim={}",
                                    node.name, in_features, last
                                )));
                            }
                        }
                    }
                }
                NodeKind::QuantumKernel { num_inputs, .. } => {
                    if let Some(edge) = ins.first() {
                        if let Some(&last) = edge.shape.last() {
                            if last > 0 && last as usize != *num_inputs {
                                return Err(BurgQCoreError::ShapeMismatch(format!(
                                    "Quantum node '{}' expects {} inputs, got incoming dim={}",
                                    node.name, num_inputs, last
                                )));
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        Ok(())
    }

    pub fn parameter_summary(&self) -> ParameterSummary {
        let mut classical_params = 0usize;
        let mut quantum_params = 0usize;
        let mut quantum_nodes = 0usize;
        let mut classical_nodes = 0usize;
        for node in &self.nodes {
            match &node.kind {
                NodeKind::ClassicalLinear {
                    in_features,
                    out_features,
                    bias,
                } => {
                    let w = in_features.saturating_mul(*out_features);
                    let b = if *bias { *out_features } else { 0 };
                    classical_params = classical_params.saturating_add(w.saturating_add(b));
                    classical_nodes += 1;
                }
                NodeKind::ClassicalCustom { num_params, .. } => {
                    classical_params = classical_params.saturating_add(*num_params);
                    classical_nodes += 1;
                }
                NodeKind::QuantumKernel { num_weights, .. } => {
                    quantum_params = quantum_params.saturating_add(*num_weights);
                    quantum_nodes += 1;
                }
                _ => {}
            }
        }
        ParameterSummary {
            classical_params,
            quantum_params,
            total_params: classical_params.saturating_add(quantum_params),
            quantum_nodes,
            classical_nodes,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_graph_topological_and_params() {
        let mut g = HybridGraph::new("demo");
        let n0 = g.add_node("x", NodeKind::Input { shape: vec![-1, 4] });
        let n1 = g.add_node(
            "fc1",
            NodeKind::ClassicalLinear {
                in_features: 4,
                out_features: 4,
                bias: true,
            },
        );
        let n2 = g.add_node(
            "q0",
            NodeKind::QuantumKernel {
                circuit_name: "variational".into(),
                num_qubits: 4,
                num_inputs: 4,
                num_weights: 8,
                num_observables: 4,
            },
        );
        let n3 = g.add_node(
            "out",
            NodeKind::ClassicalLinear {
                in_features: 4,
                out_features: 2,
                bias: true,
            },
        );
        g.add_edge(n0, n1, vec![-1, 4]).unwrap();
        g.add_edge(n1, n2, vec![-1, 4]).unwrap();
        g.add_edge(n2, n3, vec![-1, 4]).unwrap();
        assert_eq!(g.topological_order().unwrap(), vec![0, 1, 2, 3]);
        assert!(g.validate_shapes().is_ok());
        let p = g.parameter_summary();
        assert_eq!(p.classical_params, 20 + 10);
        assert_eq!(p.quantum_params, 8);
        assert_eq!(p.total_params, 38);
    }

    #[test]
    fn test_graph_detects_cycle() {
        let mut g = HybridGraph::new("cyclic");
        let a = g.add_node("a", NodeKind::ResidualAdd);
        let b = g.add_node("b", NodeKind::ResidualAdd);
        g.add_edge(a, b, vec![-1, 4]).unwrap();
        g.add_edge(b, a, vec![-1, 4]).unwrap();
        assert!(g.topological_order().is_err());
    }
}
