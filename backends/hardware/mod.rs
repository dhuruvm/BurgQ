use burgq_core::{BurgQCoreError, CircuitSpec};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BackendCapabilities {
    pub name: String,
    pub provider: String,
    pub max_qubits: usize,
    pub supports_statevector: bool,
    pub supports_shots: bool,
    pub supports_noise: bool,
    pub supports_adjoint: bool,
    pub supports_parameter_shift: bool,
    pub is_hardware: bool,
    pub target_profile: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HardwareJobEnvelope {
    pub backend_name: String,
    pub provider: String,
    pub target_profile: String,
    pub num_qubits: usize,
    pub shots: usize,
    pub circuit_depth: usize,
    pub two_qubit_gates: usize,
    pub openqasm3: Option<String>,
    pub qir_entry_point: String,
    pub observables: Vec<String>,
}

/// Check whether every two-qubit gate in `circuit` directly matches the undirected edges
/// of a hardware device coupling map. Returns list of non-adjacent edges needing SWAP routing.
pub fn validate_coupling_map(
    circuit: &CircuitSpec,
    coupling_map: &[(usize, usize)],
) -> Result<Vec<(usize, usize)>, BurgQCoreError> {
    circuit.validate()?;
    let mut allowed = BTreeSet::new();
    for &(u, v) in coupling_map {
        allowed.insert((u.min(v), u.max(v)));
    }
    let mut missing = Vec::new();
    for (u, v) in circuit.interaction_pairs() {
        if !allowed.contains(&(u, v)) {
            missing.push((u, v));
        }
    }
    Ok(missing)
}
