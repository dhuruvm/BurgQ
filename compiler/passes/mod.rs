use burgq_core::{BurgQCoreError, CircuitSpec, GateKind, GateOp, ParamExpr};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BarrenPlateauRisk {
    Low,
    Moderate,
    High,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ValidationReport {
    pub compatible: bool,
    pub circuit_depth: usize,
    pub one_qubit_gates: usize,
    pub two_qubit_gates: usize,
    pub total_gates: usize,
    pub num_observables: usize,
    pub max_observable_locality: usize,
    pub qwc_groups: usize,
    pub interaction_pairs: Vec<(usize, usize)>,
    pub barren_plateau_risk: BarrenPlateauRisk,
    pub warnings: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OptimizationStats {
    pub original_gates: usize,
    pub optimized_gates: usize,
    pub cancelled_gates: usize,
    pub merged_rotations: usize,
    pub dropped_identity_rotations: usize,
    pub original_depth: usize,
    pub optimized_depth: usize,
}

/// Validate circuit, gradient method, shot mode, noise, and backend capability compatibility.
pub fn validate_compatibility(
    circuit: &CircuitSpec,
    gradient_method: &str,
    shots: Option<usize>,
    has_noise: bool,
    backend_kind: &str,
    max_qubits: usize,
) -> Result<ValidationReport, BurgQCoreError> {
    circuit.validate()?;
    if circuit.num_qubits > max_qubits {
        return Err(BurgQCoreError::IncompatibleConfiguration(format!(
            "Circuit requires {} qubits, exceeding backend '{}' limit of {} qubits",
            circuit.num_qubits, backend_kind, max_qubits
        )));
    }
    let gm = gradient_method.to_ascii_lowercase();
    let bk = backend_kind.to_ascii_lowercase();

    if gm == "adjoint" {
        if shots.is_some() {
            return Err(BurgQCoreError::IncompatibleConfiguration(
                "Adjoint differentiation requires exact statevector simulation (shots=None). Use 'parameter_shift', 'spsa', or 'finite_diff' for shot-based execution.".into(),
            ));
        }
        if has_noise {
            return Err(BurgQCoreError::IncompatibleConfiguration(
                "Adjoint differentiation is incompatible with noisy simulation. Use 'parameter_shift' or 'spsa'.".into(),
            ));
        }
        if bk != "rust_simulator" && bk != "auto" {
            return Err(BurgQCoreError::IncompatibleConfiguration(format!(
                "Adjoint differentiation is only supported on 'rust_simulator', not '{backend_kind}'. Use 'parameter_shift' or 'spsa'."
            )));
        }
    }

    let depth = circuit.depth();
    let one_q = circuit.one_qubit_gate_count();
    let two_q = circuit.two_qubit_gate_count();
    let max_loc = circuit.observables.iter().map(|o| o.max_locality()).max().unwrap_or(0);
    let qwc_groups = circuit.qwc_measurement_groups().len();
    let mut warnings = Vec::new();

    if gm == "parameter_shift" {
        let non_shiftable = circuit
            .gates
            .iter()
            .filter(|g| g.kind.is_parameterized() && !g.kind.is_two_term_shift() && !g.kind.is_controlled_rotation())
            .count();
        if non_shiftable > 0 {
            return Err(BurgQCoreError::IncompatibleConfiguration(format!(
                "Circuit contains {non_shiftable} gate(s) unsupported by parameter-shift"
            )));
        }
    }

    let bp_risk = if circuit.num_qubits >= 10 && depth >= 20 {
        warnings.push("High barren plateau risk: deep circuit with >=10 qubits may exhibit exponentially vanishing gradients.".into());
        BarrenPlateauRisk::High
    } else if (circuit.num_qubits >= 8 && depth >= 12) || (max_loc >= circuit.num_qubits && circuit.num_qubits >= 6) {
        warnings.push("Moderate barren plateau risk: monitor quantum gradient variance during training.".into());
        BarrenPlateauRisk::Moderate
    } else {
        BarrenPlateauRisk::Low
    };

    if circuit.num_qubits > 1 && two_q == 0 {
        warnings.push("Circuit contains no entangling two-qubit gates; qubits evolve independently.".into());
    }
    if let Some(s) = shots {
        if s < 64 {
            warnings.push(format!("Low shot count ({s}) introduces high statistical variance in expectations and gradients."));
        }
    }

    Ok(ValidationReport {
        compatible: true,
        circuit_depth: depth,
        one_qubit_gates: one_q,
        two_qubit_gates: two_q,
        total_gates: circuit.gates.len(),
        num_observables: circuit.observables.len(),
        max_observable_locality: max_loc,
        qwc_groups,
        interaction_pairs: circuit.interaction_pairs(),
        barren_plateau_risk: bp_risk,
        warnings,
    })
}

/// Optimize a circuit using exact semantics-preserving passes:
/// 1) Adjacent self-inverse and inverse-pair gate cancellation.
/// 2) Adjacent same-axis single-qubit rotation merging (constant or identical parameter).
/// 3) Constant near-zero (mod 2*pi) rotation elimination.
pub fn optimize_circuit(circuit: &CircuitSpec) -> (CircuitSpec, OptimizationStats) {
    let original_gates = circuit.gates.len();
    let original_depth = circuit.depth();
    let mut gates = circuit.gates.clone();
    let mut cancelled_gates = 0usize;
    let mut merged_rotations = 0usize;
    let mut dropped_identity_rotations = 0usize;

    // Iterate to a fixed point (cancelling inner pairs exposes outer pairs).
    let mut changed = true;
    while changed {
        changed = false;
        let mut next: Vec<GateOp> = Vec::with_capacity(gates.len());
        for gate in gates {
            // Drop identity constant rotations
            if gate.kind.is_parameterized() && !gate.kind.is_two_qubit() {
                if let Some(ParamExpr::Constant(c)) = gate.param {
                    if ParamExpr::normalize_angle(c).abs() < 1e-12 {
                        dropped_identity_rotations += 1;
                        changed = true;
                        continue;
                    }
                }
            }
            if let Some(prev) = next.last().cloned() {
                // Pass 1: inverse pair cancellation on identical qubits
                if are_inverse_gates(&prev, &gate) {
                    next.pop();
                    cancelled_gates += 2;
                    changed = true;
                    continue;
                }
                // Pass 2: merge adjacent same-axis 1Q rotations on the same qubit
                if let Some(merged) = try_merge_rotations(&prev, &gate) {
                    next.pop();
                    merged_rotations += 1;
                    changed = true;
                    if let Some(ParamExpr::Constant(c)) = merged.param {
                        if ParamExpr::normalize_angle(c).abs() < 1e-12 {
                            dropped_identity_rotations += 1;
                            continue;
                        }
                    }
                    next.push(merged);
                    continue;
                }
            }
            next.push(gate);
        }
        gates = next;
    }

    let opt = CircuitSpec {
        name: circuit.name.clone(),
        num_qubits: circuit.num_qubits,
        num_inputs: circuit.num_inputs,
        num_weights: circuit.num_weights,
        gates,
        observables: circuit.observables.clone(),
    };
    let stats = OptimizationStats {
        original_gates,
        optimized_gates: opt.gates.len(),
        cancelled_gates,
        merged_rotations,
        dropped_identity_rotations,
        original_depth,
        optimized_depth: opt.depth(),
    };
    (opt, stats)
}

fn are_inverse_gates(a: &GateOp, b: &GateOp) -> bool {
    if a.qubits != b.qubits {
        // CZ and SWAP are symmetric in qubit ordering
        let symmetric_pair = matches!(a.kind, GateKind::CZ | GateKind::SWAP)
            && a.kind == b.kind
            && a.qubits.len() == 2
            && b.qubits.len() == 2
            && a.qubits[0] == b.qubits[1]
            && a.qubits[1] == b.qubits[0];
        if !symmetric_pair {
            return false;
        }
    }
    matches!(
        (a.kind, b.kind),
        (GateKind::H, GateKind::H)
            | (GateKind::X, GateKind::X)
            | (GateKind::Y, GateKind::Y)
            | (GateKind::Z, GateKind::Z)
            | (GateKind::CNOT, GateKind::CNOT)
            | (GateKind::CZ, GateKind::CZ)
            | (GateKind::SWAP, GateKind::SWAP)
            | (GateKind::S, GateKind::Sdg)
            | (GateKind::Sdg, GateKind::S)
            | (GateKind::T, GateKind::Tdg)
            | (GateKind::Tdg, GateKind::T)
    )
}

fn try_merge_rotations(a: &GateOp, b: &GateOp) -> Option<GateOp> {
    if a.kind != b.kind || a.qubits != b.qubits {
        return None;
    }
    if !matches!(a.kind, GateKind::Rx | GateKind::Ry | GateKind::Rz) {
        return None;
    }
    match (a.param?, b.param?) {
        (ParamExpr::Constant(c1), ParamExpr::Constant(c2)) => {
            Some(GateOp::param_1q(a.kind, a.qubits[0], ParamExpr::Constant(c1 + c2)))
        }
        (
            ParamExpr::Input {
                index: i1,
                scale: s1,
                offset: o1,
            },
            ParamExpr::Input {
                index: i2,
                scale: s2,
                offset: o2,
            },
        ) if i1 == i2 => Some(GateOp::param_1q(
            a.kind,
            a.qubits[0],
            ParamExpr::Input {
                index: i1,
                scale: s1 + s2,
                offset: o1 + o2,
            },
        )),
        (
            ParamExpr::Weight {
                index: i1,
                scale: s1,
                offset: o1,
            },
            ParamExpr::Weight {
                index: i2,
                scale: s2,
                offset: o2,
            },
        ) if i1 == i2 => Some(GateOp::param_1q(
            a.kind,
            a.qubits[0],
            ParamExpr::Weight {
                index: i1,
                scale: s1 + s2,
                offset: o1 + o2,
            },
        )),
        _ => None,
    }
}

/// Global unitary folding for Zero-Noise Extrapolation (ZNE):
///   U -> U * (U^dagger * U)^((scale_factor - 1) / 2)
/// Preserves exact noiseless semantics while scaling gate depth & hardware noise by `scale_factor`.
pub fn fold_circuit_unitary(
    circuit: &CircuitSpec,
    scale_factor: usize,
) -> Result<CircuitSpec, BurgQCoreError> {
    circuit.validate()?;
    if scale_factor == 0 || scale_factor.is_multiple_of(2) {
        return Err(BurgQCoreError::IncompatibleConfiguration(format!(
            "Unitary folding scale_factor must be a positive odd integer (1, 3, 5, ...), got {scale_factor}"
        )));
    }
    if scale_factor == 1 {
        return Ok(circuit.clone());
    }
    let folds = (scale_factor - 1) / 2;
    let mut folded_gates = Vec::with_capacity(circuit.gates.len() * scale_factor);
    folded_gates.extend(circuit.gates.iter().cloned());

    let inverse_gates: Vec<GateOp> = circuit
        .gates
        .iter()
        .rev()
        .map(invert_gate)
        .collect();

    for _ in 0..folds {
        folded_gates.extend(inverse_gates.iter().cloned());
        folded_gates.extend(circuit.gates.iter().cloned());
    }

    let out = CircuitSpec {
        name: format!("{}_fold{scale_factor}", circuit.name),
        num_qubits: circuit.num_qubits,
        num_inputs: circuit.num_inputs,
        num_weights: circuit.num_weights,
        gates: folded_gates,
        observables: circuit.observables.clone(),
    };
    out.validate()?;
    Ok(out)
}

fn invert_gate(g: &GateOp) -> GateOp {
    let kind = match g.kind {
        GateKind::S => GateKind::Sdg,
        GateKind::Sdg => GateKind::S,
        GateKind::T => GateKind::Tdg,
        GateKind::Tdg => GateKind::T,
        other => other,
    };
    let param = g.param.map(|p| match p {
        ParamExpr::Constant(c) => ParamExpr::Constant(-c),
        ParamExpr::Input {
            index,
            scale,
            offset,
        } => ParamExpr::Input {
            index,
            scale: -scale,
            offset: -offset,
        },
        ParamExpr::Weight {
            index,
            scale,
            offset,
        } => ParamExpr::Weight {
            index,
            scale: -scale,
            offset: -offset,
        },
    });
    GateOp {
        kind,
        qubits: g.qubits.clone(),
        param,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burgq_core::Observable;

    #[test]
    fn test_optimization_cancels_and_merges() {
        let circuit = CircuitSpec {
            name: "opt_test".into(),
            num_qubits: 2,
            num_inputs: 1,
            num_weights: 1,
            gates: vec![
                GateOp::fixed_1q(GateKind::H, 0),
                GateOp::fixed_1q(GateKind::H, 0),
                GateOp::param_1q(GateKind::Ry, 0, ParamExpr::Constant(0.4)),
                GateOp::param_1q(GateKind::Ry, 0, ParamExpr::Constant(0.6)),
                GateOp::fixed_2q(GateKind::CNOT, 0, 1),
                GateOp::fixed_2q(GateKind::CNOT, 0, 1),
                GateOp::param_1q(GateKind::Rz, 1, ParamExpr::weight(0)),
                GateOp::param_1q(GateKind::Rz, 1, ParamExpr::weight(0)),
                GateOp::param_1q(GateKind::Rx, 0, ParamExpr::Constant(0.0)),
            ],
            observables: vec![Observable::pauli_z(0)],
        };
        let (opt, stats) = optimize_circuit(&circuit);
        assert_eq!(stats.original_gates, 9);
        assert_eq!(stats.cancelled_gates, 4);
        assert_eq!(stats.merged_rotations, 2);
        assert_eq!(stats.dropped_identity_rotations, 1);
        assert_eq!(opt.gates.len(), 2);
    }

    #[test]
    fn test_compatibility_rejects_adjoint_with_shots() {
        let c = CircuitSpec {
            name: "c".into(),
            num_qubits: 2,
            num_inputs: 0,
            num_weights: 1,
            gates: vec![GateOp::param_1q(GateKind::Ry, 0, ParamExpr::weight(0))],
            observables: vec![Observable::pauli_z(0)],
        };
        assert!(validate_compatibility(&c, "adjoint", Some(100), false, "rust_simulator", 24).is_err());
        assert!(validate_compatibility(&c, "adjoint", None, true, "rust_simulator", 24).is_err());
        assert!(validate_compatibility(&c, "adjoint", None, false, "qsharp", 24).is_err());
        assert!(validate_compatibility(&c, "parameter_shift", Some(100), false, "qsharp", 24).is_ok());
    }

    #[test]
    fn test_unitary_folding_counts_and_validation() {
        let c = CircuitSpec {
            name: "f".into(),
            num_qubits: 2,
            num_inputs: 1,
            num_weights: 1,
            gates: vec![
                GateOp::param_1q(GateKind::Ry, 0, ParamExpr::input(0)),
                GateOp::fixed_1q(GateKind::S, 0),
                GateOp::fixed_2q(GateKind::CNOT, 0, 1),
                GateOp::param_1q(GateKind::Rz, 1, ParamExpr::weight(0)),
            ],
            observables: vec![Observable::pauli_z(0)],
        };
        let f1 = fold_circuit_unitary(&c, 1).unwrap();
        assert_eq!(f1.gates.len(), 4);
        let f3 = fold_circuit_unitary(&c, 3).unwrap();
        assert_eq!(f3.gates.len(), 12);
        let f5 = fold_circuit_unitary(&c, 5).unwrap();
        assert_eq!(f5.gates.len(), 20);
        assert!(fold_circuit_unitary(&c, 2).is_err());
        assert!(fold_circuit_unitary(&c, 0).is_err());
    }
}
