use burgq_core::{BurgQCoreError, CircuitSpec, GateKind, GateOp, Observable, ParamExpr, Pauli, PauliTerm};

/// Build a canonical parameterized quantum circuit template.
#[allow(clippy::too_many_arguments)]
pub fn build_circuit_template(
    template: &str,
    num_qubits: usize,
    n_layers: usize,
    encoding: &str,
    entangler: &str,
    observables: Option<Vec<Observable>>,
) -> Result<CircuitSpec, BurgQCoreError> {
    if num_qubits == 0 {
        return Err(BurgQCoreError::InvalidQubitCount(num_qubits));
    }
    let layers = n_layers.max(1);
    let enc_kind = match encoding.to_ascii_lowercase().as_str() {
        "angle_rx" | "rx" => GateKind::Rx,
        "angle_ry" | "ry" => GateKind::Ry,
        "angle_rz" | "rz" => GateKind::Rz,
        "iqp" => GateKind::Rz,
        other => {
            return Err(BurgQCoreError::IncompatibleConfiguration(format!(
                "Unknown encoding '{other}'"
            )));
        }
    };

    let mut gates = Vec::new();
    let mut num_weights = 0usize;
    let num_inputs = num_qubits;

    let tpl = template.to_ascii_lowercase();
    match tpl.as_str() {
        "variational" | "variational_layer" => {
            for q in 0..num_qubits {
                gates.push(GateOp::param_1q(enc_kind, q, ParamExpr::input(q)));
            }
            for _ in 0..layers {
                for q in 0..num_qubits {
                    gates.push(GateOp::param_1q(GateKind::Ry, q, ParamExpr::weight(num_weights)));
                    num_weights += 1;
                    gates.push(GateOp::param_1q(GateKind::Rz, q, ParamExpr::weight(num_weights)));
                    num_weights += 1;
                }
                append_entangler(&mut gates, num_qubits, entangler)?;
            }
        }
        "strongly_entangling" => {
            for q in 0..num_qubits {
                gates.push(GateOp::param_1q(enc_kind, q, ParamExpr::input(q)));
            }
            for l in 0..layers {
                for q in 0..num_qubits {
                    gates.push(GateOp::param_1q(GateKind::Rz, q, ParamExpr::weight(num_weights)));
                    num_weights += 1;
                    gates.push(GateOp::param_1q(GateKind::Ry, q, ParamExpr::weight(num_weights)));
                    num_weights += 1;
                    gates.push(GateOp::param_1q(GateKind::Rz, q, ParamExpr::weight(num_weights)));
                    num_weights += 1;
                }
                if num_qubits > 1 {
                    let step = (l % (num_qubits - 1)) + 1;
                    for q in 0..num_qubits {
                        let target = (q + step) % num_qubits;
                        if target != q {
                            gates.push(GateOp::fixed_2q(GateKind::CNOT, q, target));
                        }
                    }
                }
            }
        }
        "data_reuploading" => {
            for _ in 0..layers {
                for q in 0..num_qubits {
                    gates.push(GateOp::param_1q(enc_kind, q, ParamExpr::input(q)));
                    gates.push(GateOp::param_1q(GateKind::Ry, q, ParamExpr::weight(num_weights)));
                    num_weights += 1;
                    gates.push(GateOp::param_1q(GateKind::Rz, q, ParamExpr::weight(num_weights)));
                    num_weights += 1;
                }
                append_entangler(&mut gates, num_qubits, entangler)?;
            }
        }
        "iqp_variational" => {
            for q in 0..num_qubits {
                gates.push(GateOp::fixed_1q(GateKind::H, q));
                gates.push(GateOp::param_1q(GateKind::Rz, q, ParamExpr::input(q)));
            }
            for q in 0..num_qubits.saturating_sub(1) {
                gates.push(GateOp::param_2q(
                    GateKind::Rzz,
                    q,
                    q + 1,
                    ParamExpr::Input {
                        index: q,
                        scale: 1.0,
                        offset: 0.0,
                    },
                ));
            }
            for _ in 0..layers {
                for q in 0..num_qubits {
                    gates.push(GateOp::param_1q(GateKind::Ry, q, ParamExpr::weight(num_weights)));
                    num_weights += 1;
                    gates.push(GateOp::param_1q(GateKind::Rz, q, ParamExpr::weight(num_weights)));
                    num_weights += 1;
                }
                append_entangler(&mut gates, num_qubits, entangler)?;
            }
        }
        "quantum_attention" => {
            for q in 0..num_qubits {
                gates.push(GateOp::fixed_1q(GateKind::H, q));
                gates.push(GateOp::param_1q(GateKind::Ry, q, ParamExpr::input(q)));
            }
            for _ in 0..layers {
                for q in 0..num_qubits {
                    gates.push(GateOp::param_1q(GateKind::Rx, q, ParamExpr::weight(num_weights)));
                    num_weights += 1;
                }
                for q in 0..num_qubits.saturating_sub(1) {
                    gates.push(GateOp::param_2q(
                        GateKind::CRy,
                        q,
                        q + 1,
                        ParamExpr::weight(num_weights),
                    ));
                    num_weights += 1;
                }
                if num_qubits > 2 {
                    gates.push(GateOp::fixed_2q(GateKind::CZ, num_qubits - 1, 0));
                }
            }
        }
        "quantum_memory_cell" => {
            // Dual-input recurrent cell:
            //   Input[0..n]   = current segment summary
            //   Input[n..2*n] = persistent quantum memory state from previous segment
            let mut mem_gates = Vec::new();
            for q in 0..num_qubits {
                mem_gates.push(GateOp::param_1q(GateKind::Ry, q, ParamExpr::input(q)));
                mem_gates.push(GateOp::param_1q(GateKind::Rz, q, ParamExpr::input(num_qubits + q)));
            }
            for _ in 0..layers {
                for q in 0..num_qubits {
                    mem_gates.push(GateOp::param_1q(GateKind::Ry, q, ParamExpr::weight(num_weights)));
                    num_weights += 1;
                    mem_gates.push(GateOp::param_1q(GateKind::Rz, q, ParamExpr::weight(num_weights)));
                    num_weights += 1;
                }
                if num_qubits > 1 {
                    for q in 0..num_qubits {
                        mem_gates.push(GateOp::param_2q(
                            GateKind::CRy,
                            q,
                            (q + 1) % num_qubits,
                            ParamExpr::weight(num_weights),
                        ));
                        num_weights += 1;
                    }
                }
            }
            let obs = observables.unwrap_or_else(|| {
                (0..num_qubits).map(Observable::pauli_z).collect::<Vec<_>>()
            });
            let spec = CircuitSpec {
                name: tpl,
                num_qubits,
                num_inputs: num_qubits * 2,
                num_weights,
                gates: mem_gates,
                observables: obs,
            };
            spec.validate()?;
            return Ok(spec);
        }
        other => {
            return Err(BurgQCoreError::IncompatibleConfiguration(format!(
                "Unknown circuit template '{other}'. Supported: variational, strongly_entangling, data_reuploading, iqp_variational, quantum_attention, quantum_memory_cell"
            )));
        }
    }

    let obs = observables.unwrap_or_else(|| {
        (0..num_qubits)
            .map(Observable::pauli_z)
            .collect::<Vec<_>>()
    });

    let spec = CircuitSpec {
        name: tpl,
        num_qubits,
        num_inputs,
        num_weights,
        gates,
        observables: obs,
    };
    spec.validate()?;
    Ok(spec)
}

fn append_entangler(gates: &mut Vec<GateOp>, num_qubits: usize, entangler: &str) -> Result<(), BurgQCoreError> {
    if num_qubits < 2 {
        return Ok(());
    }
    match entangler.to_ascii_lowercase().as_str() {
        "none" => {}
        "linear" => {
            for q in 0..num_qubits - 1 {
                gates.push(GateOp::fixed_2q(GateKind::CNOT, q, q + 1));
            }
        }
        "ring" | "circular" => {
            for q in 0..num_qubits {
                gates.push(GateOp::fixed_2q(GateKind::CNOT, q, (q + 1) % num_qubits));
            }
        }
        "full" => {
            for i in 0..num_qubits {
                for j in i + 1..num_qubits {
                    gates.push(GateOp::fixed_2q(GateKind::CZ, i, j));
                }
            }
        }
        other => {
            return Err(BurgQCoreError::IncompatibleConfiguration(format!(
                "Unknown entangler '{other}'. Supported: none, linear, ring, full"
            )));
        }
    }
    Ok(())
}

/// Parse a sparse Pauli observable specification like "Z0 Z1", "0.5*X0 Y2", or "Z0".
pub fn parse_observable(spec: &str) -> Result<Observable, BurgQCoreError> {
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        return Err(BurgQCoreError::IncompatibleConfiguration(
            "Empty observable specification".into(),
        ));
    }
    let mut terms = Vec::new();
    for raw_term in trimmed.split('+') {
        let rt = raw_term.trim();
        if rt.is_empty() {
            continue;
        }
        let (coeff, body) = if let Some((c_str, rest)) = rt.split_once('*') {
            let c: f64 = c_str.trim().parse().map_err(|_| {
                BurgQCoreError::IncompatibleConfiguration(format!("Invalid coefficient '{c_str}' in observable '{spec}'"))
            })?;
            (c, rest.trim())
        } else {
            (1.0, rt)
        };
        let mut ops = Vec::new();
        for tok in body.split_whitespace() {
            if tok.eq_ignore_ascii_case("I") {
                continue;
            }
            let mut chars = tok.chars();
            let p_char = chars.next().ok_or_else(|| {
                BurgQCoreError::IncompatibleConfiguration(format!("Invalid Pauli token '{tok}'"))
            })?;
            let p = Pauli::from_char(p_char)?;
            let q_str: String = chars.collect();
            let q: usize = q_str.parse().map_err(|_| {
                BurgQCoreError::IncompatibleConfiguration(format!(
                    "Invalid qubit index in Pauli token '{tok}' (expected e.g. Z0)"
                ))
            })?;
            ops.push((q, p));
        }
        terms.push(PauliTerm::new(coeff, ops));
    }
    Ok(Observable {
        name: trimmed.to_string(),
        terms,
    })
}
