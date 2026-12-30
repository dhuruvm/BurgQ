use burgq_core::{BurgQCoreError, CircuitSpec, GateKind, Pauli};
use serde::{Deserialize, Serialize};
use std::fmt::Write;

/// Flat integer-encoded gate tape payload compatible with `qsharp/Circuits.qs::ExecuteGateTape`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QSharpTapePayload {
    pub num_qubits: usize,
    pub gate_codes: Vec<i64>,
    pub q0s: Vec<i64>,
    pub q1s: Vec<i64>,
    pub angles: Vec<f64>,
}

/// Lower a parameterized circuit with concrete numeric arguments to a Q# integer gate tape.
pub fn lower_to_qsharp_tape(
    circuit: &CircuitSpec,
    inputs: &[f64],
    weights: &[f64],
) -> Result<QSharpTapePayload, BurgQCoreError> {
    circuit.validate()?;
    circuit.validate_params(inputs, weights)?;
    let n = circuit.gates.len();
    let mut gate_codes = Vec::with_capacity(n);
    let mut q0s = Vec::with_capacity(n);
    let mut q1s = Vec::with_capacity(n);
    let mut angles = Vec::with_capacity(n);
    for g in &circuit.gates {
        gate_codes.push(g.kind.opcode());
        q0s.push(g.qubits[0] as i64);
        q1s.push(if g.qubits.len() > 1 { g.qubits[1] as i64 } else { 0 });
        angles.push(match g.param {
            Some(expr) => expr.eval(inputs, weights)?,
            None => 0.0,
        });
    }
    Ok(QSharpTapePayload {
        num_qubits: circuit.num_qubits,
        gate_codes,
        q0s,
        q1s,
        angles,
    })
}

/// Lower a circuit with concrete parameters to valid OpenQASM 3.0 source code.
pub fn lower_to_openqasm3(
    circuit: &CircuitSpec,
    inputs: &[f64],
    weights: &[f64],
    measure_basis: Option<&[Pauli]>,
) -> Result<String, BurgQCoreError> {
    circuit.validate()?;
    circuit.validate_params(inputs, weights)?;
    let mut out = String::new();
    let _ = writeln!(out, "OPENQASM 3.0;");
    let _ = writeln!(out, "include \"stdgates.inc\";");
    let _ = writeln!(out, "qubit[{}] q;", circuit.num_qubits);
    if measure_basis.is_some() {
        let _ = writeln!(out, "bit[{}] c;", circuit.num_qubits);
    }

    for g in &circuit.gates {
        let theta = match g.param {
            Some(expr) => expr.eval(inputs, weights)?,
            None => 0.0,
        };
        let q0 = g.qubits[0];
        let q1 = if g.qubits.len() > 1 { g.qubits[1] } else { 0 };
        match g.kind {
            GateKind::H => { let _ = writeln!(out, "h q[{q0}];"); }
            GateKind::X => { let _ = writeln!(out, "x q[{q0}];"); }
            GateKind::Y => { let _ = writeln!(out, "y q[{q0}];"); }
            GateKind::Z => { let _ = writeln!(out, "z q[{q0}];"); }
            GateKind::S => { let _ = writeln!(out, "s q[{q0}];"); }
            GateKind::Sdg => { let _ = writeln!(out, "sdg q[{q0}];"); }
            GateKind::T => { let _ = writeln!(out, "t q[{q0}];"); }
            GateKind::Tdg => { let _ = writeln!(out, "tdg q[{q0}];"); }
            GateKind::Rx => { let _ = writeln!(out, "rx({theta:.12}) q[{q0}];"); }
            GateKind::Ry => { let _ = writeln!(out, "ry({theta:.12}) q[{q0}];"); }
            GateKind::Rz => { let _ = writeln!(out, "rz({theta:.12}) q[{q0}];"); }
            GateKind::CNOT => { let _ = writeln!(out, "cx q[{q0}], q[{q1}];"); }
            GateKind::CZ => { let _ = writeln!(out, "cz q[{q0}], q[{q1}];"); }
            GateKind::SWAP => { let _ = writeln!(out, "swap q[{q0}], q[{q1}];"); }
            GateKind::Rxx => {
                let _ = writeln!(out, "h q[{q0}];");
                let _ = writeln!(out, "h q[{q1}];");
                let _ = writeln!(out, "cx q[{q0}], q[{q1}];");
                let _ = writeln!(out, "rz({theta:.12}) q[{q1}];");
                let _ = writeln!(out, "cx q[{q0}], q[{q1}];");
                let _ = writeln!(out, "h q[{q0}];");
                let _ = writeln!(out, "h q[{q1}];");
            }
            GateKind::Ryy => {
                let _ = writeln!(out, "sdg q[{q0}];");
                let _ = writeln!(out, "h q[{q0}];");
                let _ = writeln!(out, "sdg q[{q1}];");
                let _ = writeln!(out, "h q[{q1}];");
                let _ = writeln!(out, "cx q[{q0}], q[{q1}];");
                let _ = writeln!(out, "rz({theta:.12}) q[{q1}];");
                let _ = writeln!(out, "cx q[{q0}], q[{q1}];");
                let _ = writeln!(out, "h q[{q0}];");
                let _ = writeln!(out, "s q[{q0}];");
                let _ = writeln!(out, "h q[{q1}];");
                let _ = writeln!(out, "s q[{q1}];");
            }
            GateKind::Rzz => {
                let _ = writeln!(out, "cx q[{q0}], q[{q1}];");
                let _ = writeln!(out, "rz({theta:.12}) q[{q1}];");
                let _ = writeln!(out, "cx q[{q0}], q[{q1}];");
            }
            GateKind::CRx => { let _ = writeln!(out, "crx({theta:.12}) q[{q0}], q[{q1}];"); }
            GateKind::CRy => { let _ = writeln!(out, "cry({theta:.12}) q[{q0}], q[{q1}];"); }
            GateKind::CRz => { let _ = writeln!(out, "crz({theta:.12}) q[{q0}], q[{q1}];"); }
        }
    }

    if let Some(basis) = measure_basis {
        for (q, &p) in basis.iter().enumerate().take(circuit.num_qubits) {
            match p {
                Pauli::X => { let _ = writeln!(out, "h q[{q}];"); }
                Pauli::Y => {
                    let _ = writeln!(out, "sdg q[{q}];");
                    let _ = writeln!(out, "h q[{q}];");
                }
                Pauli::Z | Pauli::I => {}
            }
            let _ = writeln!(out, "c[{q}] = measure q[{q}];");
        }
    }
    Ok(out)
}

/// Emit a standalone, unrolled Base-Profile-compatible Q# source file suitable for
/// `qsharp.compile(..., target_profile=TargetProfile.Base)` to produce authentic QIR LLVM IR.
/// Avoids dynamic heap arrays, recursion, and mid-circuit measurement branching.
pub fn lower_to_qsharp_qir_source(
    circuit: &CircuitSpec,
    inputs: &[f64],
    weights: &[f64],
    measure_basis: Option<&[Pauli]>,
) -> Result<String, BurgQCoreError> {
    circuit.validate()?;
    circuit.validate_params(inputs, weights)?;
    let n = circuit.num_qubits;
    let mut out = String::new();
    let _ = writeln!(out, "import Std.Intrinsic.*;");
    let _ = writeln!(out, "import Std.Measurement.*;");
    let _ = writeln!(out);
    let ret_type = if n == 1 {
        "Result".to_string()
    } else {
        format!("({})", vec!["Result"; n].join(", "))
    };
    let _ = writeln!(out, "@EntryPoint()");
    let _ = writeln!(out, "operation BurgQEntry() : {ret_type} {{");
    let _ = writeln!(out, "    use qs = Qubit[{n}];");

    for g in &circuit.gates {
        let theta = match g.param {
            Some(expr) => expr.eval(inputs, weights)?,
            None => 0.0,
        };
        let q0 = g.qubits[0];
        let q1 = if g.qubits.len() > 1 { g.qubits[1] } else { 0 };
        match g.kind {
            GateKind::H => { let _ = writeln!(out, "    H(qs[{q0}]);"); }
            GateKind::X => { let _ = writeln!(out, "    X(qs[{q0}]);"); }
            GateKind::Y => { let _ = writeln!(out, "    Y(qs[{q0}]);"); }
            GateKind::Z => { let _ = writeln!(out, "    Z(qs[{q0}]);"); }
            GateKind::S => { let _ = writeln!(out, "    S(qs[{q0}]);"); }
            GateKind::Sdg => { let _ = writeln!(out, "    Adjoint S(qs[{q0}]);"); }
            GateKind::T => { let _ = writeln!(out, "    T(qs[{q0}]);"); }
            GateKind::Tdg => { let _ = writeln!(out, "    Adjoint T(qs[{q0}]);"); }
            GateKind::Rx => { let _ = writeln!(out, "    Rx({theta:.15}, qs[{q0}]);"); }
            GateKind::Ry => { let _ = writeln!(out, "    Ry({theta:.15}, qs[{q0}]);"); }
            GateKind::Rz => { let _ = writeln!(out, "    Rz({theta:.15}, qs[{q0}]);"); }
            GateKind::CNOT => { let _ = writeln!(out, "    CNOT(qs[{q0}], qs[{q1}]);"); }
            GateKind::CZ => { let _ = writeln!(out, "    CZ(qs[{q0}], qs[{q1}]);"); }
            GateKind::SWAP => { let _ = writeln!(out, "    SWAP(qs[{q0}], qs[{q1}]);"); }
            GateKind::Rxx => {
                let _ = writeln!(out, "    H(qs[{q0}]);");
                let _ = writeln!(out, "    H(qs[{q1}]);");
                let _ = writeln!(out, "    CNOT(qs[{q0}], qs[{q1}]);");
                let _ = writeln!(out, "    Rz({theta:.15}, qs[{q1}]);");
                let _ = writeln!(out, "    CNOT(qs[{q0}], qs[{q1}]);");
                let _ = writeln!(out, "    H(qs[{q0}]);");
                let _ = writeln!(out, "    H(qs[{q1}]);");
            }
            GateKind::Ryy => {
                let _ = writeln!(out, "    Adjoint S(qs[{q0}]);");
                let _ = writeln!(out, "    H(qs[{q0}]);");
                let _ = writeln!(out, "    Adjoint S(qs[{q1}]);");
                let _ = writeln!(out, "    H(qs[{q1}]);");
                let _ = writeln!(out, "    CNOT(qs[{q0}], qs[{q1}]);");
                let _ = writeln!(out, "    Rz({theta:.15}, qs[{q1}]);");
                let _ = writeln!(out, "    CNOT(qs[{q0}], qs[{q1}]);");
                let _ = writeln!(out, "    H(qs[{q0}]);");
                let _ = writeln!(out, "    S(qs[{q0}]);");
                let _ = writeln!(out, "    H(qs[{q1}]);");
                let _ = writeln!(out, "    S(qs[{q1}]);");
            }
            GateKind::Rzz => {
                let _ = writeln!(out, "    CNOT(qs[{q0}], qs[{q1}]);");
                let _ = writeln!(out, "    Rz({theta:.15}, qs[{q1}]);");
                let _ = writeln!(out, "    CNOT(qs[{q0}], qs[{q1}]);");
            }
            GateKind::CRx => {
                let half = theta * 0.5;
                let _ = writeln!(out, "    H(qs[{q1}]);");
                let _ = writeln!(out, "    Rz({half:.15}, qs[{q1}]);");
                let _ = writeln!(out, "    CNOT(qs[{q0}], qs[{q1}]);");
                let _ = writeln!(out, "    Rz({:.15}, qs[{q1}]);", -half);
                let _ = writeln!(out, "    CNOT(qs[{q0}], qs[{q1}]);");
                let _ = writeln!(out, "    H(qs[{q1}]);");
            }
            GateKind::CRy => {
                let half = theta * 0.5;
                let _ = writeln!(out, "    Ry({half:.15}, qs[{q1}]);");
                let _ = writeln!(out, "    CNOT(qs[{q0}], qs[{q1}]);");
                let _ = writeln!(out, "    Ry({:.15}, qs[{q1}]);", -half);
                let _ = writeln!(out, "    CNOT(qs[{q0}], qs[{q1}]);");
            }
            GateKind::CRz => {
                let half = theta * 0.5;
                let _ = writeln!(out, "    Rz({half:.15}, qs[{q1}]);");
                let _ = writeln!(out, "    CNOT(qs[{q0}], qs[{q1}]);");
                let _ = writeln!(out, "    Rz({:.15}, qs[{q1}]);", -half);
                let _ = writeln!(out, "    CNOT(qs[{q0}], qs[{q1}]);");
            }
        }
    }

    if let Some(basis) = measure_basis {
        for (q, &p) in basis.iter().enumerate().take(n) {
            match p {
                Pauli::X => { let _ = writeln!(out, "    H(qs[{q}]);"); }
                Pauli::Y => {
                    let _ = writeln!(out, "    Adjoint S(qs[{q}]);");
                    let _ = writeln!(out, "    H(qs[{q}]);");
                }
                Pauli::Z | Pauli::I => {}
            }
        }
    }

    if n == 1 {
        let _ = writeln!(out, "    return MResetZ(qs[0]);");
    } else {
        for q in 0..n {
            let _ = writeln!(out, "    let r{q} = MResetZ(qs[{q}]);");
        }
        let tuple = (0..n).map(|q| format!("r{q}")).collect::<Vec<_>>().join(", ");
        let _ = writeln!(out, "    return ({tuple});");
    }
    let _ = writeln!(out, "}}");
    Ok(out)
}
