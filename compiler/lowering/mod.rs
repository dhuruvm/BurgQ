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

/// Lower a parameterized circuit symbolically to OpenQASM 3.0 with `input float[64]` bindings
/// so circuit structure is emitted and transpiled once per topology instead of per sample.
pub fn lower_to_openqasm3_symbolic(
    circuit: &CircuitSpec,
    measure_basis: Option<&[Pauli]>,
) -> Result<String, BurgQCoreError> {
    circuit.validate()?;
    let mut out = String::new();
    let _ = writeln!(out, "OPENQASM 3.0;");
    let _ = writeln!(out, "include \"stdgates.inc\";");
    if circuit.num_inputs > 0 {
        let _ = writeln!(out, "input array[float[64], {}] x;", circuit.num_inputs);
    }
    if circuit.num_weights > 0 {
        let _ = writeln!(out, "input array[float[64], {}] w;", circuit.num_weights);
    }
    let _ = writeln!(out, "qubit[{}] q;", circuit.num_qubits);
    if measure_basis.is_some() {
        let _ = writeln!(out, "bit[{}] c;", circuit.num_qubits);
    }

    let fmt_expr = |p: Option<burgq_core::ParamExpr>| -> String {
        match p {
            None => "0.0".to_string(),
            Some(burgq_core::ParamExpr::Constant(c)) => format!("{c:.12}"),
            Some(burgq_core::ParamExpr::Input { index, scale, offset }) => {
                if (scale - 1.0).abs() < 1e-12 && offset.abs() < 1e-12 {
                    format!("x[{index}]")
                } else {
                    format!("({scale:.12} * x[{index}] + {offset:.12})")
                }
            }
            Some(burgq_core::ParamExpr::Weight { index, scale, offset }) => {
                if (scale - 1.0).abs() < 1e-12 && offset.abs() < 1e-12 {
                    format!("w[{index}]")
                } else {
                    format!("({scale:.12} * w[{index}] + {offset:.12})")
                }
            }
        }
    };

    for g in &circuit.gates {
        let expr_s = fmt_expr(g.param);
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
            GateKind::Rx => { let _ = writeln!(out, "rx({expr_s}) q[{q0}];"); }
            GateKind::Ry => { let _ = writeln!(out, "ry({expr_s}) q[{q0}];"); }
            GateKind::Rz => { let _ = writeln!(out, "rz({expr_s}) q[{q0}];"); }
            GateKind::CNOT => { let _ = writeln!(out, "cx q[{q0}], q[{q1}];"); }
            GateKind::CZ => { let _ = writeln!(out, "cz q[{q0}], q[{q1}];"); }
            GateKind::SWAP => { let _ = writeln!(out, "swap q[{q0}], q[{q1}];"); }
            GateKind::Rxx => {
                let _ = writeln!(out, "h q[{q0}]; h q[{q1}]; cx q[{q0}], q[{q1}]; rz({expr_s}) q[{q1}]; cx q[{q0}], q[{q1}]; h q[{q0}]; h q[{q1}];");
            }
            GateKind::Ryy => {
                let _ = writeln!(out, "sdg q[{q0}]; h q[{q0}]; sdg q[{q1}]; h q[{q1}]; cx q[{q0}], q[{q1}]; rz({expr_s}) q[{q1}]; cx q[{q0}], q[{q1}]; h q[{q0}]; s q[{q0}]; h q[{q1}]; s q[{q1}];");
            }
            GateKind::Rzz => {
                let _ = writeln!(out, "cx q[{q0}], q[{q1}]; rz({expr_s}) q[{q1}]; cx q[{q0}], q[{q1}];");
            }
            GateKind::CRx => { let _ = writeln!(out, "crx({expr_s}) q[{q0}], q[{q1}];"); }
            GateKind::CRy => { let _ = writeln!(out, "cry({expr_s}) q[{q0}], q[{q1}];"); }
            GateKind::CRz => { let _ = writeln!(out, "crz({expr_s}) q[{q0}], q[{q1}];"); }
        }
    }

    if let Some(basis) = measure_basis {
        for (q, &p) in basis.iter().enumerate().take(circuit.num_qubits) {
            match p {
                Pauli::X => { let _ = writeln!(out, "h q[{q}];"); }
                Pauli::Y => { let _ = writeln!(out, "sdg q[{q}]; h q[{q}];"); }
                Pauli::Z | Pauli::I => {}
            }
            let _ = writeln!(out, "c[{q}] = measure q[{q}];");
        }
    }
    Ok(out)
}

/// Emit symbolic parameterized QIR v1.7 LLVM IR directly from Rust (zero Q# recompile overhead).
/// Defines `@BurgQParametricEntry(double* readonly %inputs, double* readonly %weights)` with SSA
/// affine parameter bindings and `@__quantum__qis__*` calls.
pub fn lower_to_parametric_qir(
    circuit: &CircuitSpec,
    measure_basis: Option<&[Pauli]>,
) -> Result<String, BurgQCoreError> {
    circuit.validate()?;
    let n = circuit.num_qubits;
    let mut out = String::new();
    let safe_name: String = circuit
        .name
        .chars()
        .filter(|&c| c != '\r' && c != '\n' && c != '\0')
        .collect();
    let _ = writeln!(out, "; BURG Q v{} Parametric QIR v1.7 Module: {}", env!("CARGO_PKG_VERSION"), safe_name);
    let _ = writeln!(out, "%Result = type opaque");
    let _ = writeln!(out, "%Qubit = type opaque");
    let _ = writeln!(out);
    let _ = writeln!(out, "define i64 @BurgQParametricEntry(double* readonly %inputs, double* readonly %weights) #0 {{");
    let _ = writeln!(out, "entry:");
    let _ = writeln!(out, "  call void @__quantum__rt__initialize(i8* null)");

    let mut reg_id = 0usize;
    let emit_angle = |out: &mut String, param: Option<burgq_core::ParamExpr>, reg_id: &mut usize| -> String {
        match param {
            None => "0.0".to_string(),
            Some(burgq_core::ParamExpr::Constant(c)) => format!("{c:.15e}"),
            Some(burgq_core::ParamExpr::Input { index, scale, offset }) => {
                let p = format!("%p{}", *reg_id); *reg_id += 1;
                let v = format!("%v{}", *reg_id); *reg_id += 1;
                let _ = writeln!(out, "  {p} = getelementptr inbounds double, double* %inputs, i64 {index}");
                let _ = writeln!(out, "  {v} = load double, double* {p}, align 8");
                if (scale - 1.0).abs() < 1e-12 && offset.abs() < 1e-12 {
                    v
                } else {
                    let s = format!("%s{}", *reg_id); *reg_id += 1;
                    let a = format!("%a{}", *reg_id); *reg_id += 1;
                    let _ = writeln!(out, "  {s} = fmul double {v}, {scale:.15e}");
                    let _ = writeln!(out, "  {a} = fadd double {s}, {offset:.15e}");
                    a
                }
            }
            Some(burgq_core::ParamExpr::Weight { index, scale, offset }) => {
                let p = format!("%p{}", *reg_id); *reg_id += 1;
                let v = format!("%v{}", *reg_id); *reg_id += 1;
                let _ = writeln!(out, "  {p} = getelementptr inbounds double, double* %weights, i64 {index}");
                let _ = writeln!(out, "  {v} = load double, double* {p}, align 8");
                if (scale - 1.0).abs() < 1e-12 && offset.abs() < 1e-12 {
                    v
                } else {
                    let s = format!("%s{}", *reg_id); *reg_id += 1;
                    let a = format!("%a{}", *reg_id); *reg_id += 1;
                    let _ = writeln!(out, "  {s} = fmul double {v}, {scale:.15e}");
                    let _ = writeln!(out, "  {a} = fadd double {s}, {offset:.15e}");
                    a
                }
            }
        }
    };

    let qref = |q: usize| format!("%Qubit* inttoptr (i64 {q} to %Qubit*)");
    for g in &circuit.gates {
        let q0 = g.qubits[0];
        let q1 = if g.qubits.len() > 1 { g.qubits[1] } else { 0 };
        match g.kind {
            GateKind::H => { let _ = writeln!(out, "  call void @__quantum__qis__h__body({})", qref(q0)); }
            GateKind::X => { let _ = writeln!(out, "  call void @__quantum__qis__x__body({})", qref(q0)); }
            GateKind::Y => { let _ = writeln!(out, "  call void @__quantum__qis__y__body({})", qref(q0)); }
            GateKind::Z => { let _ = writeln!(out, "  call void @__quantum__qis__z__body({})", qref(q0)); }
            GateKind::S => { let _ = writeln!(out, "  call void @__quantum__qis__s__body({})", qref(q0)); }
            GateKind::Sdg => { let _ = writeln!(out, "  call void @__quantum__qis__s__adj({})", qref(q0)); }
            GateKind::T => { let _ = writeln!(out, "  call void @__quantum__qis__t__body({})", qref(q0)); }
            GateKind::Tdg => { let _ = writeln!(out, "  call void @__quantum__qis__t__adj({})", qref(q0)); }
            GateKind::Rx => {
                let a = emit_angle(&mut out, g.param, &mut reg_id);
                let _ = writeln!(out, "  call void @__quantum__qis__rx__body(double {a}, {})", qref(q0));
            }
            GateKind::Ry => {
                let a = emit_angle(&mut out, g.param, &mut reg_id);
                let _ = writeln!(out, "  call void @__quantum__qis__ry__body(double {a}, {})", qref(q0));
            }
            GateKind::Rz => {
                let a = emit_angle(&mut out, g.param, &mut reg_id);
                let _ = writeln!(out, "  call void @__quantum__qis__rz__body(double {a}, {})", qref(q0));
            }
            GateKind::CNOT => {
                let _ = writeln!(out, "  call void @__quantum__qis__cnot__body({}, {})", qref(q0), qref(q1));
            }
            GateKind::CZ => {
                let _ = writeln!(out, "  call void @__quantum__qis__cz__body({}, {})", qref(q0), qref(q1));
            }
            GateKind::SWAP => {
                let _ = writeln!(out, "  call void @__quantum__qis__swap__body({}, {})", qref(q0), qref(q1));
            }
            GateKind::Rzz | GateKind::Rxx | GateKind::Ryy => {
                let a = emit_angle(&mut out, g.param, &mut reg_id);
                if g.kind == GateKind::Rxx {
                    let _ = writeln!(out, "  call void @__quantum__qis__h__body({})", qref(q0));
                    let _ = writeln!(out, "  call void @__quantum__qis__h__body({})", qref(q1));
                } else if g.kind == GateKind::Ryy {
                    let _ = writeln!(out, "  call void @__quantum__qis__s__adj({})", qref(q0));
                    let _ = writeln!(out, "  call void @__quantum__qis__h__body({})", qref(q0));
                    let _ = writeln!(out, "  call void @__quantum__qis__s__adj({})", qref(q1));
                    let _ = writeln!(out, "  call void @__quantum__qis__h__body({})", qref(q1));
                }
                let _ = writeln!(out, "  call void @__quantum__qis__cnot__body({}, {})", qref(q0), qref(q1));
                let _ = writeln!(out, "  call void @__quantum__qis__rz__body(double {a}, {})", qref(q1));
                let _ = writeln!(out, "  call void @__quantum__qis__cnot__body({}, {})", qref(q0), qref(q1));
                if g.kind == GateKind::Rxx {
                    let _ = writeln!(out, "  call void @__quantum__qis__h__body({})", qref(q0));
                    let _ = writeln!(out, "  call void @__quantum__qis__h__body({})", qref(q1));
                } else if g.kind == GateKind::Ryy {
                    let _ = writeln!(out, "  call void @__quantum__qis__h__body({})", qref(q0));
                    let _ = writeln!(out, "  call void @__quantum__qis__s__body({})", qref(q0));
                    let _ = writeln!(out, "  call void @__quantum__qis__h__body({})", qref(q1));
                    let _ = writeln!(out, "  call void @__quantum__qis__s__body({})", qref(q1));
                }
            }
            GateKind::CRx | GateKind::CRy | GateKind::CRz => {
                let a = emit_angle(&mut out, g.param, &mut reg_id);
                let h = format!("%h{reg_id}"); reg_id += 1;
                let nh = format!("%nh{reg_id}"); reg_id += 1;
                let _ = writeln!(out, "  {h} = fmul double {a}, 5.0e-1");
                let _ = writeln!(out, "  {nh} = fneg double {h}");
                let rot = if g.kind == GateKind::CRy { "ry" } else { "rz" };
                if g.kind == GateKind::CRx {
                    let _ = writeln!(out, "  call void @__quantum__qis__h__body({})", qref(q1));
                }
                let _ = writeln!(out, "  call void @__quantum__qis__{rot}__body(double {h}, {})", qref(q1));
                let _ = writeln!(out, "  call void @__quantum__qis__cnot__body({}, {})", qref(q0), qref(q1));
                let _ = writeln!(out, "  call void @__quantum__qis__{rot}__body(double {nh}, {})", qref(q1));
                let _ = writeln!(out, "  call void @__quantum__qis__cnot__body({}, {})", qref(q0), qref(q1));
                if g.kind == GateKind::CRx {
                    let _ = writeln!(out, "  call void @__quantum__qis__h__body({})", qref(q1));
                }
            }
        }
    }

    if let Some(basis) = measure_basis {
        for (q, &p) in basis.iter().enumerate().take(n) {
            match p {
                Pauli::X => { let _ = writeln!(out, "  call void @__quantum__qis__h__body({})", qref(q)); }
                Pauli::Y => {
                    let _ = writeln!(out, "  call void @__quantum__qis__s__adj({})", qref(q));
                    let _ = writeln!(out, "  call void @__quantum__qis__h__body({})", qref(q));
                }
                Pauli::Z | Pauli::I => {}
            }
        }
    }

    for q in 0..n {
        let _ = writeln!(out, "  call void @__quantum__qis__m__body({}, %Result* inttoptr (i64 {q} to %Result*))", qref(q));
    }
    let _ = writeln!(out, "  ret i64 0");
    let _ = writeln!(out, "}}");
    let _ = writeln!(out);
    let _ = writeln!(out, "attributes #0 = {{ \"entry_point\" \"qir_profiles\"=\"base_profile\" \"required_num_qubits\"=\"{n}\" \"required_num_results\"=\"{n}\" }}");
    let _ = writeln!(out, "!llvm.module.flags = !{{!0, !1, !2, !3}}");
    let _ = writeln!(out, "!0 = !{{i32 1, !\"qir_major_version\", i32 1}}");
    let _ = writeln!(out, "!1 = !{{i32 7, !\"qir_minor_version\", i32 0}}");
    let _ = writeln!(out, "!2 = !{{i32 1, !\"dynamic_qubit_management\", i1 false}}");
    let _ = writeln!(out, "!3 = !{{i32 1, !\"dynamic_result_management\", i1 false}}");
    Ok(out)
}
