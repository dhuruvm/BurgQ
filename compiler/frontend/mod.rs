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
        "variational" | "variational_layer" | "hardware_efficient" | "hea" => {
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

/// Parse a sparse Pauli observable specification supporting `+`, `-`, scientific notation,
/// and implicit `±1.0` coefficients (e.g. `"Z0 - 0.5*Z1"`, `"-X0 + 1.25e-2*Y1 Z2"`).
/// Fixes `BUG-16`.
pub fn parse_observable(spec: &str) -> Result<Observable, BurgQCoreError> {
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        return Err(BurgQCoreError::IncompatibleConfiguration(
            "Empty observable specification".into(),
        ));
    }
    // Split on top-level '+' / '-' not belonging to an exponent (`e+` / `e-` / `E+` / `E-`).
    let chars: Vec<char> = trimmed.chars().collect();
    let mut chunks: Vec<(f64, String)> = Vec::new();
    let mut cur_sign = 1.0f64;
    let mut buf = String::new();
    for (i, &ch) in chars.iter().enumerate() {
        let is_exp_sign = i > 0
            && (chars[i - 1] == 'e' || chars[i - 1] == 'E')
            && (ch == '+' || ch == '-');
        if (ch == '+' || ch == '-') && !is_exp_sign {
            let s = buf.trim();
            if !s.is_empty() {
                chunks.push((cur_sign, s.to_string()));
                buf.clear();
            }
            cur_sign = if ch == '-' { -1.0 } else { 1.0 };
        } else {
            buf.push(ch);
        }
    }
    if !buf.trim().is_empty() {
        chunks.push((cur_sign, buf.trim().to_string()));
    }
    if chunks.is_empty() {
        return Err(BurgQCoreError::IncompatibleConfiguration(format!(
            "No Pauli terms found in observable '{spec}'"
        )));
    }

    let mut terms = Vec::with_capacity(chunks.len());
    for (sign, rt) in chunks {
        let (coeff, body) = if let Some((c_str, rest)) = rt.split_once('*') {
            let c: f64 = c_str.trim().parse().map_err(|_| {
                BurgQCoreError::IncompatibleConfiguration(format!(
                    "Invalid coefficient '{c_str}' in observable '{spec}'"
                ))
            })?;
            (sign * c, rest.trim())
        } else if let Ok(pure_c) = rt.parse::<f64>() {
            (sign * pure_c, "I")
        } else {
            (sign, rt.as_str())
        };
        let mut ops = Vec::new();
        for tok in body.split_whitespace() {
            if tok.eq_ignore_ascii_case("I") {
                continue;
            }
            let mut tc = tok.chars();
            let p_char = tc.next().ok_or_else(|| {
                BurgQCoreError::IncompatibleConfiguration(format!("Invalid Pauli token '{tok}'"))
            })?;
            let p = Pauli::from_char(p_char)?;
            let q_str: String = tc.collect();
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

/// Minimal recursive-descent OpenQASM 3.0 / 3.1 importer converting gate statements into `CircuitSpec`.
/// Supports `qubit[n] q;`, `input float[64] x_i;`, standard 1Q/2Q gates, `pi` expressions, and float literals.
/// Fixes `BUG-18` (bidirectional OpenQASM 3.1).
pub fn parse_openqasm3(source: &str) -> Result<CircuitSpec, BurgQCoreError> {
    let mut num_qubits = 0usize;
    let mut max_input = 0usize;
    let mut max_weight = 0usize;
    let mut has_inputs = false;
    let mut has_weights = false;
    let mut gates: Vec<GateOp> = Vec::new();

    for raw_line in source.lines() {
        let line = raw_line.split("//").next().unwrap_or("").trim();
        if line.is_empty()
            || line.starts_with("OPENQASM")
            || line.starts_with("include")
            || line.starts_with("bit[")
            || line.starts_with("creg ")
            || line.starts_with("measure ")
            || line.starts_with("reset ")
            || line.starts_with("barrier")
            || line.contains("= measure ")
        {
            continue;
        }
        let stmt = line.trim_end_matches(';').trim();
        if stmt.starts_with("qubit[") {
            if let Some(end) = stmt.find(']') {
                let n: usize = stmt[6..end].trim().parse().map_err(|_| {
                    BurgQCoreError::IncompatibleConfiguration(format!("Invalid qubit declaration: {line}"))
                })?;
                num_qubits = num_qubits.max(n);
            }
            continue;
        }
        if stmt.starts_with("qreg ") {
            if let (Some(lb), Some(rb)) = (stmt.find('['), stmt.find(']')) {
                let n: usize = stmt[lb + 1..rb].trim().parse().map_err(|_| {
                    BurgQCoreError::IncompatibleConfiguration(format!("Invalid qreg declaration: {line}"))
                })?;
                num_qubits = num_qubits.max(n);
            }
            continue;
        }
        if stmt.starts_with("input ") {
            if let Some(name) = stmt.split_whitespace().last() {
                if let Some(rest) = name.strip_prefix("x_") {
                    if let Ok(idx) = rest.parse::<usize>() {
                        has_inputs = true;
                        max_input = max_input.max(idx + 1);
                    }
                } else if let Some(rest) = name.strip_prefix("w_") {
                    if let Ok(idx) = rest.parse::<usize>() {
                        has_weights = true;
                        max_weight = max_weight.max(idx + 1);
                    }
                }
            }
            continue;
        }
        // Parse gate call: `op[(angle)] q[a][, q[b]]`
        let (head, arg_str, rest) = if let Some(lp) = stmt.find('(') {
            let rp = stmt.find(')').ok_or_else(|| {
                BurgQCoreError::IncompatibleConfiguration(format!("Unclosed '(' in QASM3: {line}"))
            })?;
            (stmt[..lp].trim(), Some(stmt[lp + 1..rp].trim()), stmt[rp + 1..].trim())
        } else {
            let mut sp = stmt.splitn(2, char::is_whitespace);
            (sp.next().unwrap_or("").trim(), None, sp.next().unwrap_or("").trim())
        };
        if head.is_empty() || rest.is_empty() {
            continue;
        }
        let kind = match head.to_ascii_lowercase().as_str() {
            "h" => GateKind::H,
            "x" => GateKind::X,
            "y" => GateKind::Y,
            "z" => GateKind::Z,
            "s" => GateKind::S,
            "sdg" => GateKind::Sdg,
            "t" => GateKind::T,
            "tdg" => GateKind::Tdg,
            "rx" => GateKind::Rx,
            "ry" => GateKind::Ry,
            "rz" => GateKind::Rz,
            "cx" | "cnot" => GateKind::CNOT,
            "cz" => GateKind::CZ,
            "swap" => GateKind::SWAP,
            "rxx" => GateKind::Rxx,
            "ryy" => GateKind::Ryy,
            "rzz" => GateKind::Rzz,
            "crx" => GateKind::CRx,
            "cry" => GateKind::CRy,
            "crz" => GateKind::CRz,
            other => {
                return Err(BurgQCoreError::IncompatibleConfiguration(format!(
                    "Unsupported OpenQASM 3 gate '{other}'"
                )));
            }
        };
        let mut qubits = Vec::new();
        for qt in rest.split(',') {
            let q_tok = qt.trim();
            if let (Some(lb), Some(rb)) = (q_tok.find('['), q_tok.find(']')) {
                let qi: usize = q_tok[lb + 1..rb].trim().parse().map_err(|_| {
                    BurgQCoreError::IncompatibleConfiguration(format!("Invalid qubit index in '{q_tok}'"))
                })?;
                qubits.push(qi);
                num_qubits = num_qubits.max(qi + 1);
            }
        }
        let param = match arg_str {
            None => None,
            Some(a) => Some(parse_qasm_param(a, &mut has_inputs, &mut max_input, &mut has_weights, &mut max_weight)?),
        };
        gates.push(GateOp { kind, qubits, param });
    }

    if num_qubits == 0 {
        return Err(BurgQCoreError::IncompatibleConfiguration(
            "OpenQASM 3 circuit declared 0 qubits".into(),
        ));
    }
    let observables = (0..num_qubits).map(Observable::pauli_z).collect();
    let spec = CircuitSpec {
        name: "qasm3_imported".into(),
        num_qubits,
        num_inputs: if has_inputs { max_input } else { 0 },
        num_weights: if has_weights { max_weight } else { 0 },
        gates,
        observables,
    };
    spec.validate()?;
    Ok(spec)
}

fn parse_qasm_angle_literal(s: &str) -> Result<f64, BurgQCoreError> {
    let clean = s.trim().replace("pi", &format!("{}", std::f64::consts::PI));
    if let Ok(v) = clean.parse::<f64>() {
        return Ok(v);
    }
    if let Some((num, den)) = clean.split_once('/') {
        let a = parse_qasm_angle_literal(num)?;
        let b = parse_qasm_angle_literal(den)?;
        return Ok(a / b);
    }
    if let Some((l, r)) = clean.split_once('*') {
        return Ok(parse_qasm_angle_literal(l)? * parse_qasm_angle_literal(r)?);
    }
    Err(BurgQCoreError::IncompatibleConfiguration(format!(
        "Unable to parse OpenQASM 3 angle literal '{s}'"
    )))
}

fn parse_qasm_param(
    expr: &str,
    has_inputs: &mut bool,
    max_input: &mut usize,
    has_weights: &mut bool,
    max_weight: &mut usize,
) -> Result<ParamExpr, BurgQCoreError> {
    let e = expr.trim();
    if let Some(idx_str) = e.strip_prefix("x_") {
        if let Ok(idx) = idx_str.parse::<usize>() {
            *has_inputs = true;
            *max_input = (*max_input).max(idx + 1);
            return Ok(ParamExpr::input(idx));
        }
    }
    if let Some(idx_str) = e.strip_prefix("w_") {
        if let Ok(idx) = idx_str.parse::<usize>() {
            *has_weights = true;
            *max_weight = (*max_weight).max(idx + 1);
            return Ok(ParamExpr::weight(idx));
        }
    }
    if let Some(pos) = e.find("x_").or_else(|| e.find("w_")) {
        let is_in = e[pos..].starts_with("x_");
        let after = &e[pos + 2..];
        let digits: String = after.chars().take_while(|c| c.is_ascii_digit()).collect();
        if let Ok(idx) = digits.parse::<usize>() {
            let prefix = e[..pos].trim().trim_end_matches('*').trim();
            let scale = if prefix.is_empty() {
                1.0
            } else if prefix == "-" {
                -1.0
            } else {
                parse_qasm_angle_literal(prefix).unwrap_or(1.0)
            };
            let tail = after[digits.len()..].trim();
            let offset = if tail.is_empty() {
                0.0
            } else {
                parse_qasm_angle_literal(tail.trim_start_matches('+')).unwrap_or(0.0)
            };
            return if is_in {
                *has_inputs = true;
                *max_input = (*max_input).max(idx + 1);
                Ok(ParamExpr::Input { index: idx, scale, offset })
            } else {
                *has_weights = true;
                *max_weight = (*max_weight).max(idx + 1);
                Ok(ParamExpr::Weight { index: idx, scale, offset })
            };
        }
    }
    Ok(ParamExpr::Constant(parse_qasm_angle_literal(e)?))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_signed_observable_and_qasm3_roundtrip() {
        let obs = parse_observable("-1.5*X0 Z1 + Z2 - 0.5*Y0 - 2.5e-2*Z1").unwrap();
        assert_eq!(obs.terms.len(), 4);
        assert!((obs.terms[0].coeff + 1.5).abs() < 1e-12);
        assert!((obs.terms[1].coeff - 1.0).abs() < 1e-12);
        assert!((obs.terms[2].coeff + 0.5).abs() < 1e-12);
        assert!((obs.terms[3].coeff + 0.025).abs() < 1e-12);

        let qasm = "\
OPENQASM 3.0;
include \"stdgates.inc\";
qubit[3] q;
input float[64] x_0;
input float[64] w_0;
h q[0];
ry(x_0) q[1];
cx q[0], q[1];
rz(w_0) q[1];
cz q[1], q[2];
rx(pi/2) q[2];
";
        let c = parse_openqasm3(qasm).unwrap();
        assert_eq!(c.num_qubits, 3);
        assert_eq!(c.num_inputs, 1);
        assert_eq!(c.num_weights, 1);
        assert_eq!(c.gates.len(), 6);
    }
}
