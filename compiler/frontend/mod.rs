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
    let mut pending_sign = false;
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
                pending_sign = true;
            } else if pending_sign {
                return Err(BurgQCoreError::IncompatibleConfiguration(format!(
                    "Consecutive sign operators in observable '{spec}'"
                )));
            } else {
                pending_sign = true;
            }
            cur_sign = if ch == '-' { -1.0 } else { 1.0 };
        } else {
            if !ch.is_whitespace() {
                pending_sign = false;
            }
            buf.push(ch);
        }
    }
    if pending_sign && buf.trim().is_empty() {
        return Err(BurgQCoreError::IncompatibleConfiguration(format!(
            "Trailing sign operator in observable '{spec}'"
        )));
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
        if !coeff.is_finite() {
            return Err(BurgQCoreError::NonFiniteValue {
                context: format!("observable '{spec}' coefficient"),
            });
        }
        let mut ops: Vec<(usize, Pauli)> = Vec::new();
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
            if ops.iter().any(|&(existing_q, _)| existing_q == q) {
                return Err(BurgQCoreError::IncompatibleConfiguration(format!(
                    "Duplicate Pauli operator on qubit {q} in observable term '{rt}'"
                )));
            }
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

    const MAX_QASM_PARAMS: usize = 1_000_000;
    for raw_line in source.lines() {
        let line = raw_line.split("//").next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        for raw_stmt in line.split(';') {
            let stmt = raw_stmt.trim();
            if stmt.is_empty()
                || stmt.starts_with("OPENQASM")
                || stmt.starts_with("include")
                || stmt.starts_with("bit[")
                || stmt.starts_with("creg ")
                || stmt.starts_with("measure ")
                || stmt.starts_with("reset ")
                || stmt.starts_with("barrier")
                || stmt.contains("= measure ")
            {
                continue;
            }
            if stmt.starts_with("qubit[") {
                let end = stmt.find(']').filter(|&e| e > 6).ok_or_else(|| {
                    BurgQCoreError::IncompatibleConfiguration(format!("Invalid qubit declaration: {stmt}"))
                })?;
                let n: usize = stmt[6..end].trim().parse().map_err(|_| {
                    BurgQCoreError::IncompatibleConfiguration(format!("Invalid qubit declaration: {stmt}"))
                })?;
                if n > burgq_core::MAX_CLIFFORD_QUBITS {
                    return Err(BurgQCoreError::InvalidQubitCount(n));
                }
                num_qubits = num_qubits.max(n);
                continue;
            }
            if stmt.starts_with("qreg ") {
                let (lb, rb) = match (stmt.find('['), stmt.find(']')) {
                    (Some(lb), Some(rb)) if lb + 1 < rb => (lb, rb),
                    _ => {
                        return Err(BurgQCoreError::IncompatibleConfiguration(format!(
                            "Invalid qreg declaration: {stmt}"
                        )));
                    }
                };
                let n: usize = stmt[lb + 1..rb].trim().parse().map_err(|_| {
                    BurgQCoreError::IncompatibleConfiguration(format!("Invalid qreg declaration: {stmt}"))
                })?;
                if n > burgq_core::MAX_CLIFFORD_QUBITS {
                    return Err(BurgQCoreError::InvalidQubitCount(n));
                }
                num_qubits = num_qubits.max(n);
                continue;
            }
            if stmt.starts_with("input ") {
                if let Some(name) = stmt.split_whitespace().last() {
                    if let Some(rest) = name.strip_prefix("x_") {
                        if let Ok(idx) = rest.parse::<usize>() {
                            let next = idx.checked_add(1).filter(|&v| v <= MAX_QASM_PARAMS).ok_or_else(|| {
                                BurgQCoreError::IncompatibleConfiguration(format!("Input index overflow in '{stmt}'"))
                            })?;
                            has_inputs = true;
                            max_input = max_input.max(next);
                        }
                    } else if let Some(rest) = name.strip_prefix("w_") {
                        if let Ok(idx) = rest.parse::<usize>() {
                            let next = idx.checked_add(1).filter(|&v| v <= MAX_QASM_PARAMS).ok_or_else(|| {
                                BurgQCoreError::IncompatibleConfiguration(format!("Weight index overflow in '{stmt}'"))
                            })?;
                            has_weights = true;
                            max_weight = max_weight.max(next);
                        }
                    } else if (name == "x" || name == "w") && stmt.contains("array[") {
                        if let (Some(comma), Some(rb)) = (stmt.rfind(','), stmt.rfind(']')) {
                            if comma + 1 < rb {
                                if let Ok(len) = stmt[comma + 1..rb].trim().parse::<usize>() {
                                    if len > MAX_QASM_PARAMS {
                                        return Err(BurgQCoreError::IncompatibleConfiguration(format!(
                                            "Parameter array length overflow in '{stmt}'"
                                        )));
                                    }
                                    if name == "x" {
                                        has_inputs = true;
                                        max_input = max_input.max(len);
                                    } else {
                                        has_weights = true;
                                        max_weight = max_weight.max(len);
                                    }
                                }
                            }
                        }
                    }
                }
                continue;
            }
            // Parse gate call: `op[(angle)] q[a][, q[b]]`
            let (head, arg_str, rest) = if let Some(lp) = stmt.find('(') {
                let rp = stmt.rfind(')').filter(|&r| r > lp).ok_or_else(|| {
                    BurgQCoreError::IncompatibleConfiguration(format!("Malformed parentheses in QASM3: {stmt}"))
                })?;
                (stmt[..lp].trim(), Some(stmt[lp + 1..rp].trim()), stmt[rp + 1..].trim())
            } else {
                if stmt.contains(')') {
                    return Err(BurgQCoreError::IncompatibleConfiguration(format!(
                        "Unexpected ')' in QASM3: {stmt}"
                    )));
                }
                let mut sp = stmt.splitn(2, char::is_whitespace);
                (sp.next().unwrap_or("").trim(), None, sp.next().unwrap_or("").trim())
            };
            if head.is_empty() || rest.is_empty() {
                return Err(BurgQCoreError::IncompatibleConfiguration(format!(
                    "Malformed OpenQASM 3 statement: {stmt}"
                )));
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
                let (lb, rb) = match (q_tok.find('['), q_tok.find(']')) {
                    (Some(lb), Some(rb)) if lb + 1 < rb => (lb, rb),
                    _ => {
                        return Err(BurgQCoreError::IncompatibleConfiguration(format!(
                            "Invalid qubit operand '{q_tok}'"
                        )));
                    }
                };
                let qi: usize = q_tok[lb + 1..rb].trim().parse().map_err(|_| {
                    BurgQCoreError::IncompatibleConfiguration(format!("Invalid qubit index in '{q_tok}'"))
                })?;
                let needed = qi.checked_add(1).ok_or(BurgQCoreError::InvalidQubitCount(usize::MAX))?;
                if needed > burgq_core::MAX_CLIFFORD_QUBITS {
                    return Err(BurgQCoreError::InvalidQubitCount(needed));
                }
                qubits.push(qi);
                num_qubits = num_qubits.max(needed);
            }
            let param = match arg_str {
                None => None,
                Some(a) => Some(parse_qasm_param(
                    a,
                    &mut has_inputs,
                    &mut max_input,
                    &mut has_weights,
                    &mut max_weight,
                )?),
            };
            gates.push(GateOp { kind, qubits, param });
        }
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

struct AngleParser<'a> {
    src: &'a [u8],
    pos: usize,
}

impl<'a> AngleParser<'a> {
    fn new(s: &'a str) -> Self {
        Self { src: s.as_bytes(), pos: 0 }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.src.len() && self.src[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn parse_expr(&mut self) -> Result<f64, BurgQCoreError> {
        let mut lhs = self.parse_term()?;
        loop {
            self.skip_ws();
            if self.pos >= self.src.len() {
                break;
            }
            match self.src[self.pos] {
                b'+' => {
                    self.pos += 1;
                    lhs += self.parse_term()?;
                }
                b'-' => {
                    self.pos += 1;
                    lhs -= self.parse_term()?;
                }
                _ => break,
            }
        }
        if !lhs.is_finite() {
            return Err(BurgQCoreError::NonFiniteValue {
                context: "OpenQASM 3 angle expression".into(),
            });
        }
        Ok(lhs)
    }

    fn parse_term(&mut self) -> Result<f64, BurgQCoreError> {
        let mut lhs = self.parse_unary()?;
        loop {
            self.skip_ws();
            if self.pos >= self.src.len() {
                break;
            }
            match self.src[self.pos] {
                b'*' => {
                    self.pos += 1;
                    lhs *= self.parse_unary()?;
                }
                b'/' => {
                    self.pos += 1;
                    let rhs = self.parse_unary()?;
                    if rhs == 0.0 {
                        return Err(BurgQCoreError::IncompatibleConfiguration(
                            "Division by zero in OpenQASM 3 angle expression".into(),
                        ));
                    }
                    lhs /= rhs;
                }
                _ => break,
            }
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self) -> Result<f64, BurgQCoreError> {
        self.skip_ws();
        if self.pos < self.src.len() {
            if self.src[self.pos] == b'+' {
                self.pos += 1;
                return self.parse_unary();
            }
            if self.src[self.pos] == b'-' {
                self.pos += 1;
                return Ok(-self.parse_unary()?);
            }
        }
        self.parse_primary()
    }

    fn parse_primary(&mut self) -> Result<f64, BurgQCoreError> {
        self.skip_ws();
        if self.pos >= self.src.len() {
            return Err(BurgQCoreError::IncompatibleConfiguration(
                "Unexpected end of OpenQASM 3 angle literal".into(),
            ));
        }
        if self.src[self.pos] == b'(' {
            self.pos += 1;
            let v = self.parse_expr()?;
            self.skip_ws();
            if self.pos >= self.src.len() || self.src[self.pos] != b')' {
                return Err(BurgQCoreError::IncompatibleConfiguration(
                    "Unclosed '(' in OpenQASM 3 angle literal".into(),
                ));
            }
            self.pos += 1;
            return Ok(v);
        }
        let rest = &self.src[self.pos..];
        if rest.len() >= 2
            && rest[0].eq_ignore_ascii_case(&b'p')
            && rest[1].eq_ignore_ascii_case(&b'i')
            && (rest.len() == 2 || !(rest[2].is_ascii_alphanumeric() || rest[2] == b'_'))
        {
            self.pos += 2;
            return Ok(std::f64::consts::PI);
        }
        let start = self.pos;
        let mut saw_digit = false;
        while self.pos < self.src.len() && self.src[self.pos].is_ascii_digit() {
            saw_digit = true;
            self.pos += 1;
        }
        if self.pos < self.src.len() && self.src[self.pos] == b'.' {
            self.pos += 1;
            while self.pos < self.src.len() && self.src[self.pos].is_ascii_digit() {
                saw_digit = true;
                self.pos += 1;
            }
        }
        if saw_digit
            && self.pos < self.src.len()
            && (self.src[self.pos] == b'e' || self.src[self.pos] == b'E')
        {
            self.pos += 1;
            if self.pos < self.src.len() && (self.src[self.pos] == b'+' || self.src[self.pos] == b'-') {
                self.pos += 1;
            }
            while self.pos < self.src.len() && self.src[self.pos].is_ascii_digit() {
                self.pos += 1;
            }
        }
        if !saw_digit {
            return Err(BurgQCoreError::IncompatibleConfiguration(
                "Invalid token in OpenQASM 3 angle literal".into(),
            ));
        }
        let s = std::str::from_utf8(&self.src[start..self.pos]).map_err(|_| {
            BurgQCoreError::IncompatibleConfiguration("Invalid UTF-8 in OpenQASM 3 angle literal".into())
        })?;
        let val: f64 = s.parse().map_err(|_| {
            BurgQCoreError::IncompatibleConfiguration(format!("Invalid float '{s}' in OpenQASM 3 angle literal"))
        })?;
        if !val.is_finite() {
            return Err(BurgQCoreError::NonFiniteValue {
                context: format!("OpenQASM 3 angle literal '{s}'"),
            });
        }
        Ok(val)
    }
}

fn parse_qasm_angle_literal(s: &str) -> Result<f64, BurgQCoreError> {
    let mut parser = AngleParser::new(s);
    let val = parser.parse_expr()?;
    parser.skip_ws();
    if parser.pos != parser.src.len() {
        return Err(BurgQCoreError::IncompatibleConfiguration(format!(
            "Unable to parse OpenQASM 3 angle literal '{s}'"
        )));
    }
    Ok(val)
}

fn strip_outer_parens(mut s: &str) -> &str {
    loop {
        let t = s.trim();
        if t.starts_with('(') && t.ends_with(')') {
            let mut depth = 0i32;
            let mut wraps_all = true;
            for (i, ch) in t.char_indices() {
                match ch {
                    '(' => depth += 1,
                    ')' => {
                        depth -= 1;
                        if depth == 0 && i + 1 < t.len() {
                            wraps_all = false;
                            break;
                        }
                    }
                    _ => {}
                }
            }
            if wraps_all && depth == 0 {
                s = &t[1..t.len() - 1];
                continue;
            }
        }
        return t;
    }
}

fn find_param_ref(e: &str) -> Option<(usize, usize, bool, usize)> {
    // Match `x_<digits>`, `w_<digits>`, `x[<digits>]`, `w[<digits>]`
    let bytes = e.as_bytes();
    for i in 0..bytes.len() {
        let ch = bytes[i];
        if (ch == b'x' || ch == b'w') && (i == 0 || !(bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_')) {
            let is_in = ch == b'x';
            if i + 1 < bytes.len() && bytes[i + 1] == b'_' {
                let start = i + 2;
                let mut end = start;
                while end < bytes.len() && bytes[end].is_ascii_digit() {
                    end += 1;
                }
                if end > start {
                    if let Ok(idx) = e[start..end].parse::<usize>() {
                        return Some((i, end, is_in, idx));
                    }
                }
            } else if i + 1 < bytes.len() && bytes[i + 1] == b'[' {
                let start = i + 2;
                let mut end = start;
                while end < bytes.len() && bytes[end].is_ascii_digit() {
                    end += 1;
                }
                if end > start && end < bytes.len() && bytes[end] == b']' {
                    if let Ok(idx) = e[start..end].parse::<usize>() {
                        return Some((i, end + 1, is_in, idx));
                    }
                }
            }
        }
    }
    None
}

fn parse_qasm_param(
    expr: &str,
    has_inputs: &mut bool,
    max_input: &mut usize,
    has_weights: &mut bool,
    max_weight: &mut usize,
) -> Result<ParamExpr, BurgQCoreError> {
    const MAX_QASM_PARAMS: usize = 1_000_000;
    let e = strip_outer_parens(expr);
    if let Some((start, end, is_in, idx)) = find_param_ref(e) {
        let next = idx.checked_add(1).filter(|&v| v <= MAX_QASM_PARAMS).ok_or_else(|| {
            BurgQCoreError::IncompatibleConfiguration(format!("Parameter index overflow in '{expr}'"))
        })?;
        let prefix = e[..start].trim();
        let scale = if prefix.is_empty() {
            1.0
        } else if prefix == "-" {
            -1.0
        } else if prefix == "+" {
            1.0
        } else if let Some(lhs) = prefix.strip_suffix('*') {
            parse_qasm_angle_literal(lhs.trim())?
        } else {
            return Err(BurgQCoreError::IncompatibleConfiguration(format!(
                "Invalid affine scale prefix '{prefix}' in OpenQASM 3 parameter '{expr}'"
            )));
        };
        let tail = e[end..].trim();
        let offset = if tail.is_empty() {
            0.0
        } else if tail.starts_with('+') || tail.starts_with('-') {
            parse_qasm_angle_literal(tail)?
        } else {
            return Err(BurgQCoreError::IncompatibleConfiguration(format!(
                "Invalid affine offset suffix '{tail}' in OpenQASM 3 parameter '{expr}'"
            )));
        };
        return if is_in {
            *has_inputs = true;
            *max_input = (*max_input).max(next);
            Ok(ParamExpr::Input { index: idx, scale, offset })
        } else {
            *has_weights = true;
            *max_weight = (*max_weight).max(next);
            Ok(ParamExpr::Weight { index: idx, scale, offset })
        };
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

    #[test]
    fn test_red_team_qasm3_and_observable_hardening() {
        // Left-associative arithmetic: pi/2*3 == 1.5*pi
        let v = parse_qasm_angle_literal("pi/2*3").unwrap();
        assert!((v - 1.5 * std::f64::consts::PI).abs() < 1e-12);
        // Reject division by zero
        assert!(parse_qasm_angle_literal("1/0").is_err());
        // Reject reversed brackets & parens without panicking
        assert!(parse_openqasm3("qreg q]2[\nh q[0];").is_err());
        assert!(parse_openqasm3("qubit[1] q;\nrx)0.5( q[0];").is_err());
        assert!(parse_openqasm3("qubit[1] q;\nh q]0[;").is_err());
        assert!(parse_openqasm3("qubit[1] q;\nh q[18446744073709551615];").is_err());
        // Multi-statement line & array-indexed symbolic params
        let multi = "OPENQASM 3.0;\ninput array[float[64], 2] x;\ninput array[float[64], 1] w;\nqubit[2] q;\nh q[0]; rx((2.0 * x[1] - 0.5)) q[1]; rz(w[0]) q[0];";
        let c = parse_openqasm3(multi).unwrap();
        assert_eq!(c.gates.len(), 3);
        assert_eq!(c.num_inputs, 2);
        assert_eq!(c.num_weights, 1);
        // Observable hardening: reject consecutive signs, NaN, and duplicate qubits
        assert!(parse_observable("--Z0").is_err());
        assert!(parse_observable("NaN*Z0").is_err());
        assert!(parse_observable("Z0 Z0").is_err());
    }
}
