use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::f64::consts::PI;
use thiserror::Error;

/// Maximum qubit count supported by the in-memory dense statevector simulator.
pub const MAX_SIMULATOR_QUBITS: usize = 26;
/// Maximum qubit count supported by exact density-matrix noisy simulation.
pub const MAX_DENSITY_MATRIX_QUBITS: usize = 12;
/// Maximum qubit count supported by the Matrix Product State (MPS) simulator.
pub const MAX_MPS_QUBITS: usize = 256;
/// Maximum qubit count supported by the bit-packed stabilizer Clifford simulator.
pub const MAX_CLIFFORD_QUBITS: usize = 4096;

/// Unified error type for BURG Q Rust core subsystems.
#[derive(Debug, Error, Clone, PartialEq)]
pub enum BurgQCoreError {
    #[error("Invalid qubit count {0}; expected 1..={max}", max = MAX_CLIFFORD_QUBITS)]
    InvalidQubitCount(usize),

    #[error("Qubit index {index} out of bounds for circuit with {num_qubits} qubits")]
    QubitOutOfBounds { index: usize, num_qubits: usize },

    #[error("Two-qubit gate {gate} requires distinct qubits, got ({q0}, {q1})")]
    DuplicateQubit {
        gate: String,
        q0: usize,
        q1: usize,
    },

    #[error("Parameter count mismatch for {kind}: expected {expected}, got {got}")]
    ParameterCountMismatch {
        kind: String,
        expected: usize,
        got: usize,
    },

    #[error("Parameter index {index} out of bounds for {kind} buffer of length {len}")]
    ParameterIndexOutOfBounds {
        kind: String,
        index: usize,
        len: usize,
    },

    #[error("Non-finite floating point value encountered in {context}")]
    NonFiniteValue { context: String },

    #[error("Memory budget exceeded: requested {requested} bytes (active={active}, limit={limit})")]
    BudgetExceeded {
        requested: usize,
        active: usize,
        limit: usize,
    },

    #[error("Incompatible execution configuration: {0}")]
    IncompatibleConfiguration(String),

    #[error("Graph validation error: {0}")]
    GraphError(String),

    #[error("Shape mismatch: {0}")]
    ShapeMismatch(String),

    #[error("Serialization error: {0}")]
    SerializationError(String),

    #[error("Checkpoint integrity check failed: {0}")]
    IntegrityError(String),

    #[error("IO error: {0}")]
    IoError(String),
}

/// Affine binding for a gate rotation angle.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum ParamExpr {
    Constant(f64),
    Input {
        index: usize,
        scale: f64,
        offset: f64,
    },
    Weight {
        index: usize,
        scale: f64,
        offset: f64,
    },
}

impl ParamExpr {
    #[inline]
    pub fn constant(value: f64) -> Self {
        Self::Constant(value)
    }

    #[inline]
    pub fn input(index: usize) -> Self {
        Self::Input {
            index,
            scale: 1.0,
            offset: 0.0,
        }
    }

    #[inline]
    pub fn weight(index: usize) -> Self {
        Self::Weight {
            index,
            scale: 1.0,
            offset: 0.0,
        }
    }

    #[inline]
    pub fn eval(&self, inputs: &[f64], weights: &[f64]) -> Result<f64, BurgQCoreError> {
        let val = match *self {
            ParamExpr::Constant(c) => c,
            ParamExpr::Input {
                index,
                scale,
                offset,
            } => {
                let x = *inputs.get(index).ok_or(BurgQCoreError::ParameterIndexOutOfBounds {
                    kind: "input".into(),
                    index,
                    len: inputs.len(),
                })?;
                scale * x + offset
            }
            ParamExpr::Weight {
                index,
                scale,
                offset,
            } => {
                let w = *weights.get(index).ok_or(BurgQCoreError::ParameterIndexOutOfBounds {
                    kind: "weight".into(),
                    index,
                    len: weights.len(),
                })?;
                scale * w + offset
            }
        };
        if !val.is_finite() {
            return Err(BurgQCoreError::NonFiniteValue {
                context: "gate parameter evaluation".into(),
            });
        }
        Ok(val)
    }

    #[inline]
    pub fn eval_shifted(&self, inputs: &[f64], weights: &[f64], delta: f64) -> Result<f64, BurgQCoreError> {
        let base = self.eval(inputs, weights)?;
        let val = base + delta;
        if !val.is_finite() {
            return Err(BurgQCoreError::NonFiniteValue {
                context: "shifted gate parameter evaluation".into(),
            });
        }
        Ok(val)
    }

    #[inline]
    pub fn with_offset(self, delta: f64) -> Self {
        match self {
            ParamExpr::Constant(c) => ParamExpr::Constant(c + delta),
            ParamExpr::Input {
                index,
                scale,
                offset,
            } => ParamExpr::Input {
                index,
                scale,
                offset: offset + delta,
            },
            ParamExpr::Weight {
                index,
                scale,
                offset,
            } => ParamExpr::Weight {
                index,
                scale,
                offset: offset + delta,
            },
        }
    }

    #[inline]
    pub fn scale(&self) -> f64 {
        match *self {
            ParamExpr::Constant(_) => 0.0,
            ParamExpr::Input { scale, .. } | ParamExpr::Weight { scale, .. } => scale,
        }
    }

    #[inline]
    pub fn is_parameterized(&self) -> bool {
        !matches!(self, ParamExpr::Constant(_))
    }

    /// Normalize a constant angle modulo 2*pi into (-pi, pi].
    #[inline]
    pub fn normalize_angle(angle: f64) -> f64 {
        let two_pi = 2.0 * PI;
        let mut r = angle % two_pi;
        if r <= -PI {
            r += two_pi;
        } else if r > PI {
            r -= two_pi;
        }
        r
    }
}

/// Gate operation kind using standard quantum computing conventions.
/// Rotation gates follow U(theta) = exp(-i * theta / 2 * P).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GateKind {
    // Fixed 1Q
    H,
    X,
    Y,
    Z,
    S,
    Sdg,
    T,
    Tdg,
    // Parameterized 1Q
    Rx,
    Ry,
    Rz,
    // Fixed 2Q
    CNOT,
    CZ,
    SWAP,
    // Parameterized 2Q Ising rotations (2-term parameter shift rule)
    Rxx,
    Ryy,
    Rzz,
    // Controlled Pauli rotations (4-term generalized parameter shift rule)
    CRx,
    CRy,
    CRz,
}

impl GateKind {
    /// Returns the integer opcode shared with the Q# tape executor.
    #[inline]
    pub fn opcode(self) -> i64 {
        match self {
            GateKind::H => 1,
            GateKind::X => 2,
            GateKind::Y => 3,
            GateKind::Z => 4,
            GateKind::S => 5,
            GateKind::Sdg => 6,
            GateKind::T => 7,
            GateKind::Tdg => 8,
            GateKind::Rx => 10,
            GateKind::Ry => 11,
            GateKind::Rz => 12,
            GateKind::CNOT => 20,
            GateKind::CZ => 21,
            GateKind::SWAP => 22,
            GateKind::Rxx => 30,
            GateKind::Ryy => 31,
            GateKind::Rzz => 32,
            GateKind::CRx => 40,
            GateKind::CRy => 41,
            GateKind::CRz => 42,
        }
    }

    #[inline]
    pub fn is_two_qubit(self) -> bool {
        matches!(
            self,
            GateKind::CNOT
                | GateKind::CZ
                | GateKind::SWAP
                | GateKind::Rxx
                | GateKind::Ryy
                | GateKind::Rzz
                | GateKind::CRx
                | GateKind::CRy
                | GateKind::CRz
        )
    }

    #[inline]
    pub fn is_parameterized(self) -> bool {
        matches!(
            self,
            GateKind::Rx
                | GateKind::Ry
                | GateKind::Rz
                | GateKind::Rxx
                | GateKind::Ryy
                | GateKind::Rzz
                | GateKind::CRx
                | GateKind::CRy
                | GateKind::CRz
        )
    }

    #[inline]
    pub fn is_controlled_rotation(self) -> bool {
        matches!(self, GateKind::CRx | GateKind::CRy | GateKind::CRz)
    }

    #[inline]
    pub fn is_two_term_shift(self) -> bool {
        matches!(
            self,
            GateKind::Rx
                | GateKind::Ry
                | GateKind::Rz
                | GateKind::Rxx
                | GateKind::Ryy
                | GateKind::Rzz
        )
    }

    pub fn name(self) -> &'static str {
        match self {
            GateKind::H => "H",
            GateKind::X => "X",
            GateKind::Y => "Y",
            GateKind::Z => "Z",
            GateKind::S => "S",
            GateKind::Sdg => "Sdg",
            GateKind::T => "T",
            GateKind::Tdg => "Tdg",
            GateKind::Rx => "Rx",
            GateKind::Ry => "Ry",
            GateKind::Rz => "Rz",
            GateKind::CNOT => "CNOT",
            GateKind::CZ => "CZ",
            GateKind::SWAP => "SWAP",
            GateKind::Rxx => "Rxx",
            GateKind::Ryy => "Ryy",
            GateKind::Rzz => "Rzz",
            GateKind::CRx => "CRx",
            GateKind::CRy => "CRy",
            GateKind::CRz => "CRz",
        }
    }

    pub fn from_name(s: &str) -> Result<Self, BurgQCoreError> {
        match s.to_ascii_lowercase().as_str() {
            "h" => Ok(GateKind::H),
            "x" => Ok(GateKind::X),
            "y" => Ok(GateKind::Y),
            "z" => Ok(GateKind::Z),
            "s" => Ok(GateKind::S),
            "sdg" | "s_dag" | "sadjoint" => Ok(GateKind::Sdg),
            "t" => Ok(GateKind::T),
            "tdg" | "t_dag" | "tadjoint" => Ok(GateKind::Tdg),
            "rx" => Ok(GateKind::Rx),
            "ry" => Ok(GateKind::Ry),
            "rz" => Ok(GateKind::Rz),
            "cnot" | "cx" => Ok(GateKind::CNOT),
            "cz" => Ok(GateKind::CZ),
            "swap" => Ok(GateKind::SWAP),
            "rxx" => Ok(GateKind::Rxx),
            "ryy" => Ok(GateKind::Ryy),
            "rzz" => Ok(GateKind::Rzz),
            "crx" => Ok(GateKind::CRx),
            "cry" => Ok(GateKind::CRy),
            "crz" => Ok(GateKind::CRz),
            other => Err(BurgQCoreError::IncompatibleConfiguration(format!(
                "Unknown gate kind '{other}'"
            ))),
        }
    }
}

/// A single quantum gate instruction in a circuit.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GateOp {
    pub kind: GateKind,
    pub qubits: Vec<usize>,
    pub param: Option<ParamExpr>,
}

impl GateOp {
    pub fn fixed_1q(kind: GateKind, q: usize) -> Self {
        Self {
            kind,
            qubits: vec![q],
            param: None,
        }
    }

    pub fn param_1q(kind: GateKind, q: usize, param: ParamExpr) -> Self {
        Self {
            kind,
            qubits: vec![q],
            param: Some(param),
        }
    }

    pub fn fixed_2q(kind: GateKind, q0: usize, q1: usize) -> Self {
        Self {
            kind,
            qubits: vec![q0, q1],
            param: None,
        }
    }

    pub fn param_2q(kind: GateKind, q0: usize, q1: usize, param: ParamExpr) -> Self {
        Self {
            kind,
            qubits: vec![q0, q1],
            param: Some(param),
        }
    }

    pub fn validate(&self, num_qubits: usize, num_inputs: usize, num_weights: usize) -> Result<(), BurgQCoreError> {
        let expected_qubits = if self.kind.is_two_qubit() { 2 } else { 1 };
        if self.qubits.len() != expected_qubits {
            return Err(BurgQCoreError::IncompatibleConfiguration(format!(
                "Gate {} expects {} qubits, got {}",
                self.kind.name(),
                expected_qubits,
                self.qubits.len()
            )));
        }
        for &q in &self.qubits {
            if q >= num_qubits {
                return Err(BurgQCoreError::QubitOutOfBounds {
                    index: q,
                    num_qubits,
                });
            }
        }
        if expected_qubits == 2 && self.qubits[0] == self.qubits[1] {
            return Err(BurgQCoreError::DuplicateQubit {
                gate: self.kind.name().into(),
                q0: self.qubits[0],
                q1: self.qubits[1],
            });
        }
        if self.kind.is_parameterized() && self.param.is_none() {
            return Err(BurgQCoreError::IncompatibleConfiguration(format!(
                "Parameterized gate {} requires a parameter expression",
                self.kind.name()
            )));
        }
        if !self.kind.is_parameterized() && self.param.is_some() {
            return Err(BurgQCoreError::IncompatibleConfiguration(format!(
                "Fixed gate {} cannot take a parameter expression",
                self.kind.name()
            )));
        }
        if let Some(expr) = self.param {
            match expr {
                ParamExpr::Constant(c) => {
                    if !c.is_finite() {
                        return Err(BurgQCoreError::NonFiniteValue {
                            context: format!("constant parameter for {}", self.kind.name()),
                        });
                    }
                }
                ParamExpr::Input { index, scale, offset } => {
                    if index >= num_inputs {
                        return Err(BurgQCoreError::ParameterIndexOutOfBounds {
                            kind: "input".into(),
                            index,
                            len: num_inputs,
                        });
                    }
                    if !scale.is_finite() || !offset.is_finite() {
                        return Err(BurgQCoreError::NonFiniteValue {
                            context: format!("input expr for {}", self.kind.name()),
                        });
                    }
                }
                ParamExpr::Weight { index, scale, offset } => {
                    if index >= num_weights {
                        return Err(BurgQCoreError::ParameterIndexOutOfBounds {
                            kind: "weight".into(),
                            index,
                            len: num_weights,
                        });
                    }
                    if !scale.is_finite() || !offset.is_finite() {
                        return Err(BurgQCoreError::NonFiniteValue {
                            context: format!("weight expr for {}", self.kind.name()),
                        });
                    }
                }
            }
        }
        Ok(())
    }
}

/// Single-qubit Pauli operator.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Pauli {
    I,
    X,
    Y,
    Z,
}

impl Pauli {
    /// Integer code shared with Q# measurement module: I=0, X=1, Y=2, Z=3.
    #[inline]
    pub fn code(self) -> i64 {
        match self {
            Pauli::I => 0,
            Pauli::X => 1,
            Pauli::Y => 2,
            Pauli::Z => 3,
        }
    }

    pub fn from_char(c: char) -> Result<Self, BurgQCoreError> {
        match c.to_ascii_uppercase() {
            'I' => Ok(Pauli::I),
            'X' => Ok(Pauli::X),
            'Y' => Ok(Pauli::Y),
            'Z' => Ok(Pauli::Z),
            other => Err(BurgQCoreError::IncompatibleConfiguration(format!(
                "Invalid Pauli character '{other}'"
            ))),
        }
    }

    pub fn as_char(self) -> char {
        match self {
            Pauli::I => 'I',
            Pauli::X => 'X',
            Pauli::Y => 'Y',
            Pauli::Z => 'Z',
        }
    }
}

/// Weighted tensor product of single-qubit Pauli operators.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PauliTerm {
    pub coeff: f64,
    /// Sorted list of `(qubit_index, pauli)` excluding Identity terms.
    pub ops: Vec<(usize, Pauli)>,
}

impl PauliTerm {
    pub fn new(coeff: f64, ops: Vec<(usize, Pauli)>) -> Self {
        let mut cleaned: Vec<(usize, Pauli)> = ops
            .into_iter()
            .filter(|(_, p)| *p != Pauli::I)
            .collect();
        cleaned.sort_by_key(|(q, _)| *q);
        Self { coeff, ops: cleaned }
    }

    pub fn z(q: usize) -> Self {
        Self::new(1.0, vec![(q, Pauli::Z)])
    }

    pub fn x(q: usize) -> Self {
        Self::new(1.0, vec![(q, Pauli::X)])
    }

    pub fn y(q: usize) -> Self {
        Self::new(1.0, vec![(q, Pauli::Y)])
    }

    /// Locality = number of non-identity Pauli factors.
    #[inline]
    pub fn locality(&self) -> usize {
        self.ops.len()
    }

    /// Format as sparse string e.g. "Z0 Z1" or "I".
    pub fn to_label(&self) -> String {
        if self.ops.is_empty() {
            return "I".to_string();
        }
        self.ops
            .iter()
            .map(|(q, p)| format!("{}{}", p.as_char(), q))
            .collect::<Vec<_>>()
            .join(" ")
    }

    /// Check qubit-wise commutativity (QWC) with a basis vector of length `num_qubits`.
    pub fn qwc_basis_vector(&self, num_qubits: usize) -> Vec<Pauli> {
        let mut basis = vec![Pauli::I; num_qubits];
        for &(q, p) in &self.ops {
            if q < num_qubits {
                basis[q] = p;
            }
        }
        basis
    }
}

/// Hermitian observable represented as a linear combination of Pauli terms.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Observable {
    pub name: String,
    pub terms: Vec<PauliTerm>,
}

impl Observable {
    pub fn single(name: impl Into<String>, term: PauliTerm) -> Self {
        Self {
            name: name.into(),
            terms: vec![term],
        }
    }

    pub fn pauli_z(q: usize) -> Self {
        Self::single(format!("Z{q}"), PauliTerm::z(q))
    }

    pub fn pauli_x(q: usize) -> Self {
        Self::single(format!("X{q}"), PauliTerm::x(q))
    }

    pub fn pauli_y(q: usize) -> Self {
        Self::single(format!("Y{q}"), PauliTerm::y(q))
    }

    pub fn max_locality(&self) -> usize {
        self.terms.iter().map(|t| t.locality()).max().unwrap_or(0)
    }
}

/// Noise channel configuration for Kraus density-matrix and trajectory simulation.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct NoiseConfig {
    pub depolarizing_1q: f64,
    pub depolarizing_2q: f64,
    pub phase_damping: f64,
    pub amplitude_damping: f64,
    pub readout_error: f64,
}

impl Default for NoiseConfig {
    fn default() -> Self {
        Self {
            depolarizing_1q: 0.0,
            depolarizing_2q: 0.0,
            phase_damping: 0.0,
            amplitude_damping: 0.0,
            readout_error: 0.0,
        }
    }
}

impl NoiseConfig {
    pub fn is_active(&self) -> bool {
        self.depolarizing_1q > 0.0
            || self.depolarizing_2q > 0.0
            || self.phase_damping > 0.0
            || self.amplitude_damping > 0.0
            || self.readout_error > 0.0
    }

    pub fn validate(&self) -> Result<(), BurgQCoreError> {
        let checks = [
            ("depolarizing_1q", self.depolarizing_1q, 1.0),
            ("depolarizing_2q", self.depolarizing_2q, 1.0),
            ("phase_damping", self.phase_damping, 1.0),
            ("amplitude_damping", self.amplitude_damping, 1.0),
            ("readout_error", self.readout_error, 0.5),
        ];
        for (name, val, upper) in checks {
            if !val.is_finite() || val < 0.0 || val > upper {
                return Err(BurgQCoreError::IncompatibleConfiguration(format!(
                    "Noise parameter '{name}' must be in [0.0, {upper}], got {val}"
                )));
            }
        }
        Ok(())
    }
}

/// Supported quantum gradient evaluation strategies.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum GradientMethod {
    Adjoint,
    ParameterShift,
    Spsa {
        perturbation: f64,
        num_samples: usize,
    },
    FiniteDiff {
        epsilon: f64,
    },
}

impl GradientMethod {
    pub fn validate(&self) -> Result<(), BurgQCoreError> {
        match *self {
            GradientMethod::Adjoint | GradientMethod::ParameterShift => Ok(()),
            GradientMethod::Spsa {
                perturbation,
                num_samples,
            } => {
                if !perturbation.is_finite() || perturbation <= 0.0 {
                    return Err(BurgQCoreError::IncompatibleConfiguration(format!(
                        "SPSA perturbation must be finite and > 0.0, got {perturbation}"
                    )));
                }
                if num_samples == 0 {
                    return Err(BurgQCoreError::IncompatibleConfiguration(
                        "SPSA num_samples must be >= 1".into(),
                    ));
                }
                Ok(())
            }
            GradientMethod::FiniteDiff { epsilon } => {
                if !epsilon.is_finite() || epsilon <= 0.0 {
                    return Err(BurgQCoreError::IncompatibleConfiguration(format!(
                        "FiniteDiff epsilon must be finite and > 0.0, got {epsilon}"
                    )));
                }
                Ok(())
            }
        }
    }
}

/// Complete parameterized circuit specification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CircuitSpec {
    pub name: String,
    pub num_qubits: usize,
    pub num_inputs: usize,
    pub num_weights: usize,
    pub gates: Vec<GateOp>,
    pub observables: Vec<Observable>,
}

/// A qubit-wise commuting measurement group: `(basis_per_qubit, member_(obs_idx, term_idx)_list)`.
pub type QwcGroup = (Vec<Pauli>, Vec<(usize, usize)>);

impl CircuitSpec {
    pub fn validate(&self) -> Result<(), BurgQCoreError> {
        if self.num_qubits == 0 || self.num_qubits > MAX_CLIFFORD_QUBITS {
            return Err(BurgQCoreError::InvalidQubitCount(self.num_qubits));
        }
        for gate in &self.gates {
            gate.validate(self.num_qubits, self.num_inputs, self.num_weights)?;
        }
        for obs in &self.observables {
            for term in &obs.terms {
                if !term.coeff.is_finite() {
                    return Err(BurgQCoreError::NonFiniteValue {
                        context: format!("observable '{}' coefficient", obs.name),
                    });
                }
                let mut seen_qubits = BTreeSet::new();
                for &(q, _) in &term.ops {
                    if q >= self.num_qubits {
                        return Err(BurgQCoreError::QubitOutOfBounds {
                            index: q,
                            num_qubits: self.num_qubits,
                        });
                    }
                    if !seen_qubits.insert(q) {
                        return Err(BurgQCoreError::IncompatibleConfiguration(format!(
                            "Observable '{}' contains duplicate Pauli operator on qubit {q}",
                            obs.name
                        )));
                    }
                }
            }
        }
        Ok(())
    }

    pub fn validate_params(&self, inputs: &[f64], weights: &[f64]) -> Result<(), BurgQCoreError> {
        if inputs.len() != self.num_inputs {
            return Err(BurgQCoreError::ParameterCountMismatch {
                kind: "input".into(),
                expected: self.num_inputs,
                got: inputs.len(),
            });
        }
        if weights.len() != self.num_weights {
            return Err(BurgQCoreError::ParameterCountMismatch {
                kind: "weight".into(),
                expected: self.num_weights,
                got: weights.len(),
            });
        }
        if inputs.iter().any(|v| !v.is_finite()) {
            return Err(BurgQCoreError::NonFiniteValue {
                context: "inputs".into(),
            });
        }
        if weights.iter().any(|v| !v.is_finite()) {
            return Err(BurgQCoreError::NonFiniteValue {
                context: "weights".into(),
            });
        }
        Ok(())
    }

    /// Compute exact DAG circuit depth (critical path length in gate layers).
    pub fn depth(&self) -> usize {
        if self.num_qubits == 0 || self.gates.is_empty() {
            return 0;
        }
        let mut layer_per_qubit = vec![0usize; self.num_qubits];
        for gate in &self.gates {
            let max_prev = gate
                .qubits
                .iter()
                .filter_map(|&q| layer_per_qubit.get(q))
                .copied()
                .max()
                .unwrap_or(0);
            let next_layer = max_prev + 1;
            for &q in &gate.qubits {
                if q < self.num_qubits {
                    layer_per_qubit[q] = next_layer;
                }
            }
        }
        layer_per_qubit.into_iter().max().unwrap_or(0)
    }

    pub fn two_qubit_gate_count(&self) -> usize {
        self.gates.iter().filter(|g| g.kind.is_two_qubit()).count()
    }

    pub fn one_qubit_gate_count(&self) -> usize {
        self.gates.iter().filter(|g| !g.kind.is_two_qubit()).count()
    }

    pub fn interaction_pairs(&self) -> Vec<(usize, usize)> {
        let mut set = BTreeSet::new();
        for g in &self.gates {
            if g.qubits.len() == 2 {
                let (a, b) = (g.qubits[0], g.qubits[1]);
                set.insert((a.min(b), a.max(b)));
            }
        }
        set.into_iter().collect()
    }

    /// Group all Pauli terms across all observables into qubit-wise commuting (QWC) measurement bases.
    /// Returns a vector of basis vectors (each of length `num_qubits`).
    pub fn qwc_measurement_groups(&self) -> Vec<QwcGroup> {
        // Each group holds (basis_per_qubit, list of (obs_idx, term_idx))
        let mut groups: Vec<QwcGroup> = Vec::new();
        for (oi, obs) in self.observables.iter().enumerate() {
            for (ti, term) in obs.terms.iter().enumerate() {
                if term.ops.is_empty() {
                    continue;
                }
                let mut placed = false;
                for (basis, members) in &mut groups {
                    let compatible = term
                        .ops
                        .iter()
                        .all(|&(q, p)| basis[q] == Pauli::I || basis[q] == p);
                    if compatible {
                        for &(q, p) in &term.ops {
                            if basis[q] == Pauli::I {
                                basis[q] = p;
                            }
                        }
                        members.push((oi, ti));
                        placed = true;
                        break;
                    }
                }
                if !placed {
                    let basis = term.qwc_basis_vector(self.num_qubits);
                    groups.push((basis, vec![(oi, ti)]));
                }
            }
        }
        groups
    }
}

/// Telemetry returned for every forward or backward quantum execution.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ExecutionMetadata {
    pub forward_circuits: usize,
    pub backward_circuits: usize,
    pub total_shots: usize,
    pub circuit_depth: usize,
    pub two_qubit_gates: usize,
    pub execution_time_us: u64,
    pub noise_active: bool,
    pub qwc_groups: usize,
}

/// Derive a deterministic per-job RNG seed using SplitMix64 mixing.
#[inline]
pub fn derive_seed(base_seed: u64, stream_id: u64) -> u64 {
    let mut z = base_seed.wrapping_add(stream_id.wrapping_mul(0x9E37_79B9_7F4A_7C15));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_circuit_depth_and_qwc_grouping() {
        let circuit = CircuitSpec {
            name: "test".into(),
            num_qubits: 3,
            num_inputs: 2,
            num_weights: 2,
            gates: vec![
                GateOp::param_1q(GateKind::Ry, 0, ParamExpr::input(0)),
                GateOp::param_1q(GateKind::Ry, 1, ParamExpr::input(1)),
                GateOp::fixed_2q(GateKind::CNOT, 0, 1),
                GateOp::param_1q(GateKind::Rz, 1, ParamExpr::weight(0)),
                GateOp::fixed_2q(GateKind::CNOT, 1, 2),
                GateOp::param_1q(GateKind::Rx, 2, ParamExpr::weight(1)),
            ],
            observables: vec![
                Observable::pauli_z(0),
                Observable::pauli_z(1),
                Observable::single("Z0 Z2", PauliTerm::new(1.0, vec![(0, Pauli::Z), (2, Pauli::Z)])),
                Observable::pauli_x(0),
            ],
        };
        assert!(circuit.validate().is_ok());
        assert_eq!(circuit.depth(), 5);
        assert_eq!(circuit.two_qubit_gate_count(), 2);
        assert_eq!(circuit.one_qubit_gate_count(), 4);
        assert_eq!(circuit.interaction_pairs(), vec![(0, 1), (1, 2)]);
        // Z0, Z1, Z0Z2 share one QWC group; X0 needs a second group.
        let groups = circuit.qwc_measurement_groups();
        assert_eq!(groups.len(), 2);
        assert_eq!(groups[0].1.len(), 3);
        assert_eq!(groups[1].1.len(), 1);
    }

    #[test]
    fn test_validation_rejects_bad_configs() {
        let bad = CircuitSpec {
            name: "bad".into(),
            num_qubits: 2,
            num_inputs: 0,
            num_weights: 0,
            gates: vec![GateOp::fixed_2q(GateKind::CNOT, 1, 1)],
            observables: vec![],
        };
        assert!(matches!(bad.validate(), Err(BurgQCoreError::DuplicateQubit { .. })));

        let noise = NoiseConfig {
            readout_error: 0.9,
            ..Default::default()
        };
        assert!(noise.validate().is_err());
    }
}
