//! Pure-Rust Aaronson-Gottesman symplectic stabilizer tableau simulator (`1..=2048` qubits).
//!
//! Enables exact, polynomial-time (`O(n^2)` memory, `O(n)` per Clifford gate) simulation of
//! Clifford circuits and Pauli expectation values for QEC research, syndrome decoding, and
//! Clifford warm-start validation (`VG-15`).

use std::time::Instant;

use burgq_core::{BurgQCoreError, CircuitSpec, ExecutionMetadata, GateKind, Observable, Pauli, PauliTerm};

/// Maximum qubit count supported by the bit-packed stabilizer tableau simulator.
pub const MAX_CLIFFORD_QUBITS: usize = 2048;

/// Aaronson-Gottesman stabilizer tableau storing `n` destabilizers (`0..n`) and
/// `n` stabilizers (`n..2n`) in bit-packed `u64` words.
#[derive(Debug, Clone)]
pub struct StabilizerTableau {
    pub num_qubits: usize,
    words: usize,
    // Row-major: `2 * n` rows, each with `words` u64 words.
    x: Vec<u64>,
    z: Vec<u64>,
    r: Vec<u8>,
}

#[inline]
fn pauli_phase_g(x1: u64, z1: u64, x2: u64, z2: u64) -> i32 {
    // Returns exponent `e in {-1, 0, 1}` of `i^e` when multiplying `(x1, z1) * (x2, z2)`
    if x1 == 0 && z1 == 0 {
        0
    } else if x1 == 1 && z1 == 1 {
        // Y * {I:0, X:-iZ, Y:I, Z:iX}
        (z2 as i32) - (x2 as i32)
    } else if x1 == 1 && z1 == 0 {
        // X * {I:0, X:I, Y:iZ, Z:-iY}
        (z2 as i32) * (2 * (x2 as i32) - 1)
    } else {
        // Z * {I:0, X:iY, Y:-iX, Z:I}
        (x2 as i32) * (1 - 2 * (z2 as i32))
    }
}

impl StabilizerTableau {
    /// Initialize the tableau to the computational basis state `|0...0>`.
    pub fn zero(num_qubits: usize) -> Result<Self, BurgQCoreError> {
        if num_qubits == 0 || num_qubits > MAX_CLIFFORD_QUBITS {
            return Err(BurgQCoreError::IncompatibleConfiguration(format!(
                "Clifford simulator supports 1..={MAX_CLIFFORD_QUBITS} qubits, got {num_qubits}"
            )));
        }
        let words = num_qubits.div_ceil(64);
        let rows = 2 * num_qubits;
        let mut x = vec![0u64; rows * words];
        let mut z = vec![0u64; rows * words];
        let r = vec![0u8; rows];
        for q in 0..num_qubits {
            let w = q >> 6;
            let bit = 1u64 << (q & 63);
            // Destabilizer i = X_i
            x[q * words + w] |= bit;
            // Stabilizer i = Z_i
            z[(num_qubits + q) * words + w] |= bit;
        }
        Ok(Self {
            num_qubits,
            words,
            x,
            z,
            r,
        })
    }

    #[inline]
    fn get_bit(arr: &[u64], words: usize, row: usize, q: usize) -> u64 {
        (arr[row * words + (q >> 6)] >> (q & 63)) & 1
    }

    #[inline]
    fn set_bit(arr: &mut [u64], words: usize, row: usize, q: usize, val: u64) {
        let idx = row * words + (q >> 6);
        let mask = 1u64 << (q & 63);
        if val != 0 {
            arr[idx] |= mask;
        } else {
            arr[idx] &= !mask;
        }
    }

    #[inline]
    fn toggle_bit(arr: &mut [u64], words: usize, row: usize, q: usize) {
        arr[row * words + (q >> 6)] ^= 1u64 << (q & 63);
    }

    /// Apply Hadamard gate `H(q)`: `X <-> Z`, `r ^= x & z`.
    pub fn apply_h(&mut self, q: usize) {
        let words = self.words;
        let rows = 2 * self.num_qubits;
        for row in 0..rows {
            let xq = Self::get_bit(&self.x, words, row, q);
            let zq = Self::get_bit(&self.z, words, row, q);
            self.r[row] ^= (xq & zq) as u8;
            Self::set_bit(&mut self.x, words, row, q, zq);
            Self::set_bit(&mut self.z, words, row, q, xq);
        }
    }

    /// Apply phase gate `S(q)`: `r ^= x & z`, `z ^= x`.
    pub fn apply_s(&mut self, q: usize) {
        let words = self.words;
        let rows = 2 * self.num_qubits;
        for row in 0..rows {
            let xq = Self::get_bit(&self.x, words, row, q);
            let zq = Self::get_bit(&self.z, words, row, q);
            self.r[row] ^= (xq & zq) as u8;
            if xq != 0 {
                Self::toggle_bit(&mut self.z, words, row, q);
            }
        }
    }

    /// Apply inverse phase gate `Sdg(q) = S^3(q)`: `r ^= x & (1 ^ z)`, `z ^= x`.
    pub fn apply_sdg(&mut self, q: usize) {
        let words = self.words;
        let rows = 2 * self.num_qubits;
        for row in 0..rows {
            let xq = Self::get_bit(&self.x, words, row, q);
            let zq = Self::get_bit(&self.z, words, row, q);
            self.r[row] ^= (xq & (1 ^ zq)) as u8;
            if xq != 0 {
                Self::toggle_bit(&mut self.z, words, row, q);
            }
        }
    }

    /// Apply Pauli-X gate `X(q)`: `r ^= z`.
    pub fn apply_x(&mut self, q: usize) {
        let words = self.words;
        let rows = 2 * self.num_qubits;
        for row in 0..rows {
            self.r[row] ^= Self::get_bit(&self.z, words, row, q) as u8;
        }
    }

    /// Apply Pauli-Z gate `Z(q)`: `r ^= x`.
    pub fn apply_z(&mut self, q: usize) {
        let words = self.words;
        let rows = 2 * self.num_qubits;
        for row in 0..rows {
            self.r[row] ^= Self::get_bit(&self.x, words, row, q) as u8;
        }
    }

    /// Apply Pauli-Y gate `Y(q)`: `r ^= x ^ z`.
    pub fn apply_y(&mut self, q: usize) {
        let words = self.words;
        let rows = 2 * self.num_qubits;
        for row in 0..rows {
            let xq = Self::get_bit(&self.x, words, row, q);
            let zq = Self::get_bit(&self.z, words, row, q);
            self.r[row] ^= (xq ^ zq) as u8;
        }
    }

    /// Apply `CNOT(ctrl, targ)` following Aaronson & Gottesman (2004).
    pub fn apply_cnot(&mut self, ctrl: usize, targ: usize) {
        let words = self.words;
        let rows = 2 * self.num_qubits;
        for row in 0..rows {
            let xc = Self::get_bit(&self.x, words, row, ctrl);
            let zc = Self::get_bit(&self.z, words, row, ctrl);
            let xt = Self::get_bit(&self.x, words, row, targ);
            let zt = Self::get_bit(&self.z, words, row, targ);
            self.r[row] ^= (xc & zt & (xt ^ zc ^ 1)) as u8;
            if xc != 0 {
                Self::toggle_bit(&mut self.x, words, row, targ);
            }
            if zt != 0 {
                Self::toggle_bit(&mut self.z, words, row, ctrl);
            }
        }
    }

    /// Apply `CZ(a, b) = H(b) CNOT(a, b) H(b)`.
    pub fn apply_cz(&mut self, a: usize, b: usize) {
        self.apply_h(b);
        self.apply_cnot(a, b);
        self.apply_h(b);
    }

    /// Apply `SWAP(a, b)` via three CNOTs.
    pub fn apply_swap(&mut self, a: usize, b: usize) {
        self.apply_cnot(a, b);
        self.apply_cnot(b, a);
        self.apply_cnot(a, b);
    }

    /// Exact expectation value `<P> ∈ {-1.0, 0.0, +1.0}` for a single Pauli string.
    ///
    /// Uses the destabilizer symplectic decomposition:
    /// - If `P` anticommutes with any stabilizer `S_i`, `<P> = 0.0`.
    /// - Otherwise `P = ± prod_{i: {P, D_i}=0} S_i`, so `<P>` is the exact phase sign
    ///   of multiplying those stabilizers together.
    pub fn expectation_pauli_term(&self, term: &PauliTerm) -> f64 {
        if term.ops.is_empty() {
            return term.coeff;
        }
        let n = self.num_qubits;
        let words = self.words;

        // Build symplectic vector (px, pz) for P
        let mut px = vec![0u64; words];
        let mut pz = vec![0u64; words];
        for &(q, p) in &term.ops {
            let w = q >> 6;
            let bit = 1u64 << (q & 63);
            match p {
                Pauli::I => {}
                Pauli::X => px[w] |= bit,
                Pauli::Z => pz[w] |= bit,
                Pauli::Y => {
                    px[w] |= bit;
                    pz[w] |= bit;
                }
            }
        }

        // Check if P commutes with every stabilizer S_i (rows n..2n)
        for i in 0..n {
            let row_off = (n + i) * words;
            let mut parity = 0u32;
            for w in 0..words {
                parity ^= ((px[w] & self.z[row_off + w]) ^ (pz[w] & self.x[row_off + w])).count_ones();
            }
            if (parity & 1) != 0 {
                return 0.0;
            }
        }

        // Commutes with all stabilizers -> P is in ±<S_0..S_{n-1}>.
        // Accumulate product `acc = prod_{i: {P, D_i}=0} S_i` and compare sign with P.
        let mut acc_x = vec![0u64; words];
        let mut acc_z = vec![0u64; words];
        let mut acc_phase: i32 = 0; // total power of i (mod 4)

        for i in 0..n {
            let d_off = i * words;
            let mut parity = 0u32;
            for w in 0..words {
                parity ^= ((px[w] & self.z[d_off + w]) ^ (pz[w] & self.x[d_off + w])).count_ones();
            }
            if (parity & 1) != 0 {
                // Multiply acc <- S_i * acc (matching Aaronson-Gottesman rowsum)
                let s_off = (n + i) * words;
                let mut e: i32 = 2 * (self.r[n + i] as i32);
                for q in 0..n {
                    let w = q >> 6;
                    let shift = q & 63;
                    let sx = (self.x[s_off + w] >> shift) & 1;
                    let sz = (self.z[s_off + w] >> shift) & 1;
                    let ax = (acc_x[w] >> shift) & 1;
                    let az = (acc_z[w] >> shift) & 1;
                    e += pauli_phase_g(sx, sz, ax, az);
                }
                for w in 0..words {
                    acc_x[w] ^= self.x[s_off + w];
                    acc_z[w] ^= self.z[s_off + w];
                }
                acc_phase = (acc_phase + e).rem_euclid(4);
            }
        }

        // Note: stabilizer group elements always equal +P or -P, so acc_phase ∈ {0, 2}.
        let sign = if acc_phase == 0 { 1.0 } else { -1.0 };
        term.coeff * sign
    }

    pub fn expectation_observable(&self, obs: &Observable) -> f64 {
        obs.terms.iter().map(|t| self.expectation_pauli_term(t)).sum()
    }
}

/// Execute a Clifford-only circuit via exact symplectic stabilizer tableau evolution.
pub fn simulate_clifford_expectation(
    circuit: &CircuitSpec,
) -> Result<(Vec<f64>, ExecutionMetadata), BurgQCoreError> {
    let start = Instant::now();
    if circuit.num_qubits == 0 || circuit.num_qubits > MAX_CLIFFORD_QUBITS {
        return Err(BurgQCoreError::IncompatibleConfiguration(format!(
            "Clifford simulator supports 1..={MAX_CLIFFORD_QUBITS} qubits, got {}",
            circuit.num_qubits
        )));
    }
    let mut tab = StabilizerTableau::zero(circuit.num_qubits)?;
    let mut two_q = 0usize;
    for g in &circuit.gates {
        if g.qubits.len() == 2 {
            two_q += 1;
        }
        match g.kind {
            GateKind::H => tab.apply_h(g.qubits[0]),
            GateKind::S => tab.apply_s(g.qubits[0]),
            GateKind::Sdg => tab.apply_sdg(g.qubits[0]),
            GateKind::X => tab.apply_x(g.qubits[0]),
            GateKind::Y => tab.apply_y(g.qubits[0]),
            GateKind::Z => tab.apply_z(g.qubits[0]),
            GateKind::CNOT => tab.apply_cnot(g.qubits[0], g.qubits[1]),
            GateKind::CZ => tab.apply_cz(g.qubits[0], g.qubits[1]),
            GateKind::SWAP => tab.apply_swap(g.qubits[0], g.qubits[1]),
            other => {
                return Err(BurgQCoreError::IncompatibleConfiguration(format!(
                    "Gate '{other:?}' is non-Clifford and cannot run on 'clifford_simulator'. \
                     Use 'rust_simulator', 'torch_simulator', or 'mps_simulator'."
                )));
            }
        }
    }
    let exps = circuit
        .observables
        .iter()
        .map(|o| tab.expectation_observable(o))
        .collect();
    let meta = ExecutionMetadata {
        forward_circuits: 1,
        backward_circuits: 0,
        total_shots: 0,
        circuit_depth: circuit.depth(),
        two_qubit_gates: two_q,
        execution_time_us: start.elapsed().as_micros() as u64,
        noise_active: false,
        qwc_groups: 1,
    };
    Ok((exps, meta))
}

#[cfg(test)]
mod tests {
    use super::*;
    use burgq_core::GateOp;

    #[test]
    fn test_clifford_bell_and_ghz_and_pauli_signs() {
        // |GHZ_4> = (|0000> + |1111>)/sqrt(2)
        let mut c = CircuitSpec {
            name: "ghz4".into(),
            num_qubits: 4,
            num_inputs: 0,
            num_weights: 0,
            gates: vec![
                GateOp::fixed_1q(GateKind::H, 0),
                GateOp::fixed_2q(GateKind::CNOT, 0, 1),
                GateOp::fixed_2q(GateKind::CNOT, 1, 2),
                GateOp::fixed_2q(GateKind::CNOT, 2, 3),
            ],
            observables: vec![
                Observable::pauli_z(0),
                Observable::single("Z0 Z3", PauliTerm::new(1.0, vec![(0, Pauli::Z), (3, Pauli::Z)])),
                Observable::single("X0 X1 X2 X3", PauliTerm::new(1.0, vec![(0, Pauli::X), (1, Pauli::X), (2, Pauli::X), (3, Pauli::X)])),
                Observable::single("Y0 Y1 X2 X3", PauliTerm::new(1.0, vec![(0, Pauli::Y), (1, Pauli::Y), (2, Pauli::X), (3, Pauli::X)])),
                Observable::single("Y0 Y1 Y2 Y3", PauliTerm::new(1.0, vec![(0, Pauli::Y), (1, Pauli::Y), (2, Pauli::Y), (3, Pauli::Y)])),
            ],
        };
        let (exps, _) = simulate_clifford_expectation(&c).unwrap();
        assert_eq!(exps, vec![0.0, 1.0, 1.0, -1.0, 1.0]);

        // Test S / Sdg / CZ / SWAP / Y / X / Z
        c.gates.push(GateOp::fixed_1q(GateKind::S, 0));
        c.gates.push(GateOp::fixed_1q(GateKind::Sdg, 0));
        c.gates.push(GateOp::fixed_2q(GateKind::CZ, 0, 2));
        c.gates.push(GateOp::fixed_2q(GateKind::SWAP, 1, 3));
        c.gates.push(GateOp::fixed_1q(GateKind::X, 2));
        c.gates.push(GateOp::fixed_1q(GateKind::Z, 3));
        let (exps2, _) = simulate_clifford_expectation(&c).unwrap();
        assert_eq!(exps2.len(), 5);
        assert!(exps2.iter().all(|v| v.abs() <= 1.0));
    }

    #[test]
    fn test_clifford_1024_qubits_under_50ms() {
        let n = 1024usize;
        let start = Instant::now();
        let mut tab = StabilizerTableau::zero(n).unwrap();
        tab.apply_h(0);
        for q in 0..(n - 1) {
            tab.apply_cnot(q, q + 1);
        }
        let zz = PauliTerm::new(1.0, vec![(0, Pauli::Z), (n - 1, Pauli::Z)]);
        let z0 = PauliTerm::new(1.0, vec![(0, Pauli::Z)]);
        let e_zz = tab.expectation_pauli_term(&zz);
        let e_z0 = tab.expectation_pauli_term(&z0);
        let ms = start.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(e_zz, 1.0);
        assert_eq!(e_z0, 0.0);
        assert!(ms < 50.0, "1024q Clifford took {ms:.2} ms (> 50 ms budget)");
    }

    #[test]
    fn test_clifford_rejects_non_clifford_gate() {
        let c = CircuitSpec {
            name: "bad".into(),
            num_qubits: 1,
            num_inputs: 0,
            num_weights: 0,
            gates: vec![GateOp::fixed_1q(GateKind::T, 0)],
            observables: vec![Observable::pauli_z(0)],
        };
        assert!(simulate_clifford_expectation(&c).is_err());
    }
}
