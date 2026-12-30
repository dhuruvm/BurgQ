use burgq_core::{BurgQCoreError, GateKind, Observable, Pauli, PauliTerm, MAX_DENSITY_MATRIX_QUBITS, MAX_SIMULATOR_QUBITS};
use num_complex::Complex64;
use std::f64::consts::FRAC_1_SQRT_2;

pub type Mat2 = [[Complex64; 2]; 2];

const ZERO: Complex64 = Complex64::new(0.0, 0.0);
const ONE: Complex64 = Complex64::new(1.0, 0.0);
const NEG_ONE: Complex64 = Complex64::new(-1.0, 0.0);
const I: Complex64 = Complex64::new(0.0, 1.0);
const NEG_I: Complex64 = Complex64::new(0.0, -1.0);

/// Return the 2x2 unitary matrix for a single-qubit gate.
/// Rotation gates follow U(theta) = exp(-i * theta / 2 * P).
pub fn gate_matrix_1q(kind: GateKind, theta: f64) -> Mat2 {
    match kind {
        GateKind::H => {
            let s = Complex64::new(FRAC_1_SQRT_2, 0.0);
            [[s, s], [s, -s]]
        }
        GateKind::X => [[ZERO, ONE], [ONE, ZERO]],
        GateKind::Y => [[ZERO, NEG_I], [I, ZERO]],
        GateKind::Z => [[ONE, ZERO], [ZERO, NEG_ONE]],
        GateKind::S => [[ONE, ZERO], [ZERO, I]],
        GateKind::Sdg => [[ONE, ZERO], [ZERO, NEG_I]],
        GateKind::T => {
            let phase = Complex64::new(FRAC_1_SQRT_2, FRAC_1_SQRT_2);
            [[ONE, ZERO], [ZERO, phase]]
        }
        GateKind::Tdg => {
            let phase = Complex64::new(FRAC_1_SQRT_2, -FRAC_1_SQRT_2);
            [[ONE, ZERO], [ZERO, phase]]
        }
        GateKind::Rx | GateKind::CRx => {
            let half = theta * 0.5;
            let c = Complex64::new(half.cos(), 0.0);
            let s = Complex64::new(0.0, -half.sin());
            [[c, s], [s, c]]
        }
        GateKind::Ry | GateKind::CRy => {
            let half = theta * 0.5;
            let c = Complex64::new(half.cos(), 0.0);
            let s = Complex64::new(half.sin(), 0.0);
            [[c, -s], [s, c]]
        }
        GateKind::Rz | GateKind::CRz => {
            let half = theta * 0.5;
            let e_neg = Complex64::new(half.cos(), -half.sin());
            let e_pos = Complex64::new(half.cos(), half.sin());
            [[e_neg, ZERO], [ZERO, e_pos]]
        }
        _ => [[ONE, ZERO], [ZERO, ONE]],
    }
}

/// Return the 2x2 Hermitian generator matrix G = -i/2 * P for dU/dtheta = G * U(theta).
pub fn rotation_generator_1q(kind: GateKind) -> Mat2 {
    match kind {
        GateKind::Rx | GateKind::CRx => {
            let m = Complex64::new(0.0, -0.5);
            [[ZERO, m], [m, ZERO]]
        }
        GateKind::Ry | GateKind::CRy => [
            [ZERO, Complex64::new(-0.5, 0.0)],
            [Complex64::new(0.5, 0.0), ZERO],
        ],
        GateKind::Rz | GateKind::CRz => [
            [Complex64::new(0.0, -0.5), ZERO],
            [ZERO, Complex64::new(0.0, 0.5)],
        ],
        _ => [[ZERO, ZERO], [ZERO, ZERO]],
    }
}

/// Compute the 2x2 matrix for a Pauli operator.
#[inline]
pub fn pauli_matrix(p: Pauli) -> Mat2 {
    match p {
        Pauli::I => [[ONE, ZERO], [ZERO, ONE]],
        Pauli::X => [[ZERO, ONE], [ONE, ZERO]],
        Pauli::Y => [[ZERO, NEG_I], [I, ZERO]],
        Pauli::Z => [[ONE, ZERO], [ZERO, NEG_ONE]],
    }
}

/// Dense complex statevector in little-endian qubit indexing:
/// qubit `q` (0 <= q < num_qubits) corresponds to bit `(idx >> q) & 1`.
#[derive(Debug, Clone)]
pub struct StateVector {
    pub num_qubits: usize,
    pub data: Vec<Complex64>,
}

impl StateVector {
    pub fn zero(num_qubits: usize) -> Result<Self, BurgQCoreError> {
        if num_qubits == 0 || num_qubits > MAX_SIMULATOR_QUBITS {
            return Err(BurgQCoreError::InvalidQubitCount(num_qubits));
        }
        let dim = 1usize << num_qubits;
        let mut data = vec![ZERO; dim];
        data[0] = ONE;
        Ok(Self { num_qubits, data })
    }

    pub fn zeros_uninitialized(num_qubits: usize) -> Result<Self, BurgQCoreError> {
        if num_qubits == 0 || num_qubits > MAX_SIMULATOR_QUBITS {
            return Err(BurgQCoreError::InvalidQubitCount(num_qubits));
        }
        Ok(Self {
            num_qubits,
            data: vec![ZERO; 1usize << num_qubits],
        })
    }

    #[inline]
    pub fn dim(&self) -> usize {
        self.data.len()
    }

    pub fn norm_sq(&self) -> f64 {
        self.data.iter().map(|a| a.norm_sqr()).sum()
    }

    pub fn probabilities(&self) -> Vec<f64> {
        self.data.iter().map(|a| a.norm_sqr()).collect()
    }

    pub fn inner(&self, other: &StateVector) -> Complex64 {
        self.data
            .iter()
            .zip(other.data.iter())
            .fold(ZERO, |acc, (a, b)| acc + a.conj() * b)
    }

    /// Apply a 2x2 matrix to qubit `q` in-place.
    pub fn apply_1q_matrix(&mut self, q: usize, mat: Mat2) {
        let step = 1usize << q;
        let stride = step << 1;
        let dim = self.data.len();
        let (m00, m01, m10, m11) = (mat[0][0], mat[0][1], mat[1][0], mat[1][1]);
        let mut base = 0;
        while base < dim {
            for i in base..base + step {
                let j = i + step;
                let a = self.data[i];
                let b = self.data[j];
                self.data[i] = m00 * a + m01 * b;
                self.data[j] = m10 * a + m11 * b;
            }
            base += stride;
        }
    }

    pub fn apply_cnot(&mut self, control: usize, target: usize) {
        let c_mask = 1usize << control;
        let t_mask = 1usize << target;
        let dim = self.data.len();
        for idx in 0..dim {
            if (idx & c_mask) != 0 && (idx & t_mask) == 0 {
                self.data.swap(idx, idx | t_mask);
            }
        }
    }

    pub fn apply_cz(&mut self, q0: usize, q1: usize) {
        let m0 = 1usize << q0;
        let m1 = 1usize << q1;
        let both = m0 | m1;
        for (idx, amp) in self.data.iter_mut().enumerate() {
            if (idx & both) == both {
                *amp = -*amp;
            }
        }
    }

    pub fn apply_swap(&mut self, q0: usize, q1: usize) {
        let m0 = 1usize << q0;
        let m1 = 1usize << q1;
        let dim = self.data.len();
        for idx in 0..dim {
            let b0 = (idx & m0) != 0;
            let b1 = (idx & m1) != 0;
            if b0 && !b1 {
                let swapped = (idx ^ m0) | m1;
                self.data.swap(idx, swapped);
            }
        }
    }

    pub fn apply_controlled_1q(&mut self, control: usize, target: usize, mat: Mat2) {
        let c_mask = 1usize << control;
        let t_mask = 1usize << target;
        let dim = self.data.len();
        let (m00, m01, m10, m11) = (mat[0][0], mat[0][1], mat[1][0], mat[1][1]);
        for idx in 0..dim {
            if (idx & c_mask) != 0 && (idx & t_mask) == 0 {
                let j = idx | t_mask;
                let a = self.data[idx];
                let b = self.data[j];
                self.data[idx] = m00 * a + m01 * b;
                self.data[j] = m10 * a + m11 * b;
            }
        }
    }

    /// Apply exp(-i * theta/2 * (P_q0 \otimes P_q1)) for P in {X, Y, Z}.
    pub fn apply_pauli_rot_2q(&mut self, q0: usize, q1: usize, pauli: Pauli, theta: f64) {
        let half = theta * 0.5;
        let c = Complex64::new(half.cos(), 0.0);
        let neg_is = Complex64::new(0.0, -half.sin());
        let m0 = 1usize << q0;
        let m1 = 1usize << q1;
        let dim = self.data.len();
        match pauli {
            Pauli::Z => {
                let e_neg = Complex64::new(half.cos(), -half.sin());
                let e_pos = Complex64::new(half.cos(), half.sin());
                for (idx, amp) in self.data.iter_mut().enumerate() {
                    let b0 = (idx & m0) != 0;
                    let b1 = (idx & m1) != 0;
                    // Z x Z eigenvalue is +1 if b0 == b1, -1 if b0 != b1
                    *amp *= if b0 == b1 { e_neg } else { e_pos };
                }
            }
            Pauli::X => {
                let both = m0 | m1;
                for idx in 0..dim {
                    if (idx & both) == 0 {
                        let i00 = idx;
                        let i01 = idx | m1;
                        let i10 = idx | m0;
                        let i11 = idx | both;
                        let a00 = self.data[i00];
                        let a01 = self.data[i01];
                        let a10 = self.data[i10];
                        let a11 = self.data[i11];
                        self.data[i00] = c * a00 + neg_is * a11;
                        self.data[i11] = neg_is * a00 + c * a11;
                        self.data[i01] = c * a01 + neg_is * a10;
                        self.data[i10] = neg_is * a01 + c * a10;
                    }
                }
            }
            Pauli::Y => {
                let both = m0 | m1;
                let pos_is = -neg_is;
                for idx in 0..dim {
                    if (idx & both) == 0 {
                        let i00 = idx;
                        let i01 = idx | m1;
                        let i10 = idx | m0;
                        let i11 = idx | both;
                        let a00 = self.data[i00];
                        let a01 = self.data[i01];
                        let a10 = self.data[i10];
                        let a11 = self.data[i11];
                        // Y x Y maps |00> -> -|11>, |11> -> -|00>, |01> -> +|10>, |10> -> +|01>
                        self.data[i00] = c * a00 + pos_is * a11;
                        self.data[i11] = pos_is * a00 + c * a11;
                        self.data[i01] = c * a01 + neg_is * a10;
                        self.data[i10] = neg_is * a01 + c * a10;
                    }
                }
            }
            Pauli::I => {}
        }
    }

    /// Apply a standard gate in-place (forward if `inverse == false`, adjoint if `inverse == true`).
    pub fn apply_gate(&mut self, kind: GateKind, qubits: &[usize], theta: f64, inverse: bool) {
        match kind {
            GateKind::H
            | GateKind::X
            | GateKind::Y
            | GateKind::Z
            | GateKind::S
            | GateKind::Sdg
            | GateKind::T
            | GateKind::Tdg => {
                let actual = if inverse {
                    match kind {
                        GateKind::S => GateKind::Sdg,
                        GateKind::Sdg => GateKind::S,
                        GateKind::T => GateKind::Tdg,
                        GateKind::Tdg => GateKind::T,
                        k => k,
                    }
                } else {
                    kind
                };
                self.apply_1q_matrix(qubits[0], gate_matrix_1q(actual, 0.0));
            }
            GateKind::Rx | GateKind::Ry | GateKind::Rz => {
                let angle = if inverse { -theta } else { theta };
                self.apply_1q_matrix(qubits[0], gate_matrix_1q(kind, angle));
            }
            GateKind::CNOT => self.apply_cnot(qubits[0], qubits[1]),
            GateKind::CZ => self.apply_cz(qubits[0], qubits[1]),
            GateKind::SWAP => self.apply_swap(qubits[0], qubits[1]),
            GateKind::Rxx => {
                let angle = if inverse { -theta } else { theta };
                self.apply_pauli_rot_2q(qubits[0], qubits[1], Pauli::X, angle);
            }
            GateKind::Ryy => {
                let angle = if inverse { -theta } else { theta };
                self.apply_pauli_rot_2q(qubits[0], qubits[1], Pauli::Y, angle);
            }
            GateKind::Rzz => {
                let angle = if inverse { -theta } else { theta };
                self.apply_pauli_rot_2q(qubits[0], qubits[1], Pauli::Z, angle);
            }
            GateKind::CRx | GateKind::CRy | GateKind::CRz => {
                let angle = if inverse { -theta } else { theta };
                self.apply_controlled_1q(qubits[0], qubits[1], gate_matrix_1q(kind, angle));
            }
        }
    }

    /// Apply a Pauli-term generator G (scaled by `-i/2`) to a cloned statevector for adjoint diff.
    /// Computes dU/dtheta * |psi> for parameterized gates.
    pub fn apply_gate_derivative_to(&self, kind: GateKind, qubits: &[usize], out: &mut StateVector) {
        out.data.copy_from_slice(&self.data);
        match kind {
            GateKind::Rx | GateKind::Ry | GateKind::Rz => {
                out.apply_1q_matrix(qubits[0], rotation_generator_1q(kind));
            }
            GateKind::CRx | GateKind::CRy | GateKind::CRz => {
                let gen = rotation_generator_1q(kind);
                let c_mask = 1usize << qubits[0];
                let t_mask = 1usize << qubits[1];
                let (m00, m01, m10, m11) = (gen[0][0], gen[0][1], gen[1][0], gen[1][1]);
                let dim = out.data.len();
                for idx in 0..dim {
                    if (idx & c_mask) == 0 {
                        out.data[idx] = ZERO;
                    } else if (idx & t_mask) == 0 {
                        let j = idx | t_mask;
                        let a = out.data[idx];
                        let b = out.data[j];
                        out.data[idx] = m00 * a + m01 * b;
                        out.data[j] = m10 * a + m11 * b;
                    }
                }
            }
            GateKind::Rxx | GateKind::Ryy | GateKind::Rzz => {
                let p = match kind {
                    GateKind::Rxx => Pauli::X,
                    GateKind::Ryy => Pauli::Y,
                    GateKind::Rzz => Pauli::Z,
                    _ => unreachable!(),
                };
                let pm = pauli_matrix(p);
                out.apply_1q_matrix(qubits[0], pm);
                out.apply_1q_matrix(qubits[1], pm);
                let factor = Complex64::new(0.0, -0.5);
                for a in &mut out.data {
                    *a *= factor;
                }
            }
            _ => {
                out.data.fill(ZERO);
            }
        }
    }

    pub fn apply_pauli_term_in_place(&mut self, term: &PauliTerm) {
        for &(q, p) in &term.ops {
            self.apply_1q_matrix(q, pauli_matrix(p));
        }
        let c = Complex64::new(term.coeff, 0.0);
        for a in &mut self.data {
            *a *= c;
        }
    }

    /// Copy `src` into `self` (reusing existing capacity) and apply `term` without heap allocation.
    pub fn copy_from_and_apply_pauli_term(&mut self, src: &StateVector, term: &PauliTerm) {
        self.num_qubits = src.num_qubits;
        self.data.resize(src.data.len(), ZERO);
        self.data.copy_from_slice(&src.data);
        self.apply_pauli_term_in_place(term);
    }

    /// Reset this statevector to `|0...0>` for `num_qubits`, reusing allocated capacity.
    pub fn reset_zero(&mut self, num_qubits: usize) -> Result<(), BurgQCoreError> {
        if num_qubits == 0 || num_qubits > MAX_SIMULATOR_QUBITS {
            return Err(BurgQCoreError::InvalidQubitCount(num_qubits));
        }
        let dim = 1usize << num_qubits;
        self.num_qubits = num_qubits;
        self.data.resize(dim, ZERO);
        self.data.fill(ZERO);
        self.data[0] = ONE;
        Ok(())
    }

    pub fn expectation_pauli_term(&self, term: &PauliTerm) -> f64 {
        if term.ops.is_empty() {
            return term.coeff * self.norm_sq();
        }
        let mut x_mask = 0usize;
        let mut z_mask = 0usize;
        let mut y_count = 0usize;
        let mut y_mask = 0usize;
        for &(q, p) in &term.ops {
            let bit = 1usize << q;
            match p {
                Pauli::X => x_mask |= bit,
                Pauli::Y => {
                    x_mask |= bit;
                    y_mask |= bit;
                    y_count += 1;
                }
                Pauli::Z => z_mask |= bit,
                Pauli::I => {}
            }
        }
        let dim = self.data.len();
        let mut sum = ZERO;
        for idx in 0..dim {
            let flipped = idx ^ x_mask;
            // Apply Z and Y phase to |idx>
            let z_parity = ((idx & z_mask).count_ones() + (idx & y_mask).count_ones()) & 1;
            let mut phase = if z_parity == 0 { ONE } else { NEG_ONE };
            // Each Y maps |0> -> +i|1>, |1> -> -i|0>; overall factor i^{y_count} * (-1)^{# of Y qubits that are 1}
            match y_count & 3 {
                0 => {}
                1 => phase *= I,
                2 => phase *= NEG_ONE,
                3 => phase *= NEG_I,
                _ => unreachable!(),
            }
            sum += self.data[flipped].conj() * phase * self.data[idx];
        }
        term.coeff * sum.re
    }

    pub fn expectation_observable(&self, obs: &Observable) -> f64 {
        obs.terms
            .iter()
            .map(|t| self.expectation_pauli_term(t))
            .sum()
    }
}

/// Exact density matrix simulator (`rho` of shape `2^n x 2^n`) for Kraus noise channels.
#[derive(Debug, Clone)]
pub struct DensityMatrix {
    pub num_qubits: usize,
    pub dim: usize,
    /// Row-major storage: rho[i * dim + j].
    pub data: Vec<Complex64>,
}

impl DensityMatrix {
    pub fn zero(num_qubits: usize) -> Result<Self, BurgQCoreError> {
        if num_qubits == 0 || num_qubits > MAX_DENSITY_MATRIX_QUBITS {
            return Err(BurgQCoreError::IncompatibleConfiguration(format!(
                "Exact density matrix simulation supports 1..={MAX_DENSITY_MATRIX_QUBITS} qubits, got {num_qubits}"
            )));
        }
        let dim = 1usize << num_qubits;
        let mut data = vec![ZERO; dim * dim];
        data[0] = ONE;
        Ok(Self {
            num_qubits,
            dim,
            data,
        })
    }

    #[inline]
    pub fn trace(&self) -> f64 {
        (0..self.dim).map(|i| self.data[i * self.dim + i].re).sum()
    }

    pub fn probabilities(&self) -> Vec<f64> {
        (0..self.dim)
            .map(|i| self.data[i * self.dim + i].re.max(0.0))
            .collect()
    }

    /// Transform rho -> U rho U^dagger where U is a single-qubit 2x2 matrix acting on `q`.
    pub fn apply_1q_matrix(&mut self, q: usize, mat: Mat2) {
        let dim = self.dim;
        let step = 1usize << q;
        let stride = step << 1;
        let (m00, m01, m10, m11) = (mat[0][0], mat[0][1], mat[1][0], mat[1][1]);
        // Left multiply: U * rho
        for col in 0..dim {
            let mut base = 0;
            while base < dim {
                for i in base..base + step {
                    let j = i + step;
                    let a = self.data[i * dim + col];
                    let b = self.data[j * dim + col];
                    self.data[i * dim + col] = m00 * a + m01 * b;
                    self.data[j * dim + col] = m10 * a + m11 * b;
                }
                base += stride;
            }
        }
        // Right multiply: rho * U^dagger
        let (d00, d01, d10, d11) = (m00.conj(), m10.conj(), m01.conj(), m11.conj());
        for row in 0..dim {
            let row_off = row * dim;
            let mut base = 0;
            while base < dim {
                for i in base..base + step {
                    let j = i + step;
                    let a = self.data[row_off + i];
                    let b = self.data[row_off + j];
                    self.data[row_off + i] = a * d00 + b * d10;
                    self.data[row_off + j] = a * d01 + b * d11;
                }
                base += stride;
            }
        }
    }

    /// Apply a general permutation unitary via row/column swaps (used for CNOT, SWAP).
    fn apply_index_perm<F>(&mut self, map_idx: F)
    where
        F: Fn(usize) -> usize,
    {
        let dim = self.dim;
        let mut next = vec![ZERO; dim * dim];
        let perm: Vec<usize> = (0..dim).map(map_idx).collect();
        for r in 0..dim {
            let pr = perm[r];
            for c in 0..dim {
                let pc = perm[c];
                next[pr * dim + pc] = self.data[r * dim + c];
            }
        }
        self.data = next;
    }

    /// Apply a diagonal unitary `diag[i]` to rho: rho_{ij} -> diag[i] * conj(diag[j]) * rho_{ij}.
    fn apply_diagonal_unitary(&mut self, diag: &[Complex64]) {
        let dim = self.dim;
        for r in 0..dim {
            let dr = diag[r];
            let off = r * dim;
            for c in 0..dim {
                self.data[off + c] *= dr * diag[c].conj();
            }
        }
    }

    /// Apply arbitrary Kraus operators {K_k} on qubit `q`: rho -> sum_k K_k rho K_k^dagger.
    pub fn apply_1q_kraus(&mut self, q: usize, kraus: &[Mat2]) {
        let orig = self.clone();
        let mut acc = vec![ZERO; self.data.len()];
        for &k in kraus {
            let mut branch = orig.clone();
            branch.apply_1q_matrix(q, k);
            for (dst, src) in acc.iter_mut().zip(branch.data.iter()) {
                *dst += *src;
            }
        }
        self.data = acc;
    }

    pub fn apply_depolarizing_1q(&mut self, q: usize, p: f64) {
        if p <= 0.0 {
            return;
        }
        let s0 = Complex64::new((1.0 - 0.75 * p).sqrt(), 0.0);
        let sp = Complex64::new((p * 0.25).sqrt(), 0.0);
        let kraus = [
            [[s0, ZERO], [ZERO, s0]],
            [[ZERO, sp], [sp, ZERO]],
            [[ZERO, -I * sp], [I * sp, ZERO]],
            [[sp, ZERO], [ZERO, -sp]],
        ];
        self.apply_1q_kraus(q, &kraus);
    }

    pub fn apply_depolarizing_2q(&mut self, q0: usize, q1: usize, p: f64) {
        if p <= 0.0 {
            return;
        }
        let orig = self.clone();
        let mut acc = vec![ZERO; self.data.len()];
        let w0 = 1.0 - p * 15.0 / 16.0;
        let wp = p / 16.0;
        let paulis = [Pauli::I, Pauli::X, Pauli::Y, Pauli::Z];
        for &p0 in &paulis {
            for &p1 in &paulis {
                let w = if p0 == Pauli::I && p1 == Pauli::I { w0 } else { wp };
                if w <= 0.0 {
                    continue;
                }
                let mut branch = orig.clone();
                if p0 != Pauli::I {
                    branch.apply_1q_matrix(q0, pauli_matrix(p0));
                }
                if p1 != Pauli::I {
                    branch.apply_1q_matrix(q1, pauli_matrix(p1));
                }
                let wc = Complex64::new(w, 0.0);
                for (dst, src) in acc.iter_mut().zip(branch.data.iter()) {
                    *dst += *src * wc;
                }
            }
        }
        self.data = acc;
    }

    pub fn apply_phase_damping(&mut self, q: usize, gamma: f64) {
        if gamma <= 0.0 {
            return;
        }
        let e0 = [[ONE, ZERO], [ZERO, Complex64::new((1.0 - gamma).sqrt(), 0.0)]];
        let e1 = [[ZERO, ZERO], [ZERO, Complex64::new(gamma.sqrt(), 0.0)]];
        self.apply_1q_kraus(q, &[e0, e1]);
    }

    pub fn apply_amplitude_damping(&mut self, q: usize, gamma: f64) {
        if gamma <= 0.0 {
            return;
        }
        let e0 = [[ONE, ZERO], [ZERO, Complex64::new((1.0 - gamma).sqrt(), 0.0)]];
        let e1 = [[ZERO, Complex64::new(gamma.sqrt(), 0.0)], [ZERO, ZERO]];
        self.apply_1q_kraus(q, &[e0, e1]);
    }

    /// Apply a standard unitary gate to the density matrix by evolving its columns/rows.
    pub fn apply_gate(&mut self, kind: GateKind, qubits: &[usize], theta: f64) {
        match kind {
            GateKind::H
            | GateKind::X
            | GateKind::Y
            | GateKind::Z
            | GateKind::S
            | GateKind::Sdg
            | GateKind::T
            | GateKind::Tdg
            | GateKind::Rx
            | GateKind::Ry
            | GateKind::Rz => {
                self.apply_1q_matrix(qubits[0], gate_matrix_1q(kind, theta));
            }
            GateKind::CNOT => {
                let c = 1usize << qubits[0];
                let t = 1usize << qubits[1];
                self.apply_index_perm(|i| if (i & c) != 0 { i ^ t } else { i });
            }
            GateKind::SWAP => {
                let m0 = 1usize << qubits[0];
                let m1 = 1usize << qubits[1];
                self.apply_index_perm(|i| {
                    let b0 = (i & m0) != 0;
                    let b1 = (i & m1) != 0;
                    if b0 != b1 { i ^ (m0 | m1) } else { i }
                });
            }
            GateKind::CZ => {
                let both = (1usize << qubits[0]) | (1usize << qubits[1]);
                let diag: Vec<Complex64> = (0..self.dim)
                    .map(|i| if (i & both) == both { NEG_ONE } else { ONE })
                    .collect();
                self.apply_diagonal_unitary(&diag);
            }
            GateKind::Rzz => {
                let half = theta * 0.5;
                let e_neg = Complex64::new(half.cos(), -half.sin());
                let e_pos = Complex64::new(half.cos(), half.sin());
                let m0 = 1usize << qubits[0];
                let m1 = 1usize << qubits[1];
                let diag: Vec<Complex64> = (0..self.dim)
                    .map(|i| {
                        let b0 = (i & m0) != 0;
                        let b1 = (i & m1) != 0;
                        if b0 == b1 { e_neg } else { e_pos }
                    })
                    .collect();
                self.apply_diagonal_unitary(&diag);
            }
            GateKind::Rxx | GateKind::Ryy => {
                // Conjugate Rzz using basis rotations: X = H Z H, Y = (HSdg) Z (SH)
                let (pre, post) = if kind == GateKind::Rxx {
                    (gate_matrix_1q(GateKind::H, 0.0), gate_matrix_1q(GateKind::H, 0.0))
                } else {
                    (
                        mat_mul(gate_matrix_1q(GateKind::H, 0.0), gate_matrix_1q(GateKind::Sdg, 0.0)),
                        mat_mul(gate_matrix_1q(GateKind::S, 0.0), gate_matrix_1q(GateKind::H, 0.0)),
                    )
                };
                self.apply_1q_matrix(qubits[0], pre);
                self.apply_1q_matrix(qubits[1], pre);
                self.apply_gate(GateKind::Rzz, qubits, theta);
                self.apply_1q_matrix(qubits[0], post);
                self.apply_1q_matrix(qubits[1], post);
            }
            GateKind::CRx | GateKind::CRy | GateKind::CRz => {
                // Evolve rho = U * rho * U^dagger using StateVector helper on columns then rows
                let mat = gate_matrix_1q(kind, theta);
                let c = 1usize << qubits[0];
                let t = 1usize << qubits[1];
                let dim = self.dim;
                let (m00, m01, m10, m11) = (mat[0][0], mat[0][1], mat[1][0], mat[1][1]);
                for col in 0..dim {
                    for i in 0..dim {
                        if (i & c) != 0 && (i & t) == 0 {
                            let j = i | t;
                            let a = self.data[i * dim + col];
                            let b = self.data[j * dim + col];
                            self.data[i * dim + col] = m00 * a + m01 * b;
                            self.data[j * dim + col] = m10 * a + m11 * b;
                        }
                    }
                }
                let (d00, d01, d10, d11) = (m00.conj(), m10.conj(), m01.conj(), m11.conj());
                for row in 0..dim {
                    let off = row * dim;
                    for i in 0..dim {
                        if (i & c) != 0 && (i & t) == 0 {
                            let j = i | t;
                            let a = self.data[off + i];
                            let b = self.data[off + j];
                            self.data[off + i] = a * d00 + b * d10;
                            self.data[off + j] = a * d01 + b * d11;
                        }
                    }
                }
            }
        }
    }

    pub fn expectation_pauli_term(&self, term: &PauliTerm, readout_error: f64) -> f64 {
        let mut rotated = self.clone();
        // Rotate into Z basis for each non-identity Pauli factor
        let mut z_mask = 0usize;
        for &(q, p) in &term.ops {
            match p {
                Pauli::X => rotated.apply_1q_matrix(q, gate_matrix_1q(GateKind::H, 0.0)),
                Pauli::Y => {
                    rotated.apply_1q_matrix(q, gate_matrix_1q(GateKind::Sdg, 0.0));
                    rotated.apply_1q_matrix(q, gate_matrix_1q(GateKind::H, 0.0));
                }
                Pauli::Z | Pauli::I => {}
            }
            if p != Pauli::I {
                z_mask |= 1usize << q;
            }
        }
        let mut val = 0.0;
        for i in 0..rotated.dim {
            let p_i = rotated.data[i * rotated.dim + i].re;
            let parity = if ((i & z_mask).count_ones() & 1) == 0 {
                1.0
            } else {
                -1.0
            };
            val += parity * p_i;
        }
        // Symmetric readout error scales each measured qubit expectation by (1 - 2*e)
        let atten = (1.0 - 2.0 * readout_error).powi(term.locality() as i32);
        term.coeff * atten * val
    }

    pub fn expectation_observable(&self, obs: &Observable, readout_error: f64) -> f64 {
        obs.terms
            .iter()
            .map(|t| self.expectation_pauli_term(t, readout_error))
            .sum()
    }
}

#[inline]
fn mat_mul(a: Mat2, b: Mat2) -> Mat2 {
    [
        [
            a[0][0] * b[0][0] + a[0][1] * b[1][0],
            a[0][0] * b[0][1] + a[0][1] * b[1][1],
        ],
        [
            a[1][0] * b[0][0] + a[1][1] * b[1][0],
            a[1][0] * b[0][1] + a[1][1] * b[1][1],
        ],
    ]
}

/// Contiguous f64 parameter buffer with basic summary statistics.
#[derive(Debug, Clone)]
pub struct ParameterBuffer {
    pub data: Vec<f64>,
}

impl ParameterBuffer {
    pub fn new(data: Vec<f64>) -> Result<Self, BurgQCoreError> {
        if data.iter().any(|v| !v.is_finite()) {
            return Err(BurgQCoreError::NonFiniteValue {
                context: "ParameterBuffer".into(),
            });
        }
        Ok(Self { data })
    }

    pub fn l2_norm(&self) -> f64 {
        self.data.iter().map(|v| v * v).sum::<f64>().sqrt()
    }

    pub fn variance(&self) -> f64 {
        if self.data.is_empty() {
            return 0.0;
        }
        let mean = self.data.iter().sum::<f64>() / self.data.len() as f64;
        self.data.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / self.data.len() as f64
    }

    pub fn to_le_bytes(&self) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(self.data.len() * 8);
        for v in &self.data {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        bytes
    }

    pub fn from_le_bytes(bytes: &[u8]) -> Result<Self, BurgQCoreError> {
        if !bytes.len().is_multiple_of(8) {
            return Err(BurgQCoreError::SerializationError(
                "f64 buffer byte length is not a multiple of 8".into(),
            ));
        }
        let mut data = Vec::with_capacity(bytes.len() / 8);
        for &arr in bytes.as_chunks::<8>().0 {
            data.push(f64::from_le_bytes(arr));
        }
        Self::new(data)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bell_state_expectations() {
        let mut sv = StateVector::zero(2).unwrap();
        sv.apply_gate(GateKind::H, &[0], 0.0, false);
        sv.apply_gate(GateKind::CNOT, &[0, 1], 0.0, false);
        assert!((sv.norm_sq() - 1.0).abs() < 1e-12);
        let zz = PauliTerm::new(1.0, vec![(0, Pauli::Z), (1, Pauli::Z)]);
        let xx = PauliTerm::new(1.0, vec![(0, Pauli::X), (1, Pauli::X)]);
        let yy = PauliTerm::new(1.0, vec![(0, Pauli::Y), (1, Pauli::Y)]);
        let z0 = PauliTerm::z(0);
        assert!((sv.expectation_pauli_term(&zz) - 1.0).abs() < 1e-12);
        assert!((sv.expectation_pauli_term(&xx) - 1.0).abs() < 1e-12);
        assert!((sv.expectation_pauli_term(&yy) + 1.0).abs() < 1e-12);
        assert!(sv.expectation_pauli_term(&z0).abs() < 1e-12);
    }

    #[test]
    fn test_density_matrix_matches_statevector_and_depolarizing_contracts() {
        let mut sv = StateVector::zero(2).unwrap();
        let mut dm = DensityMatrix::zero(2).unwrap();
        for (kind, qubits, theta) in [
            (GateKind::Ry, vec![0], 0.7),
            (GateKind::Rx, vec![1], 1.1),
            (GateKind::Ryy, vec![0, 1], -0.4),
            (GateKind::CRz, vec![1, 0], 0.9),
        ] {
            sv.apply_gate(kind, &qubits, theta, false);
            dm.apply_gate(kind, &qubits, theta);
        }
        assert!((dm.trace() - 1.0).abs() < 1e-12);
        let obs = Observable::single("Y0 X1", PauliTerm::new(1.0, vec![(0, Pauli::Y), (1, Pauli::X)]));
        let e_sv = sv.expectation_observable(&obs);
        let e_dm = dm.expectation_observable(&obs, 0.0);
        assert!((e_sv - e_dm).abs() < 1e-12);

        dm.apply_depolarizing_1q(0, 0.2);
        let e_noisy = dm.expectation_observable(&obs, 0.05);
        assert!((dm.trace() - 1.0).abs() < 1e-12);
        assert!(e_noisy.abs() < e_dm.abs() + 1e-12);
    }
}
