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
        use rayon::prelude::*;
        let dim = self.dim;
        let step = 1usize << q;
        let stride = step << 1;
        let (m00, m01, m10, m11) = (mat[0][0], mat[0][1], mat[1][0], mat[1][1]);
        // Left multiply: U * rho (row-major cache-friendly inner loop over contiguous columns)
        let mut base = 0;
        while base < dim {
            for i in base..base + step {
                let j = i + step;
                let (lo, hi) = self.data.split_at_mut(j * dim);
                let row_i = &mut lo[i * dim..(i + 1) * dim];
                let row_j = &mut hi[..dim];
                if dim >= 1024 {
                    row_i.par_iter_mut().zip(row_j.par_iter_mut()).for_each(|(ai, bj)| {
                        let a = *ai;
                        let b = *bj;
                        *ai = m00 * a + m01 * b;
                        *bj = m10 * a + m11 * b;
                    });
                } else {
                    for col in 0..dim {
                        let a = row_i[col];
                        let b = row_j[col];
                        row_i[col] = m00 * a + m01 * b;
                        row_j[col] = m10 * a + m11 * b;
                    }
                }
            }
            base += stride;
        }
        // Right multiply: rho * U^dagger (embarrassingly parallel across rows)
        let (d00, d01, d10, d11) = (m00.conj(), m10.conj(), m01.conj(), m11.conj());
        let right_row = |row_slice: &mut [Complex64]| {
            let mut b = 0;
            while b < dim {
                for i in b..b + step {
                    let j = i + step;
                    let a = row_slice[i];
                    let c = row_slice[j];
                    row_slice[i] = a * d00 + c * d10;
                    row_slice[j] = a * d01 + c * d11;
                }
                b += stride;
            }
        };
        if dim >= 1024 {
            self.data.par_chunks_mut(dim).for_each(right_row);
        } else {
            self.data.chunks_mut(dim).for_each(right_row);
        }
    }

    /// Apply a general permutation unitary via in-place row/column swaps (zero clone).
    fn apply_index_perm<F>(&mut self, map_idx: F)
    where
        F: Fn(usize) -> usize,
    {
        let dim = self.dim;
        // All supported gates here (CNOT, SWAP) are involutions: map_idx(map_idx(i)) == i.
        // Swap rows (i < p) then swap columns (i < p) in place!
        for r in 0..dim {
            let pr = map_idx(r);
            if r < pr {
                let off_r = r * dim;
                let off_p = pr * dim;
                for c in 0..dim {
                    self.data.swap(off_r + c, off_p + c);
                }
            }
        }
        for r in 0..dim {
            let off = r * dim;
            for c in 0..dim {
                let pc = map_idx(c);
                if c < pc {
                    self.data.swap(off + c, off + pc);
                }
            }
        }
    }

    /// Apply arbitrary 1Q Kraus operators `{K_k}` on qubit `q` in-place per 2x2 block (zero matrix clone!).
    pub fn apply_1q_kraus(&mut self, q: usize, kraus: &[Mat2]) {
        let dim = self.dim;
        let step = 1usize << q;
        let stride = step << 1;
        let mut rb = 0;
        while rb < dim {
            for r0 in rb..rb + step {
                let r1 = r0 + step;
                let off0 = r0 * dim;
                let off1 = r1 * dim;
                let mut cb = 0;
                while cb < dim {
                    for c0 in cb..cb + step {
                        let c1 = c0 + step;
                        let a00 = self.data[off0 + c0];
                        let a01 = self.data[off0 + c1];
                        let a10 = self.data[off1 + c0];
                        let a11 = self.data[off1 + c1];
                        let mut o00 = ZERO;
                        let mut o01 = ZERO;
                        let mut o10 = ZERO;
                        let mut o11 = ZERO;
                        for &k in kraus {
                            let (k00, k01, k10, k11) = (k[0][0], k[0][1], k[1][0], k[1][1]);
                            // T = K * A
                            let t00 = k00 * a00 + k01 * a10;
                            let t01 = k00 * a01 + k01 * a11;
                            let t10 = k10 * a00 + k11 * a10;
                            let t11 = k10 * a01 + k11 * a11;
                            // O += T * K^dagger
                            let (d00, d01, d10, d11) = (k00.conj(), k10.conj(), k01.conj(), k11.conj());
                            o00 += t00 * d00 + t01 * d10;
                            o01 += t00 * d01 + t01 * d11;
                            o10 += t10 * d00 + t11 * d10;
                            o11 += t10 * d01 + t11 * d11;
                        }
                        self.data[off0 + c0] = o00;
                        self.data[off0 + c1] = o01;
                        self.data[off1 + c0] = o10;
                        self.data[off1 + c1] = o11;
                    }
                    cb += stride;
                }
            }
            rb += stride;
        }
    }

    /// Closed-form zero-clone 1Q depolarizing channel:
    /// rho -> (1 - 3p/4) rho + (p/4)(X rho X + Y rho Y + Z rho Z)
    pub fn apply_depolarizing_1q(&mut self, q: usize, p: f64) {
        if p <= 0.0 {
            return;
        }
        let dim = self.dim;
        let step = 1usize << q;
        let stride = step << 1;
        let keep_diag = 1.0 - 0.5 * p;
        let swap_diag = 0.5 * p;
        let keep_off = 1.0 - p;
        let mut rb = 0;
        while rb < dim {
            for r0 in rb..rb + step {
                let r1 = r0 + step;
                let off0 = r0 * dim;
                let off1 = r1 * dim;
                let mut cb = 0;
                while cb < dim {
                    for c0 in cb..cb + step {
                        let c1 = c0 + step;
                        let a00 = self.data[off0 + c0];
                        let a11 = self.data[off1 + c1];
                        self.data[off0 + c0] = a00 * keep_diag + a11 * swap_diag;
                        self.data[off1 + c1] = a11 * keep_diag + a00 * swap_diag;
                        self.data[off0 + c1] *= keep_off;
                        self.data[off1 + c0] *= keep_off;
                    }
                    cb += stride;
                }
            }
            rb += stride;
        }
    }

    /// Closed-form zero-clone 2Q depolarizing channel using exact Pauli-twirl identity:
    /// (1 - p) rho + (p / 4) Tr_{q0,q1}(rho) \otimes I_4
    /// (Eliminates all 17 full-matrix clones per 2Q gate!)
    pub fn apply_depolarizing_2q(&mut self, q0: usize, q1: usize, p: f64) {
        if p <= 0.0 {
            return;
        }
        let dim = self.dim;
        let m0 = 1usize << q0;
        let m1 = 1usize << q1;
        let both = m0 | m1;
        let keep = 1.0 - p;
        let depol_diag = p * 0.25;
        let offsets = [0usize, m1, m0, both];

        for rb in 0..dim {
            if (rb & both) != 0 {
                continue;
            }
            for cb in 0..dim {
                if (cb & both) != 0 {
                    continue;
                }
                let tr = (0..4).fold(ZERO, |acc, k| {
                    acc + self.data[(rb | offsets[k]) * dim + (cb | offsets[k])]
                });
                let add_diag = tr * depol_diag;
                for (i, &off_i) in offsets.iter().enumerate() {
                    let row_off = (rb | off_i) * dim;
                    for (j, &off_j) in offsets.iter().enumerate() {
                        let idx = row_off + (cb | off_j);
                        let scaled = self.data[idx] * keep;
                        self.data[idx] = if i == j { scaled + add_diag } else { scaled };
                    }
                }
            }
        }
    }

    /// Closed-form zero-clone phase damping: off-diagonal `(b_r != b_c)` scaled by `sqrt(1 - gamma)`.
    pub fn apply_phase_damping(&mut self, q: usize, gamma: f64) {
        use rayon::prelude::*;
        if gamma <= 0.0 {
            return;
        }
        let dim = self.dim;
        let mask = 1usize << q;
        let damp = (1.0 - gamma).sqrt();
        if dim >= 1024 {
            self.data.par_chunks_mut(dim).enumerate().for_each(|(r, row)| {
                let r_bit = r & mask;
                for (c, val) in row.iter_mut().enumerate() {
                    if r_bit != (c & mask) {
                        *val *= damp;
                    }
                }
            });
        } else {
            for r in 0..dim {
                let r_bit = r & mask;
                let off = r * dim;
                for c in 0..dim {
                    if r_bit != (c & mask) {
                        self.data[off + c] *= damp;
                    }
                }
            }
        }
    }

    /// Closed-form zero-clone amplitude damping (`T_1` relaxation) on qubit `q`.
    pub fn apply_amplitude_damping(&mut self, q: usize, gamma: f64) {
        if gamma <= 0.0 {
            return;
        }
        let dim = self.dim;
        let step = 1usize << q;
        let stride = step << 1;
        let s = (1.0 - gamma).sqrt();
        let one_minus_g = 1.0 - gamma;
        let mut rb = 0;
        while rb < dim {
            for r0 in rb..rb + step {
                let r1 = r0 + step;
                let off0 = r0 * dim;
                let off1 = r1 * dim;
                let mut cb = 0;
                while cb < dim {
                    for c0 in cb..cb + step {
                        let c1 = c0 + step;
                        let p11 = self.data[off1 + c1];
                        self.data[off0 + c0] += p11 * gamma;
                        self.data[off0 + c1] *= s;
                        self.data[off1 + c0] *= s;
                        self.data[off1 + c1] = p11 * one_minus_g;
                    }
                    cb += stride;
                }
            }
            rb += stride;
        }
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
                let dim = self.dim;
                for r in 0..dim {
                    let sr = (r & both) == both;
                    let off = r * dim;
                    for c in 0..dim {
                        let sc = (c & both) == both;
                        if sr != sc {
                            self.data[off + c] = -self.data[off + c];
                        }
                    }
                }
            }
            GateKind::Rzz => {
                let half = theta * 0.5;
                let e_neg = Complex64::new(half.cos(), -half.sin());
                let e_pos = Complex64::new(half.cos(), half.sin());
                let e_diff_np = e_neg * e_pos.conj();
                let e_diff_pn = e_pos * e_neg.conj();
                let m0 = 1usize << qubits[0];
                let m1 = 1usize << qubits[1];
                let dim = self.dim;
                for r in 0..dim {
                    let r_same = ((r & m0) != 0) == ((r & m1) != 0);
                    let off = r * dim;
                    for c in 0..dim {
                        let c_same = ((c & m0) != 0) == ((c & m1) != 0);
                        if r_same && !c_same {
                            self.data[off + c] *= e_diff_np;
                        } else if !r_same && c_same {
                            self.data[off + c] *= e_diff_pn;
                        }
                    }
                }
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

    /// Zero-clone O(2^n) bitmask computation of `Tr(P * rho)` with symmetric readout attenuation.
    pub fn expectation_pauli_term(&self, term: &PauliTerm, readout_error: f64) -> f64 {
        if term.ops.is_empty() {
            return term.coeff * self.trace();
        }
        let mut x_mask = 0usize;
        let mut z_mask = 0usize;
        let mut y_mask = 0usize;
        let mut y_count = 0usize;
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
        let base_phase = match y_count & 3 {
            0 => ONE,
            1 => I,
            2 => NEG_ONE,
            3 => NEG_I,
            _ => unreachable!(),
        };
        let dim = self.dim;
        let mut sum = ZERO;
        // Tr(P * rho) = sum_idx <flipped|P|idx> * rho[idx, flipped]
        // Note: <idx ^ x_mask | P | idx> = base_phase * (-1)^{popcount(idx & (z_mask | y_mask))}
        let zy_mask = z_mask | y_mask;
        for idx in 0..dim {
            let flipped = idx ^ x_mask;
            let z_parity = (idx & zy_mask).count_ones() & 1;
            let phase = if z_parity == 0 { base_phase } else { -base_phase };
            sum += phase * self.data[idx * dim + flipped];
        }
        let atten = (1.0 - 2.0 * readout_error).powi(term.locality() as i32);
        term.coeff * atten * sum.re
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

/// Single-precision dense statevector (`Complex32`) cutting RAM by 2x for large-qubit forward simulation.
#[derive(Debug, Clone)]
pub struct StateVectorF32 {
    pub num_qubits: usize,
    pub data: Vec<num_complex::Complex32>,
}

impl StateVectorF32 {
    pub fn zero(num_qubits: usize) -> Result<Self, BurgQCoreError> {
        if num_qubits == 0 || num_qubits > MAX_SIMULATOR_QUBITS {
            return Err(BurgQCoreError::InvalidQubitCount(num_qubits));
        }
        let mut data = vec![num_complex::Complex32::new(0.0, 0.0); 1usize << num_qubits];
        data[0] = num_complex::Complex32::new(1.0, 0.0);
        Ok(Self { num_qubits, data })
    }

    pub fn apply_gate(&mut self, kind: GateKind, qubits: &[usize], theta: f64) {
        use num_complex::Complex32;
        if !kind.is_two_qubit() {
            let m = gate_matrix_1q(kind, theta);
            let m00 = Complex32::new(m[0][0].re as f32, m[0][0].im as f32);
            let m01 = Complex32::new(m[0][1].re as f32, m[0][1].im as f32);
            let m10 = Complex32::new(m[1][0].re as f32, m[1][0].im as f32);
            let m11 = Complex32::new(m[1][1].re as f32, m[1][1].im as f32);
            let step = 1usize << qubits[0];
            let stride = step << 1;
            let dim = self.data.len();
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
            return;
        }
        let (q0, q1) = (qubits[0], qubits[1]);
        let (m0, m1) = (1usize << q0, 1usize << q1);
        let dim = self.data.len();
        match kind {
            GateKind::CNOT => {
                for idx in 0..dim {
                    if (idx & m0) != 0 && (idx & m1) == 0 {
                        self.data.swap(idx, idx | m1);
                    }
                }
            }
            GateKind::CZ => {
                let both = m0 | m1;
                for (idx, amp) in self.data.iter_mut().enumerate() {
                    if (idx & both) == both {
                        *amp = -*amp;
                    }
                }
            }
            GateKind::SWAP => {
                for idx in 0..dim {
                    if (idx & m0) != 0 && (idx & m1) == 0 {
                        self.data.swap(idx, (idx ^ m0) | m1);
                    }
                }
            }
            GateKind::Rzz => {
                let half = (theta * 0.5) as f32;
                let e_neg = Complex32::new(half.cos(), -half.sin());
                let e_pos = Complex32::new(half.cos(), half.sin());
                for (idx, amp) in self.data.iter_mut().enumerate() {
                    *amp *= if ((idx & m0) != 0) == ((idx & m1) != 0) { e_neg } else { e_pos };
                }
            }
            GateKind::CRx | GateKind::CRy | GateKind::CRz => {
                let m = gate_matrix_1q(kind, theta);
                let m00 = Complex32::new(m[0][0].re as f32, m[0][0].im as f32);
                let m01 = Complex32::new(m[0][1].re as f32, m[0][1].im as f32);
                let m10 = Complex32::new(m[1][0].re as f32, m[1][0].im as f32);
                let m11 = Complex32::new(m[1][1].re as f32, m[1][1].im as f32);
                for idx in 0..dim {
                    if (idx & m0) != 0 && (idx & m1) == 0 {
                        let j = idx | m1;
                        let a = self.data[idx];
                        let b = self.data[j];
                        self.data[idx] = m00 * a + m01 * b;
                        self.data[j] = m10 * a + m11 * b;
                    }
                }
            }
            GateKind::Rxx | GateKind::Ryy => {
                let half = (theta * 0.5) as f32;
                let c = Complex32::new(half.cos(), 0.0);
                let neg_is = Complex32::new(0.0, -half.sin());
                let diag_s = if kind == GateKind::Ryy { -neg_is } else { neg_is };
                let both = m0 | m1;
                for idx in 0..dim {
                    if (idx & both) == 0 {
                        let (i00, i01, i10, i11) = (idx, idx | m1, idx | m0, idx | both);
                        let (a00, a01, a10, a11) = (self.data[i00], self.data[i01], self.data[i10], self.data[i11]);
                        self.data[i00] = c * a00 + diag_s * a11;
                        self.data[i11] = diag_s * a00 + c * a11;
                        self.data[i01] = c * a01 + neg_is * a10;
                        self.data[i10] = neg_is * a01 + c * a10;
                    }
                }
            }
            _ => {}
        }
    }

    pub fn expectation_observable(&self, obs: &Observable) -> f64 {
        use num_complex::Complex32;
        let mut total = 0.0f64;
        for term in &obs.terms {
            if term.ops.is_empty() {
                let nsq: f64 = self.data.iter().map(|a| a.norm_sqr() as f64).sum();
                total += term.coeff * nsq;
                continue;
            }
            let (mut x_mask, mut z_mask, mut y_mask, mut y_count) = (0usize, 0usize, 0usize, 0usize);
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
            let base_phase = match y_count & 3 {
                0 => Complex32::new(1.0, 0.0),
                1 => Complex32::new(0.0, 1.0),
                2 => Complex32::new(-1.0, 0.0),
                3 => Complex32::new(0.0, -1.0),
                _ => unreachable!(),
            };
            let zy_mask = z_mask | y_mask;
            let mut sum = Complex64::new(0.0, 0.0);
            for idx in 0..self.data.len() {
                let flipped = idx ^ x_mask;
                let ph = if ((idx & zy_mask).count_ones() & 1) == 0 { base_phase } else { -base_phase };
                let prod = self.data[flipped].conj() * ph * self.data[idx];
                sum += Complex64::new(prod.re as f64, prod.im as f64);
            }
            total += term.coeff * sum.re;
        }
        total
    }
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
        if bytes.len() % 8 != 0 {
            return Err(BurgQCoreError::SerializationError(
                "f64 buffer byte length is not a multiple of 8".into(),
            ));
        }
        let mut data = Vec::with_capacity(bytes.len() / 8);
        for chunk in bytes.chunks_exact(8) {
            let arr: [u8; 8] = chunk.try_into().unwrap();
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
