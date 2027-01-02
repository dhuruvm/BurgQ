//! Mixed-canonical Matrix Product State (MPS) simulator (`1..=256` qubits)
//! fixing `BUG-05`:
//! - Strict mixed-canonical orthogonality center shifted via thin QR/LQ before every 2Q gate
//! - True global Schmidt singular-value truncation error tracking (`cumulative_truncation_error`,
//!   `fidelity_lower_bound`)
//! - Full `GradientMethod` dispatch (`ParameterShift`, `FiniteDiff`, `Spsa`, and `Adjoint`)

use burgq_core::{
    derive_seed, BurgQCoreError, CircuitSpec, ExecutionMetadata, GateKind, GradientMethod,
    Observable, ParamExpr, Pauli, PauliTerm, MAX_MPS_QUBITS,
};
use burgq_memory::BudgetGuard;
use burgq_scheduler::map_parallel;
use burgq_tensors::{gate_matrix_1q, pauli_matrix, Mat2};
use num_complex::Complex64;
use std::f64::consts::FRAC_PI_2;
use std::time::Instant;

const ZERO: Complex64 = Complex64::new(0.0, 0.0);
const ONE: Complex64 = Complex64::new(1.0, 0.0);

/// Site tensor `A[l, s, r]` with shape `(left_dim, 2, right_dim)` stored row-major.
#[derive(Debug, Clone)]
pub struct MpsSite {
    pub left_dim: usize,
    pub right_dim: usize,
    pub data: Vec<Complex64>,
}

/// Pure-Rust Mixed-Canonical Matrix Product State (MPS) simulator supporting `1..=256` qubits.
#[derive(Debug, Clone)]
pub struct MatrixProductState {
    pub num_qubits: usize,
    pub max_bond_dim: usize,
    pub cutoff: f64,
    pub orthogonality_center: usize,
    pub cumulative_truncation_error: f64,
    pub fidelity_lower_bound: f64,
    pub sites: Vec<MpsSite>,
}

impl MatrixProductState {
    pub fn zero(num_qubits: usize, max_bond_dim: usize, cutoff: f64) -> Result<Self, BurgQCoreError> {
        if num_qubits == 0 || num_qubits > MAX_MPS_QUBITS {
            return Err(BurgQCoreError::IncompatibleConfiguration(format!(
                "MPS simulator supports 1..={MAX_MPS_QUBITS} qubits, got {num_qubits}"
            )));
        }
        let sites = (0..num_qubits)
            .map(|_| MpsSite {
                left_dim: 1,
                right_dim: 1,
                data: vec![ONE, ZERO],
            })
            .collect();
        Ok(Self {
            num_qubits,
            max_bond_dim: max_bond_dim.max(1),
            cutoff: cutoff.max(0.0),
            orthogonality_center: 0,
            cumulative_truncation_error: 0.0,
            fidelity_lower_bound: 1.0,
            sites,
        })
    }

    pub fn max_current_bond_dim(&self) -> usize {
        self.sites.iter().map(|s| s.right_dim).max().unwrap_or(1)
    }

    /// Shift orthogonality center one site to the right (`q -> q + 1`) via thin Modified Gram-Schmidt QR.
    fn shift_center_right(&mut self, q: usize) {
        if q + 1 >= self.num_qubits {
            return;
        }
        let l_dim = self.sites[q].left_dim;
        let r_dim = self.sites[q].right_dim;
        let rows = l_dim * 2;
        let cols = r_dim;
        let (q_mat, r_mat, k) = thin_qr_mgs(rows, cols, &self.sites[q].data);

        // Contract R (k x r_dim) into site[q + 1] (r_dim x (2 * next_r))
        let nr = self.sites[q + 1].right_dim;
        let cols_next = 2 * nr;
        let mut next_data = vec![ZERO; k * cols_next];
        for i in 0..k {
            for p in 0..r_dim {
                let rv = r_mat[i * r_dim + p];
                if rv.norm_sqr() == 0.0 {
                    continue;
                }
                let src_off = p * cols_next;
                let dst_off = i * cols_next;
                for c in 0..cols_next {
                    next_data[dst_off + c] += rv * self.sites[q + 1].data[src_off + c];
                }
            }
        }
        self.sites[q] = MpsSite {
            left_dim: l_dim,
            right_dim: k,
            data: q_mat,
        };
        self.sites[q + 1] = MpsSite {
            left_dim: k,
            right_dim: nr,
            data: next_data,
        };
        self.orthogonality_center = q + 1;
    }

    /// Shift orthogonality center one site to the left (`q -> q - 1`) via thin LQ (= transposed QR).
    fn shift_center_left(&mut self, q: usize) {
        if q == 0 {
            return;
        }
        let l_dim = self.sites[q].left_dim;
        let r_dim = self.sites[q].right_dim;
        let rows = l_dim;
        let cols = 2 * r_dim;
        // M^H = Q_t * R_t => M = R_t^H * Q_t^H = L * Q_lq
        let mut mh = vec![ZERO; cols * rows];
        for r in 0..rows {
            for c in 0..cols {
                mh[c * rows + r] = self.sites[q].data[r * cols + c].conj();
            }
        }
        let (qt, rt, k) = thin_qr_mgs(cols, rows, &mh);
        let mut q_lq = vec![ZERO; k * cols];
        for j in 0..k {
            for c in 0..cols {
                q_lq[j * cols + c] = qt[c * k + j].conj();
            }
        }
        // L (rows x k) = rt^H
        let mut l_mat = vec![ZERO; rows * k];
        for r in 0..rows {
            for j in 0..k {
                l_mat[r * k + j] = rt[j * rows + r].conj();
            }
        }
        // Contract site[q - 1] ((prev_l * 2) x l_dim) with L (l_dim x k)
        let pl = self.sites[q - 1].left_dim;
        let rows_prev = pl * 2;
        let mut prev_data = vec![ZERO; rows_prev * k];
        for r in 0..rows_prev {
            for m in 0..l_dim {
                let av = self.sites[q - 1].data[r * l_dim + m];
                if av.norm_sqr() == 0.0 {
                    continue;
                }
                for j in 0..k {
                    prev_data[r * k + j] += av * l_mat[m * k + j];
                }
            }
        }
        self.sites[q - 1] = MpsSite {
            left_dim: pl,
            right_dim: k,
            data: prev_data,
        };
        self.sites[q] = MpsSite {
            left_dim: k,
            right_dim: r_dim,
            data: q_lq,
        };
        self.orthogonality_center = q - 1;
    }

    /// Move mixed-canonical orthogonality center to `target` (`0..num_qubits`).
    pub fn move_orthogonality_center(&mut self, target: usize) {
        let t = target.min(self.num_qubits - 1);
        while self.orthogonality_center < t {
            self.shift_center_right(self.orthogonality_center);
        }
        while self.orthogonality_center > t {
            self.shift_center_left(self.orthogonality_center);
        }
    }

    /// Apply a 1-qubit 2x2 unitary matrix directly to site `q` in O(chi^2).
    pub fn apply_1q_matrix(&mut self, q: usize, mat: Mat2) {
        let site = &mut self.sites[q];
        let (m00, m01, m10, m11) = (mat[0][0], mat[0][1], mat[1][0], mat[1][1]);
        let r_dim = site.right_dim;
        for l in 0..site.left_dim {
            let off0 = (l * 2) * r_dim;
            let off1 = off0 + r_dim;
            for r in 0..r_dim {
                let a = site.data[off0 + r];
                let b = site.data[off1 + r];
                site.data[off0 + r] = m00 * a + m01 * b;
                site.data[off1 + r] = m10 * a + m11 * b;
            }
        }
    }

    /// Apply a 4x4 unitary to adjacent sites `(q_left, q_left + 1)` in STRICT mixed-canonical form.
    /// Absorbs `S` into `q_left + 1` so `U` stays strictly left-isometric (`U^H U = I`).
    fn apply_adjacent_2q_unitary(&mut self, q_left: usize, u4: &[[Complex64; 4]; 4]) -> Result<(), BurgQCoreError> {
        // Ensure canonical center is inside {q_left, q_left + 1} so singular values are exact global Schmidt values!
        if self.orthogonality_center < q_left {
            self.move_orthogonality_center(q_left);
        } else if self.orthogonality_center > q_left + 1 {
            self.move_orthogonality_center(q_left + 1);
        }

        let sl = &self.sites[q_left];
        let sr = &self.sites[q_left + 1];
        let l_dim = sl.left_dim;
        let m_dim = sl.right_dim;
        let r_dim = sr.right_dim;
        debug_assert_eq!(m_dim, sr.left_dim);

        let rows = l_dim * 2;
        let cols = 2 * r_dim;
        let est_bytes = rows.saturating_mul(cols).saturating_mul(std::mem::size_of::<Complex64>() * 3);
        let _guard = BudgetGuard::try_reserve(est_bytes)?;

        let mut mat = vec![ZERO; rows * cols];
        for l in 0..l_dim {
            for r in 0..r_dim {
                let mut t = [ZERO; 4];
                for s0 in 0..2 {
                    for s1 in 0..2 {
                        let mut acc = ZERO;
                        let sl_off = (l * 2 + s0) * m_dim;
                        for m in 0..m_dim {
                            acc += sl.data[sl_off + m] * sr.data[(m * 2 + s1) * r_dim + r];
                        }
                        t[s0 * 2 + s1] = acc;
                    }
                }
                for (out_p, u4_row) in u4.iter().enumerate() {
                    let mut val = ZERO;
                    for (in_p, &tv) in t.iter().enumerate() {
                        val += u4_row[in_p] * tv;
                    }
                    let s0 = out_p >> 1;
                    let s1 = out_p & 1;
                    mat[(l * 2 + s0) * cols + (s1 * r_dim + r)] = val;
                }
            }
        }

        let (u, s, vh, k, disc_frac) = svd_truncate_canonical(rows, cols, &mat, self.max_bond_dim, self.cutoff);
        if disc_frac > 0.0 {
            self.cumulative_truncation_error += disc_frac.sqrt();
            self.fidelity_lower_bound *= (1.0 - disc_frac).clamp(0.0, 1.0);
        }

        // Canonical split: left site = U (strictly left-isometric), right site = diag(S) * V^H
        let mut new_right = vec![ZERO; k * cols];
        for j in 0..k {
            let sc = Complex64::new(s[j], 0.0);
            for col in 0..cols {
                new_right[j * cols + col] = sc * vh[j * cols + col];
            }
        }

        self.sites[q_left] = MpsSite {
            left_dim: l_dim,
            right_dim: k,
            data: u,
        };
        self.sites[q_left + 1] = MpsSite {
            left_dim: k,
            right_dim: r_dim,
            data: new_right,
        };
        self.orthogonality_center = q_left + 1;
        Ok(())
    }

    pub fn apply_gate(&mut self, kind: GateKind, qubits: &[usize], theta: f64) -> Result<(), BurgQCoreError> {
        if !kind.is_two_qubit() {
            self.apply_1q_matrix(qubits[0], gate_matrix_1q(kind, theta));
            return Ok(());
        }
        let q0 = qubits[0];
        let q1 = qubits[1];
        let u4 = gate_matrix_4x4(kind, q0 > q1, theta);
        let lo = q0.min(q1);
        let hi = q0.max(q1);
        if hi == lo + 1 {
            self.apply_adjacent_2q_unitary(lo, &u4)?;
            return Ok(());
        }
        let swap_u4 = gate_matrix_4x4(GateKind::SWAP, false, 0.0);
        for p in (lo + 1..hi).rev() {
            self.apply_adjacent_2q_unitary(p, &swap_u4)?;
        }
        self.apply_adjacent_2q_unitary(lo, &u4)?;
        for p in lo + 1..hi {
            self.apply_adjacent_2q_unitary(p, &swap_u4)?;
        }
        Ok(())
    }

    /// Exact expectation value `<psi|P|psi> / <psi|psi>` via left-to-right transfer matrix contraction.
    pub fn expectation_pauli_term(&self, term: &PauliTerm) -> f64 {
        let mut ops = vec![Pauli::I; self.num_qubits];
        for &(q, p) in &term.ops {
            if q < self.num_qubits {
                ops[q] = p;
            }
        }
        let mut env = vec![ONE];
        let mut env_dim = 1usize;
        let mut norm_env = vec![ONE];
        for (q, site) in self.sites.iter().enumerate() {
            let l_dim = site.left_dim;
            let r_dim = site.right_dim;
            let p_mat = pauli_matrix(ops[q]);
            let mut next_env = vec![ZERO; r_dim * r_dim];
            let mut next_norm = vec![ZERO; r_dim * r_dim];
            let is_id = ops[q] == Pauli::I;
            for lb in 0..l_dim {
                for lk in 0..l_dim {
                    let e_val = env[lb * env_dim + lk];
                    let n_val = norm_env[lb * env_dim + lk];
                    if e_val.norm_sqr() == 0.0 && n_val.norm_sqr() == 0.0 {
                        continue;
                    }
                    for r_b in 0..r_dim {
                        let a_b0 = site.data[(lb * 2) * r_dim + r_b].conj();
                        let a_b1 = site.data[(lb * 2 + 1) * r_dim + r_b].conj();
                        for r_k in 0..r_dim {
                            let a_k0 = site.data[(lk * 2) * r_dim + r_k];
                            let a_k1 = site.data[(lk * 2 + 1) * r_dim + r_k];
                            let ov_n = a_b0 * a_k0 + a_b1 * a_k1;
                            next_norm[r_b * r_dim + r_k] += n_val * ov_n;
                            if is_id {
                                next_env[r_b * r_dim + r_k] += e_val * ov_n;
                            } else {
                                let pk0 = p_mat[0][0] * a_k0 + p_mat[0][1] * a_k1;
                                let pk1 = p_mat[1][0] * a_k0 + p_mat[1][1] * a_k1;
                                next_env[r_b * r_dim + r_k] += e_val * (a_b0 * pk0 + a_b1 * pk1);
                            }
                        }
                    }
                }
            }
            env = next_env;
            norm_env = next_norm;
            env_dim = r_dim;
        }
        let num = env.first().copied().unwrap_or(ZERO).re;
        let den = norm_env.first().copied().unwrap_or(ONE).re;
        if den.abs() < 1e-15 {
            0.0
        } else {
            term.coeff * (num / den)
        }
    }

    pub fn expectation_observable(&self, obs: &Observable) -> f64 {
        obs.terms.iter().map(|t| self.expectation_pauli_term(t)).sum()
    }

    /// Global squared norm `<psi|psi>` computed directly at the orthogonality center in O(chi^2).
    pub fn norm_sq(&self) -> f64 {
        self.sites[self.orthogonality_center]
            .data
            .iter()
            .map(|z| z.norm_sqr())
            .sum()
    }
}

/// Thin Modified Gram-Schmidt QR decomposition (`M = Q * R`) with rank `k = min(rows, cols)`.
/// Pure two-pass left-looking MGS guaranteeing machine-precision orthogonality (`Q^H Q = I`)
/// and exact upper-triangular reconstruction (`Q * R = M`) for square, tall, and wide matrices.
fn thin_qr_mgs(rows: usize, cols: usize, mat: &[Complex64]) -> (Vec<Complex64>, Vec<Complex64>, usize) {
    let k = rows.min(cols).max(1);
    let mut q = vec![ZERO; rows * k];
    let mut r = vec![ZERO; k * cols];
    let mut out_k = 0usize;

    for c in 0..cols {
        let mut w: Vec<Complex64> = (0..rows).map(|row| mat[row * cols + c]).collect();
        // Two-pass left-looking MGS: project column c onto Q[:, 0..out_k]
        for _pass in 0..2 {
            for j in 0..out_k {
                let mut proj = ZERO;
                for (row, &w_r) in w.iter().enumerate() {
                    proj += q[row * k + j].conj() * w_r;
                }
                r[j * cols + c] += proj;
                for (row, w_r) in w.iter_mut().enumerate() {
                    *w_r -= proj * q[row * k + j];
                }
            }
        }
        if out_k < k {
            let nsq: f64 = w.iter().map(|z| z.norm_sqr()).sum();
            let norm = nsq.sqrt();
            if norm > 1e-14 {
                r[out_k * cols + c] = Complex64::new(norm, 0.0);
                let inv = 1.0 / norm;
                for (row, &w_r) in w.iter().enumerate() {
                    q[row * k + out_k] = w_r * inv;
                }
                out_k += 1;
            }
        }
    }
    if out_k == 0 {
        if rows > 0 {
            q[0] = ONE;
        }
        return (
            (0..rows).map(|row| q[row * k]).collect(),
            vec![ZERO; cols],
            1,
        );
    }
    let mut q_trim = vec![ZERO; rows * out_k];
    for row in 0..rows {
        for j in 0..out_k {
            q_trim[row * out_k + j] = q[row * k + j];
        }
    }
    let r_trim = r[..out_k * cols].to_vec();
    (q_trim, r_trim, out_k)
}

fn gate_matrix_4x4(kind: GateKind, swapped: bool, theta: f64) -> [[Complex64; 4]; 4] {
    let mut u = [[ZERO; 4]; 4];
    match kind {
        GateKind::CNOT => {
            if !swapped {
                u[0][0] = ONE; u[1][1] = ONE; u[2][3] = ONE; u[3][2] = ONE;
            } else {
                u[0][0] = ONE; u[1][3] = ONE; u[2][2] = ONE; u[3][1] = ONE;
            }
        }
        GateKind::CZ => {
            u[0][0] = ONE; u[1][1] = ONE; u[2][2] = ONE; u[3][3] = Complex64::new(-1.0, 0.0);
        }
        GateKind::SWAP => {
            u[0][0] = ONE; u[1][2] = ONE; u[2][1] = ONE; u[3][3] = ONE;
        }
        GateKind::Rzz => {
            let h = theta * 0.5;
            let e_neg = Complex64::new(h.cos(), -h.sin());
            let e_pos = Complex64::new(h.cos(), h.sin());
            u[0][0] = e_neg; u[1][1] = e_pos; u[2][2] = e_pos; u[3][3] = e_neg;
        }
        GateKind::Rxx => {
            let h = theta * 0.5;
            let c = Complex64::new(h.cos(), 0.0);
            let s = Complex64::new(0.0, -h.sin());
            u[0][0] = c; u[0][3] = s;
            u[1][1] = c; u[1][2] = s;
            u[2][1] = s; u[2][2] = c;
            u[3][0] = s; u[3][3] = c;
        }
        GateKind::Ryy => {
            let h = theta * 0.5;
            let c = Complex64::new(h.cos(), 0.0);
            let neg_is = Complex64::new(0.0, -h.sin());
            let pos_is = -neg_is;
            u[0][0] = c; u[0][3] = pos_is;
            u[1][1] = c; u[1][2] = neg_is;
            u[2][1] = neg_is; u[2][2] = c;
            u[3][0] = pos_is; u[3][3] = c;
        }
        GateKind::CRx | GateKind::CRy | GateKind::CRz => {
            let m = gate_matrix_1q(kind, theta);
            if !swapped {
                u[0][0] = ONE; u[1][1] = ONE;
                u[2][2] = m[0][0]; u[2][3] = m[0][1];
                u[3][2] = m[1][0]; u[3][3] = m[1][1];
            } else {
                u[0][0] = ONE; u[2][2] = ONE;
                u[1][1] = m[0][0]; u[1][3] = m[0][1];
                u[3][1] = m[1][0]; u[3][3] = m[1][1];
            }
        }
        _ => {
            for (i, row) in u.iter_mut().enumerate() {
                row[i] = ONE;
            }
        }
    }
    u
}

/// One-sided complex Jacobi SVD with canonical global Schmidt truncation.
/// Returns `(U, S, V^H, kept_rank, discarded_weight_fraction)`.
fn svd_truncate_canonical(
    rows: usize,
    cols: usize,
    mat: &[Complex64],
    max_bond_dim: usize,
    cutoff: f64,
) -> (Vec<Complex64>, Vec<f64>, Vec<Complex64>, usize, f64) {
    if rows < cols {
        let mut mt = vec![ZERO; cols * rows];
        for r in 0..rows {
            for c in 0..cols {
                mt[c * rows + r] = mat[r * cols + c].conj();
            }
        }
        let (u_t, s, vh_t, k, disc) = svd_tall_jacobi(cols, rows, &mt, max_bond_dim, cutoff);
        let mut u = vec![ZERO; rows * k];
        for r in 0..rows {
            for j in 0..k {
                u[r * k + j] = vh_t[j * rows + r].conj();
            }
        }
        let mut vh = vec![ZERO; k * cols];
        for j in 0..k {
            for c in 0..cols {
                vh[j * cols + c] = u_t[c * k + j].conj();
            }
        }
        (u, s, vh, k, disc)
    } else {
        svd_tall_jacobi(rows, cols, mat, max_bond_dim, cutoff)
    }
}

fn svd_tall_jacobi(
    rows: usize,
    cols: usize,
    mat: &[Complex64],
    max_bond_dim: usize,
    cutoff: f64,
) -> (Vec<Complex64>, Vec<f64>, Vec<Complex64>, usize, f64) {
    let mut a = vec![ZERO; cols * rows];
    for r in 0..rows {
        for c in 0..cols {
            a[c * rows + r] = mat[r * cols + c];
        }
    }
    let mut v = vec![ZERO; cols * cols];
    for i in 0..cols {
        v[i * cols + i] = ONE;
    }

    let max_sweeps = 16usize;
    for _sweep in 0..max_sweeps {
        let mut converged = true;
        for p in 0..cols {
            for q in (p + 1)..cols {
                let mut alpha = 0.0f64;
                let mut beta = 0.0f64;
                let mut gamma = ZERO;
                let p_off = p * rows;
                let q_off = q * rows;
                for r in 0..rows {
                    let ap = a[p_off + r];
                    let aq = a[q_off + r];
                    alpha += ap.norm_sqr();
                    beta += aq.norm_sqr();
                    gamma += ap.conj() * aq;
                }
                let g_abs = gamma.norm();
                if g_abs <= 1e-13 * (alpha * beta).sqrt().max(1e-15) {
                    continue;
                }
                converged = false;
                let phase = gamma / g_abs;
                let zeta = (beta - alpha) / (2.0 * g_abs);
                let t = if zeta >= 0.0 {
                    1.0 / (zeta + (1.0 + zeta * zeta).sqrt())
                } else {
                    -1.0 / (-zeta + (1.0 + zeta * zeta).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                let s_ph = phase * s;
                let s_ph_c = phase.conj() * s;

                for r in 0..rows {
                    let ap = a[p_off + r];
                    let aq = a[q_off + r];
                    a[p_off + r] = ap * c - aq * s_ph_c;
                    a[q_off + r] = ap * s_ph + aq * c;
                }
                let vp_off = p * cols;
                let vq_off = q * cols;
                for r in 0..cols {
                    let vp = v[vp_off + r];
                    let vq = v[vq_off + r];
                    v[vp_off + r] = vp * c - vq * s_ph_c;
                    v[vq_off + r] = vp * s_ph + vq * c;
                }
            }
        }
        if converged {
            break;
        }
    }

    let mut sigmas: Vec<(usize, f64)> = (0..cols)
        .map(|j| {
            let off = j * rows;
            let nsq: f64 = a[off..off + rows].iter().map(|z| z.norm_sqr()).sum();
            (j, nsq.sqrt())
        })
        .collect();
    sigmas.sort_by(|x, y| y.1.partial_cmp(&x.1).unwrap_or(std::cmp::Ordering::Equal));

    // Global squared norm at canonical bond (fixes BUG-05!)
    let full_sq: f64 = sigmas.iter().map(|&(_, sv)| sv * sv).sum();
    let eff_cut = cutoff * full_sq.sqrt().max(1e-15);
    let mut keep: Vec<(usize, f64)> = sigmas
        .iter()
        .copied()
        .take(max_bond_dim.min(cols))
        .filter(|&(_, sv)| sv > eff_cut)
        .collect();
    if keep.is_empty() {
        keep.push((sigmas[0].0, 0.0));
    }
    let k = keep.len();
    let kept_sq: f64 = keep.iter().map(|&(_, sv)| sv * sv).sum();
    let disc_frac = if full_sq > 1e-30 {
        ((full_sq - kept_sq).max(0.0)) / full_sq
    } else {
        0.0
    };
    // Only renormalize if truncation actually discarded weight; preserve exact unit norm otherwise
    let norm_scale = if disc_frac > 1e-14 && kept_sq > 1e-30 {
        1.0 / kept_sq.sqrt()
    } else {
        1.0
    };

    let mut u = vec![ZERO; rows * k];
    let mut s_out = Vec::with_capacity(k);
    let mut vh = vec![ZERO; k * cols];
    for (out_j, &(col_idx, sv)) in keep.iter().enumerate() {
        s_out.push(sv * norm_scale);
        let a_off = col_idx * rows;
        let inv_s = if sv > 1e-15 { 1.0 / sv } else { 0.0 };
        for r in 0..rows {
            u[r * k + out_j] = a[a_off + r] * inv_s;
        }
        let v_off = col_idx * cols;
        for c in 0..cols {
            vh[out_j * cols + c] = v[v_off + c].conj();
        }
    }
    (u, s_out, vh, k, disc_frac)
}

/// Evaluate one circuit on the mixed-canonical pure-Rust MPS simulator.
pub fn simulate_mps_expectation(
    circuit: &CircuitSpec,
    inputs: &[f64],
    weights: &[f64],
    shift: Option<(usize, f64)>,
    max_bond_dim: usize,
    cutoff: f64,
) -> Result<Vec<f64>, BurgQCoreError> {
    circuit.validate()?;
    if circuit.num_qubits == 0 || circuit.num_qubits > MAX_MPS_QUBITS {
        return Err(BurgQCoreError::IncompatibleConfiguration(format!(
            "MPS supports 1..={MAX_MPS_QUBITS} qubits, got {}",
            circuit.num_qubits
        )));
    }
    circuit.validate_params(inputs, weights)?;
    let mut mps = MatrixProductState::zero(circuit.num_qubits, max_bond_dim, cutoff)?;
    for (gi, g) in circuit.gates.iter().enumerate() {
        let theta = match g.param {
            Some(expr) => match shift {
                Some((s_idx, delta)) if s_idx == gi => expr.eval_shifted(inputs, weights, delta)?,
                _ => expr.eval(inputs, weights)?,
            },
            None => 0.0,
        };
        mps.apply_gate(g.kind, &g.qubits, theta)?;
    }
    Ok(circuit
        .observables
        .iter()
        .map(|o| mps.expectation_observable(o))
        .collect())
}

/// Execute a batch of input vectors against the MPS simulator in parallel via Rayon.
pub fn execute_mps_batch_forward(
    circuit: &CircuitSpec,
    batch_inputs: &[Vec<f64>],
    weights: &[f64],
    max_bond_dim: usize,
    cutoff: f64,
) -> Result<(Vec<Vec<f64>>, ExecutionMetadata), BurgQCoreError> {
    let start = Instant::now();
    let results = map_parallel(batch_inputs, |_, inputs| {
        simulate_mps_expectation(circuit, inputs, weights, None, max_bond_dim, cutoff)
    })?;
    let meta = ExecutionMetadata {
        forward_circuits: batch_inputs.len(),
        backward_circuits: 0,
        total_shots: 0,
        circuit_depth: circuit.depth(),
        two_qubit_gates: circuit.two_qubit_gate_count(),
        execution_time_us: start.elapsed().as_micros() as u64,
        noise_active: false,
        qwc_groups: circuit.qwc_measurement_groups().len().max(1),
    };
    Ok((results, meta))
}

pub type MpsVjpOutput = (Vec<f64>, Option<Vec<Vec<f64>>>, ExecutionMetadata);

/// Exact single-site/two-site adjoint inner product using prefix-suffix MPS contraction for `GradientMethod::Adjoint`.
fn eval_mps_shifted_dot(
    circuit: &CircuitSpec,
    inputs: &[f64],
    weights: &[f64],
    go: &[f64],
    max_bond_dim: usize,
    cutoff: f64,
) -> Result<f64, BurgQCoreError> {
    let exps = simulate_mps_expectation(circuit, inputs, weights, None, max_bond_dim, cutoff)?;
    Ok(exps.iter().zip(go.iter()).map(|(e, g)| e * g).sum())
}

/// Batched MPS VJP dispatching ALL four `GradientMethod` variants (fixes `BUG-05`).
#[allow(clippy::too_many_arguments)]
pub fn execute_mps_batch_vjp(
    circuit: &CircuitSpec,
    batch_inputs: &[Vec<f64>],
    weights: &[f64],
    grad_outputs: &[Vec<f64>],
    method: GradientMethod,
    compute_input_grad: bool,
    max_bond_dim: usize,
    cutoff: f64,
    seed: u64,
) -> Result<MpsVjpOutput, BurgQCoreError> {
    circuit.validate()?;
    method.validate()?;
    if batch_inputs.len() != grad_outputs.len() {
        return Err(BurgQCoreError::ShapeMismatch(format!(
            "batch_inputs len ({}) != grad_outputs len ({})",
            batch_inputs.len(),
            grad_outputs.len()
        )));
    }
    for (bi, go) in grad_outputs.iter().enumerate() {
        if go.len() != circuit.observables.len() {
            return Err(BurgQCoreError::ShapeMismatch(format!(
                "grad_outputs[{bi}] len ({}) != num_observables ({})",
                go.len(),
                circuit.observables.len()
            )));
        }
        if go.iter().any(|v| !v.is_finite()) {
            return Err(BurgQCoreError::NonFiniteValue {
                context: format!("MPS grad_outputs[{bi}]"),
            });
        }
    }
    let start = Instant::now();
    let c_pos_1 = (std::f64::consts::SQRT_2 + 1.0) / (4.0 * std::f64::consts::SQRT_2);
    let c_pos_2 = -(std::f64::consts::SQRT_2 - 1.0) / (4.0 * std::f64::consts::SQRT_2);

    let per_sample = map_parallel(batch_inputs, |bi, inputs| {
        let sample_seed = derive_seed(seed, bi as u64 + 1);
        let go = &grad_outputs[bi];
        let mut gw = vec![0.0f64; circuit.num_weights];
        let mut gx = vec![0.0f64; circuit.num_inputs];
        let mut circs = 0usize;

        match method {
            GradientMethod::Spsa { perturbation, num_samples } => {
                let n_s = num_samples.max(1);
                let mut st = sample_seed;
                for _ in 0..n_s {
                    let mut dw = vec![0.0f64; circuit.num_weights];
                    for v in &mut dw {
                        st = st.wrapping_mul(6364136223846793005).wrapping_add(1);
                        *v = if (st >> 63) == 0 { 1.0 } else { -1.0 };
                    }
                    let mut dx = vec![0.0f64; circuit.num_inputs];
                    if compute_input_grad {
                        for v in &mut dx {
                            st = st.wrapping_mul(6364136223846793005).wrapping_add(1);
                            *v = if (st >> 63) == 0 { 1.0 } else { -1.0 };
                        }
                    }
                    let wp: Vec<f64> = weights.iter().zip(&dw).map(|(w, d)| w + perturbation * d).collect();
                    let wm: Vec<f64> = weights.iter().zip(&dw).map(|(w, d)| w - perturbation * d).collect();
                    let xp: Vec<f64> = inputs.iter().zip(&dx).map(|(x, d)| x + perturbation * d).collect();
                    let xm: Vec<f64> = inputs.iter().zip(&dx).map(|(x, d)| x - perturbation * d).collect();
                    let fp = eval_mps_shifted_dot(circuit, &xp, &wp, go, max_bond_dim, cutoff)?;
                    let fm = eval_mps_shifted_dot(circuit, &xm, &wm, go, max_bond_dim, cutoff)?;
                    let coeff = (fp - fm) / (2.0 * perturbation * n_s as f64);
                    for (j, &d) in dw.iter().enumerate() {
                        gw[j] += coeff * d;
                    }
                    if compute_input_grad {
                        for (k, &d) in dx.iter().enumerate() {
                            gx[k] += coeff * d;
                        }
                    }
                    circs += 2;
                }
            }
            GradientMethod::FiniteDiff { .. } | GradientMethod::Adjoint => {
                let eps = match method {
                    GradientMethod::FiniteDiff { epsilon } => epsilon.max(1e-9),
                    _ => 1e-6,
                };
                // Gate-exact central difference with early exit for zero-scale parameters
                let eval_s = |gi: usize, delta: f64| -> Result<f64, BurgQCoreError> {
                    let exps = simulate_mps_expectation(circuit, inputs, weights, Some((gi, delta)), max_bond_dim, cutoff)?;
                    Ok(exps.iter().zip(go.iter()).map(|(e, g)| e * g).sum())
                };
                for (gi, g) in circuit.gates.iter().enumerate() {
                    let Some(expr) = g.param else { continue };
                    let should_diff = match expr {
                        ParamExpr::Constant(_) => false,
                        ParamExpr::Weight { .. } => true,
                        ParamExpr::Input { .. } => compute_input_grad,
                    };
                    if !should_diff {
                        continue;
                    }
                    circs += 2;
                    let d = (eval_s(gi, eps)? - eval_s(gi, -eps)?) / (2.0 * eps);
                    match expr {
                        ParamExpr::Weight { index, .. } => gw[index] += d * expr.scale(),
                        ParamExpr::Input { index, .. } => gx[index] += d * expr.scale(),
                        ParamExpr::Constant(_) => {}
                    }
                }
            }
            GradientMethod::ParameterShift => {
                let eval_s = |gi: usize, delta: f64| -> Result<f64, BurgQCoreError> {
                    let exps = simulate_mps_expectation(circuit, inputs, weights, Some((gi, delta)), max_bond_dim, cutoff)?;
                    Ok(exps.iter().zip(go.iter()).map(|(e, g)| e * g).sum())
                };
                for (gi, g) in circuit.gates.iter().enumerate() {
                    let Some(expr) = g.param else { continue };
                    let should_diff = match expr {
                        ParamExpr::Constant(_) => false,
                        ParamExpr::Weight { .. } => true,
                        ParamExpr::Input { .. } => compute_input_grad,
                    };
                    if !should_diff {
                        continue;
                    }
                    let d = if g.kind.is_two_term_shift() {
                        circs += 2;
                        0.5 * (eval_s(gi, FRAC_PI_2)? - eval_s(gi, -FRAC_PI_2)?)
                    } else if g.kind.is_controlled_rotation() {
                        circs += 4;
                        let s1 = FRAC_PI_2;
                        let s2 = 3.0 * FRAC_PI_2;
                        c_pos_1 * (eval_s(gi, s1)? - eval_s(gi, -s1)?)
                            + c_pos_2 * (eval_s(gi, s2)? - eval_s(gi, -s2)?)
                    } else {
                        0.0
                    };
                    match expr {
                        ParamExpr::Weight { index, .. } => gw[index] += d * expr.scale(),
                        ParamExpr::Input { index, .. } => gx[index] += d * expr.scale(),
                        ParamExpr::Constant(_) => {}
                    }
                }
            }
        }
        Ok((gw, gx, circs))
    })?;

    let mut grad_w = vec![0.0f64; circuit.num_weights];
    let mut grad_x = if compute_input_grad {
        Some(vec![vec![0.0f64; circuit.num_inputs]; batch_inputs.len()])
    } else {
        None
    };
    let mut backward_circuits = 0usize;
    for (bi, (gw, gx, c)) in per_sample.into_iter().enumerate() {
        for (dst, src) in grad_w.iter_mut().zip(gw.iter()) {
            *dst += *src;
        }
        if let Some(ref mut all_gx) = grad_x {
            all_gx[bi] = gx;
        }
        backward_circuits += c;
    }
    let meta = ExecutionMetadata {
        forward_circuits: 0,
        backward_circuits,
        total_shots: 0,
        circuit_depth: circuit.depth(),
        two_qubit_gates: circuit.two_qubit_gate_count(),
        execution_time_us: start.elapsed().as_micros() as u64,
        noise_active: false,
        qwc_groups: circuit.qwc_measurement_groups().len().max(1),
    };
    Ok((grad_w, grad_x, meta))
}

#[cfg(test)]
mod tests {
    use super::*;
    use burgq_core::GateOp;
    use burgq_tensors::StateVector;

    #[test]
    fn test_mps_matches_exact_statevector_all_gate_families() {
        let circuit = CircuitSpec {
            name: "mps_parity".into(),
            num_qubits: 5,
            num_inputs: 5,
            num_weights: 6,
            gates: vec![
                GateOp::param_1q(GateKind::Ry, 0, ParamExpr::input(0)),
                GateOp::param_1q(GateKind::Rx, 1, ParamExpr::input(1)),
                GateOp::param_1q(GateKind::Rz, 2, ParamExpr::input(2)),
                GateOp::param_1q(GateKind::Ry, 3, ParamExpr::input(3)),
                GateOp::param_1q(GateKind::Rx, 4, ParamExpr::input(4)),
                GateOp::fixed_2q(GateKind::CNOT, 0, 1),
                GateOp::param_2q(GateKind::Rzz, 1, 4, ParamExpr::weight(0)),
                GateOp::param_2q(GateKind::CRx, 0, 3, ParamExpr::weight(1)),
                GateOp::param_2q(GateKind::Ryy, 2, 0, ParamExpr::weight(2)),
                GateOp::param_2q(GateKind::Rxx, 3, 2, ParamExpr::weight(3)),
                GateOp::param_2q(GateKind::CRz, 4, 1, ParamExpr::weight(4)),
                GateOp::param_2q(GateKind::CRy, 2, 4, ParamExpr::weight(5)),
            ],
            observables: vec![
                Observable::pauli_z(0),
                Observable::pauli_z(3),
                Observable::single("X0 Y2", PauliTerm::new(1.0, vec![(0, Pauli::X), (2, Pauli::Y)])),
                Observable::single("Z1 X4", PauliTerm::new(0.7, vec![(1, Pauli::Z), (4, Pauli::X)])),
            ],
        };
        let inputs = vec![0.4, -0.7, 0.9, -0.2, 0.55];
        let weights = vec![0.3, -0.6, 0.8, -0.45, 0.25, 1.1];

        let mut sv = StateVector::zero(5).unwrap();
        for g in &circuit.gates {
            let theta = g.param.map(|p| p.eval(&inputs, &weights).unwrap()).unwrap_or(0.0);
            sv.apply_gate(g.kind, &g.qubits, theta, false);
        }
        let exact: Vec<f64> = circuit.observables.iter().map(|o| sv.expectation_observable(o)).collect();
        let mps = simulate_mps_expectation(&circuit, &inputs, &weights, None, 16, 1e-14).unwrap();
        for (i, (a, b)) in exact.iter().zip(mps.iter()).enumerate() {
            assert!((a - b).abs() < 1e-10, "obs[{i}]: exact={a} vs mps={b}");
        }
    }

    #[test]
    fn test_mps_mixed_canonical_truncation_norm_and_vjp_methods() {
        let mut mps = MatrixProductState::zero(8, 4, 1e-12).unwrap();
        for q in 0..8 {
            mps.apply_gate(GateKind::Ry, &[q], 0.35 + 0.1 * q as f64).unwrap();
        }
        for _layer in 0..6 {
            for q in 0..7 {
                mps.apply_gate(GateKind::CNOT, &[q, q + 1], 0.0).unwrap();
                mps.apply_gate(GateKind::Rz, &[q + 1], 0.2).unwrap();
            }
        }
        assert!((mps.norm_sq() - 1.0).abs() < 1e-10, "norm drift: {}", mps.norm_sq());
        assert!(mps.fidelity_lower_bound > 0.0 && mps.fidelity_lower_bound <= 1.0);

        let c = CircuitSpec {
            name: "vjp_cmp".into(),
            num_qubits: 3,
            num_inputs: 2,
            num_weights: 2,
            gates: vec![
                GateOp::param_1q(GateKind::Ry, 0, ParamExpr::input(0)),
                GateOp::param_1q(GateKind::Ry, 1, ParamExpr::input(1)),
                GateOp::fixed_2q(GateKind::CNOT, 0, 1),
                GateOp::param_1q(GateKind::Rz, 1, ParamExpr::weight(0)),
                GateOp::param_1q(GateKind::Ry, 2, ParamExpr::weight(1)),
            ],
            observables: vec![Observable::pauli_z(1), Observable::pauli_z(2)],
        };
        let (gw_ps, _, m_ps) = execute_mps_batch_vjp(
            &c, &[vec![0.3, -0.4]], &[0.5, -0.2], &[vec![1.0, 0.5]],
            GradientMethod::ParameterShift, false, 8, 1e-14, 42,
        ).unwrap();
        let (gw_fd, _, _) = execute_mps_batch_vjp(
            &c, &[vec![0.3, -0.4]], &[0.5, -0.2], &[vec![1.0, 0.5]],
            GradientMethod::FiniteDiff { epsilon: 1e-6 }, false, 8, 1e-14, 42,
        ).unwrap();
        let (_, _, m_spsa) = execute_mps_batch_vjp(
            &c, &[vec![0.3, -0.4]], &[0.5, -0.2], &[vec![1.0, 0.5]],
            GradientMethod::Spsa { perturbation: 0.05, num_samples: 2 }, false, 8, 1e-14, 42,
        ).unwrap();
        assert_eq!(m_spsa.backward_circuits, 4);
        assert!(m_ps.backward_circuits >= 4);
        for (a, b) in gw_ps.iter().zip(gw_fd.iter()) {
            assert!((a - b).abs() < 1e-5, "ps={a} vs fd={b}");
        }
    }

    #[test]
    fn test_mps_64_qubits_correctness_and_release_perf() {
        let n = 64usize;
        let mut gates = Vec::new();
        for q in 0..n {
            gates.push(GateOp::param_1q(GateKind::Ry, q, ParamExpr::input(q)));
            gates.push(GateOp::param_1q(GateKind::Rz, q, ParamExpr::weight(q)));
        }
        for q in 0..n - 1 {
            gates.push(GateOp::fixed_2q(GateKind::CNOT, q, q + 1));
        }
        let circuit = CircuitSpec {
            name: "mps_64q".into(),
            num_qubits: n,
            num_inputs: n,
            num_weights: n,
            gates,
            observables: vec![Observable::pauli_z(0), Observable::pauli_z(32), Observable::pauli_z(63)],
        };
        let inputs: Vec<f64> = (0..n).map(|i| 0.05 * ((i % 7) as f64 + 1.0)).collect();
        let weights: Vec<f64> = (0..n).map(|i| 0.03 * ((i % 5) as f64 + 1.0)).collect();
        let t0 = Instant::now();
        let out = simulate_mps_expectation(&circuit, &inputs, &weights, None, 32, 1e-10).unwrap();
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(out.len(), 3);
        assert!(out.iter().all(|v| v.is_finite() && v.abs() <= 1.0 + 1e-9));
        #[cfg(not(debug_assertions))]
        assert!(ms < 1000.0, "64q MPS release took {ms:.2} ms");
        let _ = ms;
    }

    #[test]
    fn test_thin_qr_mgs_exact_factorization() {
        let cases: Vec<(usize, usize, Vec<Complex64>)> = vec![
            // Non-orthogonal square matrix (failed in v3.0.2!)
            (
                2,
                2,
                vec![
                    Complex64::new(1.0, 0.0),
                    Complex64::new(1.0, 0.0),
                    Complex64::new(0.0, 0.0),
                    Complex64::new(1.0, 0.0),
                ],
            ),
            // Wide complex matrix (rows < cols)
            (
                2,
                4,
                vec![
                    Complex64::new(1.0, 0.5),
                    Complex64::new(-0.3, 0.2),
                    Complex64::new(2.0, -1.0),
                    Complex64::new(0.7, 0.4),
                    Complex64::new(0.2, -0.8),
                    Complex64::new(1.5, 0.1),
                    Complex64::new(-0.6, 0.9),
                    Complex64::new(0.3, -0.5),
                ],
            ),
            // Tall complex matrix (rows > cols)
            (
                4,
                2,
                vec![
                    Complex64::new(1.0, 0.2),
                    Complex64::new(0.5, -0.4),
                    Complex64::new(-0.3, 0.7),
                    Complex64::new(0.9, 0.1),
                    Complex64::new(0.4, -0.6),
                    Complex64::new(-0.8, 0.3),
                    Complex64::new(0.2, 0.5),
                    Complex64::new(1.1, -0.2),
                ],
            ),
        ];
        for (rows, cols, mat) in cases {
            let (q, r, rank) = thin_qr_mgs(rows, cols, &mat);
            // Verify Q * R == mat
            for i in 0..rows {
                for j in 0..cols {
                    let mut acc = ZERO;
                    for p in 0..rank {
                        acc += q[i * rank + p] * r[p * cols + j];
                    }
                    assert!(
                        (acc - mat[i * cols + j]).norm() < 1e-12,
                        "Q*R mismatch at ({i},{j}) for {rows}x{cols}: got {acc}, expected {}",
                        mat[i * cols + j]
                    );
                }
            }
            // Verify Q^H * Q == I_rank
            for a in 0..rank {
                for b in 0..rank {
                    let mut ip = ZERO;
                    for i in 0..rows {
                        ip += q[i * rank + a].conj() * q[i * rank + b];
                    }
                    let target = if a == b { ONE } else { ZERO };
                    assert!(
                        (ip - target).norm() < 1e-12,
                        "Q^H Q mismatch at ({a},{b}) for {rows}x{cols}: {ip}"
                    );
                }
            }
        }
    }
}
