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

/// Pure-Rust Matrix Product State (MPS) simulator supporting 50–128+ qubits for bounded entanglement.
#[derive(Debug, Clone)]
pub struct MatrixProductState {
    pub num_qubits: usize,
    pub max_bond_dim: usize,
    pub cutoff: f64,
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
            sites,
        })
    }

    pub fn max_current_bond_dim(&self) -> usize {
        self.sites.iter().map(|s| s.right_dim).max().unwrap_or(1)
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

    /// Apply a 4x4 two-qubit unitary acting on adjacent sites `(q_left, q_left + 1)`.
    /// Basis ordering inside the 4x4 matrix is `|s_left, s_right>`: `(00, 01, 10, 11)`.
    fn apply_adjacent_2q_unitary(&mut self, q_left: usize, u4: &[[Complex64; 4]; 4]) -> Result<(), BurgQCoreError> {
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

        // Contract theta[l, s0, s1, r] = sum_m A[l, s0, m] * B[m, s1, r]
        // and apply U4 on (s0, s1) directly.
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

        // Factor theta into U (rows x k) * diag(S) * V^H (k x cols)
        let (u, s, vh, k) = svd_truncate_complex(rows, cols, &mat, self.max_bond_dim, self.cutoff);

        // Absorb sqrt(S) symmetrically (keeps amplitudes balanced across sweeps)
        let sqrt_s: Vec<f64> = s.iter().map(|&sv| sv.sqrt()).collect();
        let mut new_left = vec![ZERO; l_dim * 2 * k];
        for row in 0..rows {
            for j in 0..k {
                new_left[row * k + j] = u[row * k + j] * Complex64::new(sqrt_s[j], 0.0);
            }
        }
        let mut new_right = vec![ZERO; k * cols];
        for j in 0..k {
            let sc = Complex64::new(sqrt_s[j], 0.0);
            for col in 0..cols {
                new_right[j * cols + col] = sc * vh[j * cols + col];
            }
        }

        self.sites[q_left] = MpsSite {
            left_dim: l_dim,
            right_dim: k,
            data: new_left,
        };
        self.sites[q_left + 1] = MpsSite {
            left_dim: k,
            right_dim: r_dim,
            data: new_right,
        };
        Ok(())
    }

    /// Apply any supported BURG Q gate to the MPS (non-adjacent 2Q gates route via SWAP chains).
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
        // SWAP q1 down adjacent to lo, apply gate on (lo, lo+1), SWAP back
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

    /// Compute exact expectation `<psi|P|psi> / <psi|psi>` via left-to-right transfer matrix contraction.
    pub fn expectation_pauli_term(&self, term: &PauliTerm) -> f64 {
        let mut ops = vec![Pauli::I; self.num_qubits];
        for &(q, p) in &term.ops {
            if q < self.num_qubits {
                ops[q] = p;
            }
        }
        // Transfer matrix E[r_bra, r_ket] of shape (chi, chi)
        let mut env = vec![ONE];
        let mut env_dim = 1usize;

        // Track norm denominator alongside numerator in case of SVD truncation
        let mut norm_env = vec![ONE];
        for (q, site) in self.sites.iter().enumerate() {
            let l_dim = site.left_dim;
            let r_dim = site.right_dim;
            let p_mat = pauli_matrix(ops[q]);
            let mut next_env = vec![ZERO; r_dim * r_dim];
            let mut next_norm = vec![ZERO; r_dim * r_dim];

            // B[sp, l, r] = sum_s P[sp, s] * A[l, s, r]
            let is_id = ops[q] == Pauli::I;
            for lb in 0..l_dim {
                for lk in 0..l_dim {
                    let e_val = env[lb * env_dim + lk];
                    let n_val = norm_env[lb * env_dim + lk];
                    if e_val.norm_sqr() == 0.0 && n_val.norm_sqr() == 0.0 {
                        continue;
                    }
                    for r_b in 0..r_dim {
                        // A^*[lb, sp, rb]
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
}

/// Build the 4x4 matrix in basis `|s_left, s_right>` (`00, 01, 10, 11`).
/// If `swapped == true`, `q_left` is the second qubit (`qubits[1]`) and `q_right` is `qubits[0]`.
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
                // control = left bit (10, 11)
                u[0][0] = ONE;
                u[1][1] = ONE;
                u[2][2] = m[0][0]; u[2][3] = m[0][1];
                u[3][2] = m[1][0]; u[3][3] = m[1][1];
            } else {
                // control = right bit (01, 11)
                u[0][0] = ONE;
                u[2][2] = ONE;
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

/// One-sided complex Jacobi SVD with truncation (`M = U * diag(S) * V^H`).
fn svd_truncate_complex(
    rows: usize,
    cols: usize,
    mat: &[Complex64],
    max_bond_dim: usize,
    cutoff: f64,
) -> (Vec<Complex64>, Vec<f64>, Vec<Complex64>, usize) {
    if rows < cols {
        // Transpose M -> M^T (cols x rows), factor, then swap/transpose factors back
        let mut mt = vec![ZERO; cols * rows];
        for r in 0..rows {
            for c in 0..cols {
                mt[c * rows + r] = mat[r * cols + c].conj();
            }
        }
        let (u_t, s, vh_t, k) = svd_tall_jacobi(cols, rows, &mt, max_bond_dim, cutoff);
        // M = (U_t * S * V_t^H)^H = V_t * S * U_t^H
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
        (u, s, vh, k)
    } else {
        svd_tall_jacobi(rows, cols, mat, max_bond_dim, cutoff)
    }
}

/// One-sided complex Jacobi SVD for tall/square matrices (`rows >= cols`).
fn svd_tall_jacobi(
    rows: usize,
    cols: usize,
    mat: &[Complex64],
    max_bond_dim: usize,
    cutoff: f64,
) -> (Vec<Complex64>, Vec<f64>, Vec<Complex64>, usize) {
    // Work columns A[:, j] stored column-major for cache locality
    let mut a = vec![ZERO; cols * rows];
    for r in 0..rows {
        for c in 0..cols {
            a[c * rows + r] = mat[r * cols + c];
        }
    }
    // Right eigenvectors V[:, j] stored column-major (cols x cols)
    let mut v = vec![ZERO; cols * cols];
    for i in 0..cols {
        v[i * cols + i] = ONE;
    }

    let max_sweeps = 14usize;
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
                let phase = gamma / g_abs; // |phase| = 1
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

    let max_s = sigmas.first().map(|x| x.1).unwrap_or(0.0);
    let eff_cut = cutoff * max_s.max(1.0);
    let mut keep: Vec<(usize, f64)> = sigmas
        .into_iter()
        .take(max_bond_dim.min(cols))
        .filter(|&(_, sv)| sv > eff_cut)
        .collect();
    if keep.is_empty() {
        keep.push((0, 0.0));
    }
    let k = keep.len();
    let total_sq: f64 = keep.iter().map(|&(_, sv)| sv * sv).sum();
    let norm_scale = if total_sq > 1e-24 { 1.0 / total_sq.sqrt() } else { 1.0 };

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
    (u, s_out, vh, k)
}

/// Evaluate one circuit on the pure-Rust MPS simulator.
pub fn simulate_mps_expectation(
    circuit: &CircuitSpec,
    inputs: &[f64],
    weights: &[f64],
    shift: Option<(usize, f64)>,
    max_bond_dim: usize,
    cutoff: f64,
) -> Result<Vec<f64>, BurgQCoreError> {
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

/// Return type for batched MPS vector-Jacobian product execution.
pub type MpsVjpOutput = (Vec<f64>, Option<Vec<Vec<f64>>>, ExecutionMetadata);

/// Batched Parameter-Shift VJP over the MPS simulator (zero `CircuitSpec::clone()`).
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
    let _ = (method, seed);
    let start = Instant::now();
    let c_pos_1 = (std::f64::consts::SQRT_2 + 1.0) / (4.0 * std::f64::consts::SQRT_2);
    let c_pos_2 = -(std::f64::consts::SQRT_2 - 1.0) / (4.0 * std::f64::consts::SQRT_2);

    let per_sample = map_parallel(batch_inputs, |bi, inputs| {
        let _s = derive_seed(seed, bi as u64 + 1);
        let go = &grad_outputs[bi];
        let mut gw = vec![0.0f64; circuit.num_weights];
        let mut gx = vec![0.0f64; circuit.num_inputs];
        let mut circs = 0usize;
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
    fn test_mps_64_qubits_runs_fast_within_budget() {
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
        assert!(ms < 500.0, "64q MPS took {ms:.2} ms");
    }
}
