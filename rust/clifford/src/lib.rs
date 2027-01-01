//! Pure-Rust Aaronson-Gottesman symplectic stabilizer tableau simulator (`1..=4096` qubits)
//! with **projective mid-circuit `measure_z`**, **`reset_z`**, and high-throughput **QEC syndrome
//! sampling** for **Rotated Surface Codes** and **Bivariate Bicycle `qLDPC` Codes** (`[[72, 12, 6]]`,
//! `[[144, 12, 12]]`).

use std::time::Instant;

use burgq_core::{
    derive_seed, BurgQCoreError, CircuitSpec, ExecutionMetadata, GateKind, Observable, Pauli,
    PauliTerm, MAX_CLIFFORD_QUBITS,
};
use rayon::prelude::*;

pub use burgq_core::MAX_CLIFFORD_QUBITS as CLIFFORD_MAX_QUBITS;

/// Aaronson-Gottesman stabilizer tableau storing `n` destabilizers (`0..n`) and
/// `n` stabilizers (`n..2n`) in bit-packed `u64` words.
#[derive(Debug, Clone)]
pub struct StabilizerTableau {
    pub num_qubits: usize,
    words: usize,
    x: Vec<u64>,
    z: Vec<u64>,
    r: Vec<u8>,
}

#[inline]
fn pauli_phase_g(x1: u64, z1: u64, x2: u64, z2: u64) -> i32 {
    if x1 == 0 && z1 == 0 {
        0
    } else if x1 == 1 && z1 == 1 {
        (z2 as i32) - (x2 as i32)
    } else if x1 == 1 && z1 == 0 {
        (z2 as i32) * (2 * (x2 as i32) - 1)
    } else {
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
            x[q * words + w] |= bit;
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

    /// Aaronson-Gottesman `rowsum(h, i)`: sets generator `h <- g_i * g_h`.
    fn rowsum(&mut self, h: usize, i: usize) {
        let words = self.words;
        let h_off = h * words;
        let i_off = i * words;
        let mut e: i32 = 2 * (self.r[h] as i32) + 2 * (self.r[i] as i32);
        for q in 0..self.num_qubits {
            let w = q >> 6;
            let shift = q & 63;
            let ix = (self.x[i_off + w] >> shift) & 1;
            let iz = (self.z[i_off + w] >> shift) & 1;
            let hx = (self.x[h_off + w] >> shift) & 1;
            let hz = (self.z[h_off + w] >> shift) & 1;
            e += pauli_phase_g(ix, iz, hx, hz);
        }
        for w in 0..words {
            let xv = self.x[i_off + w];
            let zv = self.z[i_off + w];
            self.x[h_off + w] ^= xv;
            self.z[h_off + w] ^= zv;
        }
        let rem = e.rem_euclid(4);
        self.r[h] = if rem == 0 { 0 } else { 1 };
    }

    fn copy_row(&mut self, dst: usize, src: usize) {
        if dst == src {
            return;
        }
        let words = self.words;
        for w in 0..words {
            self.x[dst * words + w] = self.x[src * words + w];
            self.z[dst * words + w] = self.z[src * words + w];
        }
        self.r[dst] = self.r[src];
    }

    fn clear_row(&mut self, row: usize) {
        let words = self.words;
        for w in 0..words {
            self.x[row * words + w] = 0;
            self.z[row * words + w] = 0;
        }
        self.r[row] = 0;
    }

    /// Exact projective computational-basis measurement `M_Z(q)` following Aaronson & Gottesman (2004).
    /// Returns `(outcome_bit, was_random)`.
    pub fn measure_z(&mut self, q: usize, coin_bit: u8) -> (u8, bool) {
        let n = self.num_qubits;
        let words = self.words;
        // Find first stabilizer p in [n..2n) that anticommutes with Z_q (i.e. x[p, q] == 1)
        let mut p_opt: Option<usize> = None;
        for row in n..(2 * n) {
            if Self::get_bit(&self.x, words, row, q) != 0 {
                p_opt = Some(row);
                break;
            }
        }
        if let Some(p) = p_opt {
            // Random outcome: collapse stabilizer tableau
            for i in 0..(2 * n) {
                if i != p && Self::get_bit(&self.x, words, i, q) != 0 {
                    self.rowsum(i, p);
                }
            }
            self.copy_row(p - n, p);
            self.clear_row(p);
            Self::set_bit(&mut self.z, words, p, q, 1);
            let outcome = coin_bit & 1;
            self.r[p] = outcome;
            (outcome, true)
        } else {
            // Deterministic outcome: compute sign of prod_{i: x[i, q] == 1} S_i (i in 0..n)
            let mut acc_x = vec![0u64; words];
            let mut acc_z = vec![0u64; words];
            let mut e: i32 = 0;
            for i in 0..n {
                if Self::get_bit(&self.x, words, i, q) != 0 {
                    let s_off = (n + i) * words;
                    e += 2 * (self.r[n + i] as i32);
                    for j in 0..n {
                        let w = j >> 6;
                        let shift = j & 63;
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
                }
            }
            let outcome = if e.rem_euclid(4) == 0 { 0 } else { 1 };
            (outcome, false)
        }
    }

    /// Measure qubit `q` in Z basis and conditionally apply `X(q)` to reset to `|0>`.
    pub fn reset_z(&mut self, q: usize, coin_bit: u8) -> u8 {
        let (bit, _) = self.measure_z(q, coin_bit);
        if bit == 1 {
            self.apply_x(q);
        }
        bit
    }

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

    pub fn apply_x(&mut self, q: usize) {
        let words = self.words;
        let rows = 2 * self.num_qubits;
        for row in 0..rows {
            self.r[row] ^= Self::get_bit(&self.z, words, row, q) as u8;
        }
    }

    pub fn apply_z(&mut self, q: usize) {
        let words = self.words;
        let rows = 2 * self.num_qubits;
        for row in 0..rows {
            self.r[row] ^= Self::get_bit(&self.x, words, row, q) as u8;
        }
    }

    pub fn apply_y(&mut self, q: usize) {
        let words = self.words;
        let rows = 2 * self.num_qubits;
        for row in 0..rows {
            let xq = Self::get_bit(&self.x, words, row, q);
            let zq = Self::get_bit(&self.z, words, row, q);
            self.r[row] ^= (xq ^ zq) as u8;
        }
    }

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

    pub fn apply_cz(&mut self, a: usize, b: usize) {
        self.apply_h(b);
        self.apply_cnot(a, b);
        self.apply_h(b);
    }

    pub fn apply_swap(&mut self, a: usize, b: usize) {
        self.apply_cnot(a, b);
        self.apply_cnot(b, a);
        self.apply_cnot(a, b);
    }

    pub fn expectation_pauli_term(&self, term: &PauliTerm) -> f64 {
        if term.ops.is_empty() {
            return term.coeff;
        }
        let n = self.num_qubits;
        let words = self.words;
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
        let mut acc_x = vec![0u64; words];
        let mut acc_z = vec![0u64; words];
        let mut acc_phase: i32 = 0;
        for i in 0..n {
            let d_off = i * words;
            let mut parity = 0u32;
            for w in 0..words {
                parity ^= ((px[w] & self.z[d_off + w]) ^ (pz[w] & self.x[d_off + w])).count_ones();
            }
            if (parity & 1) != 0 {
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
        let sign = if acc_phase == 0 { 1.0 } else { -1.0 };
        term.coeff * sign
    }

    pub fn expectation_observable(&self, obs: &Observable) -> f64 {
        obs.terms.iter().map(|t| self.expectation_pauli_term(t)).sum()
    }
}

/// Apply all gates of a Clifford `CircuitSpec` to a fresh tableau.
pub fn run_clifford_tableau(circuit: &CircuitSpec) -> Result<StabilizerTableau, BurgQCoreError> {
    if circuit.num_qubits == 0 || circuit.num_qubits > MAX_CLIFFORD_QUBITS {
        return Err(BurgQCoreError::IncompatibleConfiguration(format!(
            "Clifford simulator supports 1..={MAX_CLIFFORD_QUBITS} qubits, got {}",
            circuit.num_qubits
        )));
    }
    let mut tab = StabilizerTableau::zero(circuit.num_qubits)?;
    for g in &circuit.gates {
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
    Ok(tab)
}

/// Execute a Clifford-only circuit via exact symplectic stabilizer tableau evolution.
pub fn simulate_clifford_expectation(
    circuit: &CircuitSpec,
) -> Result<(Vec<f64>, ExecutionMetadata), BurgQCoreError> {
    let start = Instant::now();
    let tab = run_clifford_tableau(circuit)?;
    let two_q = circuit.gates.iter().filter(|g| g.qubits.len() == 2).count();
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

/// Sample computational-basis projective bitstrings from a Clifford circuit (real Born-rule collapse).
pub fn sample_clifford_measurements(
    circuit: &CircuitSpec,
    shots: usize,
    seed: u64,
) -> Result<Vec<Vec<u8>>, BurgQCoreError> {
    let base_tab = run_clifford_tableau(circuit)?;
    let n = circuit.num_qubits;
    let idxs: Vec<usize> = (0..shots).collect();
    let rows = idxs
        .into_par_iter()
        .map(|si| {
            let mut tab = base_tab.clone();
            let mut rng = derive_seed(seed, si as u64 + 1);
            let mut bits = Vec::with_capacity(n);
            for q in 0..n {
                rng = derive_seed(rng, q as u64 + 17);
                let (b, _) = tab.measure_z(q, (rng & 1) as u8);
                bits.push(b);
            }
            bits
        })
        .collect();
    Ok(rows)
}

/// Sparse CSS stabilizer parity-check specification for fast Pauli-frame QEC syndrome sampling.
struct CssParityCode {
    num_data: usize,
    hx_checks: Vec<Vec<usize>>, // X-type checks detect Z errors
    hz_checks: Vec<Vec<usize>>, // Z-type checks detect X errors
    logical_z_ops: Vec<Vec<usize>>, // Logical Z observables flip under X errors
    logical_x_ops: Vec<Vec<usize>>, // Logical X observables flip under Z errors
}

fn build_rotated_surface_code(d: usize) -> Result<CssParityCode, BurgQCoreError> {
    if d < 3 || d % 2 == 0 {
        return Err(BurgQCoreError::IncompatibleConfiguration(format!(
            "Rotated surface code distance must be an odd integer >= 3, got {d}"
        )));
    }
    let num_data = d * d;
    let mut hx_checks = Vec::new();
    let mut hz_checks = Vec::new();
    let idx = |r: usize, c: usize| r * d + c;

    // Bulk 4-body plaquettes alternating X and Z checkerboard
    for r in 0..(d - 1) {
        for c in 0..(d - 1) {
            let q = vec![idx(r, c), idx(r, c + 1), idx(r + 1, c), idx(r + 1, c + 1)];
            if (r + c) % 2 == 0 {
                hx_checks.push(q);
            } else {
                hz_checks.push(q);
            }
        }
    }
    // Boundary 2-body checks
    for c in (0..(d - 1)).step_by(2) {
        hz_checks.push(vec![idx(0, c), idx(0, c + 1)]);
        hz_checks.push(vec![idx(d - 1, c + 1), idx(d - 1, c + 2).min(num_data - 1)]);
    }
    for r in (1..(d - 1)).step_by(2) {
        hx_checks.push(vec![idx(r, 0), idx(r + 1, 0)]);
        hx_checks.push(vec![idx(r - 1, d - 1), idx(r, d - 1)]);
    }
    let logical_z = (0..d).map(|r| idx(r, 0)).collect();
    let logical_x = (0..d).map(|c| idx(0, c)).collect();
    Ok(CssParityCode {
        num_data,
        hx_checks,
        hz_checks,
        logical_z_ops: vec![logical_z],
        logical_x_ops: vec![logical_x],
    })
}

/// Build IBM-style Bivariate Bicycle qLDPC code (`[[72, 12, 6]]` with `l=6, m=6` or `[[144, 12, 12]]` with `l=12, m=6`).
fn build_bivariate_bicycle_qldpc(n_code: usize) -> Result<CssParityCode, BurgQCoreError> {
    type BbSpec = (usize, usize, [(usize, usize); 3], [(usize, usize); 3]);
    let (l, m, a_terms, b_terms): BbSpec = match n_code {
        72 => (6, 6, [(3, 0), (0, 1), (0, 2)], [(0, 3), (1, 0), (2, 0)]),
        144 => (12, 6, [(3, 0), (0, 1), (0, 2)], [(0, 3), (1, 0), (2, 0)]),
        other => {
            return Err(BurgQCoreError::IncompatibleConfiguration(format!(
                "bivariate_bicycle_qldpc supports n=72 or n=144, got {other}"
            )));
        }
    };
    let half = l * m;
    let num_data = 2 * half;
    let lin = |i: usize, j: usize| (i % l) * m + (j % m);
    let mut hx_checks = Vec::with_capacity(half);
    let mut hz_checks = Vec::with_capacity(half);
    for i in 0..l {
        for j in 0..m {
            // Row of H_X = [A | B]
            let mut rx = Vec::with_capacity(6);
            for &(ax, ay) in &a_terms {
                rx.push(lin(i + ax, j + ay));
            }
            for &(bx, by) in &b_terms {
                rx.push(half + lin(i + bx, j + by));
            }
            hx_checks.push(rx);
            // Row of H_Z = [B^T | A^T]
            let mut rz = Vec::with_capacity(6);
            for &(bx, by) in &b_terms {
                rz.push(lin(i + l - bx, j + m - by));
            }
            for &(ax, ay) in &a_terms {
                rz.push(half + lin(i + l - ax, j + m - ay));
            }
            hz_checks.push(rz);
        }
    }
    // Representative logical observables spanning cyclic rows (even-weight parity checks)
    let mut logical_z_ops = Vec::new();
    let mut logical_x_ops = Vec::new();
    for k in 0..6 {
        logical_z_ops.push((0..l).map(|i| lin(i, k % m)).collect());
        logical_x_ops.push((0..m).map(|j| half + lin(k % l, j)).collect());
    }
    Ok(CssParityCode {
        num_data,
        hx_checks,
        hz_checks,
        logical_z_ops,
        logical_x_ops,
    })
}

/// High-throughput parallel QEC syndrome & logical-flip sampler for training AI/GNN QEC decoders.
/// Returns `(detectors_flat_u8, logicals_flat_u8, num_detectors, num_logicals)`.
pub fn sample_qec_syndromes(
    code_kind: &str,
    size_param: usize,
    rounds: usize,
    phys_error_rate: f64,
    shots: usize,
    seed: u64,
) -> Result<(Vec<u8>, Vec<u8>, usize, usize), BurgQCoreError> {
    if !(0.0..=0.5).contains(&phys_error_rate) {
        return Err(BurgQCoreError::IncompatibleConfiguration(format!(
            "phys_error_rate must be in [0, 0.5], got {phys_error_rate}"
        )));
    }
    let code = match code_kind.to_ascii_lowercase().as_str() {
        "rotated_surface" | "surface" => build_rotated_surface_code(size_param)?,
        "bivariate_bicycle_qldpc" | "qldpc" => build_bivariate_bicycle_qldpc(size_param)?,
        other => {
            return Err(BurgQCoreError::IncompatibleConfiguration(format!(
                "Unsupported QEC code '{other}'. Expected: rotated_surface, bivariate_bicycle_qldpc"
            )));
        }
    };
    let n_rounds = rounds.max(1);
    let checks_per_round = code.hx_checks.len() + code.hz_checks.len();
    let num_detectors = checks_per_round * n_rounds;
    let num_logicals = code.logical_x_ops.len() + code.logical_z_ops.len();
    // Each depolarizing error applies X, Z, or Y (=X+Z) with p/3 each
    let p_thresh = ((phys_error_rate * 2.0 / 3.0) * (u64::MAX as f64)) as u64;
    let meas_thresh = (phys_error_rate * (u64::MAX as f64)) as u64;

    // Precompute sparse reverse lookup: data_qubit -> check indices
    let mut x_adj: Vec<Vec<usize>> = vec![Vec::new(); code.num_data];
    let mut z_adj: Vec<Vec<usize>> = vec![Vec::new(); code.num_data];
    for (ci, chk) in code.hx_checks.iter().enumerate() {
        for &q in chk {
            if q < code.num_data {
                x_adj[q].push(ci);
            }
        }
    }
    for (ci, chk) in code.hz_checks.iter().enumerate() {
        for &q in chk {
            if q < code.num_data {
                z_adj[q].push(ci);
            }
        }
    }

    let n_hx = code.hx_checks.len();
    let n_hz = code.hz_checks.len();
    let n_data = code.num_data;
    let shot_ids: Vec<usize> = (0..shots).collect();

    let results: Vec<(Vec<u8>, Vec<u8>)> = shot_ids
        .into_par_iter()
        .map(|si| {
            let mut st = derive_seed(seed, si as u64 + 1);
            let mut x_err = vec![0u8; n_data];
            let mut z_err = vec![0u8; n_data];
            let mut syn_x = vec![0u8; n_hx];
            let mut syn_z = vec![0u8; n_hz];
            let mut prev_x = vec![0u8; n_hx];
            let mut prev_z = vec![0u8; n_hz];
            let mut dets = vec![0u8; num_detectors];

            for rd in 0..n_rounds {
                for q in 0..n_data {
                    st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    let r1 = st ^ (st >> 31);
                    if r1 < p_thresh {
                        x_err[q] ^= 1;
                        for &ci in &z_adj[q] {
                            syn_z[ci] ^= 1;
                        }
                    }
                    st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    let r2 = st ^ (st >> 31);
                    if r2 < p_thresh {
                        z_err[q] ^= 1;
                        for &ci in &x_adj[q] {
                            syn_x[ci] ^= 1;
                        }
                    }
                }
                let base = rd * checks_per_round;
                for ci in 0..n_hx {
                    st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    let m_flip = if (st ^ (st >> 31)) < meas_thresh { 1 } else { 0 };
                    let m_val = syn_x[ci] ^ m_flip;
                    dets[base + ci] = m_val ^ prev_x[ci];
                    prev_x[ci] = m_val;
                }
                for ci in 0..n_hz {
                    st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    let m_flip = if (st ^ (st >> 31)) < meas_thresh { 1 } else { 0 };
                    let m_val = syn_z[ci] ^ m_flip;
                    dets[base + n_hx + ci] = m_val ^ prev_z[ci];
                    prev_z[ci] = m_val;
                }
            }
            let mut logs = vec![0u8; num_logicals];
            for (li, op) in code.logical_x_ops.iter().enumerate() {
                let mut par = 0u8;
                for &q in op {
                    par ^= z_err[q];
                }
                logs[li] = par;
            }
            let off = code.logical_x_ops.len();
            for (li, op) in code.logical_z_ops.iter().enumerate() {
                let mut par = 0u8;
                for &q in op {
                    par ^= x_err[q];
                }
                logs[off + li] = par;
            }
            (dets, logs)
        })
        .collect();

    let mut det_flat = Vec::with_capacity(shots.saturating_mul(num_detectors));
    let mut log_flat = Vec::with_capacity(shots.saturating_mul(num_logicals));
    for (d, l) in results {
        det_flat.extend_from_slice(&d);
        log_flat.extend_from_slice(&l);
    }
    Ok((det_flat, log_flat, num_detectors, num_logicals))
}

#[cfg(test)]
mod tests {
    use super::*;
    use burgq_core::GateOp;

    #[test]
    fn test_clifford_bell_and_ghz_and_pauli_signs() {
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
    fn test_clifford_projective_measurement_bell_correlation() {
        for coin in [0u8, 1u8] {
            let mut tab = StabilizerTableau::zero(2).unwrap();
            tab.apply_h(0);
            tab.apply_cnot(0, 1);
            let (m0, r0) = tab.measure_z(0, coin);
            let (m1, r1) = tab.measure_z(1, coin ^ 1);
            assert!(r0, "first qubit of Bell state must be random");
            assert!(!r1, "second qubit of Bell state must be deterministic");
            assert_eq!(m0, m1, "Bell state outcomes must correlate identically");
            tab.reset_z(0, 0);
            tab.reset_z(1, 0);
            let (z0, _) = tab.measure_z(0, 1);
            let (z1, _) = tab.measure_z(1, 1);
            assert_eq!((z0, z1), (0, 0));
        }
    }

    #[test]
    fn test_qec_syndrome_sampling_surface_and_qldpc() {
        let (dets_s, logs_s, nd_s, nl_s) =
            sample_qec_syndromes("rotated_surface", 3, 2, 0.01, 256, 42).unwrap();
        assert_eq!(dets_s.len(), 256 * nd_s);
        assert_eq!(logs_s.len(), 256 * nl_s);
        assert!(nd_s > 0 && nl_s == 2);

        let (dets_q, logs_q, nd_q, nl_q) =
            sample_qec_syndromes("bivariate_bicycle_qldpc", 144, 1, 0.005, 128, 7).unwrap();
        assert_eq!(dets_q.len(), 128 * nd_q);
        assert_eq!(logs_q.len(), 128 * nl_q);
        assert_eq!(nd_q, 144);
        assert_eq!(nl_q, 12);
    }

    #[test]
    fn test_clifford_1024_qubits_correctness_and_release_perf() {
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
        #[cfg(not(debug_assertions))]
        assert!(ms < 200.0, "1024q Clifford release took {ms:.2} ms");
        let _ = ms;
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
