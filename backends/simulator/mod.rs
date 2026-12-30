use burgq_core::{
    derive_seed, BurgQCoreError, CircuitSpec, GateKind, NoiseConfig, ParamExpr, Pauli,
    MAX_DENSITY_MATRIX_QUBITS,
};
use burgq_memory::{
    cache_get, cache_insert, estimate_state_bytes, fnv1a_update, with_single_scratch_buffer,
    BudgetGuard, CacheKey, FNV1A_INIT,
};
use burgq_tensors::{DensityMatrix, StateVector, StateVectorF32};
use num_complex::Complex64;
use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// Compute a deterministic 64-bit structural fingerprint over a circuit's qubits, gates, and observables.
fn circuit_fingerprint(circuit: &CircuitSpec) -> u64 {
    let mut h = FNV1A_INIT;
    h = fnv1a_update(h, &circuit.num_qubits.to_le_bytes());
    h = fnv1a_update(h, &circuit.num_inputs.to_le_bytes());
    h = fnv1a_update(h, &circuit.num_weights.to_le_bytes());
    for g in &circuit.gates {
        h = fnv1a_update(h, &g.kind.opcode().to_le_bytes());
        for &q in &g.qubits {
            h = fnv1a_update(h, &q.to_le_bytes());
        }
        match g.param {
            None => h = fnv1a_update(h, &[0]),
            Some(ParamExpr::Constant(c)) => {
                h = fnv1a_update(h, &[1]);
                h = fnv1a_update(h, &c.to_bits().to_le_bytes());
            }
            Some(ParamExpr::Input { index, scale, offset }) => {
                h = fnv1a_update(h, &[2]);
                h = fnv1a_update(h, &index.to_le_bytes());
                h = fnv1a_update(h, &scale.to_bits().to_le_bytes());
                h = fnv1a_update(h, &offset.to_bits().to_le_bytes());
            }
            Some(ParamExpr::Weight { index, scale, offset }) => {
                h = fnv1a_update(h, &[3]);
                h = fnv1a_update(h, &index.to_le_bytes());
                h = fnv1a_update(h, &scale.to_bits().to_le_bytes());
                h = fnv1a_update(h, &offset.to_bits().to_le_bytes());
            }
        }
    }
    for obs in &circuit.observables {
        h = fnv1a_update(h, &[0xFF]);
        for t in &obs.terms {
            h = fnv1a_update(h, &t.coeff.to_bits().to_le_bytes());
            for &(q, p) in &t.ops {
                h = fnv1a_update(h, &q.to_le_bytes());
                h = fnv1a_update(h, &p.code().to_le_bytes());
            }
        }
    }
    h
}

#[inline]
fn eval_gate_angle(
    gate_idx: usize,
    param: Option<ParamExpr>,
    inputs: &[f64],
    weights: &[f64],
    shift: Option<(usize, f64)>,
) -> Result<f64, BurgQCoreError> {
    match param {
        Some(expr) => match shift {
            Some((s_idx, delta)) if s_idx == gate_idx => expr.eval_shifted(inputs, weights, delta),
            _ => expr.eval(inputs, weights),
        },
        None => Ok(0.0),
    }
}

/// Run exact noiseless statevector evolution (returning an owned StateVector).
pub fn simulate_statevector(
    circuit: &CircuitSpec,
    inputs: &[f64],
    weights: &[f64],
) -> Result<StateVector, BurgQCoreError> {
    circuit.validate()?;
    circuit.validate_params(inputs, weights)?;
    let _guard = BudgetGuard::try_reserve(estimate_state_bytes(circuit.num_qubits, false))?;
    let mut sv = StateVector::zero(circuit.num_qubits)?;
    for g in &circuit.gates {
        let theta = eval_gate_angle(0, g.param, inputs, weights, None)?;
        sv.apply_gate(g.kind, &g.qubits, theta, false);
    }
    Ok(sv)
}

/// Run single-precision (`Complex32`) noiseless expectation simulation (2x less RAM for up to 26q).
pub fn simulate_expectation_f32(
    circuit: &CircuitSpec,
    inputs: &[f64],
    weights: &[f64],
) -> Result<Vec<f64>, BurgQCoreError> {
    circuit.validate()?;
    circuit.validate_params(inputs, weights)?;
    let _guard = BudgetGuard::try_reserve(estimate_state_bytes(circuit.num_qubits, false) / 2)?;
    let mut sv = StateVectorF32::zero(circuit.num_qubits)?;
    for g in &circuit.gates {
        let theta = eval_gate_angle(0, g.param, inputs, weights, None)?;
        sv.apply_gate(g.kind, &g.qubits, theta);
    }
    Ok(circuit
        .observables
        .iter()
        .map(|o| sv.expectation_observable(o))
        .collect())
}

/// Evaluate observable expectation values with optional noise channel and finite shots.
pub fn simulate_expectation(
    circuit: &CircuitSpec,
    inputs: &[f64],
    weights: &[f64],
    shots: Option<usize>,
    noise: Option<&NoiseConfig>,
    seed: u64,
) -> Result<Vec<f64>, BurgQCoreError> {
    simulate_expectation_with_shift(circuit, inputs, weights, None, shots, noise, seed)
}

/// Evaluate expectations with an optional single-gate angle shift (zero `CircuitSpec::clone()`).
pub fn simulate_expectation_with_shift(
    circuit: &CircuitSpec,
    inputs: &[f64],
    weights: &[f64],
    shift: Option<(usize, f64)>,
    shots: Option<usize>,
    noise: Option<&NoiseConfig>,
    seed: u64,
) -> Result<Vec<f64>, BurgQCoreError> {
    circuit.validate()?;
    circuit.validate_params(inputs, weights)?;
    let active_noise = noise.filter(|n| n.is_active());
    if let Some(n) = active_noise {
        n.validate()?;
    }

    match (active_noise, shots) {
        (None, None) => {
            if shift.is_none() {
                let key = CacheKey::new(circuit_fingerprint(circuit), circuit.gates.len(), inputs, weights);
                if let Some(cached) = cache_get(&key) {
                    return Ok(cached);
                }
                let exps = with_single_scratch_buffer(circuit.num_qubits, |buf| {
                    let mut sv = StateVector {
                        num_qubits: circuit.num_qubits,
                        data: std::mem::take(buf),
                    };
                    let res = (|| -> Result<Vec<f64>, BurgQCoreError> {
                        sv.reset_zero(circuit.num_qubits)?;
                        for (gi, g) in circuit.gates.iter().enumerate() {
                            let theta = eval_gate_angle(gi, g.param, inputs, weights, None)?;
                            sv.apply_gate(g.kind, &g.qubits, theta, false);
                        }
                        Ok(circuit
                            .observables
                            .iter()
                            .map(|o| sv.expectation_observable(o))
                            .collect())
                    })();
                    *buf = sv.data;
                    res
                })?;
                cache_insert(key, exps.clone());
                Ok(exps)
            } else {
                with_single_scratch_buffer(circuit.num_qubits, |buf| {
                    let mut sv = StateVector {
                        num_qubits: circuit.num_qubits,
                        data: std::mem::take(buf),
                    };
                    let res = (|| -> Result<Vec<f64>, BurgQCoreError> {
                        sv.reset_zero(circuit.num_qubits)?;
                        for (gi, g) in circuit.gates.iter().enumerate() {
                            let theta = eval_gate_angle(gi, g.param, inputs, weights, shift)?;
                            sv.apply_gate(g.kind, &g.qubits, theta, false);
                        }
                        Ok(circuit
                            .observables
                            .iter()
                            .map(|o| sv.expectation_observable(o))
                            .collect())
                    })();
                    *buf = sv.data;
                    res
                })
            }
        }
        (None, Some(n_shots)) => {
            if n_shots == 0 {
                return Err(BurgQCoreError::IncompatibleConfiguration(
                    "Shot count must be >= 1".into(),
                ));
            }
            let _guard = BudgetGuard::try_reserve(estimate_state_bytes(circuit.num_qubits, false))?;
            let mut sv = StateVector::zero(circuit.num_qubits)?;
            for (gi, g) in circuit.gates.iter().enumerate() {
                let theta = eval_gate_angle(gi, g.param, inputs, weights, shift)?;
                sv.apply_gate(g.kind, &g.qubits, theta, false);
            }
            sample_observables_from_statevector(circuit, &sv, n_shots, 0.0, seed)
        }
        (Some(n_cfg), None) => {
            if circuit.num_qubits <= MAX_DENSITY_MATRIX_QUBITS {
                let _guard = BudgetGuard::try_reserve(estimate_state_bytes(circuit.num_qubits, true))?;
                let dm = simulate_density_matrix(circuit, inputs, weights, shift, n_cfg)?;
                Ok(circuit
                    .observables
                    .iter()
                    .map(|o| dm.expectation_observable(o, n_cfg.readout_error))
                    .collect())
            } else {
                simulate_trajectories(circuit, inputs, weights, shift, n_cfg, 1024, seed)
            }
        }
        (Some(n_cfg), Some(n_shots)) => {
            if n_shots == 0 {
                return Err(BurgQCoreError::IncompatibleConfiguration(
                    "Shot count must be >= 1".into(),
                ));
            }
            if circuit.num_qubits <= MAX_DENSITY_MATRIX_QUBITS {
                let _guard = BudgetGuard::try_reserve(estimate_state_bytes(circuit.num_qubits, true))?;
                let dm = simulate_density_matrix(circuit, inputs, weights, shift, n_cfg)?;
                sample_observables_from_density_matrix(
                    circuit,
                    &dm,
                    n_shots,
                    n_cfg.readout_error,
                    seed,
                )
            } else {
                simulate_trajectories(circuit, inputs, weights, shift, n_cfg, n_shots, seed)
            }
        }
    }
}

fn simulate_density_matrix(
    circuit: &CircuitSpec,
    inputs: &[f64],
    weights: &[f64],
    shift: Option<(usize, f64)>,
    noise: &NoiseConfig,
) -> Result<DensityMatrix, BurgQCoreError> {
    let mut dm = DensityMatrix::zero(circuit.num_qubits)?;
    for (gi, g) in circuit.gates.iter().enumerate() {
        let theta = eval_gate_angle(gi, g.param, inputs, weights, shift)?;
        dm.apply_gate(g.kind, &g.qubits, theta);
        if g.kind.is_two_qubit() {
            if noise.depolarizing_2q > 0.0 {
                dm.apply_depolarizing_2q(g.qubits[0], g.qubits[1], noise.depolarizing_2q);
            }
        } else if noise.depolarizing_1q > 0.0 {
            dm.apply_depolarizing_1q(g.qubits[0], noise.depolarizing_1q);
        }
        for &q in &g.qubits {
            if noise.phase_damping > 0.0 {
                dm.apply_phase_damping(q, noise.phase_damping);
            }
            if noise.amplitude_damping > 0.0 {
                dm.apply_amplitude_damping(q, noise.amplitude_damping);
            }
        }
    }
    Ok(dm)
}

/// Exact Quantum-Jump Monte Carlo wavefunction trajectories matching Kraus DensityMatrix unbiasedly
/// across ALL 5 channels: 1Q depol (3p/4), uniform 2Q depol (15p/16), exact phase damping, exact T1
/// amplitude damping jump, and symmetric readout attenuation.
fn simulate_trajectories(
    circuit: &CircuitSpec,
    inputs: &[f64],
    weights: &[f64],
    shift: Option<(usize, f64)>,
    noise: &NoiseConfig,
    num_trajectories: usize,
    seed: u64,
) -> Result<Vec<f64>, BurgQCoreError> {
    let mut accum = vec![0.0; circuit.observables.len()];
    let mut rng = ChaCha8Rng::seed_from_u64(derive_seed(seed, 0x5452414A));
    let p_dep1 = 0.75 * noise.depolarizing_1q;
    let p_dep2 = (15.0 / 16.0) * noise.depolarizing_2q;
    let p_phase = if noise.phase_damping > 0.0 {
        0.5 * (1.0 - (1.0 - noise.phase_damping).sqrt())
    } else {
        0.0
    };
    let gamma_amp = noise.amplitude_damping;

    with_single_scratch_buffer(circuit.num_qubits, |buf| {
        let mut sv = StateVector {
            num_qubits: circuit.num_qubits,
            data: std::mem::take(buf),
        };
        let res = (|| -> Result<(), BurgQCoreError> {
            let mut angles = Vec::with_capacity(circuit.gates.len());
            for (gi, g) in circuit.gates.iter().enumerate() {
                angles.push(eval_gate_angle(gi, g.param, inputs, weights, shift)?);
            }
            for _ in 0..num_trajectories {
                sv.reset_zero(circuit.num_qubits)?;
                for (gi, g) in circuit.gates.iter().enumerate() {
                    sv.apply_gate(g.kind, &g.qubits, angles[gi], false);
                    if g.kind.is_two_qubit() {
                        if p_dep2 > 0.0 && rng.gen::<f64>() < p_dep2 {
                            // Draw uniformly from the 15 non-identity two-qubit Pauli pairs (1..=15)
                            let code: u8 = rng.gen_range(1..16);
                            let p0 = code_to_pauli(code & 3);
                            let p1 = code_to_pauli((code >> 2) & 3);
                            if p0 != Pauli::I {
                                sv.apply_1q_matrix(g.qubits[0], burgq_tensors::pauli_matrix(p0));
                            }
                            if p1 != Pauli::I {
                                sv.apply_1q_matrix(g.qubits[1], burgq_tensors::pauli_matrix(p1));
                            }
                        }
                    } else if p_dep1 > 0.0 && rng.gen::<f64>() < p_dep1 {
                        let p = match rng.gen_range(0..3) {
                            0 => GateKind::X,
                            1 => GateKind::Y,
                            _ => GateKind::Z,
                        };
                        sv.apply_gate(p, &[g.qubits[0]], 0.0, false);
                    }
                    for &q in &g.qubits {
                        if p_phase > 0.0 && rng.gen::<f64>() < p_phase {
                            sv.apply_gate(GateKind::Z, &[q], 0.0, false);
                        }
                        if gamma_amp > 0.0 {
                            apply_amplitude_damping_jump(&mut sv, q, gamma_amp, &mut rng);
                        }
                    }
                }
                for (oi, obs) in circuit.observables.iter().enumerate() {
                    for term in &obs.terms {
                        let atten = (1.0 - 2.0 * noise.readout_error).powi(term.locality() as i32);
                        accum[oi] += atten * sv.expectation_pauli_term(term);
                    }
                }
            }
            Ok(())
        })();
        *buf = sv.data;
        res
    })?;

    let inv = 1.0 / num_trajectories as f64;
    for v in &mut accum {
        *v *= inv;
    }
    Ok(accum)
}

#[inline]
fn code_to_pauli(code: u8) -> Pauli {
    match code {
        1 => Pauli::X,
        2 => Pauli::Y,
        3 => Pauli::Z,
        _ => Pauli::I,
    }
}

/// Exact Kraus `T_1` quantum jump:
/// `p_jump = gamma * sum_{i: bit_q(i)=1} |psi_i|^2`.
/// Matches exact density-matrix `apply_amplitude_damping` unbiasedly for all `gamma in [0, 1]`.
fn apply_amplitude_damping_jump(
    sv: &mut StateVector,
    q: usize,
    gamma: f64,
    rng: &mut ChaCha8Rng,
) {
    let mask = 1usize << q;
    let dim = sv.data.len();
    let mut p_one = 0.0f64;
    for (idx, amp) in sv.data.iter().enumerate() {
        if (idx & mask) != 0 {
            p_one += amp.norm_sqr();
        }
    }
    let p_jump = (gamma * p_one).clamp(0.0, 1.0);
    let zero = Complex64::new(0.0, 0.0);
    if p_jump > 1e-15 && rng.gen::<f64>() < p_jump {
        let scale = (gamma / p_jump).sqrt();
        for i0 in 0..dim {
            if (i0 & mask) == 0 {
                let i1 = i0 | mask;
                sv.data[i0] = sv.data[i1] * scale;
                sv.data[i1] = zero;
            }
        }
    } else {
        let no_jump = (1.0 - p_jump).max(1e-15);
        let s0 = 1.0 / no_jump.sqrt();
        let s1 = ((1.0 - gamma) / no_jump).sqrt();
        for (idx, amp) in sv.data.iter_mut().enumerate() {
            *amp *= if (idx & mask) == 0 { s0 } else { s1 };
        }
    }
}

fn sample_observables_from_statevector(
    circuit: &CircuitSpec,
    sv: &StateVector,
    shots: usize,
    readout_error: f64,
    seed: u64,
) -> Result<Vec<f64>, BurgQCoreError> {
    let mut results = vec![0.0; circuit.observables.len()];
    for (oi, obs) in circuit.observables.iter().enumerate() {
        for term in &obs.terms {
            if term.ops.is_empty() {
                results[oi] += term.coeff;
            }
        }
    }
    let groups = circuit.qwc_measurement_groups();
    for (gi, (basis, members)) in groups.iter().enumerate() {
        let mut rotated = sv.clone();
        for (q, &p) in basis.iter().enumerate() {
            match p {
                Pauli::X => rotated.apply_gate(GateKind::H, &[q], 0.0, false),
                Pauli::Y => {
                    rotated.apply_gate(GateKind::Sdg, &[q], 0.0, false);
                    rotated.apply_gate(GateKind::H, &[q], 0.0, false);
                }
                Pauli::Z | Pauli::I => {}
            }
        }
        let probs = rotated.probabilities();
        let mut rng = ChaCha8Rng::seed_from_u64(derive_seed(seed, gi as u64 + 1));
        accumulate_group_samples(circuit, &probs, members, shots, readout_error, &mut rng, &mut results)?;
    }
    Ok(results)
}

fn sample_observables_from_density_matrix(
    circuit: &CircuitSpec,
    dm: &DensityMatrix,
    shots: usize,
    readout_error: f64,
    seed: u64,
) -> Result<Vec<f64>, BurgQCoreError> {
    let mut results = vec![0.0; circuit.observables.len()];
    for (oi, obs) in circuit.observables.iter().enumerate() {
        for term in &obs.terms {
            if term.ops.is_empty() {
                results[oi] += term.coeff;
            }
        }
    }
    let groups = circuit.qwc_measurement_groups();
    for (gi, (basis, members)) in groups.iter().enumerate() {
        let mut rotated = dm.clone();
        for (q, &p) in basis.iter().enumerate() {
            match p {
                Pauli::X => rotated.apply_gate(GateKind::H, &[q], 0.0),
                Pauli::Y => {
                    rotated.apply_gate(GateKind::Sdg, &[q], 0.0);
                    rotated.apply_gate(GateKind::H, &[q], 0.0);
                }
                Pauli::Z | Pauli::I => {}
            }
        }
        let probs = rotated.probabilities();
        let mut rng = ChaCha8Rng::seed_from_u64(derive_seed(seed, gi as u64 + 1));
        accumulate_group_samples(circuit, &probs, members, shots, readout_error, &mut rng, &mut results)?;
    }
    Ok(results)
}

fn accumulate_group_samples(
    circuit: &CircuitSpec,
    probs: &[f64],
    members: &[(usize, usize)],
    shots: usize,
    readout_error: f64,
    rng: &mut ChaCha8Rng,
    results: &mut [f64],
) -> Result<(), BurgQCoreError> {
    let _cdf_guard = BudgetGuard::try_reserve(probs.len().saturating_mul(std::mem::size_of::<f64>()))?;
    let total: f64 = probs.iter().sum();
    let norm = if total > 0.0 { 1.0 / total } else { 1.0 };
    let mut cdf = Vec::with_capacity(probs.len());
    let mut acc = 0.0;
    for &p in probs {
        acc += p * norm;
        cdf.push(acc);
    }
    if let Some(last) = cdf.last_mut() {
        *last = 1.0;
    }

    let term_masks: Vec<(usize, usize, usize, f64)> = members
        .iter()
        .map(|&(oi, ti)| {
            let term = &circuit.observables[oi].terms[ti];
            let mask = term.ops.iter().fold(0usize, |m, &(q, _)| m | (1usize << q));
            (oi, ti, mask, term.coeff)
        })
        .collect();
    let mut parities = vec![0.0f64; term_masks.len()];

    for _ in 0..shots {
        let u: f64 = rng.gen();
        let mut outcome = cdf.partition_point(|&c| c < u);
        if outcome >= probs.len() {
            outcome = probs.len() - 1;
        }
        if readout_error > 0.0 {
            for q in 0..circuit.num_qubits {
                if rng.gen::<f64>() < readout_error {
                    outcome ^= 1usize << q;
                }
            }
        }
        for (mi, &(_, _, mask, _)) in term_masks.iter().enumerate() {
            let p = if ((outcome & mask).count_ones() & 1) == 0 {
                1.0
            } else {
                -1.0
            };
            parities[mi] += p;
        }
    }

    let inv_shots = 1.0 / shots as f64;
    for (mi, &(oi, _, _, coeff)) in term_masks.iter().enumerate() {
        results[oi] += coeff * parities[mi] * inv_shots;
    }
    Ok(())
}
