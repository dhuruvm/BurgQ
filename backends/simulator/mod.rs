use burgq_core::{
    derive_seed, BurgQCoreError, CircuitSpec, GateKind, NoiseConfig, ParamExpr, Pauli,
    MAX_DENSITY_MATRIX_QUBITS,
};
use burgq_memory::{
    cache_get, cache_insert, check_budget, estimate_state_bytes, fnv1a_update, CacheKey,
    FNV1A_INIT,
};
use burgq_tensors::{DensityMatrix, StateVector};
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

/// Run exact noiseless statevector evolution.
pub fn simulate_statevector(
    circuit: &CircuitSpec,
    inputs: &[f64],
    weights: &[f64],
) -> Result<StateVector, BurgQCoreError> {
    circuit.validate()?;
    circuit.validate_params(inputs, weights)?;
    check_budget(estimate_state_bytes(circuit.num_qubits, false))?;
    let mut sv = StateVector::zero(circuit.num_qubits)?;
    for g in &circuit.gates {
        let theta = match g.param {
            Some(expr) => expr.eval(inputs, weights)?,
            None => 0.0,
        };
        sv.apply_gate(g.kind, &g.qubits, theta, false);
    }
    Ok(sv)
}

/// Evaluate observable expectation values with optional noise channel and finite shots.
/// Uses exact statevector when `shots=None && noise=None`, exact density matrix when
/// `noise` is active and `num_qubits <= 8`, and Monte Carlo Kraus trajectories for `num_qubits > 8`.
pub fn simulate_expectation(
    circuit: &CircuitSpec,
    inputs: &[f64],
    weights: &[f64],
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
            let key = CacheKey::new(circuit_fingerprint(circuit), circuit.gates.len(), inputs, weights);
            if let Some(cached) = cache_get(&key) {
                return Ok(cached);
            }
            let sv = simulate_statevector(circuit, inputs, weights)?;
            let exps: Vec<f64> = circuit
                .observables
                .iter()
                .map(|o| sv.expectation_observable(o))
                .collect();
            cache_insert(key, exps.clone());
            Ok(exps)
        }
        (None, Some(n_shots)) => {
            if n_shots == 0 {
                return Err(BurgQCoreError::IncompatibleConfiguration(
                    "Shot count must be >= 1".into(),
                ));
            }
            let sv = simulate_statevector(circuit, inputs, weights)?;
            sample_observables_from_statevector(circuit, &sv, n_shots, 0.0, seed)
        }
        (Some(n_cfg), None) => {
            if circuit.num_qubits <= MAX_DENSITY_MATRIX_QUBITS {
                let dm = simulate_density_matrix(circuit, inputs, weights, n_cfg)?;
                Ok(circuit
                    .observables
                    .iter()
                    .map(|o| dm.expectation_observable(o, n_cfg.readout_error))
                    .collect())
            } else {
                // Monte Carlo quantum trajectories fallback for > 8 qubits
                let traj = 256usize;
                simulate_trajectories(circuit, inputs, weights, n_cfg, traj, seed)
            }
        }
        (Some(n_cfg), Some(n_shots)) => {
            if n_shots == 0 {
                return Err(BurgQCoreError::IncompatibleConfiguration(
                    "Shot count must be >= 1".into(),
                ));
            }
            if circuit.num_qubits <= MAX_DENSITY_MATRIX_QUBITS {
                let dm = simulate_density_matrix(circuit, inputs, weights, n_cfg)?;
                sample_observables_from_density_matrix(
                    circuit,
                    &dm,
                    n_shots,
                    n_cfg.readout_error,
                    seed,
                )
            } else {
                simulate_trajectories(circuit, inputs, weights, n_cfg, n_shots, seed)
            }
        }
    }
}

fn simulate_density_matrix(
    circuit: &CircuitSpec,
    inputs: &[f64],
    weights: &[f64],
    noise: &NoiseConfig,
) -> Result<DensityMatrix, BurgQCoreError> {
    check_budget(estimate_state_bytes(circuit.num_qubits, true))?;
    let mut dm = DensityMatrix::zero(circuit.num_qubits)?;
    for g in &circuit.gates {
        let theta = match g.param {
            Some(expr) => expr.eval(inputs, weights)?,
            None => 0.0,
        };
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

fn simulate_trajectories(
    circuit: &CircuitSpec,
    inputs: &[f64],
    weights: &[f64],
    noise: &NoiseConfig,
    num_trajectories: usize,
    seed: u64,
) -> Result<Vec<f64>, BurgQCoreError> {
    let mut accum = vec![0.0; circuit.observables.len()];
    let mut rng = ChaCha8Rng::seed_from_u64(derive_seed(seed, 0x5452414A));
    for _ in 0..num_trajectories {
        let mut sv = StateVector::zero(circuit.num_qubits)?;
        for g in &circuit.gates {
            let theta = match g.param {
                Some(expr) => expr.eval(inputs, weights)?,
                None => 0.0,
            };
            sv.apply_gate(g.kind, &g.qubits, theta, false);
            if g.kind.is_two_qubit() {
                if noise.depolarizing_2q > 0.0 && rng.gen::<f64>() < noise.depolarizing_2q {
                    let p0 = random_non_identity_pauli(&mut rng);
                    let p1 = random_non_identity_pauli(&mut rng);
                    if p0 != Pauli::I {
                        sv.apply_1q_matrix(g.qubits[0], burgq_tensors::pauli_matrix(p0));
                    }
                    if p1 != Pauli::I {
                        sv.apply_1q_matrix(g.qubits[1], burgq_tensors::pauli_matrix(p1));
                    }
                }
            } else if noise.depolarizing_1q > 0.0 && rng.gen::<f64>() < noise.depolarizing_1q {
                let p = match rng.gen_range(0..3) {
                    0 => GateKind::X,
                    1 => GateKind::Y,
                    _ => GateKind::Z,
                };
                sv.apply_gate(p, &[g.qubits[0]], 0.0, false);
            }
            for &q in &g.qubits {
                if noise.phase_damping > 0.0 && rng.gen::<f64>() < noise.phase_damping * 0.5 {
                    sv.apply_gate(GateKind::Z, &[q], 0.0, false);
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
    let inv = 1.0 / num_trajectories as f64;
    for v in &mut accum {
        *v *= inv;
    }
    Ok(accum)
}

fn random_non_identity_pauli(rng: &mut ChaCha8Rng) -> Pauli {
    match rng.gen_range(1..16) % 4 {
        0 => Pauli::I,
        1 => Pauli::X,
        2 => Pauli::Y,
        _ => Pauli::Z,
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
    // Constant identity terms need no shots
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
        accumulate_group_samples(circuit, &probs, members, shots, readout_error, &mut rng, &mut results);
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
        accumulate_group_samples(circuit, &probs, members, shots, readout_error, &mut rng, &mut results);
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
) {
    // Build CDF for fast deterministic sampling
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
        // Apply classical symmetric readout bit-flip noise per qubit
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
}
