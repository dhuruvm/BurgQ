use burgq_backends::{simulate_expectation, simulate_expectation_with_shift};
use burgq_core::{
    derive_seed, BurgQCoreError, CircuitSpec, ExecutionMetadata, GradientMethod, NoiseConfig,
    ParamExpr,
};
use burgq_memory::{estimate_state_bytes, with_scratch_buffers, BudgetGuard};
use burgq_scheduler::map_parallel;
use burgq_tensors::StateVector;
use num_complex::Complex64;
use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use std::f64::consts::{FRAC_PI_2, SQRT_2};
use std::time::Instant;

/// Maximum samples dispatched per chunk to keep peak memory bounded on long sequences.
const BATCH_CHUNK_SIZE: usize = 256;

/// Execute a batch of input vectors against shared circuit weights in parallel.
pub fn execute_batch_forward(
    circuit: &CircuitSpec,
    batch_inputs: &[Vec<f64>],
    weights: &[f64],
    shots: Option<usize>,
    noise: Option<&NoiseConfig>,
    seed: u64,
) -> Result<(Vec<Vec<f64>>, ExecutionMetadata), BurgQCoreError> {
    circuit.validate()?;
    let start = Instant::now();
    let active_noise = noise.filter(|n| n.is_active());
    if let Some(n) = active_noise {
        n.validate()?;
    }

    let qwc_groups = circuit.qwc_measurement_groups().len().max(1);
    let mut results = Vec::with_capacity(batch_inputs.len());
    for (chunk_idx, chunk) in batch_inputs.chunks(BATCH_CHUNK_SIZE).enumerate() {
        let base_bi = chunk_idx * BATCH_CHUNK_SIZE;
        let chunk_res = map_parallel(chunk, |local_bi, inputs| {
            let job_seed = derive_seed(seed, (base_bi + local_bi) as u64 + 1);
            simulate_expectation(circuit, inputs, weights, shots, active_noise, job_seed)
        })?;
        results.extend(chunk_res);
    }

    let n_jobs = batch_inputs.len();
    let meta = ExecutionMetadata {
        forward_circuits: n_jobs * qwc_groups,
        backward_circuits: 0,
        total_shots: shots.unwrap_or(0) * n_jobs * qwc_groups,
        circuit_depth: circuit.depth(),
        two_qubit_gates: circuit.two_qubit_gate_count(),
        execution_time_us: start.elapsed().as_micros() as u64,
        noise_active: active_noise.is_some(),
        qwc_groups,
    };
    Ok((results, meta))
}

/// Batched VJP output: `(grad_weights, optional_grad_inputs, execution_metadata)`.
pub type BatchVjpOutput = (Vec<f64>, Option<Vec<Vec<f64>>>, ExecutionMetadata);
/// Full Jacobian output: `(jacobian_weights, jacobian_inputs, execution_metadata)`.
pub type JacobianOutput = (Vec<Vec<f64>>, Vec<Vec<f64>>, ExecutionMetadata);

/// Compute exact or estimated Vector-Jacobian Products (VJP):
///   grad_weights[j] = sum_{b, m} grad_outputs[b][m] * d<O_m>(x_b, theta)/d theta_j
///   grad_inputs[b][k] = sum_m grad_outputs[b][m] * d<O_m>(x_b, theta)/d x_{b,k} (optional)
#[allow(clippy::too_many_arguments)]
pub fn execute_batch_vjp(
    circuit: &CircuitSpec,
    batch_inputs: &[Vec<f64>],
    weights: &[f64],
    grad_outputs: &[Vec<f64>],
    method: GradientMethod,
    compute_input_grad: bool,
    shots: Option<usize>,
    noise: Option<&NoiseConfig>,
    seed: u64,
) -> Result<BatchVjpOutput, BurgQCoreError> {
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
                context: format!("grad_outputs[{bi}]"),
            });
        }
    }
    let active_noise = noise.filter(|n| n.is_active());
    if let Some(n) = active_noise {
        n.validate()?;
    }

    let start = Instant::now();
    let qwc_groups = circuit.qwc_measurement_groups().len().max(1);
    let mut grad_weights = vec![0.0f64; circuit.num_weights];
    let mut grad_inputs: Option<Vec<Vec<f64>>> = if compute_input_grad {
        Some(vec![vec![0.0f64; circuit.num_inputs]; batch_inputs.len()])
    } else {
        None
    };
    let mut backward_circuits = 0usize;
    let mut total_shots = 0usize;

    match method {
        GradientMethod::Adjoint => {
            if shots.is_some() || active_noise.is_some() {
                return Err(BurgQCoreError::IncompatibleConfiguration(
                    "Adjoint differentiation requires shots=None and no active noise".into(),
                ));
            }
            for (chunk_idx, chunk) in batch_inputs.chunks(BATCH_CHUNK_SIZE).enumerate() {
                let base_bi = chunk_idx * BATCH_CHUNK_SIZE;
                let per_sample = map_parallel(chunk, |local_bi, inputs| {
                    adjoint_vjp_single(
                        circuit,
                        inputs,
                        weights,
                        &grad_outputs[base_bi + local_bi],
                        compute_input_grad,
                    )
                })?;
                for (local_bi, (gw, gx)) in per_sample.into_iter().enumerate() {
                    for (dst, src) in grad_weights.iter_mut().zip(gw.iter()) {
                        *dst += *src;
                    }
                    if let Some(ref mut all_gx) = grad_inputs {
                        all_gx[base_bi + local_bi] = gx;
                    }
                }
            }
            // Adjoint computes full VJP in O(1) forward + backward statevector sweep per sample
            backward_circuits = batch_inputs.len();
        }
        GradientMethod::ParameterShift => {
            for (chunk_idx, chunk) in batch_inputs.chunks(BATCH_CHUNK_SIZE).enumerate() {
                let base_bi = chunk_idx * BATCH_CHUNK_SIZE;
                let per_sample = map_parallel(chunk, |local_bi, inputs| {
                    let bi = base_bi + local_bi;
                    parameter_shift_vjp_single(
                        circuit,
                        inputs,
                        weights,
                        &grad_outputs[bi],
                        compute_input_grad,
                        shots,
                        active_noise,
                        derive_seed(seed, 10_000 + bi as u64),
                    )
                })?;
                for (local_bi, (gw, gx, circs)) in per_sample.into_iter().enumerate() {
                    for (dst, src) in grad_weights.iter_mut().zip(gw.iter()) {
                        *dst += *src;
                    }
                    if let Some(ref mut all_gx) = grad_inputs {
                        all_gx[base_bi + local_bi] = gx;
                    }
                    backward_circuits += circs * qwc_groups;
                    total_shots += shots.unwrap_or(0) * circs * qwc_groups;
                }
            }
        }
        GradientMethod::FiniteDiff { epsilon } => {
            if !epsilon.is_finite() || epsilon <= 0.0 {
                return Err(BurgQCoreError::IncompatibleConfiguration(format!(
                    "Finite-difference epsilon must be positive, got {epsilon}"
                )));
            }
            let per_sample = map_parallel(batch_inputs, |bi, inputs| {
                finite_diff_vjp_single(
                    circuit,
                    inputs,
                    weights,
                    &grad_outputs[bi],
                    epsilon,
                    compute_input_grad,
                    shots,
                    active_noise,
                    derive_seed(seed, 20_000 + bi as u64),
                )
            })?;
            for (bi, (gw, gx, circs)) in per_sample.into_iter().enumerate() {
                for (dst, src) in grad_weights.iter_mut().zip(gw.iter()) {
                    *dst += *src;
                }
                if let Some(ref mut all_gx) = grad_inputs {
                    all_gx[bi] = gx;
                }
                backward_circuits += circs * qwc_groups;
                total_shots += shots.unwrap_or(0) * circs * qwc_groups;
            }
        }
        GradientMethod::Spsa {
            perturbation,
            num_samples,
        } => {
            if !perturbation.is_finite() || perturbation <= 0.0 || num_samples == 0 {
                return Err(BurgQCoreError::IncompatibleConfiguration(
                    "SPSA requires perturbation > 0 and num_samples >= 1".into(),
                ));
            }
            let per_sample = map_parallel(batch_inputs, |bi, inputs| {
                spsa_vjp_single(
                    circuit,
                    inputs,
                    weights,
                    &grad_outputs[bi],
                    perturbation,
                    num_samples,
                    compute_input_grad,
                    shots,
                    active_noise,
                    derive_seed(seed, 30_000 + bi as u64),
                )
            })?;
            for (bi, (gw, gx, circs)) in per_sample.into_iter().enumerate() {
                for (dst, src) in grad_weights.iter_mut().zip(gw.iter()) {
                    *dst += *src;
                }
                if let Some(ref mut all_gx) = grad_inputs {
                    all_gx[bi] = gx;
                }
                backward_circuits += circs * qwc_groups;
                total_shots += shots.unwrap_or(0) * circs * qwc_groups;
            }
        }
    }

    let meta = ExecutionMetadata {
        forward_circuits: 0,
        backward_circuits,
        total_shots,
        circuit_depth: circuit.depth(),
        two_qubit_gates: circuit.two_qubit_gate_count(),
        execution_time_us: start.elapsed().as_micros() as u64,
        noise_active: active_noise.is_some(),
        qwc_groups,
    };
    Ok((grad_weights, grad_inputs, meta))
}

/// Exact full Jacobian matrix `(d<O_m>/d theta_j)` of shape `[num_observables][num_weights]`
/// and optionally input Jacobian `[num_observables][num_inputs]`.
#[allow(clippy::too_many_arguments)]
pub fn compute_jacobian(
    circuit: &CircuitSpec,
    inputs: &[f64],
    weights: &[f64],
    method: GradientMethod,
    shots: Option<usize>,
    noise: Option<&NoiseConfig>,
    seed: u64,
) -> Result<JacobianOutput, BurgQCoreError> {
    circuit.validate()?;
    circuit.validate_params(inputs, weights)?;
    method.validate()?;
    let m = circuit.observables.len();
    let mut j_w = Vec::with_capacity(m);
    let mut j_x = Vec::with_capacity(m);
    let mut total_meta = ExecutionMetadata::default();
    for oi in 0..m {
        let mut go = vec![0.0; m];
        go[oi] = 1.0;
        let (gw, gx, meta) = execute_batch_vjp(
            circuit,
            &[inputs.to_vec()],
            weights,
            &[go],
            method,
            true,
            shots,
            noise,
            derive_seed(seed, oi as u64 + 1),
        )?;
        j_w.push(gw);
        j_x.push(gx.unwrap_or_default().into_iter().next().unwrap_or_default());
        total_meta.backward_circuits += meta.backward_circuits;
        total_meta.total_shots += meta.total_shots;
        total_meta.execution_time_us += meta.execution_time_us;
        total_meta.circuit_depth = meta.circuit_depth;
        total_meta.two_qubit_gates = meta.two_qubit_gates;
        total_meta.noise_active = meta.noise_active;
        total_meta.qwc_groups = meta.qwc_groups;
    }
    Ok((j_w, j_x, total_meta))
}

/// Exact reverse-mode statevector adjoint VJP.
/// Computes sum_m grad_out[m] * d<psi|O_m|psi>/d p_k in a single reverse sweep over gates.
///
/// Derivation:
///   d/dtheta <psi|H|psi> = 2 * Re(<lambda| G_k |psi_k>)
/// where |lambda> = U_{k+1..L}^dagger H |psi>, and G_k is dU_k/dtheta * U_k^dagger.
/// Because apply_gate_derivative_to computes G_k |psi_k> directly, we uncompute gate k
/// on |psi> first, then compute <lambda| G_k |psi_k>, and finally uncompute gate k on |lambda>.
fn adjoint_vjp_single(
    circuit: &CircuitSpec,
    inputs: &[f64],
    weights: &[f64],
    grad_out: &[f64],
    compute_input_grad: bool,
) -> Result<(Vec<f64>, Vec<f64>), BurgQCoreError> {
    circuit.validate_params(inputs, weights)?;
    let n_obs = circuit.observables.len();
    if grad_out.len() != n_obs {
        return Err(BurgQCoreError::ShapeMismatch(format!(
            "grad_out len ({}) != num_observables ({n_obs})",
            grad_out.len()
        )));
    }

    // Forward + backward reverse sweep reusing thread-local pooled Complex64 buffers (zero inner heap clones).
    with_scratch_buffers(circuit.num_qubits, |psi_buf, lambda_buf, mu_buf, tmp_buf| {
        let mut psi = StateVector {
            num_qubits: circuit.num_qubits,
            data: std::mem::take(psi_buf),
        };
        let mut lambda = StateVector {
            num_qubits: circuit.num_qubits,
            data: std::mem::take(lambda_buf),
        };
        let mut mu = StateVector {
            num_qubits: circuit.num_qubits,
            data: std::mem::take(mu_buf),
        };
        let mut tmp = StateVector {
            num_qubits: circuit.num_qubits,
            data: std::mem::take(tmp_buf),
        };

        let result = (|| -> Result<(Vec<f64>, Vec<f64>), BurgQCoreError> {
            psi.reset_zero(circuit.num_qubits)?;
            let mut angles = Vec::with_capacity(circuit.gates.len());
            for g in &circuit.gates {
                let theta = match g.param {
                    Some(expr) => expr.eval(inputs, weights)?,
                    None => 0.0,
                };
                angles.push(theta);
                psi.apply_gate(g.kind, &g.qubits, theta, false);
            }

            // Build |lambda> = (sum_m grad_out[m] * O_m) |psi> using pooled `tmp` buffer.
            lambda.data.fill(Complex64::new(0.0, 0.0));
            for (oi, obs) in circuit.observables.iter().enumerate() {
                let w_o = grad_out[oi];
                if w_o == 0.0 {
                    continue;
                }
                for term in &obs.terms {
                    tmp.copy_from_and_apply_pauli_term(&psi, term);
                    for (dst, src) in lambda.data.iter_mut().zip(tmp.data.iter()) {
                        *dst += *src * w_o;
                    }
                }
            }

            let mut grad_w = vec![0.0f64; circuit.num_weights];
            let mut grad_x = vec![0.0f64; circuit.num_inputs];

            // Reverse sweep over gates
            for (gi, g) in circuit.gates.iter().enumerate().rev() {
                let theta = angles[gi];
                psi.apply_gate(g.kind, &g.qubits, theta, true);

                if let Some(expr) = g.param {
                    let should_diff = match expr {
                        ParamExpr::Constant(_) => false,
                        ParamExpr::Weight { .. } => true,
                        ParamExpr::Input { .. } => compute_input_grad,
                    };
                    if should_diff {
                        lambda.apply_gate(g.kind, &g.qubits, theta, true);
                        psi.apply_gate_derivative_to(g.kind, &g.qubits, &mut mu);
                        let val = 2.0 * lambda.inner(&mu).re * expr.scale();
                        match expr {
                            ParamExpr::Weight { index, .. } => grad_w[index] += val,
                            ParamExpr::Input { index, .. } => grad_x[index] += val,
                            ParamExpr::Constant(_) => {}
                        }
                        continue;
                    }
                }
                lambda.apply_gate(g.kind, &g.qubits, theta, true);
            }

            Ok((grad_w, grad_x))
        })();

        // Return pooled buffers back to the thread-local arena
        *psi_buf = psi.data;
        *lambda_buf = lambda.data;
        *mu_buf = mu.data;
        *tmp_buf = tmp.data;
        result
    })
}

/// Compute the exact Fubini-Study Quantum Geometric Tensor (metric tensor) for weight parameters:
///   F_{ij} = Re( <d_i psi | d_j psi> - <d_i psi | psi> <psi | d_j psi> )
/// Averaged across `batch_inputs`. Returns `1 x P` diagonal when `full_matrix == false`
/// or `P x P` symmetric positive-semidefinite matrix when `full_matrix == true`.
pub fn compute_fubini_study_metric(
    circuit: &CircuitSpec,
    batch_inputs: &[Vec<f64>],
    weights: &[f64],
    full_matrix: bool,
) -> Result<Vec<Vec<f64>>, BurgQCoreError> {
    circuit.validate()?;
    let p = circuit.num_weights;
    if p == 0 {
        return Ok(Vec::new());
    }
    if batch_inputs.is_empty() {
        return Err(BurgQCoreError::IncompatibleConfiguration(
            "compute_fubini_study_metric requires at least one input sample".into(),
        ));
    }

    let per_sample = map_parallel(batch_inputs, |_, inputs| {
        fubini_study_single(circuit, inputs, weights, full_matrix)
    })?;

    let inv_b = 1.0 / per_sample.len() as f64;
    if !full_matrix {
        let mut diag = vec![0.0f64; p];
        for row in per_sample {
            for (d, v) in diag.iter_mut().zip(row[0].iter()) {
                *d += *v * inv_b;
            }
        }
        Ok(vec![diag])
    } else {
        let mut mat = vec![vec![0.0f64; p]; p];
        for sample_mat in per_sample {
            for i in 0..p {
                for j in 0..p {
                    mat[i][j] += sample_mat[i][j] * inv_b;
                }
            }
        }
        Ok(mat)
    }
}

fn fubini_study_single(
    circuit: &CircuitSpec,
    inputs: &[f64],
    weights: &[f64],
    full_matrix: bool,
) -> Result<Vec<Vec<f64>>, BurgQCoreError> {
    if circuit.num_qubits == 0 || circuit.num_qubits > burgq_core::MAX_SIMULATOR_QUBITS {
        return Err(BurgQCoreError::InvalidQubitCount(circuit.num_qubits));
    }
    circuit.validate_params(inputs, weights)?;
    let p = circuit.num_weights;
    let dim = 1usize << circuit.num_qubits;

    let mut angles = Vec::with_capacity(circuit.gates.len());
    let _guard = BudgetGuard::try_reserve(estimate_state_bytes(circuit.num_qubits, false).saturating_mul(p + 2))?;
    let mut psi = StateVector::zero(circuit.num_qubits)?;
    let mut tangents: Vec<StateVector> = (0..p)
        .map(|_| StateVector::zeros_uninitialized(circuit.num_qubits))
        .collect::<Result<Vec<_>, _>>()?;
    let mut tmp = StateVector::zeros_uninitialized(circuit.num_qubits)?;

    // Forward tangent evolution:
    // For U_g(theta) = exp(-i theta/2 P), dU_g/dtheta = G_g U_g(theta),
    // so apply U_g(theta) first, then accumulate s_g * G_g |psi_g> into tangent[j].
    for g in &circuit.gates {
        let theta = match g.param {
            Some(expr) => expr.eval(inputs, weights)?,
            None => 0.0,
        };
        angles.push(theta);
        psi.apply_gate(g.kind, &g.qubits, theta, false);

        // Propagate existing tangent vectors through gate U_g
        for t in &mut tangents {
            t.apply_gate(g.kind, &g.qubits, theta, false);
        }

        // Inject local derivative term for weight-parameterized gate
        if let Some(ParamExpr::Weight { index, scale, .. }) = g.param {
            if scale != 0.0 {
                psi.apply_gate_derivative_to(g.kind, &g.qubits, &mut tmp);
                let s = Complex64::new(scale, 0.0);
                for (dst, src) in tangents[index].data.iter_mut().zip(tmp.data.iter()) {
                    *dst += *src * s;
                }
            }
        }
    }

    debug_assert_eq!(psi.data.len(), dim);
    // Compute overlaps <psi | d_j psi>
    let overlaps: Vec<Complex64> = tangents.iter().map(|t| psi.inner(t)).collect();

    if !full_matrix {
        let mut diag = vec![0.0f64; p];
        for j in 0..p {
            let norm_sq = tangents[j].norm_sq();
            let proj = overlaps[j].norm_sqr();
            diag[j] = (norm_sq - proj).max(0.0);
        }
        Ok(vec![diag])
    } else {
        let mut mat = vec![vec![0.0f64; p]; p];
        for i in 0..p {
            for j in i..p {
                let ip = tangents[i].inner(&tangents[j]);
                let proj = overlaps[i].conj() * overlaps[j];
                let val = (ip - proj).re;
                mat[i][j] = val;
                mat[j][i] = val;
            }
        }
        Ok(mat)
    }
}

/// Block-diagonal Fubini-Study Quantum Geometric Tensor bounding peak tangent memory to
/// `(max_block_size + 2) * 2^num_qubits * 16 B` per Rayon worker (works cleanly up to 18q+).
pub fn compute_fubini_study_block_metric(
    circuit: &CircuitSpec,
    batch_inputs: &[Vec<f64>],
    weights: &[f64],
    max_block_size: usize,
) -> Result<Vec<Vec<f64>>, BurgQCoreError> {
    circuit.validate()?;
    let p = circuit.num_weights;
    if p == 0 {
        return Ok(Vec::new());
    }
    if batch_inputs.is_empty() {
        return Err(BurgQCoreError::IncompatibleConfiguration(
            "compute_fubini_study_block_metric requires at least one input sample".into(),
        ));
    }
    let bsz = max_block_size.max(1);
    let per_sample = map_parallel(batch_inputs, |_, inputs| {
        fubini_study_block_single(circuit, inputs, weights, bsz)
    })?;
    let inv_b = 1.0 / per_sample.len() as f64;
    let mut mat = vec![vec![0.0f64; p]; p];
    for sm in per_sample {
        for i in 0..p {
            for j in 0..p {
                mat[i][j] += sm[i][j] * inv_b;
            }
        }
    }
    Ok(mat)
}

fn fubini_study_block_single(
    circuit: &CircuitSpec,
    inputs: &[f64],
    weights: &[f64],
    block_size: usize,
) -> Result<Vec<Vec<f64>>, BurgQCoreError> {
    if circuit.num_qubits == 0 || circuit.num_qubits > burgq_core::MAX_SIMULATOR_QUBITS {
        return Err(BurgQCoreError::InvalidQubitCount(circuit.num_qubits));
    }
    circuit.validate_params(inputs, weights)?;
    let p = circuit.num_weights;
    let mut mat = vec![vec![0.0f64; p]; p];
    for start in (0..p).step_by(block_size) {
        let end = (start + block_size).min(p);
        let k = end - start;
        let _guard = BudgetGuard::try_reserve(estimate_state_bytes(circuit.num_qubits, false).saturating_mul(k + 2))?;
        let mut psi = StateVector::zero(circuit.num_qubits)?;
        let mut tangents: Vec<StateVector> = (0..k)
            .map(|_| StateVector::zeros_uninitialized(circuit.num_qubits))
            .collect::<Result<Vec<_>, _>>()?;
        let mut tmp = StateVector::zeros_uninitialized(circuit.num_qubits)?;

        for g in &circuit.gates {
            let theta = match g.param {
                Some(expr) => expr.eval(inputs, weights)?,
                None => 0.0,
            };
            psi.apply_gate(g.kind, &g.qubits, theta, false);
            for t in &mut tangents {
                t.apply_gate(g.kind, &g.qubits, theta, false);
            }
            if let Some(ParamExpr::Weight { index, scale, .. }) = g.param {
                if scale != 0.0 && index >= start && index < end {
                    psi.apply_gate_derivative_to(g.kind, &g.qubits, &mut tmp);
                    let s = Complex64::new(scale, 0.0);
                    for (dst, src) in tangents[index - start].data.iter_mut().zip(tmp.data.iter()) {
                        *dst += *src * s;
                    }
                }
            }
        }
        let overlaps: Vec<Complex64> = tangents.iter().map(|t| psi.inner(t)).collect();
        for i in 0..k {
            for j in i..k {
                let ip = tangents[i].inner(&tangents[j]);
                let proj = overlaps[i].conj() * overlaps[j];
                let val = (ip - proj).re;
                mat[start + i][start + j] = val;
                mat[start + j][start + i] = val;
            }
        }
    }
    Ok(mat)
}

/// Exact Parameter-Shift VJP supporting:
/// - 2-term rule (+/- pi/2, coeff 1/2) for Rx, Ry, Rz, Rxx, Ryy, Rzz
/// - 4-term generalized rule (+/- pi/2, +/- 3*pi/2) for CRx, CRy, CRz
///
/// Properly sums across reused parameters (e.g., data reuploading).
#[allow(clippy::too_many_arguments)]
fn parameter_shift_vjp_single(
    circuit: &CircuitSpec,
    inputs: &[f64],
    weights: &[f64],
    grad_out: &[f64],
    compute_input_grad: bool,
    shots: Option<usize>,
    noise: Option<&NoiseConfig>,
    seed: u64,
) -> Result<(Vec<f64>, Vec<f64>, usize), BurgQCoreError> {
    circuit.validate_params(inputs, weights)?;
    let mut grad_w = vec![0.0f64; circuit.num_weights];
    let mut grad_x = vec![0.0f64; circuit.num_inputs];
    let mut eval_count = 0usize;

    let c_pos_1 = (SQRT_2 + 1.0) / (4.0 * SQRT_2);
    let c_pos_2 = -(SQRT_2 - 1.0) / (4.0 * SQRT_2);

    let eval_shifted = |gate_idx: usize, delta: f64, tag: u64| -> Result<f64, BurgQCoreError> {
        let exps = simulate_expectation_with_shift(
            circuit,
            inputs,
            weights,
            Some((gate_idx, delta)),
            shots,
            noise,
            derive_seed(seed, tag),
        )?;
        Ok(exps
            .iter()
            .zip(grad_out.iter())
            .map(|(e, g)| e * g)
            .sum::<f64>())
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
        let deriv_gate = if g.kind.is_two_term_shift() {
            let f_plus = eval_shifted(gi, FRAC_PI_2, gi as u64 * 8 + 1)?;
            let f_minus = eval_shifted(gi, -FRAC_PI_2, gi as u64 * 8 + 2)?;
            eval_count += 2;
            0.5 * (f_plus - f_minus)
        } else if g.kind.is_controlled_rotation() {
            // Exact 4-term parameter-shift rule for controlled Pauli rotations:
            // f'(theta) = ((sqrt(2)+1)/(4*sqrt(2))) * (f(theta+pi/2) - f(theta-pi/2))
            //           - ((sqrt(2)-1)/(4*sqrt(2))) * (f(theta+3*pi/2) - f(theta-3*pi/2))
            let s1 = FRAC_PI_2;
            let s2 = 3.0 * FRAC_PI_2;
            let fp1 = eval_shifted(gi, s1, gi as u64 * 8 + 1)?;
            let fm1 = eval_shifted(gi, -s1, gi as u64 * 8 + 2)?;
            let fp2 = eval_shifted(gi, s2, gi as u64 * 8 + 3)?;
            let fm2 = eval_shifted(gi, -s2, gi as u64 * 8 + 4)?;
            eval_count += 4;
            c_pos_1 * (fp1 - fm1) + c_pos_2 * (fp2 - fm2)
        } else {
            return Err(BurgQCoreError::IncompatibleConfiguration(format!(
                "Gate {} is not supported by parameter-shift",
                g.kind.name()
            )));
        };

        let val = deriv_gate * expr.scale();
        match expr {
            ParamExpr::Weight { index, .. } => grad_w[index] += val,
            ParamExpr::Input { index, .. } => grad_x[index] += val,
            ParamExpr::Constant(_) => {}
        }
    }
    Ok((grad_w, grad_x, eval_count))
}

#[allow(clippy::too_many_arguments)]
fn finite_diff_vjp_single(
    circuit: &CircuitSpec,
    inputs: &[f64],
    weights: &[f64],
    grad_out: &[f64],
    epsilon: f64,
    compute_input_grad: bool,
    shots: Option<usize>,
    noise: Option<&NoiseConfig>,
    seed: u64,
) -> Result<(Vec<f64>, Vec<f64>, usize), BurgQCoreError> {
    circuit.validate_params(inputs, weights)?;
    let mut grad_w = vec![0.0f64; circuit.num_weights];
    let mut grad_x = vec![0.0f64; circuit.num_inputs];
    let mut eval_count = 0usize;
    let inv_2eps = 0.5 / epsilon;

    let dot = |exps: &[f64]| -> f64 {
        exps.iter().zip(grad_out.iter()).map(|(e, g)| e * g).sum()
    };

    let mut w_buf = weights.to_vec();
    for j in 0..circuit.num_weights {
        w_buf[j] = weights[j] + epsilon;
        let fp = dot(&simulate_expectation(
            circuit,
            inputs,
            &w_buf,
            shots,
            noise,
            derive_seed(seed, j as u64 * 4 + 1),
        )?);
        w_buf[j] = weights[j] - epsilon;
        let fm = dot(&simulate_expectation(
            circuit,
            inputs,
            &w_buf,
            shots,
            noise,
            derive_seed(seed, j as u64 * 4 + 2),
        )?);
        w_buf[j] = weights[j];
        grad_w[j] = (fp - fm) * inv_2eps;
        eval_count += 2;
    }

    if compute_input_grad {
        let mut x_buf = inputs.to_vec();
        for k in 0..circuit.num_inputs {
            x_buf[k] = inputs[k] + epsilon;
            let fp = dot(&simulate_expectation(
                circuit,
                &x_buf,
                weights,
                shots,
                noise,
                derive_seed(seed, 50_000 + k as u64 * 4 + 1),
            )?);
            x_buf[k] = inputs[k] - epsilon;
            let fm = dot(&simulate_expectation(
                circuit,
                &x_buf,
                weights,
                shots,
                noise,
                derive_seed(seed, 50_000 + k as u64 * 4 + 2),
            )?);
            x_buf[k] = inputs[k];
            grad_x[k] = (fp - fm) * inv_2eps;
            eval_count += 2;
        }
    }

    Ok((grad_w, grad_x, eval_count))
}

#[allow(clippy::too_many_arguments)]
fn spsa_vjp_single(
    circuit: &CircuitSpec,
    inputs: &[f64],
    weights: &[f64],
    grad_out: &[f64],
    perturbation: f64,
    num_samples: usize,
    compute_input_grad: bool,
    shots: Option<usize>,
    noise: Option<&NoiseConfig>,
    seed: u64,
) -> Result<(Vec<f64>, Vec<f64>, usize), BurgQCoreError> {
    circuit.validate_params(inputs, weights)?;
    let mut grad_w = vec![0.0f64; circuit.num_weights];
    let mut grad_x = vec![0.0f64; circuit.num_inputs];
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut eval_count = 0usize;

    let dot = |exps: &[f64]| -> f64 {
        exps.iter().zip(grad_out.iter()).map(|(e, g)| e * g).sum()
    };

    for s in 0..num_samples {
        let dw: Vec<f64> = (0..circuit.num_weights)
            .map(|_| if rng.gen::<bool>() { 1.0 } else { -1.0 })
            .collect();
        let dx: Vec<f64> = (0..circuit.num_inputs)
            .map(|_| if compute_input_grad && rng.gen::<bool>() { 1.0 } else if compute_input_grad { -1.0 } else { 0.0 })
            .collect();

        let wp: Vec<f64> = weights.iter().zip(&dw).map(|(w, d)| w + perturbation * d).collect();
        let wm: Vec<f64> = weights.iter().zip(&dw).map(|(w, d)| w - perturbation * d).collect();
        let xp: Vec<f64> = inputs.iter().zip(&dx).map(|(x, d)| x + perturbation * d).collect();
        let xm: Vec<f64> = inputs.iter().zip(&dx).map(|(x, d)| x - perturbation * d).collect();

        let fp = dot(&simulate_expectation(
            circuit,
            &xp,
            &wp,
            shots,
            noise,
            derive_seed(seed, s as u64 * 2 + 1),
        )?);
        let fm = dot(&simulate_expectation(
            circuit,
            &xm,
            &wm,
            shots,
            noise,
            derive_seed(seed, s as u64 * 2 + 2),
        )?);
        let coeff = (fp - fm) / (2.0 * perturbation);
        for j in 0..circuit.num_weights {
            grad_w[j] += coeff * dw[j];
        }
        if compute_input_grad {
            for k in 0..circuit.num_inputs {
                grad_x[k] += coeff * dx[k];
            }
        }
        eval_count += 2;
    }

    let inv = 1.0 / num_samples as f64;
    for v in &mut grad_w {
        *v *= inv;
    }
    for v in &mut grad_x {
        *v *= inv;
    }
    Ok((grad_w, grad_x, eval_count))
}

#[cfg(test)]
mod tests {
    use super::*;
    use burgq_core::{GateKind, GateOp, Observable, Pauli, PauliTerm};

    fn rich_test_circuit() -> CircuitSpec {
        CircuitSpec {
            name: "rich_grad_test".into(),
            num_qubits: 3,
            num_inputs: 3,
            num_weights: 6,
            gates: vec![
                GateOp::param_1q(GateKind::Ry, 0, ParamExpr::Input { index: 0, scale: 1.5, offset: 0.1 }),
                GateOp::param_1q(GateKind::Rx, 1, ParamExpr::input(1)),
                GateOp::param_1q(GateKind::Rz, 2, ParamExpr::input(2)),
                GateOp::param_2q(GateKind::CRy, 0, 1, ParamExpr::weight(0)),
                GateOp::param_2q(GateKind::Rzz, 1, 2, ParamExpr::weight(1)),
                GateOp::param_2q(GateKind::CRx, 2, 0, ParamExpr::weight(2)),
                // Reuse input 0 (data reuploading) and weight 3 scaled
                GateOp::param_1q(GateKind::Rx, 0, ParamExpr::Input { index: 0, scale: -0.7, offset: 0.0 }),
                GateOp::param_1q(GateKind::Ry, 1, ParamExpr::Weight { index: 3, scale: 2.0, offset: 0.2 }),
                GateOp::param_2q(GateKind::Rxx, 0, 2, ParamExpr::weight(4)),
                GateOp::param_2q(GateKind::CRz, 1, 0, ParamExpr::weight(5)),
                GateOp::fixed_2q(GateKind::CNOT, 0, 1),
            ],
            observables: vec![
                Observable::pauli_z(0),
                Observable::single("X1 Z2", PauliTerm::new(0.8, vec![(1, Pauli::X), (2, Pauli::Z)])),
                Observable::single("Y0 Y1", PauliTerm::new(1.2, vec![(0, Pauli::Y), (1, Pauli::Y)])),
            ],
        }
    }

    #[test]
    fn test_adjoint_vs_parameter_shift_vs_finite_diff() {
        let circuit = rich_test_circuit();
        let inputs = vec![vec![0.3, -0.8, 1.1], vec![-0.4, 0.5, 0.2]];
        let weights = vec![0.4, -0.7, 1.2, 0.3, -0.9, 0.6];
        let grad_out = vec![vec![0.5, -1.1, 0.7], vec![-0.3, 0.9, 0.4]];

        let (gw_adj, gx_adj, _) = execute_batch_vjp(
            &circuit, &inputs, &weights, &grad_out, GradientMethod::Adjoint, true, None, None, 42,
        ).unwrap();
        let (gw_ps, gx_ps, _) = execute_batch_vjp(
            &circuit, &inputs, &weights, &grad_out, GradientMethod::ParameterShift, true, None, None, 42,
        ).unwrap();
        let (gw_fd, gx_fd, _) = execute_batch_vjp(
            &circuit,
            &inputs,
            &weights,
            &grad_out,
            GradientMethod::FiniteDiff { epsilon: 1e-6 },
            true,
            None,
            None,
            42,
        ).unwrap();

        let gx_adj = gx_adj.unwrap();
        let gx_ps = gx_ps.unwrap();
        let gx_fd = gx_fd.unwrap();

        for j in 0..weights.len() {
            assert!(
                (gw_adj[j] - gw_ps[j]).abs() < 1e-10,
                "weight[{j}] adj={} vs ps={}", gw_adj[j], gw_ps[j]
            );
            assert!(
                (gw_adj[j] - gw_fd[j]).abs() < 1e-7,
                "weight[{j}] adj={} vs fd={}", gw_adj[j], gw_fd[j]
            );
        }
        for b in 0..inputs.len() {
            for k in 0..inputs[b].len() {
                assert!(
                    (gx_adj[b][k] - gx_ps[b][k]).abs() < 1e-10,
                    "input[{b}][{k}] adj={} vs ps={}", gx_adj[b][k], gx_ps[b][k]
                );
                assert!(
                    (gx_adj[b][k] - gx_fd[b][k]).abs() < 1e-7,
                    "input[{b}][{k}] adj={} vs fd={}", gx_adj[b][k], gx_fd[b][k]
                );
            }
        }
    }

    #[test]
    fn test_fubini_study_metric_single_qubit_and_multiqubit() {
        // Single-qubit Ry(theta)|0>: exact F_00 = 0.25 for all theta
        let c1 = CircuitSpec {
            name: "ry1".into(),
            num_qubits: 1,
            num_inputs: 0,
            num_weights: 1,
            gates: vec![GateOp::param_1q(GateKind::Ry, 0, ParamExpr::weight(0))],
            observables: vec![Observable::pauli_z(0)],
        };
        let f1 = compute_fubini_study_metric(&c1, &[vec![]], &[0.73], true).unwrap();
        assert!((f1[0][0] - 0.25).abs() < 1e-12, "Expected 0.25, got {}", f1[0][0]);

        // Multi-qubit circuit vs central finite-difference statevector Fubini-Study metric
        let c = rich_test_circuit();
        let x = vec![0.3, -0.8, 1.1];
        let w = vec![0.4, -0.7, 1.2, 0.3, -0.9, 0.6];
        let f_ana = compute_fubini_study_metric(&c, &[x.clone()], &w, true).unwrap();
        let f_diag = compute_fubini_study_metric(&c, &[x.clone()], &w, false).unwrap();

        let eps = 1e-6;
        let psi = burgq_backends::simulate_statevector(&c, &x, &w).unwrap();
        let mut dpsis = Vec::with_capacity(w.len());
        for j in 0..w.len() {
            let mut wp = w.clone();
            let mut wm = w.clone();
            wp[j] += eps;
            wm[j] -= eps;
            let sp = burgq_backends::simulate_statevector(&c, &x, &wp).unwrap();
            let sm = burgq_backends::simulate_statevector(&c, &x, &wm).unwrap();
            let data: Vec<Complex64> = sp
                .data
                .iter()
                .zip(sm.data.iter())
                .map(|(a, b)| (a - b) / (2.0 * eps))
                .collect();
            dpsis.push(StateVector {
                num_qubits: c.num_qubits,
                data,
            });
        }
        let ov: Vec<Complex64> = dpsis.iter().map(|d| psi.inner(d)).collect();
        for i in 0..w.len() {
            assert!((f_ana[i][i] - f_diag[0][i]).abs() < 1e-12);
            for j in 0..w.len() {
                let expected = (dpsis[i].inner(&dpsis[j]) - ov[i].conj() * ov[j]).re;
                assert!(
                    (f_ana[i][j] - expected).abs() < 1e-7,
                    "F[{i}][{j}] ana={} vs fd={expected}",
                    f_ana[i][j]
                );
            }
        }
    }
}
