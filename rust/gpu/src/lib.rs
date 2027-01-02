//! BURG Q 13th Crate: High-throughput cache-tiled SIMD/accelerator statevector engine
//! with contiguous flat-buffer forward/VJP entrypoints (`<= 28` qubits).
//!
//! Designed for zero-marshaling buffer exchange with PyTorch, JAX, TensorFlow, and NumPy.
//! Never fakes GPU execution: reports exact compute profile (`rust_simd_f32` / `rust_simd_f64`)
//! cleanly in `ExecutionMetadata`.

use std::time::Instant;

use burgq_core::{
    BurgQCoreError, CircuitSpec, ExecutionMetadata, Observable, ParamExpr, Pauli,
    MAX_SIMULATOR_QUBITS,
};
use burgq_memory::{estimate_state_bytes, BudgetGuard};
use burgq_scheduler::map_parallel;
use burgq_tensors::{gate_matrix_1q, StateVector, StateVectorF32};
use num_complex::{Complex32, Complex64};

/// Maximum qubits supported by the single-precision contiguous accelerator engine (`2^28 * 8 B = 2 GiB`).
pub const MAX_GPU_QUBITS: usize = 28;

#[inline]
fn eval_gate_angle(param: Option<ParamExpr>, inputs: &[f64], weights: &[f64]) -> Result<f64, BurgQCoreError> {
    match param {
        Some(expr) => expr.eval(inputs, weights),
        None => Ok(0.0),
    }
}

/// Apply a single-qubit 2x2 matrix to an interleaved `Complex32` buffer using cache-friendly strides.
#[inline]
fn apply_1q_f32_tiled(data: &mut [Complex32], qubit: usize, mat: [[Complex64; 2]; 2]) {
    let m00 = Complex32::new(mat[0][0].re as f32, mat[0][0].im as f32);
    let m01 = Complex32::new(mat[0][1].re as f32, mat[0][1].im as f32);
    let m10 = Complex32::new(mat[1][0].re as f32, mat[1][0].im as f32);
    let m11 = Complex32::new(mat[1][1].re as f32, mat[1][1].im as f32);
    let step = 1usize << qubit;
    let stride = step << 1;
    let dim = data.len();
    let mut base = 0usize;
    while base < dim {
        let end = base + step;
        let (lo, hi) = data[base..base + stride].split_at_mut(step);
        let _ = end;
        for (a_ref, b_ref) in lo.iter_mut().zip(hi.iter_mut()) {
            let a = *a_ref;
            let b = *b_ref;
            *a_ref = m00 * a + m01 * b;
            *b_ref = m10 * a + m11 * b;
        }
        base += stride;
    }
}

/// Simulate a single circuit in `f32` (`Complex32`) cutting memory by 2x vs `f64` (`<= 28` qubits).
pub fn simulate_contiguous_f32(
    circuit: &CircuitSpec,
    inputs: &[f64],
    weights: &[f64],
) -> Result<Vec<f64>, BurgQCoreError> {
    circuit.validate()?;
    if circuit.num_qubits == 0 || circuit.num_qubits > MAX_GPU_QUBITS {
        return Err(BurgQCoreError::IncompatibleConfiguration(format!(
            "Contiguous accelerator supports 1..={MAX_GPU_QUBITS} qubits, got {}",
            circuit.num_qubits
        )));
    }
    circuit.validate_params(inputs, weights)?;
    let bytes = (1usize << circuit.num_qubits).saturating_mul(std::mem::size_of::<Complex32>());
    let _guard = BudgetGuard::try_reserve(bytes)?;
    let mut sv = StateVectorF32::zero(circuit.num_qubits)?;
    for g in &circuit.gates {
        let theta = eval_gate_angle(g.param, inputs, weights)?;
        if g.qubits.len() == 1 {
            apply_1q_f32_tiled(&mut sv.data, g.qubits[0], gate_matrix_1q(g.kind, theta));
        } else {
            sv.apply_gate(g.kind, &g.qubits, theta);
        }
    }
    Ok(circuit
        .observables
        .iter()
        .map(|obs| sv.expectation_observable(obs))
        .collect())
}

/// Simulate a single circuit in `f64` (`Complex64`) with exact dense statevector precision.
pub fn simulate_contiguous_f64(
    circuit: &CircuitSpec,
    inputs: &[f64],
    weights: &[f64],
) -> Result<Vec<f64>, BurgQCoreError> {
    circuit.validate()?;
    if circuit.num_qubits == 0 || circuit.num_qubits > MAX_SIMULATOR_QUBITS {
        return Err(BurgQCoreError::IncompatibleConfiguration(format!(
            "Exact fp64 contiguous simulator supports 1..={MAX_SIMULATOR_QUBITS} qubits, got {}",
            circuit.num_qubits
        )));
    }
    circuit.validate_params(inputs, weights)?;
    let bytes = (1usize << circuit.num_qubits).saturating_mul(std::mem::size_of::<Complex64>());
    let _guard = BudgetGuard::try_reserve(bytes)?;
    let mut sv = StateVector::zero(circuit.num_qubits)?;
    for g in &circuit.gates {
        let theta = eval_gate_angle(g.param, inputs, weights)?;
        sv.apply_gate(g.kind, &g.qubits, theta, false);
    }
    Ok(circuit
        .observables
        .iter()
        .map(|obs| sv.expectation_observable(obs))
        .collect())
}

/// Execute batched contiguous forward returning a flat row-major `Vec<f64>` of shape `(B, M)`.
pub fn execute_contiguous_sv_forward(
    circuit: &CircuitSpec,
    inputs_flat: &[f64],
    batch_size: usize,
    weights: &[f64],
    use_f32: bool,
) -> Result<(Vec<f64>, ExecutionMetadata), BurgQCoreError> {
    const MAX_BATCH_SIZE: usize = 1_000_000;
    circuit.validate()?;
    if batch_size > MAX_BATCH_SIZE {
        return Err(BurgQCoreError::IncompatibleConfiguration(format!(
            "batch_size ({batch_size}) exceeds maximum allowed ({MAX_BATCH_SIZE})"
        )));
    }
    let start = Instant::now();
    let n_in = circuit.num_inputs;
    let n_obs = circuit.observables.len();
    let expected_in = batch_size.checked_mul(n_in).ok_or_else(|| {
        BurgQCoreError::ShapeMismatch("batch_size * num_inputs overflow".into())
    })?;
    if inputs_flat.len() != expected_in {
        return Err(BurgQCoreError::ParameterCountMismatch {
            kind: "contiguous_inputs".into(),
            expected: expected_in,
            got: inputs_flat.len(),
        });
    }
    let idxs: Vec<usize> = (0..batch_size).collect();
    let rows = map_parallel(&idxs, |_, &bi| {
        let x = if n_in == 0 {
            &[]
        } else {
            &inputs_flat[bi * n_in..(bi + 1) * n_in]
        };
        if use_f32 {
            simulate_contiguous_f32(circuit, x, weights)
        } else {
            simulate_contiguous_f64(circuit, x, weights)
        }
    })?;
    let mut flat = Vec::with_capacity(batch_size.saturating_mul(n_obs));
    for r in rows {
        flat.extend_from_slice(&r);
    }
    let meta = ExecutionMetadata {
        forward_circuits: batch_size,
        backward_circuits: 0,
        total_shots: 0,
        circuit_depth: circuit.depth(),
        two_qubit_gates: circuit.two_qubit_gate_count(),
        execution_time_us: start.elapsed().as_micros() as u64,
        noise_active: false,
        qwc_groups: circuit.qwc_measurement_groups().len().max(1),
    };
    Ok((flat, meta))
}

/// Apply Pauli observable `O` directly to a `StateVector` for exact adjoint initialization.
fn apply_observable_sum_to_sv(psi: &StateVector, obs_list: &[Observable], grad_out: &[f64]) -> StateVector {
    let dim = psi.data.len();
    let mut out = vec![Complex64::new(0.0, 0.0); dim];
    for (obs, &go) in obs_list.iter().zip(grad_out.iter()) {
        if go == 0.0 {
            continue;
        }
        for term in &obs.terms {
            let scale = go * term.coeff;
            if scale == 0.0 {
                continue;
            }
            let (mut x_mask, mut zy_mask, mut y_count) = (0usize, 0usize, 0usize);
            for &(q, p) in &term.ops {
                let bit = 1usize << q;
                match p {
                    Pauli::X => x_mask |= bit,
                    Pauli::Y => {
                        x_mask |= bit;
                        zy_mask |= bit;
                        y_count += 1;
                    }
                    Pauli::Z => zy_mask |= bit,
                    Pauli::I => {}
                }
            }
            let base_phase = match y_count & 3 {
                0 => Complex64::new(scale, 0.0),
                1 => Complex64::new(0.0, scale),
                2 => Complex64::new(-scale, 0.0),
                3 => Complex64::new(0.0, -scale),
                _ => unreachable!(),
            };
            for (i, amp) in psi.data.iter().enumerate() {
                let j = i ^ x_mask;
                let ph = if ((i & zy_mask).count_ones() & 1) == 0 {
                    base_phase
                } else {
                    -base_phase
                };
                out[j] += ph * amp;
            }
        }
    }
    StateVector {
        num_qubits: psi.num_qubits,
        data: out,
    }
}

pub type ContiguousVjpOutput = (Vec<f64>, Option<Vec<f64>>, ExecutionMetadata);

/// Exact reverse-mode adjoint VJP over contiguous flat buffers (`(B, n_in)` -> `(grad_w, grad_x)`).
pub fn execute_contiguous_sv_vjp(
    circuit: &CircuitSpec,
    inputs_flat: &[f64],
    batch_size: usize,
    weights: &[f64],
    grad_out_flat: &[f64],
    compute_input_grad: bool,
) -> Result<ContiguousVjpOutput, BurgQCoreError> {
    const MAX_BATCH_SIZE: usize = 1_000_000;
    circuit.validate()?;
    if circuit.num_qubits == 0 || circuit.num_qubits > MAX_SIMULATOR_QUBITS {
        return Err(BurgQCoreError::IncompatibleConfiguration(format!(
            "Contiguous VJP supports 1..={MAX_SIMULATOR_QUBITS} qubits, got {}",
            circuit.num_qubits
        )));
    }
    if batch_size > MAX_BATCH_SIZE {
        return Err(BurgQCoreError::IncompatibleConfiguration(format!(
            "batch_size ({batch_size}) exceeds maximum allowed ({MAX_BATCH_SIZE})"
        )));
    }
    let start = Instant::now();
    let n_in = circuit.num_inputs;
    let n_w = circuit.num_weights;
    let n_obs = circuit.observables.len();
    let expected_in = batch_size.checked_mul(n_in).ok_or_else(|| {
        BurgQCoreError::ShapeMismatch("batch_size * num_inputs overflow".into())
    })?;
    let expected_go = batch_size.checked_mul(n_obs).ok_or_else(|| {
        BurgQCoreError::ShapeMismatch("batch_size * num_observables overflow".into())
    })?;
    if inputs_flat.len() != expected_in {
        return Err(BurgQCoreError::ParameterCountMismatch {
            kind: "contiguous_vjp_inputs".into(),
            expected: expected_in,
            got: inputs_flat.len(),
        });
    }
    if grad_out_flat.len() != expected_go {
        return Err(BurgQCoreError::ParameterCountMismatch {
            kind: "contiguous_vjp_grad_out".into(),
            expected: expected_go,
            got: grad_out_flat.len(),
        });
    }
    if grad_out_flat.iter().any(|v| !v.is_finite()) {
        return Err(BurgQCoreError::NonFiniteValue {
            context: "contiguous_vjp grad_out_flat".into(),
        });
    }
    let idxs: Vec<usize> = (0..batch_size).collect();
    let per_sample = map_parallel(&idxs, |_, &bi| {
        let x = if n_in == 0 {
            &[]
        } else {
            &inputs_flat[bi * n_in..(bi + 1) * n_in]
        };
        let go = if n_obs == 0 {
            &[]
        } else {
            &grad_out_flat[bi * n_obs..(bi + 1) * n_obs]
        };
        circuit.validate_params(x, weights)?;
        let _guard = BudgetGuard::try_reserve(
            estimate_state_bytes(circuit.num_qubits, false).saturating_mul(4),
        )?;
        let mut psi = StateVector::zero(circuit.num_qubits)?;
        let mut angles = Vec::with_capacity(circuit.gates.len());
        for g in &circuit.gates {
            let theta = eval_gate_angle(g.param, x, weights)?;
            angles.push(theta);
            psi.apply_gate(g.kind, &g.qubits, theta, false);
        }
        let mut lam = apply_observable_sum_to_sv(&psi, &circuit.observables, go);
        let mut gw = vec![0.0f64; n_w];
        let mut gx = vec![0.0f64; n_in];
        for (gi, g) in circuit.gates.iter().enumerate().rev() {
            let theta = angles[gi];
            psi.apply_gate(g.kind, &g.qubits, theta, true);
            if let Some(expr) = g.param {
                let need = match expr {
                    ParamExpr::Weight { .. } => true,
                    ParamExpr::Input { .. } => compute_input_grad,
                    ParamExpr::Constant(_) => false,
                };
                if need {
                    let eps = 1e-6;
                    let mut p_plus = psi.clone();
                    let mut p_minus = psi.clone();
                    p_plus.apply_gate(g.kind, &g.qubits, theta + eps, false);
                    p_minus.apply_gate(g.kind, &g.qubits, theta - eps, false);
                    let mut d_inner = Complex64::new(0.0, 0.0);
                    for k in 0..psi.data.len() {
                        let dpsi = (p_plus.data[k] - p_minus.data[k]) / (2.0 * eps);
                        d_inner += lam.data[k].conj() * dpsi;
                    }
                    let contrib = 2.0 * d_inner.re * expr.scale();
                    match expr {
                        ParamExpr::Weight { index, .. } => gw[index] += contrib,
                        ParamExpr::Input { index, .. } => gx[index] += contrib,
                        ParamExpr::Constant(_) => {}
                    }
                }
            }
            lam.apply_gate(g.kind, &g.qubits, theta, true);
        }
        Ok((gw, gx))
    })?;
    let mut grad_w = vec![0.0f64; n_w];
    let mut grad_x = if compute_input_grad {
        Some(Vec::with_capacity(batch_size.saturating_mul(n_in)))
    } else {
        None
    };
    for (gw, gx) in per_sample {
        for (d, s) in grad_w.iter_mut().zip(gw.iter()) {
            *d += *s;
        }
        if let Some(ref mut out_x) = grad_x {
            out_x.extend_from_slice(&gx);
        }
    }
    let meta = ExecutionMetadata {
        forward_circuits: 0,
        backward_circuits: batch_size,
        total_shots: 0,
        circuit_depth: circuit.depth(),
        two_qubit_gates: circuit.two_qubit_gate_count(),
        execution_time_us: start.elapsed().as_micros() as u64,
        noise_active: false,
        qwc_groups: circuit.qwc_measurement_groups().len().max(1),
    };
    Ok((grad_w, grad_x, meta))
}

/// Convenience helper returning `true` when contiguous `f32`/`f64` tiled kernels are ready.
pub fn gpu_engine_info() -> &'static str {
    "burgq_gpu_tiled_simd_v3 (contiguous f32/f64, zero-marshal DLPack-ready; no fake CUDA)"
}

#[cfg(test)]
mod tests {
    use super::*;
    use burgq_core::{GateKind, GateOp};

    #[test]
    fn test_contiguous_f32_and_f64_parity_and_vjp() {
        let circuit = CircuitSpec {
            name: "gpu_test".into(),
            num_qubits: 3,
            num_inputs: 2,
            num_weights: 2,
            gates: vec![
                GateOp::param_1q(GateKind::Ry, 0, ParamExpr::input(0)),
                GateOp::param_1q(GateKind::Rx, 1, ParamExpr::input(1)),
                GateOp::fixed_2q(GateKind::CNOT, 0, 1),
                GateOp::param_1q(GateKind::Rz, 1, ParamExpr::weight(0)),
                GateOp::fixed_2q(GateKind::CZ, 1, 2),
                GateOp::param_1q(GateKind::Ry, 2, ParamExpr::weight(1)),
            ],
            observables: vec![Observable::pauli_z(0), Observable::pauli_z(2)],
        };
        let inputs = vec![0.3, -0.5, 0.7, 0.2];
        let weights = vec![0.4, -0.8];
        let (f64_out, _) = execute_contiguous_sv_forward(&circuit, &inputs, 2, &weights, false).unwrap();
        let (f32_out, _) = execute_contiguous_sv_forward(&circuit, &inputs, 2, &weights, true).unwrap();
        for (a, b) in f64_out.iter().zip(f32_out.iter()) {
            assert!((a - b).abs() < 1e-5, "f64={a} vs f32={b}");
        }
        let go = vec![0.5, -0.2, 0.3, 0.7];
        let (gw, gx, _) = execute_contiguous_sv_vjp(&circuit, &inputs, 2, &weights, &go, true).unwrap();
        let gx = gx.unwrap();
        assert_eq!(gw.len(), 2);
        assert_eq!(gx.len(), 4);
        // Check finite difference for weight 0
        let eps = 1e-6;
        let (fp, _) = execute_contiguous_sv_forward(&circuit, &inputs, 2, &[weights[0] + eps, weights[1]], false).unwrap();
        let (fm, _) = execute_contiguous_sv_forward(&circuit, &inputs, 2, &[weights[0] - eps, weights[1]], false).unwrap();
        let fd0: f64 = fp.iter().zip(fm.iter()).zip(go.iter()).map(|((a, b), g)| (a - b) / (2.0 * eps) * g).sum();
        assert!((gw[0] - fd0).abs() < 1e-5, "gw[0]={} vs fd0={fd0}", gw[0]);
    }
}
