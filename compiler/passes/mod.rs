use burgq_core::{BurgQCoreError, CircuitSpec, GateKind, GateOp, ParamExpr};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BarrenPlateauRisk {
    Low,
    Moderate,
    High,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ValidationReport {
    pub compatible: bool,
    pub circuit_depth: usize,
    pub one_qubit_gates: usize,
    pub two_qubit_gates: usize,
    pub total_gates: usize,
    pub num_observables: usize,
    pub max_observable_locality: usize,
    pub qwc_groups: usize,
    pub interaction_pairs: Vec<(usize, usize)>,
    pub barren_plateau_risk: BarrenPlateauRisk,
    pub warnings: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OptimizationStats {
    pub original_gates: usize,
    pub optimized_gates: usize,
    pub cancelled_gates: usize,
    pub merged_rotations: usize,
    pub dropped_identity_rotations: usize,
    pub original_depth: usize,
    pub optimized_depth: usize,
}

/// Validate circuit, gradient method, shot mode, noise, and backend capability compatibility.
pub fn validate_compatibility(
    circuit: &CircuitSpec,
    gradient_method: &str,
    shots: Option<usize>,
    has_noise: bool,
    backend_kind: &str,
    max_qubits: usize,
) -> Result<ValidationReport, BurgQCoreError> {
    circuit.validate()?;
    if circuit.num_qubits > max_qubits {
        return Err(BurgQCoreError::IncompatibleConfiguration(format!(
            "Circuit requires {} qubits, exceeding backend '{}' limit of {} qubits",
            circuit.num_qubits, backend_kind, max_qubits
        )));
    }
    let gm = gradient_method.to_ascii_lowercase();
    let bk = backend_kind.to_ascii_lowercase();

    if gm == "adjoint" {
        if shots.is_some() {
            return Err(BurgQCoreError::IncompatibleConfiguration(
                "Adjoint differentiation requires exact statevector simulation (shots=None). Use 'parameter_shift', 'spsa', or 'finite_diff' for shot-based execution.".into(),
            ));
        }
        if has_noise {
            return Err(BurgQCoreError::IncompatibleConfiguration(
                "Adjoint differentiation is incompatible with noisy simulation. Use 'parameter_shift' or 'spsa'.".into(),
            ));
        }
        if !matches!(
            bk.as_str(),
            "rust_simulator" | "torch_simulator" | "gpu_simulator" | "burgq_gpu" | "mps_simulator" | "auto" | "auto_device"
        ) {
            return Err(BurgQCoreError::IncompatibleConfiguration(format!(
                "Adjoint differentiation is not supported on '{backend_kind}'. Use 'parameter_shift' or 'spsa'."
            )));
        }
    }

    let depth = circuit.depth();
    let one_q = circuit.one_qubit_gate_count();
    let two_q = circuit.two_qubit_gate_count();
    let max_loc = circuit.observables.iter().map(|o| o.max_locality()).max().unwrap_or(0);
    let qwc_groups = circuit.qwc_measurement_groups().len();
    let mut warnings = Vec::new();

    if gm == "parameter_shift" {
        let non_shiftable = circuit
            .gates
            .iter()
            .filter(|g| g.kind.is_parameterized() && !g.kind.is_two_term_shift() && !g.kind.is_controlled_rotation())
            .count();
        if non_shiftable > 0 {
            return Err(BurgQCoreError::IncompatibleConfiguration(format!(
                "Circuit contains {non_shiftable} gate(s) unsupported by parameter-shift"
            )));
        }
    }

    let bp_risk = if circuit.num_qubits >= 10 && depth >= 20 {
        warnings.push("High barren plateau risk: deep circuit with >=10 qubits may exhibit exponentially vanishing gradients.".into());
        BarrenPlateauRisk::High
    } else if (circuit.num_qubits >= 8 && depth >= 12) || (max_loc >= circuit.num_qubits && circuit.num_qubits >= 6) {
        warnings.push("Moderate barren plateau risk: monitor quantum gradient variance during training.".into());
        BarrenPlateauRisk::Moderate
    } else {
        BarrenPlateauRisk::Low
    };

    if circuit.num_qubits > 1 && two_q == 0 {
        warnings.push("Circuit contains no entangling two-qubit gates; qubits evolve independently.".into());
    }
    if let Some(s) = shots {
        if s < 64 {
            warnings.push(format!("Low shot count ({s}) introduces high statistical variance in expectations and gradients."));
        }
    }

    Ok(ValidationReport {
        compatible: true,
        circuit_depth: depth,
        one_qubit_gates: one_q,
        two_qubit_gates: two_q,
        total_gates: circuit.gates.len(),
        num_observables: circuit.observables.len(),
        max_observable_locality: max_loc,
        qwc_groups,
        interaction_pairs: circuit.interaction_pairs(),
        barren_plateau_risk: bp_risk,
        warnings,
    })
}

/// Optimize a circuit using exact wire-DAG semantics-preserving passes:
/// 1) Wire-local inverse-pair cancellation (catches disjoint-wire pairs like `[H(0), H(1), H(0)]` -> `[H(1)]`).
/// 2) Wire-local same-axis 1Q rotation merging (constant or identical parameter).
/// 3) Constant near-zero (mod 2*pi) rotation elimination.
/// 4) 1Q `SU(2)` Euler `ZYZ` constant gate fusion on runs of >= 3 fixed/constant 1Q gates.
pub fn optimize_circuit(circuit: &CircuitSpec) -> (CircuitSpec, OptimizationStats) {
    let original_gates = circuit.gates.len();
    let original_depth = circuit.depth();
    let n_q = circuit.num_qubits;
    let mut gates = circuit.gates.clone();
    let mut cancelled_gates = 0usize;
    let mut merged_rotations = 0usize;
    let mut dropped_identity_rotations = 0usize;

    // Iterate wire-local cancellation + rotation merging to a fixed point.
    let mut changed = true;
    while changed {
        changed = false;
        let mut active: Vec<Option<GateOp>> = Vec::with_capacity(gates.len());
        let mut last_on_q: Vec<Option<usize>> = vec![None; n_q];

        for gate in gates {
            // Drop identity constant 1Q rotations
            if gate.kind.is_parameterized() && !gate.kind.is_two_qubit() {
                if let Some(ParamExpr::Constant(c)) = gate.param {
                    if ParamExpr::normalize_angle(c).abs() < 1e-12 {
                        dropped_identity_rotations += 1;
                        changed = true;
                        continue;
                    }
                }
            }

            if gate.qubits.len() == 1 {
                let q = gate.qubits[0];
                if let Some(prev_idx) = last_on_q[q] {
                    if let Some(prev) = active[prev_idx].clone() {
                        if prev.qubits.len() == 1 && prev.qubits[0] == q {
                            if are_inverse_gates(&prev, &gate) {
                                active[prev_idx] = None;
                                last_on_q[q] = find_prev_active_on_qubit(&active, prev_idx, q);
                                cancelled_gates += 2;
                                changed = true;
                                continue;
                            }
                            if let Some(merged) = try_merge_rotations(&prev, &gate) {
                                merged_rotations += 1;
                                changed = true;
                                if let Some(ParamExpr::Constant(c)) = merged.param {
                                    if ParamExpr::normalize_angle(c).abs() < 1e-12 {
                                        active[prev_idx] = None;
                                        last_on_q[q] = find_prev_active_on_qubit(&active, prev_idx, q);
                                        dropped_identity_rotations += 1;
                                        continue;
                                    }
                                }
                                active[prev_idx] = Some(merged);
                                continue;
                            }
                        }
                    }
                }
                let new_idx = active.len();
                active.push(Some(gate));
                last_on_q[q] = Some(new_idx);
            } else {
                let q0 = gate.qubits[0];
                let q1 = gate.qubits[1];
                if let (Some(i0), Some(i1)) = (last_on_q[q0], last_on_q[q1]) {
                    if i0 == i1 {
                        if let Some(prev) = active[i0].clone() {
                            if are_inverse_gates(&prev, &gate) {
                                active[i0] = None;
                                last_on_q[q0] = find_prev_active_on_qubit(&active, i0, q0);
                                last_on_q[q1] = find_prev_active_on_qubit(&active, i0, q1);
                                cancelled_gates += 2;
                                changed = true;
                                continue;
                            }
                        }
                    }
                }
                let new_idx = active.len();
                active.push(Some(gate));
                last_on_q[q0] = Some(new_idx);
                last_on_q[q1] = Some(new_idx);
            }
        }
        gates = active.into_iter().flatten().collect();
    }

    // Pass 4: SU(2) ZYZ constant 1Q fusion on runs of >= 3 non-symbolic 1Q gates per wire
    gates = fuse_constant_1q_runs(&gates, n_q);

    let opt = CircuitSpec {
        name: circuit.name.clone(),
        num_qubits: circuit.num_qubits,
        num_inputs: circuit.num_inputs,
        num_weights: circuit.num_weights,
        gates,
        observables: circuit.observables.clone(),
    };
    let stats = OptimizationStats {
        original_gates,
        optimized_gates: opt.gates.len(),
        cancelled_gates,
        merged_rotations,
        dropped_identity_rotations,
        original_depth,
        optimized_depth: opt.depth(),
    };
    (opt, stats)
}

fn find_prev_active_on_qubit(active: &[Option<GateOp>], before: usize, q: usize) -> Option<usize> {
    for idx in (0..before).rev() {
        if let Some(ref g) = active[idx] {
            if g.qubits.contains(&q) {
                return Some(idx);
            }
        }
    }
    None
}

type C64 = (f64, f64);

#[inline]
fn c_add(a: C64, b: C64) -> C64 { (a.0 + b.0, a.1 + b.1) }
#[inline]
fn c_mul(a: C64, b: C64) -> C64 { (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0) }
#[inline]
fn c_abs(a: C64) -> f64 { (a.0 * a.0 + a.1 * a.1).sqrt() }
#[inline]
fn c_arg(a: C64) -> f64 { a.1.atan2(a.0) }

fn u2_mul(a: [[C64; 2]; 2], b: [[C64; 2]; 2]) -> [[C64; 2]; 2] {
    [
        [c_add(c_mul(a[0][0], b[0][0]), c_mul(a[0][1], b[1][0])), c_add(c_mul(a[0][0], b[0][1]), c_mul(a[0][1], b[1][1]))],
        [c_add(c_mul(a[1][0], b[0][0]), c_mul(a[1][1], b[1][0])), c_add(c_mul(a[1][0], b[0][1]), c_mul(a[1][1], b[1][1]))],
    ]
}

fn const_gate_u2(g: &GateOp) -> Option<[[C64; 2]; 2]> {
    if g.qubits.len() != 1 {
        return None;
    }
    let s = std::f64::consts::FRAC_1_SQRT_2;
    let theta = match g.param {
        None => 0.0,
        Some(ParamExpr::Constant(c)) => c,
        _ => return None,
    };
    let h = theta * 0.5;
    Some(match g.kind {
        GateKind::H => [[(s, 0.0), (s, 0.0)], [(s, 0.0), (-s, 0.0)]],
        GateKind::X => [[(0.0, 0.0), (1.0, 0.0)], [(1.0, 0.0), (0.0, 0.0)]],
        GateKind::Y => [[(0.0, 0.0), (0.0, -1.0)], [(0.0, 1.0), (0.0, 0.0)]],
        GateKind::Z => [[(1.0, 0.0), (0.0, 0.0)], [(0.0, 0.0), (-1.0, 0.0)]],
        GateKind::S => [[(1.0, 0.0), (0.0, 0.0)], [(0.0, 0.0), (0.0, 1.0)]],
        GateKind::Sdg => [[(1.0, 0.0), (0.0, 0.0)], [(0.0, 0.0), (0.0, -1.0)]],
        GateKind::T => [[(1.0, 0.0), (0.0, 0.0)], [(0.0, 0.0), (s, s)]],
        GateKind::Tdg => [[(1.0, 0.0), (0.0, 0.0)], [(0.0, 0.0), (s, -s)]],
        GateKind::Rx => [[(h.cos(), 0.0), (0.0, -h.sin())], [(0.0, -h.sin()), (h.cos(), 0.0)]],
        GateKind::Ry => [[(h.cos(), 0.0), (-h.sin(), 0.0)], [(h.sin(), 0.0), (h.cos(), 0.0)]],
        GateKind::Rz => [[(h.cos(), -h.sin()), (0.0, 0.0)], [(0.0, 0.0), (h.cos(), h.sin())]],
        _ => return None,
    })
}

/// Decompose a 2x2 unitary matrix `U` into `Rz(lambda) -> Ry(theta) -> Rz(phi)` (circuit order).
/// Matrix convention: `U_su2 = Rz(phi) * Ry(theta) * Rz(lambda)` with `det(U_su2) = +1`:
///   a = e^{-i(phi+lambda)/2} cos(theta/2),  c = e^{i(phi-lambda)/2} sin(theta/2),  d = a*.
fn decompose_zyz(u: [[C64; 2]; 2], q: usize) -> Vec<GateOp> {
    // Normalize global phase so det(U_su2) = +1
    let det = c_add(c_mul(u[0][0], u[1][1]), (-c_mul(u[0][1], u[1][0]).0, -c_mul(u[0][1], u[1][0]).1));
    let phase = -0.5 * c_arg(det);
    let ph = (phase.cos(), phase.sin());
    let a = c_mul(u[0][0], ph);
    let c = c_mul(u[1][0], ph);
    let d = c_mul(u[1][1], ph);

    let abs_a = c_abs(a).clamp(0.0, 1.0);
    let abs_c = c_abs(c).clamp(0.0, 1.0);
    let theta = 2.0 * abs_c.atan2(abs_a);

    let (phi, lambda) = if abs_a < 1e-12 {
        (0.0, -2.0 * c_arg(c))
    } else if abs_c < 1e-12 {
        (2.0 * c_arg(d), 0.0)
    } else {
        let alpha = -c_arg(a);
        let beta = c_arg(c);
        (alpha + beta, alpha - beta)
    };

    let mut out = Vec::with_capacity(3);
    for (kind, angle) in [(GateKind::Rz, lambda), (GateKind::Ry, theta), (GateKind::Rz, phi)] {
        let norm = ParamExpr::normalize_angle(angle);
        if norm.abs() >= 1e-12 {
            out.push(GateOp::param_1q(kind, q, ParamExpr::Constant(norm)));
        }
    }
    out
}

type U2Run = Vec<(usize, [[C64; 2]; 2])>;

fn fuse_constant_1q_runs(gates: &[GateOp], num_qubits: usize) -> Vec<GateOp> {
    let mut out: Vec<GateOp> = Vec::with_capacity(gates.len());
    let mut runs: Vec<U2Run> = vec![Vec::new(); num_qubits];
    let mut keep_flags = vec![true; gates.len()];
    let mut replacements: Vec<(usize, Vec<GateOp>)> = Vec::new();

    let flush = |q: usize, runs: &mut [U2Run], keep: &mut [bool], repl: &mut Vec<(usize, Vec<GateOp>)>| {
        if runs[q].len() >= 3 {
            let mut acc = [[(1.0, 0.0), (0.0, 0.0)], [(0.0, 0.0), (1.0, 0.0)]];
            for &(idx, m) in &runs[q] {
                acc = u2_mul(m, acc);
                keep[idx] = false;
            }
            let first_idx = runs[q][0].0;
            repl.push((first_idx, decompose_zyz(acc, q)));
        }
        runs[q].clear();
    };

    for (gi, g) in gates.iter().enumerate() {
        if let Some(m) = const_gate_u2(g) {
            runs[g.qubits[0]].push((gi, m));
        } else {
            for &q in &g.qubits {
                flush(q, &mut runs, &mut keep_flags, &mut replacements);
            }
        }
    }
    for q in 0..num_qubits {
        flush(q, &mut runs, &mut keep_flags, &mut replacements);
    }

    let mut repl_map = std::collections::HashMap::new();
    for (idx, seq) in replacements {
        repl_map.insert(idx, seq);
    }
    for (gi, g) in gates.iter().enumerate() {
        if let Some(seq) = repl_map.remove(&gi) {
            out.extend(seq);
        } else if keep_flags[gi] {
            out.push(g.clone());
        }
    }
    out
}

/// Li-Ding-Xie **Two-Pass Lookahead SABRE** hardware topology router (fixes `BUG-17`).
/// Uses front layer `F`, extended lookahead set `E` (weight `W = 0.5`), per-qubit `decay`
/// to prevent Heavy-Hex cycles, and forward-reverse layout refinement.
pub fn route_circuit_sabre(
    circuit: &CircuitSpec,
    num_physical_qubits: usize,
    coupling_map: &[(usize, usize)],
) -> Result<(CircuitSpec, Vec<usize>), BurgQCoreError> {
    circuit.validate()?;
    let n_v = circuit.num_qubits;
    if num_physical_qubits > burgq_core::MAX_CLIFFORD_QUBITS {
        return Err(BurgQCoreError::InvalidQubitCount(num_physical_qubits));
    }
    if num_physical_qubits < n_v {
        return Err(BurgQCoreError::IncompatibleConfiguration(format!(
            "Circuit requires {n_v} qubits, topology has only {num_physical_qubits}"
        )));
    }
    let n_p = num_physical_qubits;
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n_p];
    for &(u, v) in coupling_map {
        if u < n_p && v < n_p && u != v {
            if !adj[u].contains(&v) {
                adj[u].push(v);
            }
            if !adj[v].contains(&u) {
                adj[v].push(u);
            }
        }
    }
    let inf = n_p * 4 + 10;
    let mut dist = vec![vec![inf; n_p]; n_p];
    for (src, row) in dist.iter_mut().enumerate() {
        row[src] = 0;
        let mut q = std::collections::VecDeque::new();
        q.push_back(src);
        while let Some(u) = q.pop_front() {
            let d = row[u] + 1;
            for &v in &adj[u] {
                if row[v] > d {
                    row[v] = d;
                    q.push_back(v);
                }
            }
        }
    }

    // Build initial layout and refine via forward -> reverse -> forward passes
    let init_v2p: Vec<usize> = (0..n_v).collect();
    let (_, rev_v2p) = sabre_single_pass(&circuit.gates, n_v, n_p, &adj, &dist, &init_v2p, false)?;
    let rev_gates: Vec<GateOp> = circuit.gates.iter().rev().cloned().collect();
    let (_, refined_v2p) = sabre_single_pass(&rev_gates, n_v, n_p, &adj, &dist, &rev_v2p, false)?;
    let (routed_gates, v2p) = sabre_single_pass(&circuit.gates, n_v, n_p, &adj, &dist, &refined_v2p, true)?;

    let remapped_obs = circuit
        .observables
        .iter()
        .map(|obs| {
            let terms = obs
                .terms
                .iter()
                .map(|t| {
                    let ops = t.ops.iter().map(|&(vq, p)| (v2p[vq], p)).collect();
                    burgq_core::PauliTerm::new(t.coeff, ops)
                })
                .collect();
            burgq_core::Observable {
                name: obs.name.clone(),
                terms,
            }
        })
        .collect();

    let out = CircuitSpec {
        name: format!("{}_sabre", circuit.name),
        num_qubits: n_p,
        num_inputs: circuit.num_inputs,
        num_weights: circuit.num_weights,
        gates: routed_gates,
        observables: remapped_obs,
    };
    out.validate()?;
    Ok((out, v2p))
}

fn sabre_single_pass(
    gates: &[GateOp],
    n_v: usize,
    n_p: usize,
    adj: &[Vec<usize>],
    dist: &[Vec<usize>],
    initial_v2p: &[usize],
    emit_gates: bool,
) -> Result<(Vec<GateOp>, Vec<usize>), BurgQCoreError> {
    let mut v2p = initial_v2p.to_vec();
    let mut p2v: Vec<Option<usize>> = vec![None; n_p];
    for (v, &p) in v2p.iter().enumerate().take(n_v) {
        p2v[p] = Some(v);
    }
    let mut routed_gates: Vec<GateOp> = if emit_gates {
        Vec::with_capacity(gates.len() * 2)
    } else {
        Vec::new()
    };
    let mut decay = vec![1.0f64; n_p];
    let ext_weight = 0.5f64;
    let ext_cap = 20usize;

    let mut last_on_q: Vec<Option<usize>> = vec![None; n_v];
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); gates.len()];
    let mut succs: Vec<Vec<usize>> = vec![Vec::new(); gates.len()];
    let mut indeg: Vec<usize> = vec![0; gates.len()];
    for (gi, g) in gates.iter().enumerate() {
        for &q in &g.qubits {
            if let Some(prev) = last_on_q[q] {
                if !preds[gi].contains(&prev) {
                    preds[gi].push(prev);
                    succs[prev].push(gi);
                    indeg[gi] += 1;
                }
            }
            last_on_q[q] = Some(gi);
        }
    }
    let mut front: Vec<usize> = (0..gates.len()).filter(|&i| indeg[i] == 0).collect();
    let mut scheduled = 0usize;
    let mut swap_guard = 0usize;
    let swap_limit = (gates.len() + 1) * n_p * 8;

    while scheduled < gates.len() {
        let mut progressed = false;
        let mut next_front = Vec::new();
        for gi in front.drain(..) {
            let g = &gates[gi];
            let executable = if g.qubits.len() == 1 {
                true
            } else {
                dist[v2p[g.qubits[0]]][v2p[g.qubits[1]]] == 1
            };
            if executable {
                progressed = true;
                scheduled += 1;
                if emit_gates {
                    let mapped_q: Vec<usize> = g.qubits.iter().map(|&vq| v2p[vq]).collect();
                    routed_gates.push(GateOp {
                        kind: g.kind,
                        qubits: mapped_q,
                        param: g.param,
                    });
                }
                for &s in &succs[gi] {
                    indeg[s] -= 1;
                    if indeg[s] == 0 {
                        next_front.push(s);
                    }
                }
            } else {
                next_front.push(gi);
            }
        }
        front = next_front;
        if progressed {
            for d in &mut decay {
                *d = 1.0;
            }
            continue;
        }
        if front.is_empty() {
            break;
        }
        swap_guard += 1;
        if swap_guard > swap_limit {
            return Err(BurgQCoreError::IncompatibleConfiguration(
                "Coupling map is disconnected or cyclic deadlock exceeded SABRE guard".into(),
            ));
        }

        // Collect extended lookahead set E (next <= 20 2Q gates reachable from front layer)
        let mut ext_set = Vec::new();
        let mut seen = std::collections::HashSet::new();
        let mut queue: std::collections::VecDeque<usize> = front.iter().copied().collect();
        while let Some(u) = queue.pop_front() {
            for &s in &succs[u] {
                if seen.insert(s) {
                    if gates[s].qubits.len() == 2 {
                        ext_set.push(s);
                        if ext_set.len() >= ext_cap {
                            break;
                        }
                    }
                    queue.push_back(s);
                }
            }
            if ext_set.len() >= ext_cap {
                break;
            }
        }

        // Candidate SWAPs touch at least one physical qubit active in the front layer
        let mut cand_swaps: Vec<(usize, usize)> = Vec::new();
        let mut active_p = std::collections::HashSet::new();
        for &gi in &front {
            for &vq in &gates[gi].qubits {
                active_p.insert(v2p[vq]);
            }
        }
        for &p in &active_p {
            for &nb in &adj[p] {
                let edge = (p.min(nb), p.max(nb));
                if !cand_swaps.contains(&edge) {
                    cand_swaps.push(edge);
                }
            }
        }

        let mut best_score = f64::INFINITY;
        let mut best_edge: Option<(usize, usize)> = None;
        for &(sa, sb) in &cand_swaps {
            // Temporarily swap layout
            let va = p2v[sa];
            let vb = p2v[sb];
            if let Some(v) = va { v2p[v] = sb; }
            if let Some(v) = vb { v2p[v] = sa; }

            let mut h_front = 0.0f64;
            for &gi in &front {
                let q0 = v2p[gates[gi].qubits[0]];
                let q1 = v2p[gates[gi].qubits[1]];
                h_front += dist[q0][q1] as f64;
            }
            h_front /= front.len().max(1) as f64;

            let mut h_ext = 0.0f64;
            if !ext_set.is_empty() {
                for &gi in &ext_set {
                    let q0 = v2p[gates[gi].qubits[0]];
                    let q1 = v2p[gates[gi].qubits[1]];
                    h_ext += dist[q0][q1] as f64;
                }
                h_ext /= ext_set.len() as f64;
            }
            let score = decay[sa].max(decay[sb]) * (h_front + ext_weight * h_ext);
            if score < best_score {
                best_score = score;
                best_edge = Some((sa, sb));
            }
            // Restore layout
            if let Some(v) = va { v2p[v] = sa; }
            if let Some(v) = vb { v2p[v] = sb; }
        }

        let Some((sa, sb)) = best_edge else {
            return Err(BurgQCoreError::IncompatibleConfiguration(
                "Coupling map has no adjacent edges for active SABRE qubits".into(),
            ));
        };
        if emit_gates {
            routed_gates.push(GateOp::fixed_2q(GateKind::SWAP, sa, sb));
        }
        let va = p2v[sa];
        let vb = p2v[sb];
        p2v[sa] = vb;
        p2v[sb] = va;
        if let Some(v) = va { v2p[v] = sb; }
        if let Some(v) = vb { v2p[v] = sa; }
        decay[sa] += 0.001;
        decay[sb] += 0.001;
    }
    Ok((routed_gates, v2p))
}

fn are_inverse_gates(a: &GateOp, b: &GateOp) -> bool {
    if a.qubits != b.qubits {
        // CZ and SWAP are symmetric in qubit ordering
        let symmetric_pair = matches!(a.kind, GateKind::CZ | GateKind::SWAP)
            && a.kind == b.kind
            && a.qubits.len() == 2
            && b.qubits.len() == 2
            && a.qubits[0] == b.qubits[1]
            && a.qubits[1] == b.qubits[0];
        if !symmetric_pair {
            return false;
        }
    }
    matches!(
        (a.kind, b.kind),
        (GateKind::H, GateKind::H)
            | (GateKind::X, GateKind::X)
            | (GateKind::Y, GateKind::Y)
            | (GateKind::Z, GateKind::Z)
            | (GateKind::CNOT, GateKind::CNOT)
            | (GateKind::CZ, GateKind::CZ)
            | (GateKind::SWAP, GateKind::SWAP)
            | (GateKind::S, GateKind::Sdg)
            | (GateKind::Sdg, GateKind::S)
            | (GateKind::T, GateKind::Tdg)
            | (GateKind::Tdg, GateKind::T)
    )
}

fn try_merge_rotations(a: &GateOp, b: &GateOp) -> Option<GateOp> {
    if a.kind != b.kind || a.qubits != b.qubits {
        return None;
    }
    if !matches!(a.kind, GateKind::Rx | GateKind::Ry | GateKind::Rz) {
        return None;
    }
    match (a.param?, b.param?) {
        (ParamExpr::Constant(c1), ParamExpr::Constant(c2)) => {
            Some(GateOp::param_1q(a.kind, a.qubits[0], ParamExpr::Constant(c1 + c2)))
        }
        (
            ParamExpr::Input {
                index: i1,
                scale: s1,
                offset: o1,
            },
            ParamExpr::Input {
                index: i2,
                scale: s2,
                offset: o2,
            },
        ) if i1 == i2 => Some(GateOp::param_1q(
            a.kind,
            a.qubits[0],
            ParamExpr::Input {
                index: i1,
                scale: s1 + s2,
                offset: o1 + o2,
            },
        )),
        (
            ParamExpr::Weight {
                index: i1,
                scale: s1,
                offset: o1,
            },
            ParamExpr::Weight {
                index: i2,
                scale: s2,
                offset: o2,
            },
        ) if i1 == i2 => Some(GateOp::param_1q(
            a.kind,
            a.qubits[0],
            ParamExpr::Weight {
                index: i1,
                scale: s1 + s2,
                offset: o1 + o2,
            },
        )),
        _ => None,
    }
}

const MAX_FOLDED_GATES: usize = 1_000_000;

/// Global unitary folding for Zero-Noise Extrapolation (ZNE):
///   U -> U * (U^dagger * U)^((scale_factor - 1) / 2)
/// Preserves exact noiseless semantics while scaling gate depth & hardware noise by `scale_factor`.
pub fn fold_circuit_unitary(
    circuit: &CircuitSpec,
    scale_factor: usize,
) -> Result<CircuitSpec, BurgQCoreError> {
    circuit.validate()?;
    if scale_factor == 0 || scale_factor % 2 == 0 {
        return Err(BurgQCoreError::IncompatibleConfiguration(format!(
            "Unitary folding scale_factor must be a positive odd integer (1, 3, 5, ...), got {scale_factor}"
        )));
    }
    if scale_factor == 1 {
        return Ok(circuit.clone());
    }
    let folds = (scale_factor - 1) / 2;
    let total_gates = circuit
        .gates
        .len()
        .checked_mul(scale_factor)
        .filter(|&n| n <= MAX_FOLDED_GATES)
        .ok_or_else(|| {
            BurgQCoreError::IncompatibleConfiguration(format!(
                "Unitary folding scale_factor={scale_factor} exceeds maximum folded gate budget ({MAX_FOLDED_GATES})"
            ))
        })?;
    let mut folded_gates = Vec::with_capacity(total_gates);
    folded_gates.extend(circuit.gates.iter().cloned());

    let inverse_gates: Vec<GateOp> = circuit
        .gates
        .iter()
        .rev()
        .map(invert_gate)
        .collect();

    for _ in 0..folds {
        folded_gates.extend(inverse_gates.iter().cloned());
        folded_gates.extend(circuit.gates.iter().cloned());
    }

    let out = CircuitSpec {
        name: format!("{}_fold{scale_factor}", circuit.name),
        num_qubits: circuit.num_qubits,
        num_inputs: circuit.num_inputs,
        num_weights: circuit.num_weights,
        gates: folded_gates,
        observables: circuit.observables.clone(),
    };
    out.validate()?;
    Ok(out)
}

/// Fractional unitary folding for ZNE supporting arbitrary float `scale_factor >= 1.0` (e.g. `1.5`, `2.0`, `3.0`).
/// Fixes `BUG-31`: performs `k` full global folds plus local `g * g^-1 * g` folding on the tail gates.
pub fn fold_circuit_fractional(
    circuit: &CircuitSpec,
    scale_factor: f64,
) -> Result<CircuitSpec, BurgQCoreError> {
    circuit.validate()?;
    if !scale_factor.is_finite() || !(1.0..=MAX_FOLDED_GATES as f64).contains(&scale_factor) {
        return Err(BurgQCoreError::IncompatibleConfiguration(format!(
            "Fractional folding scale_factor must be finite and in [1.0, {MAX_FOLDED_GATES}], got {scale_factor}"
        )));
    }
    let full_folds = ((scale_factor - 1.0) / 2.0).floor() as usize;
    let rem_frac = (scale_factor - (1.0 + 2.0 * full_folds as f64)).clamp(0.0, 2.0) * 0.5;
    let n_gates = circuit.gates.len();
    let tail_count = ((rem_frac * n_gates as f64).round() as usize).min(n_gates);

    let total_gates = full_folds
        .checked_mul(2)
        .and_then(|v| v.checked_add(1))
        .and_then(|mult| n_gates.checked_mul(mult))
        .and_then(|base| tail_count.checked_mul(2).and_then(|t| base.checked_add(t)))
        .filter(|&n| n <= MAX_FOLDED_GATES)
        .ok_or_else(|| {
            BurgQCoreError::IncompatibleConfiguration(format!(
                "Fractional folding scale_factor={scale_factor} exceeds maximum folded gate budget ({MAX_FOLDED_GATES})"
            ))
        })?;
    let mut folded_gates = Vec::with_capacity(total_gates);
    let inverse_gates: Vec<GateOp> = circuit.gates.iter().rev().map(invert_gate).collect();

    // Base circuit with local folding on the last `tail_count` gates
    let split = n_gates.saturating_sub(tail_count);
    folded_gates.extend(circuit.gates[..split].iter().cloned());
    for g in &circuit.gates[split..] {
        folded_gates.push(g.clone());
        folded_gates.push(invert_gate(g));
        folded_gates.push(g.clone());
    }
    for _ in 0..full_folds {
        folded_gates.extend(inverse_gates.iter().cloned());
        folded_gates.extend(circuit.gates.iter().cloned());
    }
    let out = CircuitSpec {
        name: format!("{}_ffold{scale_factor:.2}", circuit.name),
        num_qubits: circuit.num_qubits,
        num_inputs: circuit.num_inputs,
        num_weights: circuit.num_weights,
        gates: folded_gates,
        observables: circuit.observables.clone(),
    };
    out.validate()?;
    Ok(out)
}

fn invert_gate(g: &GateOp) -> GateOp {
    let kind = match g.kind {
        GateKind::S => GateKind::Sdg,
        GateKind::Sdg => GateKind::S,
        GateKind::T => GateKind::Tdg,
        GateKind::Tdg => GateKind::T,
        other => other,
    };
    let param = g.param.map(|p| match p {
        ParamExpr::Constant(c) => ParamExpr::Constant(-c),
        ParamExpr::Input {
            index,
            scale,
            offset,
        } => ParamExpr::Input {
            index,
            scale: -scale,
            offset: -offset,
        },
        ParamExpr::Weight {
            index,
            scale,
            offset,
        } => ParamExpr::Weight {
            index,
            scale: -scale,
            offset: -offset,
        },
    });
    GateOp {
        kind,
        qubits: g.qubits.clone(),
        param,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burgq_core::Observable;

    #[test]
    fn test_optimization_cancels_and_merges() {
        let circuit = CircuitSpec {
            name: "opt_test".into(),
            num_qubits: 2,
            num_inputs: 1,
            num_weights: 1,
            gates: vec![
                GateOp::fixed_1q(GateKind::H, 0),
                GateOp::fixed_1q(GateKind::H, 0),
                GateOp::param_1q(GateKind::Ry, 0, ParamExpr::Constant(0.4)),
                GateOp::param_1q(GateKind::Ry, 0, ParamExpr::Constant(0.6)),
                GateOp::fixed_2q(GateKind::CNOT, 0, 1),
                GateOp::fixed_2q(GateKind::CNOT, 0, 1),
                GateOp::param_1q(GateKind::Rz, 1, ParamExpr::weight(0)),
                GateOp::param_1q(GateKind::Rz, 1, ParamExpr::weight(0)),
                GateOp::param_1q(GateKind::Rx, 0, ParamExpr::Constant(0.0)),
            ],
            observables: vec![Observable::pauli_z(0)],
        };
        let (opt, stats) = optimize_circuit(&circuit);
        assert_eq!(stats.original_gates, 9);
        assert_eq!(stats.cancelled_gates, 4);
        assert_eq!(stats.merged_rotations, 2);
        assert_eq!(stats.dropped_identity_rotations, 1);
        assert_eq!(opt.gates.len(), 2);
    }

    #[test]
    fn test_compatibility_rejects_adjoint_with_shots() {
        let c = CircuitSpec {
            name: "c".into(),
            num_qubits: 2,
            num_inputs: 0,
            num_weights: 1,
            gates: vec![GateOp::param_1q(GateKind::Ry, 0, ParamExpr::weight(0))],
            observables: vec![Observable::pauli_z(0)],
        };
        assert!(validate_compatibility(&c, "adjoint", Some(100), false, "rust_simulator", 24).is_err());
        assert!(validate_compatibility(&c, "adjoint", None, true, "rust_simulator", 24).is_err());
        assert!(validate_compatibility(&c, "adjoint", None, false, "qsharp", 24).is_err());
        assert!(validate_compatibility(&c, "parameter_shift", Some(100), false, "qsharp", 24).is_ok());
    }

    #[test]
    fn test_unitary_folding_counts_and_validation() {
        let c = CircuitSpec {
            name: "f".into(),
            num_qubits: 2,
            num_inputs: 1,
            num_weights: 1,
            gates: vec![
                GateOp::param_1q(GateKind::Ry, 0, ParamExpr::input(0)),
                GateOp::fixed_1q(GateKind::S, 0),
                GateOp::fixed_2q(GateKind::CNOT, 0, 1),
                GateOp::param_1q(GateKind::Rz, 1, ParamExpr::weight(0)),
            ],
            observables: vec![Observable::pauli_z(0)],
        };
        let f1 = fold_circuit_unitary(&c, 1).unwrap();
        assert_eq!(f1.gates.len(), 4);
        let f3 = fold_circuit_unitary(&c, 3).unwrap();
        assert_eq!(f3.gates.len(), 12);
        let f5 = fold_circuit_unitary(&c, 5).unwrap();
        assert_eq!(f5.gates.len(), 20);
        assert!(fold_circuit_unitary(&c, 2).is_err());
        assert!(fold_circuit_unitary(&c, 0).is_err());
        assert!(fold_circuit_fractional(&c, 1e100).is_err());
    }

    #[test]
    fn test_decompose_zyz_exact_su2_fidelity() {
        let cases: Vec<Vec<GateOp>> = vec![
            // H * T * H = Rx(pi/4) up to global phase
            vec![
                GateOp::fixed_1q(GateKind::H, 0),
                GateOp::fixed_1q(GateKind::T, 0),
                GateOp::fixed_1q(GateKind::H, 0),
            ],
            // Boundary |a| == 0 (X, Y)
            vec![
                GateOp::fixed_1q(GateKind::Z, 0),
                GateOp::fixed_1q(GateKind::X, 0),
                GateOp::fixed_1q(GateKind::Z, 0),
            ],
            // General 4-gate run
            vec![
                GateOp::fixed_1q(GateKind::S, 0),
                GateOp::fixed_1q(GateKind::H, 0),
                GateOp::fixed_1q(GateKind::T, 0),
                GateOp::param_1q(GateKind::Rx, 0, ParamExpr::Constant(0.73)),
            ],
        ];
        for seq in cases {
            let mut target = [[(1.0, 0.0), (0.0, 0.0)], [(0.0, 0.0), (1.0, 0.0)]];
            for g in &seq {
                target = u2_mul(const_gate_u2(g).unwrap(), target);
            }
            let decomp = decompose_zyz(target, 0);
            let mut recon = [[(1.0, 0.0), (0.0, 0.0)], [(0.0, 0.0), (1.0, 0.0)]];
            for g in &decomp {
                recon = u2_mul(const_gate_u2(g).unwrap(), recon);
            }
            // Check |Tr(target^H * recon)| / 2 == 1.0 (exact equality up to global phase)
            let mut tr = (0.0, 0.0);
            for (t_row, r_row) in target.iter().zip(recon.iter()) {
                for (&t_val, &r_val) in t_row.iter().zip(r_row.iter()) {
                    let t_conj = (t_val.0, -t_val.1);
                    tr = c_add(tr, c_mul(t_conj, r_val));
                }
            }
            let fidelity = 0.5 * c_abs(tr);
            assert!(
                (fidelity - 1.0).abs() < 1e-11,
                "ZYZ fidelity mismatch: {fidelity}"
            );
        }
    }
}
