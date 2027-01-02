use burgq_core::{BurgQCoreError, CircuitSpec, Pauli};

/// Convert a basis vector into integer codes expected by `qsharp/Measurements.qs`:
/// I=0, X=1, Y=2, Z=3.
pub fn build_qsharp_measurement_codes(basis: &[Pauli]) -> Vec<i64> {
    basis.iter().map(|p| p.code()).collect()
}

/// Aggregate raw Q# measurement shot results (each row is `Vec<u8>` with `0 => Zero (+1), 1 => One (-1)`)
/// into expectation values for every observable in `circuit` belonging to the given measurement basis.
pub fn aggregate_pauli_bitstrings(
    circuit: &CircuitSpec,
    member_indices: &[(usize, usize)],
    shots_bits: &[Vec<u8>],
) -> Result<Vec<(usize, f64)>, BurgQCoreError> {
    if shots_bits.is_empty() {
        return Ok(Vec::new());
    }
    let inv = 1.0 / shots_bits.len() as f64;
    let mut out = Vec::with_capacity(member_indices.len());
    for &(oi, ti) in member_indices {
        let obs = circuit.observables.get(oi).ok_or_else(|| {
            BurgQCoreError::IncompatibleConfiguration(format!(
                "Observable index {oi} out of bounds (num_observables={})",
                circuit.observables.len()
            ))
        })?;
        let term = obs.terms.get(ti).ok_or_else(|| {
            BurgQCoreError::IncompatibleConfiguration(format!(
                "Term index {ti} out of bounds for observable {oi} (num_terms={})",
                obs.terms.len()
            ))
        })?;
        let mut sum = 0.0;
        for row in shots_bits {
            let mut parity = 1.0;
            for &(q, _) in &term.ops {
                if let Some(&b) = row.get(q) {
                    if b != 0 {
                        parity = -parity;
                    }
                }
            }
            sum += parity;
        }
        out.push((oi, term.coeff * sum * inv));
    }
    Ok(out)
}
