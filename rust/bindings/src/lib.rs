use burgq_backends::{aggregate_pauli_bitstrings, validate_coupling_map};
use burgq_compiler::frontend::{parse_observable, parse_openqasm3};
use burgq_compiler::{
    build_circuit_template, emit_mlir, fold_circuit_fractional, fold_circuit_unitary,
    lower_to_openqasm3, lower_to_openqasm3_symbolic, lower_to_parametric_qir,
    lower_to_qsharp_qir_source, lower_to_qsharp_tape, optimize_circuit, route_circuit_sabre,
    validate_compatibility, BarrenPlateauRisk, BhirModule,
};
use burgq_clifford::{
    sample_clifford_measurements, sample_qec_syndromes, simulate_clifford_expectation,
};
use burgq_gpu::{
    execute_contiguous_sv_forward, execute_contiguous_sv_vjp, gpu_engine_info, MAX_GPU_QUBITS,
};
use burgq_core::{
    BurgQCoreError, CircuitSpec, ExecutionMetadata, GateKind, GateOp, GradientMethod, NoiseConfig,
    Observable, ParamExpr, Pauli, PauliTerm, MAX_CLIFFORD_QUBITS, MAX_DENSITY_MATRIX_QUBITS,
    MAX_MPS_QUBITS, MAX_SIMULATOR_QUBITS,
};
use burgq_graph::{HybridGraph, NodeKind};
use burgq_memory::{
    clear_expectation_cache, clear_thread_arena, memory_stats, reset_stats, set_memory_budget_bytes,
    topk_cosine_f32, HnswIndex,
};
use burgq_mps::{execute_mps_batch_forward, execute_mps_batch_vjp};
use burgq_runtime::{
    compute_fubini_study_block_metric, compute_fubini_study_metric, compute_jacobian,
    execute_batch_forward, execute_batch_vjp,
};
use burgq_scheduler::worker_count;
use burgq_serialization::{
    generate_ed25519_keypair, inspect_checkpoint_any, inspect_checkpoint_v2, load_checkpoint,
    load_checkpoint_v2, load_checkpoint_v3, quantize_ggml_f32, save_checkpoint, save_checkpoint_v2,
    save_checkpoint_v3,
};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};
use std::collections::BTreeMap;

fn to_py_err(e: BurgQCoreError) -> PyErr {
    match e {
        BurgQCoreError::IntegrityError(_) | BurgQCoreError::IoError(_) => {
            PyRuntimeError::new_err(e.to_string())
        }
        _ => PyValueError::new_err(e.to_string()),
    }
}

fn parse_gradient_method(
    method: &str,
    epsilon: f64,
    perturbation: f64,
    spsa_samples: usize,
) -> PyResult<GradientMethod> {
    let gm = match method.to_ascii_lowercase().as_str() {
        "adjoint" => GradientMethod::Adjoint,
        "parameter_shift" | "param_shift" => GradientMethod::ParameterShift,
        "finite_diff" | "finite_difference" => GradientMethod::FiniteDiff { epsilon },
        "spsa" => GradientMethod::Spsa {
            perturbation,
            num_samples: spsa_samples,
        },
        other => {
            return Err(PyValueError::new_err(format!(
                "Unknown gradient method '{other}'. Expected: adjoint, parameter_shift, finite_diff, spsa"
            )));
        }
    };
    gm.validate().map_err(to_py_err)?;
    Ok(gm)
}

fn parse_pauli_basis(basis: Option<Vec<String>>) -> PyResult<Option<Vec<Pauli>>> {
    match basis {
        None => Ok(None),
        Some(list) => {
            let mut out = Vec::with_capacity(list.len());
            for s in list {
                let c = s
                    .chars()
                    .next()
                    .ok_or_else(|| PyValueError::new_err("Empty Pauli string in basis"))?;
                out.push(Pauli::from_char(c).map_err(to_py_err)?);
            }
            Ok(Some(out))
        }
    }
}

#[pyclass(name = "NoiseConfig")]
#[derive(Clone)]
pub struct PyNoiseConfig {
    pub inner: NoiseConfig,
}

#[pymethods]
impl PyNoiseConfig {
    #[new]
    #[pyo3(signature = (depolarizing_1q=0.0, depolarizing_2q=0.0, phase_damping=0.0, amplitude_damping=0.0, readout_error=0.0))]
    fn new(
        depolarizing_1q: f64,
        depolarizing_2q: f64,
        phase_damping: f64,
        amplitude_damping: f64,
        readout_error: f64,
    ) -> PyResult<Self> {
        let inner = NoiseConfig {
            depolarizing_1q,
            depolarizing_2q,
            phase_damping,
            amplitude_damping,
            readout_error,
        };
        inner.validate().map_err(to_py_err)?;
        Ok(Self { inner })
    }

    #[getter]
    fn depolarizing_1q(&self) -> f64 { self.inner.depolarizing_1q }
    #[getter]
    fn depolarizing_2q(&self) -> f64 { self.inner.depolarizing_2q }
    #[getter]
    fn phase_damping(&self) -> f64 { self.inner.phase_damping }
    #[getter]
    fn amplitude_damping(&self) -> f64 { self.inner.amplitude_damping }
    #[getter]
    fn readout_error(&self) -> f64 { self.inner.readout_error }
    #[getter]
    fn is_active(&self) -> bool { self.inner.is_active() }

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("depolarizing_1q", self.inner.depolarizing_1q)?;
        d.set_item("depolarizing_2q", self.inner.depolarizing_2q)?;
        d.set_item("phase_damping", self.inner.phase_damping)?;
        d.set_item("amplitude_damping", self.inner.amplitude_damping)?;
        d.set_item("readout_error", self.inner.readout_error)?;
        Ok(d)
    }
}

#[pyclass(name = "ExecutionMetadata")]
#[derive(Clone)]
pub struct PyExecutionMetadata {
    pub inner: ExecutionMetadata,
}

#[pymethods]
impl PyExecutionMetadata {
    #[getter]
    fn forward_circuits(&self) -> usize { self.inner.forward_circuits }
    #[getter]
    fn backward_circuits(&self) -> usize { self.inner.backward_circuits }
    #[getter]
    fn total_shots(&self) -> usize { self.inner.total_shots }
    #[getter]
    fn circuit_depth(&self) -> usize { self.inner.circuit_depth }
    #[getter]
    fn two_qubit_gates(&self) -> usize { self.inner.two_qubit_gates }
    #[getter]
    fn execution_time_us(&self) -> u64 { self.inner.execution_time_us }
    #[getter]
    fn noise_active(&self) -> bool { self.inner.noise_active }
    #[getter]
    fn qwc_groups(&self) -> usize { self.inner.qwc_groups }

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("forward_circuits", self.inner.forward_circuits)?;
        d.set_item("backward_circuits", self.inner.backward_circuits)?;
        d.set_item("total_shots", self.inner.total_shots)?;
        d.set_item("circuit_depth", self.inner.circuit_depth)?;
        d.set_item("two_qubit_gates", self.inner.two_qubit_gates)?;
        d.set_item("execution_time_us", self.inner.execution_time_us)?;
        d.set_item("noise_active", self.inner.noise_active)?;
        d.set_item("qwc_groups", self.inner.qwc_groups)?;
        Ok(d)
    }
}

#[pyclass(name = "CircuitSpec")]
#[derive(Clone)]
pub struct PyCircuitSpec {
    pub inner: CircuitSpec,
}

#[pymethods]
impl PyCircuitSpec {
    #[staticmethod]
    #[pyo3(signature = (template, num_qubits, n_layers=2, encoding="angle_ry", entangler="linear", observable_specs=None))]
    fn from_template(
        template: &str,
        num_qubits: usize,
        n_layers: usize,
        encoding: &str,
        entangler: &str,
        observable_specs: Option<Vec<String>>,
    ) -> PyResult<Self> {
        let obs = match observable_specs {
            Some(specs) => {
                let mut parsed = Vec::with_capacity(specs.len());
                for s in specs {
                    parsed.push(parse_observable(&s).map_err(to_py_err)?);
                }
                Some(parsed)
            }
            None => None,
        };
        let inner = build_circuit_template(template, num_qubits, n_layers, encoding, entangler, obs)
            .map_err(to_py_err)?;
        Ok(Self { inner })
    }

    #[new]
    #[pyo3(signature = (name, num_qubits, num_inputs, num_weights))]
    fn new(name: String, num_qubits: usize, num_inputs: usize, num_weights: usize) -> PyResult<Self> {
        if num_qubits == 0 || num_qubits > MAX_CLIFFORD_QUBITS {
            return Err(to_py_err(BurgQCoreError::InvalidQubitCount(num_qubits)));
        }
        Ok(Self {
            inner: CircuitSpec {
                name,
                num_qubits,
                num_inputs,
                num_weights,
                gates: Vec::new(),
                observables: Vec::new(),
            },
        })
    }

    #[pyo3(signature = (kind, qubits, param_kind=None, param_index=0, scale=1.0, offset=0.0, constant=0.0))]
    #[allow(clippy::too_many_arguments)]
    fn add_gate(
        &mut self,
        kind: &str,
        qubits: Vec<usize>,
        param_kind: Option<&str>,
        param_index: usize,
        scale: f64,
        offset: f64,
        constant: f64,
    ) -> PyResult<()> {
        let gk = GateKind::from_name(kind).map_err(to_py_err)?;
        let param = match param_kind.map(|s| s.to_ascii_lowercase()) {
            None => None,
            Some(ref k) if k == "constant" || k == "const" => Some(ParamExpr::Constant(constant)),
            Some(ref k) if k == "input" => Some(ParamExpr::Input {
                index: param_index,
                scale,
                offset,
            }),
            Some(ref k) if k == "weight" => Some(ParamExpr::Weight {
                index: param_index,
                scale,
                offset,
            }),
            Some(other) => {
                return Err(PyValueError::new_err(format!(
                    "Unknown param_kind '{other}'. Expected None, 'constant', 'input', or 'weight'"
                )));
            }
        };
        let gate = GateOp {
            kind: gk,
            qubits,
            param,
        };
        gate.validate(self.inner.num_qubits, self.inner.num_inputs, self.inner.num_weights)
            .map_err(to_py_err)?;
        self.inner.gates.push(gate);
        Ok(())
    }

    fn add_observable(&mut self, spec: &str) -> PyResult<()> {
        let obs = parse_observable(spec).map_err(to_py_err)?;
        for t in &obs.terms {
            if !t.coeff.is_finite() {
                return Err(to_py_err(BurgQCoreError::NonFiniteValue {
                    context: format!("observable '{}' coefficient", obs.name),
                }));
            }
            for &(q, _) in &t.ops {
                if q >= self.inner.num_qubits {
                    return Err(to_py_err(BurgQCoreError::QubitOutOfBounds {
                        index: q,
                        num_qubits: self.inner.num_qubits,
                    }));
                }
            }
        }
        self.inner.observables.push(obs);
        Ok(())
    }

    fn add_observable_terms(&mut self, name: String, terms: Vec<(f64, Vec<(usize, String)>)>) -> PyResult<()> {
        let mut parsed = Vec::with_capacity(terms.len());
        for (coeff, ops) in terms {
            if !coeff.is_finite() {
                return Err(to_py_err(BurgQCoreError::NonFiniteValue {
                    context: format!("observable '{name}' coefficient"),
                }));
            }
            let mut p_ops = Vec::with_capacity(ops.len());
            let mut seen = std::collections::BTreeSet::new();
            for (q, ps) in ops {
                if q >= self.inner.num_qubits {
                    return Err(to_py_err(BurgQCoreError::QubitOutOfBounds {
                        index: q,
                        num_qubits: self.inner.num_qubits,
                    }));
                }
                let c = ps.chars().next().ok_or_else(|| PyValueError::new_err("Empty Pauli"))?;
                let p = Pauli::from_char(c).map_err(to_py_err)?;
                if p != Pauli::I && !seen.insert(q) {
                    return Err(to_py_err(BurgQCoreError::IncompatibleConfiguration(format!(
                        "Observable '{name}' contains duplicate Pauli operator on qubit {q}"
                    ))));
                }
                p_ops.push((q, p));
            }
            parsed.push(PauliTerm::new(coeff, p_ops));
        }
        self.inner.observables.push(Observable { name, terms: parsed });
        Ok(())
    }

    #[getter]
    fn name(&self) -> &str { &self.inner.name }
    #[getter]
    fn num_qubits(&self) -> usize { self.inner.num_qubits }
    #[getter]
    fn num_inputs(&self) -> usize { self.inner.num_inputs }
    #[getter]
    fn num_weights(&self) -> usize { self.inner.num_weights }
    #[getter]
    fn num_gates(&self) -> usize { self.inner.gates.len() }
    #[getter]
    fn num_observables(&self) -> usize { self.inner.observables.len() }
    #[getter]
    fn depth(&self) -> usize { self.inner.depth() }
    #[getter]
    fn two_qubit_gates(&self) -> usize { self.inner.two_qubit_gate_count() }

    fn observable_names(&self) -> Vec<String> {
        self.inner.observables.iter().map(|o| o.name.clone()).collect()
    }

    fn qwc_groups<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let groups = self.inner.qwc_measurement_groups();
        let mut out = Vec::with_capacity(groups.len());
        for (basis, members) in groups {
            let d = PyDict::new(py);
            let b_str: Vec<String> = basis.iter().map(|p| p.as_char().to_string()).collect();
            let b_codes: Vec<i64> = basis.iter().map(|p| p.code()).collect();
            d.set_item("basis", b_str)?;
            d.set_item("basis_codes", b_codes)?;
            d.set_item("members", members)?;
            out.push(d);
        }
        Ok(out)
    }

    fn gates_as_dicts<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let mut out = Vec::with_capacity(self.inner.gates.len());
        for g in &self.inner.gates {
            let d = PyDict::new(py);
            d.set_item("kind", g.kind.name())?;
            d.set_item("opcode", g.kind.opcode())?;
            d.set_item("qubits", g.qubits.clone())?;
            match g.param {
                None => d.set_item("param", py.None())?,
                Some(ParamExpr::Constant(c)) => {
                    let pd = PyDict::new(py);
                    pd.set_item("type", "constant")?;
                    pd.set_item("value", c)?;
                    d.set_item("param", pd)?;
                }
                Some(ParamExpr::Input { index, scale, offset }) => {
                    let pd = PyDict::new(py);
                    pd.set_item("type", "input")?;
                    pd.set_item("index", index)?;
                    pd.set_item("scale", scale)?;
                    pd.set_item("offset", offset)?;
                    d.set_item("param", pd)?;
                }
                Some(ParamExpr::Weight { index, scale, offset }) => {
                    let pd = PyDict::new(py);
                    pd.set_item("type", "weight")?;
                    pd.set_item("index", index)?;
                    pd.set_item("scale", scale)?;
                    pd.set_item("offset", offset)?;
                    d.set_item("param", pd)?;
                }
            }
            out.push(d);
        }
        Ok(out)
    }

    fn observables_as_dicts<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let mut out = Vec::with_capacity(self.inner.observables.len());
        for o in &self.inner.observables {
            let d = PyDict::new(py);
            d.set_item("name", &o.name)?;
            let mut terms = Vec::with_capacity(o.terms.len());
            for t in &o.terms {
                let td = PyDict::new(py);
                td.set_item("coeff", t.coeff)?;
                let ops: Vec<(usize, String)> =
                    t.ops.iter().map(|(q, p)| (*q, p.as_char().to_string())).collect();
                td.set_item("ops", ops)?;
                terms.push(td);
            }
            d.set_item("terms", terms)?;
            out.push(d);
        }
        Ok(out)
    }

    fn optimize(&self) -> (PyCircuitSpec, String) {
        let (opt, stats) = optimize_circuit(&self.inner);
        let stats_json = serde_json::to_string(&stats).unwrap_or_else(|_| "{}".into());
        (PyCircuitSpec { inner: opt }, stats_json)
    }

    fn fold(&self, scale_factor: usize) -> PyResult<PyCircuitSpec> {
        let folded = fold_circuit_unitary(&self.inner, scale_factor).map_err(to_py_err)?;
        Ok(PyCircuitSpec { inner: folded })
    }

    fn fold_fractional(&self, scale_factor: f64) -> PyResult<PyCircuitSpec> {
        let folded = fold_circuit_fractional(&self.inner, scale_factor).map_err(to_py_err)?;
        Ok(PyCircuitSpec { inner: folded })
    }

    #[staticmethod]
    fn from_openqasm3(source: &str) -> PyResult<Self> {
        let inner = parse_openqasm3(source).map_err(to_py_err)?;
        Ok(Self { inner })
    }

    fn validate_for<'py>(
        &self,
        py: Python<'py>,
        gradient_method: &str,
        shots: Option<usize>,
        has_noise: bool,
        backend_kind: &str,
        max_qubits: usize,
    ) -> PyResult<Bound<'py, PyDict>> {
        let report = validate_compatibility(
            &self.inner,
            gradient_method,
            shots,
            has_noise,
            backend_kind,
            max_qubits,
        )
        .map_err(to_py_err)?;
        let d = PyDict::new(py);
        d.set_item("compatible", report.compatible)?;
        d.set_item("circuit_depth", report.circuit_depth)?;
        d.set_item("one_qubit_gates", report.one_qubit_gates)?;
        d.set_item("two_qubit_gates", report.two_qubit_gates)?;
        d.set_item("total_gates", report.total_gates)?;
        d.set_item("num_observables", report.num_observables)?;
        d.set_item("max_observable_locality", report.max_observable_locality)?;
        d.set_item("qwc_groups", report.qwc_groups)?;
        d.set_item("interaction_pairs", report.interaction_pairs)?;
        let risk = match report.barren_plateau_risk {
            BarrenPlateauRisk::Low => "low",
            BarrenPlateauRisk::Moderate => "moderate",
            BarrenPlateauRisk::High => "high",
        };
        d.set_item("barren_plateau_risk", risk)?;
        d.set_item("warnings", report.warnings)?;
        Ok(d)
    }

    fn to_json(&self) -> PyResult<String> {
        serde_json::to_string_pretty(&self.inner)
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    #[staticmethod]
    fn from_json(data: &str) -> PyResult<Self> {
        let inner: CircuitSpec =
            serde_json::from_str(data).map_err(|e| PyValueError::new_err(e.to_string()))?;
        inner.validate().map_err(to_py_err)?;
        Ok(Self { inner })
    }

    fn to_bhir_json(&self, gradient_method: &str, backend: &str) -> String {
        BhirModule::from_circuit(self.inner.clone(), gradient_method, backend).to_json()
    }

    fn to_mlir(&self, gradient_method: &str, backend: &str) -> String {
        let module = BhirModule::from_circuit(self.inner.clone(), gradient_method, backend);
        emit_mlir(&module)
    }

    #[pyo3(signature = (inputs, weights, measure_basis=None))]
    fn to_openqasm3(
        &self,
        inputs: Vec<f64>,
        weights: Vec<f64>,
        measure_basis: Option<Vec<String>>,
    ) -> PyResult<String> {
        let basis = parse_pauli_basis(measure_basis)?;
        lower_to_openqasm3(&self.inner, &inputs, &weights, basis.as_deref()).map_err(to_py_err)
    }

    fn to_qsharp_tape<'py>(
        &self,
        py: Python<'py>,
        inputs: Vec<f64>,
        weights: Vec<f64>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let payload = lower_to_qsharp_tape(&self.inner, &inputs, &weights).map_err(to_py_err)?;
        let d = PyDict::new(py);
        d.set_item("num_qubits", payload.num_qubits)?;
        d.set_item("gate_codes", payload.gate_codes)?;
        d.set_item("q0s", payload.q0s)?;
        d.set_item("q1s", payload.q1s)?;
        d.set_item("angles", payload.angles)?;
        Ok(d)
    }

    #[pyo3(signature = (inputs, weights, measure_basis=None))]
    fn to_qsharp_qir_source(
        &self,
        inputs: Vec<f64>,
        weights: Vec<f64>,
        measure_basis: Option<Vec<String>>,
    ) -> PyResult<String> {
        let basis = parse_pauli_basis(measure_basis)?;
        lower_to_qsharp_qir_source(&self.inner, &inputs, &weights, basis.as_deref())
            .map_err(to_py_err)
    }

    #[pyo3(signature = (measure_basis=None))]
    fn to_openqasm3_symbolic(&self, measure_basis: Option<Vec<String>>) -> PyResult<String> {
        let basis = parse_pauli_basis(measure_basis)?;
        lower_to_openqasm3_symbolic(&self.inner, basis.as_deref()).map_err(to_py_err)
    }

    #[pyo3(signature = (measure_basis=None))]
    fn to_parametric_qir(&self, measure_basis: Option<Vec<String>>) -> PyResult<String> {
        let basis = parse_pauli_basis(measure_basis)?;
        lower_to_parametric_qir(&self.inner, basis.as_deref()).map_err(to_py_err)
    }

    fn route_sabre(
        &self,
        num_physical_qubits: usize,
        coupling_map: Vec<(usize, usize)>,
    ) -> PyResult<(PyCircuitSpec, Vec<usize>)> {
        let (routed, layout) = route_circuit_sabre(&self.inner, num_physical_qubits, &coupling_map)
            .map_err(to_py_err)?;
        Ok((PyCircuitSpec { inner: routed }, layout))
    }

    fn check_coupling_map(&self, coupling_map: Vec<(usize, usize)>) -> PyResult<Vec<(usize, usize)>> {
        validate_coupling_map(&self.inner, &coupling_map).map_err(to_py_err)
    }
}

#[pyclass(name = "HybridGraph")]
#[derive(Clone)]
pub struct PyHybridGraph {
    inner: HybridGraph,
}

#[pymethods]
impl PyHybridGraph {
    #[new]
    fn new(name: String) -> Self {
        Self {
            inner: HybridGraph::new(name),
        }
    }

    fn add_input_node(&mut self, name: String, shape: Vec<isize>) -> usize {
        self.inner.add_node(name, NodeKind::Input { shape })
    }

    fn add_linear_node(&mut self, name: String, in_features: usize, out_features: usize, bias: bool) -> usize {
        self.inner.add_node(
            name,
            NodeKind::ClassicalLinear {
                in_features,
                out_features,
                bias,
            },
        )
    }

    fn add_custom_classical_node(&mut self, name: String, module_type: String, num_params: usize, output_shape: Vec<isize>) -> usize {
        self.inner.add_node(
            name,
            NodeKind::ClassicalCustom {
                module_type,
                num_params,
                output_shape,
            },
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn add_quantum_node(
        &mut self,
        name: String,
        circuit_name: String,
        num_qubits: usize,
        num_inputs: usize,
        num_weights: usize,
        num_observables: usize,
    ) -> usize {
        self.inner.add_node(
            name,
            NodeKind::QuantumKernel {
                circuit_name,
                num_qubits,
                num_inputs,
                num_weights,
                num_observables,
            },
        )
    }

    fn add_output_node(&mut self, name: String) -> usize {
        self.inner.add_node(name, NodeKind::Output)
    }

    fn add_edge(&mut self, src: usize, dst: usize, shape: Vec<isize>) -> PyResult<()> {
        self.inner.add_edge(src, dst, shape).map_err(to_py_err)
    }

    fn topological_order(&self) -> PyResult<Vec<usize>> {
        self.inner.topological_order().map_err(to_py_err)
    }

    fn validate_shapes(&self) -> PyResult<()> {
        self.inner.validate_shapes().map_err(to_py_err)
    }

    fn parameter_summary<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let s = self.inner.parameter_summary();
        let d = PyDict::new(py);
        d.set_item("classical_params", s.classical_params)?;
        d.set_item("quantum_params", s.quantum_params)?;
        d.set_item("total_params", s.total_params)?;
        d.set_item("quantum_nodes", s.quantum_nodes)?;
        d.set_item("classical_nodes", s.classical_nodes)?;
        Ok(d)
    }

    fn to_json(&self) -> String {
        serde_json::to_string_pretty(&self.inner).unwrap_or_else(|_| "{}".into())
    }
}

fn decode_f64_le(bytes: &[u8], label: &str) -> PyResult<Vec<f64>> {
    if bytes.len() % 8 != 0 {
        return Err(PyValueError::new_err(format!(
            "{label} byte length ({}) must be a multiple of 8",
            bytes.len()
        )));
    }
    let mut out = Vec::with_capacity(bytes.len() / 8);
    for chunk in bytes.chunks_exact(8) {
        let arr: [u8; 8] = chunk.try_into().unwrap();
        out.push(f64::from_le_bytes(arr));
    }
    Ok(out)
}

fn encode_f64_le(vals: &[f64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 8);
    for v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

#[pyfunction]
#[pyo3(signature = (circuit, batch_inputs, weights, shots=None, noise=None, seed=42))]
fn run_batch_forward(
    py: Python<'_>,
    circuit: &PyCircuitSpec,
    batch_inputs: Vec<Vec<f64>>,
    weights: Vec<f64>,
    shots: Option<usize>,
    noise: Option<&PyNoiseConfig>,
    seed: u64,
) -> PyResult<(Vec<Vec<f64>>, PyExecutionMetadata)> {
    let c = circuit.inner.clone();
    let n = noise.map(|nc| nc.inner);
    let (res, meta) = py
        .allow_threads(|| execute_batch_forward(&c, &batch_inputs, &weights, shots, n.as_ref(), seed))
        .map_err(to_py_err)?;
    Ok((res, PyExecutionMetadata { inner: meta }))
}

#[pyfunction]
#[pyo3(signature = (circuit, inputs_bytes, batch_size, weights_bytes, shots=None, noise=None, seed=42))]
#[allow(clippy::too_many_arguments)]
fn run_batch_forward_bytes<'py>(
    py: Python<'py>,
    circuit: &PyCircuitSpec,
    inputs_bytes: &[u8],
    batch_size: usize,
    weights_bytes: &[u8],
    shots: Option<usize>,
    noise: Option<&PyNoiseConfig>,
    seed: u64,
) -> PyResult<(Bound<'py, PyBytes>, PyExecutionMetadata)> {
    let flat_x = decode_f64_le(inputs_bytes, "inputs_bytes")?;
    let weights = decode_f64_le(weights_bytes, "weights_bytes")?;
    if batch_size > 1_000_000 {
        return Err(PyValueError::new_err("batch_size exceeds maximum limit (1_000_000)"));
    }
    let n_in = circuit.inner.num_inputs;
    let expected_x = batch_size
        .checked_mul(n_in)
        .ok_or_else(|| PyValueError::new_err("batch_size * num_inputs overflow"))?;
    if expected_x != flat_x.len() {
        return Err(PyValueError::new_err(format!(
            "inputs_bytes len {} != batch_size ({batch_size}) * num_inputs ({n_in})",
            flat_x.len()
        )));
    }
    let batch_inputs: Vec<Vec<f64>> = if n_in == 0 {
        vec![Vec::new(); batch_size]
    } else {
        flat_x.chunks_exact(n_in).map(|s| s.to_vec()).collect()
    };
    let c = circuit.inner.clone();
    let n = noise.map(|nc| nc.inner);
    let (res, meta) = py
        .allow_threads(|| execute_batch_forward(&c, &batch_inputs, &weights, shots, n.as_ref(), seed))
        .map_err(to_py_err)?;
    let out_bytes = batch_size
        .checked_mul(c.observables.len())
        .and_then(|v| v.checked_mul(8))
        .ok_or_else(|| PyValueError::new_err("output buffer size overflow"))?;
    let mut flat_out = Vec::with_capacity(out_bytes);
    for row in &res {
        for v in row {
            flat_out.extend_from_slice(&v.to_le_bytes());
        }
    }
    Ok((PyBytes::new(py, &flat_out), PyExecutionMetadata { inner: meta }))
}

type PyVjpResult = (Vec<f64>, Option<Vec<Vec<f64>>>, PyExecutionMetadata);
type PyVjpBytesResult<'py> = (Bound<'py, PyBytes>, Option<Bound<'py, PyBytes>>, PyExecutionMetadata);
type PyJacobianResult = (Vec<Vec<f64>>, Vec<Vec<f64>>, PyExecutionMetadata);

#[pyfunction]
#[pyo3(signature = (circuit, batch_inputs, weights, grad_outputs, method="adjoint", compute_input_grad=true, shots=None, noise=None, seed=42, epsilon=1e-6, perturbation=0.05, spsa_samples=4))]
#[allow(clippy::too_many_arguments)]
fn run_batch_vjp(
    py: Python<'_>,
    circuit: &PyCircuitSpec,
    batch_inputs: Vec<Vec<f64>>,
    weights: Vec<f64>,
    grad_outputs: Vec<Vec<f64>>,
    method: &str,
    compute_input_grad: bool,
    shots: Option<usize>,
    noise: Option<&PyNoiseConfig>,
    seed: u64,
    epsilon: f64,
    perturbation: f64,
    spsa_samples: usize,
) -> PyResult<PyVjpResult> {
    let gm = parse_gradient_method(method, epsilon, perturbation, spsa_samples)?;
    let c = circuit.inner.clone();
    let n = noise.map(|nc| nc.inner);
    let (gw, gx, meta) = py
        .allow_threads(|| {
            execute_batch_vjp(
                &c,
                &batch_inputs,
                &weights,
                &grad_outputs,
                gm,
                compute_input_grad,
                shots,
                n.as_ref(),
                seed,
            )
        })
        .map_err(to_py_err)?;
    Ok((gw, gx, PyExecutionMetadata { inner: meta }))
}

#[pyfunction]
#[pyo3(signature = (circuit, inputs_bytes, batch_size, weights_bytes, grad_out_bytes, method="adjoint", compute_input_grad=true, shots=None, noise=None, seed=42, epsilon=1e-6, perturbation=0.05, spsa_samples=4))]
#[allow(clippy::too_many_arguments)]
fn run_batch_vjp_bytes<'py>(
    py: Python<'py>,
    circuit: &PyCircuitSpec,
    inputs_bytes: &[u8],
    batch_size: usize,
    weights_bytes: &[u8],
    grad_out_bytes: &[u8],
    method: &str,
    compute_input_grad: bool,
    shots: Option<usize>,
    noise: Option<&PyNoiseConfig>,
    seed: u64,
    epsilon: f64,
    perturbation: f64,
    spsa_samples: usize,
) -> PyResult<PyVjpBytesResult<'py>> {
    let gm = parse_gradient_method(method, epsilon, perturbation, spsa_samples)?;
    let flat_x = decode_f64_le(inputs_bytes, "inputs_bytes")?;
    let weights = decode_f64_le(weights_bytes, "weights_bytes")?;
    let flat_go = decode_f64_le(grad_out_bytes, "grad_out_bytes")?;
    if batch_size > 1_000_000 {
        return Err(PyValueError::new_err("batch_size exceeds maximum limit (1_000_000)"));
    }
    let n_in = circuit.inner.num_inputs;
    let n_obs = circuit.inner.observables.len();
    let expected_x = batch_size
        .checked_mul(n_in)
        .ok_or_else(|| PyValueError::new_err("batch_size * num_inputs overflow"))?;
    let expected_go = batch_size
        .checked_mul(n_obs)
        .ok_or_else(|| PyValueError::new_err("batch_size * num_observables overflow"))?;
    if expected_x != flat_x.len() || expected_go != flat_go.len() {
        return Err(PyValueError::new_err("Flat buffer shape mismatch in run_batch_vjp_bytes"));
    }
    let batch_inputs: Vec<Vec<f64>> = if n_in == 0 {
        vec![Vec::new(); batch_size]
    } else {
        flat_x.chunks_exact(n_in).map(|s| s.to_vec()).collect()
    };
    let grad_outputs: Vec<Vec<f64>> = if n_obs == 0 {
        vec![Vec::new(); batch_size]
    } else {
        flat_go.chunks_exact(n_obs).map(|s| s.to_vec()).collect()
    };
    let c = circuit.inner.clone();
    let n = noise.map(|nc| nc.inner);
    let (gw, gx, meta) = py
        .allow_threads(|| {
            execute_batch_vjp(
                &c,
                &batch_inputs,
                &weights,
                &grad_outputs,
                gm,
                compute_input_grad,
                shots,
                n.as_ref(),
                seed,
            )
        })
        .map_err(to_py_err)?;
    let gw_bytes = PyBytes::new(py, &encode_f64_le(&gw));
    let gx_bytes = match gx {
        Some(rows) => {
            let cap = batch_size
                .checked_mul(n_in)
                .and_then(|v| v.checked_mul(8))
                .ok_or_else(|| PyValueError::new_err("grad_x buffer size overflow"))?;
            let mut flat = Vec::with_capacity(cap);
            for row in &rows {
                for v in row {
                    flat.extend_from_slice(&v.to_le_bytes());
                }
            }
            Some(PyBytes::new(py, &flat))
        }
        None => None,
    };
    Ok((gw_bytes, gx_bytes, PyExecutionMetadata { inner: meta }))
}

#[pyfunction]
#[pyo3(signature = (circuit, batch_inputs, weights, max_bond_dim=32, cutoff=1e-10))]
fn run_mps_forward(
    py: Python<'_>,
    circuit: &PyCircuitSpec,
    batch_inputs: Vec<Vec<f64>>,
    weights: Vec<f64>,
    max_bond_dim: usize,
    cutoff: f64,
) -> PyResult<(Vec<Vec<f64>>, PyExecutionMetadata)> {
    let c = circuit.inner.clone();
    let (res, meta) = py
        .allow_threads(|| execute_mps_batch_forward(&c, &batch_inputs, &weights, max_bond_dim, cutoff))
        .map_err(to_py_err)?;
    Ok((res, PyExecutionMetadata { inner: meta }))
}

#[pyfunction]
#[pyo3(signature = (circuit, batch_inputs, weights, grad_outputs, compute_input_grad=true, max_bond_dim=32, cutoff=1e-10, seed=42, method="parameter_shift", epsilon=1e-6, perturbation=0.05, spsa_samples=4))]
#[allow(clippy::too_many_arguments)]
fn run_mps_vjp(
    py: Python<'_>,
    circuit: &PyCircuitSpec,
    batch_inputs: Vec<Vec<f64>>,
    weights: Vec<f64>,
    grad_outputs: Vec<Vec<f64>>,
    compute_input_grad: bool,
    max_bond_dim: usize,
    cutoff: f64,
    seed: u64,
    method: &str,
    epsilon: f64,
    perturbation: f64,
    spsa_samples: usize,
) -> PyResult<PyVjpResult> {
    let gm = parse_gradient_method(method, epsilon, perturbation, spsa_samples)?;
    let c = circuit.inner.clone();
    let (gw, gx, meta) = py
        .allow_threads(|| {
            execute_mps_batch_vjp(
                &c,
                &batch_inputs,
                &weights,
                &grad_outputs,
                gm,
                compute_input_grad,
                max_bond_dim,
                cutoff,
                seed,
            )
        })
        .map_err(to_py_err)?;
    Ok((gw, gx, PyExecutionMetadata { inner: meta }))
}

#[pyfunction]
#[pyo3(signature = (circuit, inputs, weights, method="adjoint", shots=None, noise=None, seed=42, epsilon=1e-6, perturbation=0.05, spsa_samples=4))]
#[allow(clippy::too_many_arguments)]
fn run_jacobian(
    py: Python<'_>,
    circuit: &PyCircuitSpec,
    inputs: Vec<f64>,
    weights: Vec<f64>,
    method: &str,
    shots: Option<usize>,
    noise: Option<&PyNoiseConfig>,
    seed: u64,
    epsilon: f64,
    perturbation: f64,
    spsa_samples: usize,
) -> PyResult<PyJacobianResult> {
    let gm = parse_gradient_method(method, epsilon, perturbation, spsa_samples)?;
    let c = circuit.inner.clone();
    let n = noise.map(|nc| nc.inner);
    let (jw, jx, meta) = py
        .allow_threads(|| compute_jacobian(&c, &inputs, &weights, gm, shots, n.as_ref(), seed))
        .map_err(to_py_err)?;
    Ok((jw, jx, PyExecutionMetadata { inner: meta }))
}

#[pyfunction]
fn aggregate_qsharp_shots(
    circuit: &PyCircuitSpec,
    member_indices: Vec<(usize, usize)>,
    shots_bits: Vec<Vec<u8>>,
) -> PyResult<Vec<(usize, f64)>> {
    aggregate_pauli_bitstrings(&circuit.inner, &member_indices, &shots_bits).map_err(to_py_err)
}

#[pyfunction]
fn save_verified_checkpoint(
    path: String,
    metadata_json: String,
    buffers: BTreeMap<String, Vec<u8>>,
) -> PyResult<String> {
    save_checkpoint(path, &metadata_json, &buffers).map_err(to_py_err)
}

#[pyfunction]
fn load_verified_checkpoint<'py>(
    py: Python<'py>,
    path: String,
) -> PyResult<(String, Bound<'py, PyDict>, String)> {
    let (meta, buffers, digest) = load_checkpoint(path).map_err(to_py_err)?;
    let d = PyDict::new(py);
    for (k, v) in buffers {
        d.set_item(k, PyBytes::new(py, &v))?;
    }
    Ok((meta, d, digest))
}

#[pyfunction]
fn save_verified_checkpoint_v2(
    py: Python<'_>,
    path: String,
    header_json: String,
    data_region: &[u8],
) -> PyResult<String> {
    let bytes = data_region.to_vec();
    py.allow_threads(|| save_checkpoint_v2(path, &header_json, &bytes))
        .map_err(to_py_err)
}

#[pyfunction]
#[pyo3(signature = (path, verify_hash=true))]
fn inspect_verified_checkpoint_v2(
    py: Python<'_>,
    path: String,
    verify_hash: bool,
) -> PyResult<(String, String, String, u64)> {
    py.allow_threads(|| inspect_checkpoint_v2(path, verify_hash))
        .map_err(to_py_err)
}

#[pyfunction]
fn load_verified_checkpoint_v2<'py>(
    py: Python<'py>,
    path: String,
) -> PyResult<(String, Bound<'py, PyBytes>, String)> {
    let (header, data, digest) = py
        .allow_threads(|| load_checkpoint_v2(path))
        .map_err(to_py_err)?;
    Ok((header, PyBytes::new(py, &data), digest))
}

#[pyfunction]
#[pyo3(signature = (circuit, batch_inputs, weights, full_matrix=true))]
fn run_fubini_study_metric(
    py: Python<'_>,
    circuit: &PyCircuitSpec,
    batch_inputs: Vec<Vec<f64>>,
    weights: Vec<f64>,
    full_matrix: bool,
) -> PyResult<Vec<Vec<f64>>> {
    let c = circuit.inner.clone();
    py.allow_threads(|| compute_fubini_study_metric(&c, &batch_inputs, &weights, full_matrix))
        .map_err(to_py_err)
}

#[pyfunction]
#[pyo3(signature = (circuit, batch_inputs, weights, max_block_size=16))]
fn run_fubini_study_block_metric(
    py: Python<'_>,
    circuit: &PyCircuitSpec,
    batch_inputs: Vec<Vec<f64>>,
    weights: Vec<f64>,
    max_block_size: usize,
) -> PyResult<Vec<Vec<f64>>> {
    let c = circuit.inner.clone();
    py.allow_threads(|| compute_fubini_study_block_metric(&c, &batch_inputs, &weights, max_block_size))
        .map_err(to_py_err)
}

#[pyfunction]
fn set_memory_budget_mb(mb: f64) -> PyResult<()> {
    if !mb.is_finite() || mb <= 0.0 {
        return Err(PyValueError::new_err(format!(
            "Memory budget (MB) must be finite and > 0, got {mb}"
        )));
    }
    let bytes = (mb * 1024.0 * 1024.0) as usize;
    set_memory_budget_bytes(bytes);
    Ok(())
}

#[pyfunction]
fn get_memory_stats<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
    let s = memory_stats();
    let d = PyDict::new(py);
    d.set_item("max_budget_bytes", s.max_budget_bytes)?;
    d.set_item("max_budget_mb", s.max_budget_bytes as f64 / (1024.0 * 1024.0))?;
    d.set_item("active_bytes", s.active_bytes)?;
    d.set_item("arena_resident_bytes", s.arena_resident_bytes)?;
    d.set_item("arena_resident_mb", s.arena_resident_bytes as f64 / (1024.0 * 1024.0))?;
    d.set_item("peak_bytes", s.peak_bytes)?;
    d.set_item("peak_mb", s.peak_bytes as f64 / (1024.0 * 1024.0))?;
    d.set_item("pooled_reuses", s.pooled_reuses)?;
    d.set_item("fresh_allocations", s.fresh_allocations)?;
    d.set_item("budget_rejections", s.budget_rejections)?;
    d.set_item("cache_hits", s.cache_hits)?;
    d.set_item("cache_misses", s.cache_misses)?;
    d.set_item("cache_entries", s.cache_entries)?;
    d.set_item("cache_capacity", s.cache_capacity)?;
    Ok(d)
}

#[pyfunction]
fn clear_memory_pool() {
    clear_thread_arena();
    clear_expectation_cache();
}

#[pyfunction]
fn reset_memory_stats() {
    reset_stats();
}

#[pyfunction]
fn run_clifford_forward(
    py: Python<'_>,
    circuit: &PyCircuitSpec,
) -> PyResult<(Vec<f64>, PyExecutionMetadata)> {
    let c = circuit.inner.clone();
    let (res, meta) = py
        .allow_threads(|| simulate_clifford_expectation(&c))
        .map_err(to_py_err)?;
    Ok((res, PyExecutionMetadata { inner: meta }))
}

fn decode_f32_le(bytes: &[u8], label: &str) -> PyResult<Vec<f32>> {
    if bytes.len() % 4 != 0 {
        return Err(PyValueError::new_err(format!(
            "{label} byte length ({}) must be a multiple of 4",
            bytes.len()
        )));
    }
    let mut out = Vec::with_capacity(bytes.len() / 4);
    for chunk in bytes.chunks_exact(4) {
        let arr: [u8; 4] = chunk.try_into().unwrap();
        out.push(f32::from_le_bytes(arr));
    }
    Ok(out)
}

#[pyclass(name = "RustHnswIndex")]
pub struct PyHnswIndex {
    inner: HnswIndex,
}

#[pymethods]
impl PyHnswIndex {
    #[new]
    #[pyo3(signature = (dim, m=16, ef_construction=128, seed=42))]
    fn new(dim: usize, m: usize, ef_construction: usize, seed: u64) -> PyResult<Self> {
        if dim == 0 {
            return Err(PyValueError::new_err("HNSW dim must be >= 1"));
        }
        Ok(Self {
            inner: HnswIndex::new(dim, m, ef_construction, seed),
        })
    }

    fn insert_batch_bytes(&mut self, vectors_bytes: &[u8], n_vecs: usize) -> PyResult<()> {
        let vecs = decode_f32_le(vectors_bytes, "vectors_bytes")?;
        self.inner.insert_batch(&vecs, n_vecs).map_err(to_py_err)
    }

    #[pyo3(signature = (queries_bytes, n_queries, top_k=4, ef_search=64))]
    fn search_batch_bytes(
        &self,
        py: Python<'_>,
        queries_bytes: &[u8],
        n_queries: usize,
        top_k: usize,
        ef_search: usize,
    ) -> PyResult<(Vec<u32>, Vec<f32>)> {
        let qs = decode_f32_le(queries_bytes, "queries_bytes")?;
        py.allow_threads(|| self.inner.search_batch(&qs, n_queries, top_k, ef_search))
            .map_err(to_py_err)
    }

    fn clear(&mut self) {
        self.inner.clear();
    }

    #[getter]
    fn len(&self) -> usize {
        self.inner.len()
    }

    #[getter]
    fn dim(&self) -> usize {
        self.inner.dim()
    }
}

#[pyfunction]
#[pyo3(signature = (circuit, shots=1024, seed=42))]
fn clifford_measure_circuit(
    py: Python<'_>,
    circuit: &PyCircuitSpec,
    shots: usize,
    seed: u64,
) -> PyResult<Vec<Vec<u8>>> {
    let c = circuit.inner.clone();
    py.allow_threads(|| sample_clifford_measurements(&c, shots, seed))
        .map_err(to_py_err)
}

#[pyfunction]
#[pyo3(signature = (code_kind, size_param, rounds=1, phys_error_rate=0.005, shots=1024, seed=42))]
fn py_sample_qec_syndromes<'py>(
    py: Python<'py>,
    code_kind: &str,
    size_param: usize,
    rounds: usize,
    phys_error_rate: f64,
    shots: usize,
    seed: u64,
) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyBytes>, usize, usize)> {
    let kind = code_kind.to_string();
    let (dets, logs, n_det, n_log) = py
        .allow_threads(|| sample_qec_syndromes(&kind, size_param, rounds, phys_error_rate, shots, seed))
        .map_err(to_py_err)?;
    Ok((PyBytes::new(py, &dets), PyBytes::new(py, &logs), n_det, n_log))
}

#[pyfunction]
fn py_generate_ed25519_keypair() -> (String, String) {
    generate_ed25519_keypair()
}

#[pyfunction]
#[pyo3(signature = (path, header_json, data_region, signing_key_hex=None))]
fn save_verified_checkpoint_v3(
    py: Python<'_>,
    path: String,
    header_json: String,
    data_region: &[u8],
    signing_key_hex: Option<String>,
) -> PyResult<(String, Option<String>)> {
    let bytes = data_region.to_vec();
    py.allow_threads(|| save_checkpoint_v3(path, &header_json, &bytes, signing_key_hex.as_deref()))
        .map_err(to_py_err)
}

#[pyfunction]
#[pyo3(signature = (path, verify_hash=true, expected_pubkey_hex=None))]
fn inspect_verified_checkpoint_v3(
    py: Python<'_>,
    path: String,
    verify_hash: bool,
    expected_pubkey_hex: Option<String>,
) -> PyResult<(String, String, String, u64, Option<String>)> {
    py.allow_threads(|| inspect_checkpoint_any(path, verify_hash, expected_pubkey_hex.as_deref()))
        .map_err(to_py_err)
}

#[pyfunction]
#[pyo3(signature = (path, expected_pubkey_hex=None))]
fn load_verified_checkpoint_v3<'py>(
    py: Python<'py>,
    path: String,
    expected_pubkey_hex: Option<String>,
) -> PyResult<(String, Bound<'py, PyBytes>, String, Option<String>)> {
    let (hdr, data, digest, signer) = py
        .allow_threads(|| load_checkpoint_v3(path, expected_pubkey_hex.as_deref()))
        .map_err(to_py_err)?;
    Ok((hdr, PyBytes::new(py, &data), digest, signer))
}

#[pyfunction]
fn quantize_ggml_bytes<'py>(
    py: Python<'py>,
    f32_bytes: &[u8],
    qtype: &str,
) -> PyResult<(Bound<'py, PyBytes>, u32)> {
    let data = decode_f32_le(f32_bytes, "f32_bytes")?;
    let qt = qtype.to_string();
    let (encoded, type_id) = py
        .allow_threads(|| quantize_ggml_f32(&data, &qt))
        .map_err(to_py_err)?;
    Ok((PyBytes::new(py, &encoded), type_id))
}

#[pyfunction]
#[pyo3(signature = (circuit, inputs_bytes, batch_size, weights_bytes, use_f32=true))]
fn run_gpu_buffer_forward<'py>(
    py: Python<'py>,
    circuit: &PyCircuitSpec,
    inputs_bytes: &[u8],
    batch_size: usize,
    weights_bytes: &[u8],
    use_f32: bool,
) -> PyResult<(Bound<'py, PyBytes>, PyExecutionMetadata)> {
    let inputs = decode_f64_le(inputs_bytes, "inputs_bytes")?;
    let weights = decode_f64_le(weights_bytes, "weights_bytes")?;
    let c = circuit.inner.clone();
    let (out, meta) = py
        .allow_threads(|| execute_contiguous_sv_forward(&c, &inputs, batch_size, &weights, use_f32))
        .map_err(to_py_err)?;
    Ok((PyBytes::new(py, &encode_f64_le(&out)), PyExecutionMetadata { inner: meta }))
}

#[pyfunction]
#[pyo3(signature = (circuit, inputs_bytes, batch_size, weights_bytes, grad_out_bytes, compute_input_grad=true))]
fn run_gpu_buffer_vjp<'py>(
    py: Python<'py>,
    circuit: &PyCircuitSpec,
    inputs_bytes: &[u8],
    batch_size: usize,
    weights_bytes: &[u8],
    grad_out_bytes: &[u8],
    compute_input_grad: bool,
) -> PyResult<PyVjpBytesResult<'py>> {
    let inputs = decode_f64_le(inputs_bytes, "inputs_bytes")?;
    let weights = decode_f64_le(weights_bytes, "weights_bytes")?;
    let go = decode_f64_le(grad_out_bytes, "grad_out_bytes")?;
    let c = circuit.inner.clone();
    let (gw, gx, meta) = py
        .allow_threads(|| execute_contiguous_sv_vjp(&c, &inputs, batch_size, &weights, &go, compute_input_grad))
        .map_err(to_py_err)?;
    Ok((
        PyBytes::new(py, &encode_f64_le(&gw)),
        gx.map(|v| PyBytes::new(py, &encode_f64_le(&v))),
        PyExecutionMetadata { inner: meta },
    ))
}

#[pyfunction]
fn topk_cosine_bytes(
    py: Python<'_>,
    queries_bytes: &[u8],
    keys_bytes: &[u8],
    n_queries: usize,
    n_keys: usize,
    dim: usize,
    top_k: usize,
) -> PyResult<(Vec<u32>, Vec<f32>)> {
    let queries = decode_f32_le(queries_bytes, "queries_bytes")?;
    let keys = decode_f32_le(keys_bytes, "keys_bytes")?;
    let exp_q = n_queries
        .checked_mul(dim)
        .ok_or_else(|| PyValueError::new_err("n_queries * dim overflow"))?;
    let exp_k = n_keys
        .checked_mul(dim)
        .ok_or_else(|| PyValueError::new_err("n_keys * dim overflow"))?;
    if queries.len() != exp_q || keys.len() != exp_k {
        return Err(PyValueError::new_err("Shape mismatch in topk_cosine_bytes"));
    }
    Ok(py.allow_threads(|| topk_cosine_f32(&queries, &keys, n_queries, n_keys, dim, top_k)))
}

#[pyfunction]
fn rust_core_info<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("crate_version", env!("CARGO_PKG_VERSION"))?;
    d.set_item("rayon_threads", worker_count())?;
    d.set_item("max_simulator_qubits", MAX_SIMULATOR_QUBITS)?;
    d.set_item("max_density_matrix_qubits", MAX_DENSITY_MATRIX_QUBITS)?;
    d.set_item("max_mps_qubits", MAX_MPS_QUBITS)?;
    d.set_item("max_clifford_qubits", MAX_CLIFFORD_QUBITS)?;
    d.set_item("max_gpu_qubits", MAX_GPU_QUBITS)?;
    d.set_item("gpu_engine", gpu_engine_info())?;
    d.set_item("crate_count", 13usize)?;
    Ok(d)
}

#[pymodule(gil_used = false)]
fn _burgq_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyNoiseConfig>()?;
    m.add_class::<PyExecutionMetadata>()?;
    m.add_class::<PyCircuitSpec>()?;
    m.add_class::<PyHybridGraph>()?;
    m.add_class::<PyHnswIndex>()?;
    m.add_function(wrap_pyfunction!(run_batch_forward, m)?)?;
    m.add_function(wrap_pyfunction!(run_batch_forward_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(run_batch_vjp, m)?)?;
    m.add_function(wrap_pyfunction!(run_batch_vjp_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(run_mps_forward, m)?)?;
    m.add_function(wrap_pyfunction!(run_mps_vjp, m)?)?;
    m.add_function(wrap_pyfunction!(run_clifford_forward, m)?)?;
    m.add_function(wrap_pyfunction!(clifford_measure_circuit, m)?)?;
    m.add_function(wrap_pyfunction!(py_sample_qec_syndromes, m)?)?;
    m.add_function(wrap_pyfunction!(run_gpu_buffer_forward, m)?)?;
    m.add_function(wrap_pyfunction!(run_gpu_buffer_vjp, m)?)?;
    m.add_function(wrap_pyfunction!(topk_cosine_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(run_jacobian, m)?)?;
    m.add_function(wrap_pyfunction!(run_fubini_study_metric, m)?)?;
    m.add_function(wrap_pyfunction!(run_fubini_study_block_metric, m)?)?;
    m.add_function(wrap_pyfunction!(set_memory_budget_mb, m)?)?;
    m.add_function(wrap_pyfunction!(get_memory_stats, m)?)?;
    m.add_function(wrap_pyfunction!(clear_memory_pool, m)?)?;
    m.add_function(wrap_pyfunction!(reset_memory_stats, m)?)?;
    m.add_function(wrap_pyfunction!(aggregate_qsharp_shots, m)?)?;
    m.add_function(wrap_pyfunction!(save_verified_checkpoint, m)?)?;
    m.add_function(wrap_pyfunction!(load_verified_checkpoint, m)?)?;
    m.add_function(wrap_pyfunction!(save_verified_checkpoint_v2, m)?)?;
    m.add_function(wrap_pyfunction!(inspect_verified_checkpoint_v2, m)?)?;
    m.add_function(wrap_pyfunction!(load_verified_checkpoint_v2, m)?)?;
    m.add_function(wrap_pyfunction!(py_generate_ed25519_keypair, m)?)?;
    m.add_function(wrap_pyfunction!(save_verified_checkpoint_v3, m)?)?;
    m.add_function(wrap_pyfunction!(inspect_verified_checkpoint_v3, m)?)?;
    m.add_function(wrap_pyfunction!(load_verified_checkpoint_v3, m)?)?;
    m.add_function(wrap_pyfunction!(quantize_ggml_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(rust_core_info, m)?)?;
    Ok(())
}
