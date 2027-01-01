pub mod frontend;
pub mod ir;
pub mod lowering;
pub mod passes;

pub use frontend::{build_circuit_template, parse_observable, parse_openqasm3};
pub use ir::{emit_mlir, BhirModule};
pub use lowering::{
    lower_to_openqasm3, lower_to_openqasm3_symbolic, lower_to_parametric_qir,
    lower_to_qsharp_qir_source, lower_to_qsharp_tape, QSharpTapePayload,
};
pub use passes::{
    fold_circuit_fractional, fold_circuit_unitary, optimize_circuit, route_circuit_sabre,
    validate_compatibility, BarrenPlateauRisk, OptimizationStats, ValidationReport,
};
