pub mod frontend;
pub mod ir;
pub mod lowering;
pub mod passes;

pub use frontend::build_circuit_template;
pub use ir::{emit_mlir, BhirModule};
pub use lowering::{lower_to_openqasm3, lower_to_qsharp_qir_source, lower_to_qsharp_tape, QSharpTapePayload};
pub use passes::{
    fold_circuit_unitary, optimize_circuit, validate_compatibility, BarrenPlateauRisk,
    OptimizationStats, ValidationReport,
};
