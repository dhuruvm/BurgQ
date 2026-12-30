# Quantum Backends and Hardware Adapters

BURG Q exposes every execution target behind the `QuantumBackend` interface with explicit `BackendCapabilities`.

## Supported Backends

| Backend Identifier | Provider | Type | Max Qubits | Statevector | Shots | Noise | Adjoint | Param-Shift |
| --- | --- | --- | ---: | :---: | :---: | :---: | :---: | :---: |
| `rust_simulator` | BURG Q Rust | Local Simulator | 24 | Yes | Yes | No | Yes | Yes |
| `noisy_simulator` / `noisy_superconducting` / `noisy_trapped_ion` | BURG Q Rust Kraus | Local Noisy Sim | 24 (DM <= 8) | No | Yes | Yes | No | Yes |
| `hardware_twin` (`CalibratedHardwareTwinBackend`) | BURG Q Offline Twin | Local Sim (`is_hardware=False`) | 5–27 | No | Yes | Yes | No | Yes |
| `qsharp` | Microsoft Q# (`qsharp 1.x`) | Local Simulator + QIR Compiler | 20 | Yes | Yes | No | No | Yes |
| `ibm_quantum` / `ibm_quantum:<name>` | IBM Quantum (`qiskit-ibm-runtime`) | Cloud QPU Adapter | 127 | No | Yes | HW | No | Yes |
| `azure_quantum` / `azure_quantum:<target>` | Azure Quantum (QIR) | Cloud QPU Adapter | 20-82 | No | Yes | HW | No | Yes |

## Cross-Backend Verification

All three exact simulators (**Rust**, **Q#**, and **Qiskit `Statevector`**) are tested for numerical equivalence across fixed gates, single-qubit rotations, two-qubit Ising rotations (`Rxx/Ryy/Rzz`), controlled rotations (`CRx/CRy/CRz`), and multi-qubit Pauli observables (`X, Y, Z, XY, YZ, XYZ`).

## Live Hardware Credentials & Honest Limitations

BURG Q **never fakes quantum hardware execution**. Without configured provider credentials, hardware adapters still support offline validation and compilation, while live execution explicitly raises `HardwareAuthenticationError`.

### IBM Quantum (`IBMQuantumBackend`)
- **Offline features**: `to_qiskit_circuit()`, `to_openqasm3()`, `transpile_for_target()` (including `GenericBackendV2` ISA layout validation & `SparsePauliOp.apply_layout`).
- **Live execution**: Set `IBM_QUANTUM_TOKEN` (or `QISKIT_IBM_TOKEN`) or save an account via `QiskitRuntimeService.save_account(...)`. Jobs execute batched PUBs via `EstimatorV2` and capture backend calibration metadata and `job_id`.

### Calibrated Hardware Twin & Error Mitigation (`CalibratedHardwareTwinBackend`)
- **Explicit non-hardware marker**: `hardware_twin` sets `is_hardware=False` in `BackendCapabilities`. It is a deterministic offline testbed, not a live QPU.
- **Offline topology transpilation**: Transpiles circuits through Qiskit `GenericBackendV2` coupling maps into native basis gates (`["rx", "ry", "rz", "cx"]`) and maps transpiled gates back onto `CircuitSpec` for calibrated Kraus noise simulation (`NoisySimulatorBackend`).
- **Composable error mitigation (`burgq.mitigation`)**:
  - `ZeroNoiseExtrapolator`: Uses exact global unitary folding (`fold_circuit_unitary` in Rust, odd scale factors such as `(1, 3, 5)`) with Richardson or linear extrapolation back to zero noise.
  - `ReadoutErrorMitigator`: Inverts symmetric readout confusion matrices on measured expectation values.
  - `CompositeMitigator`: Chains readout error mitigation and ZNE cleanly on `CalibratedHardwareTwinBackend` or directly inside `QuantumLayer(mitigator=...)`.
  - **Empirical validation**: On a 3-qubit Kraus preset (benchmark suite), RMSE drops from `0.0688` unmitigated to `0.0002` mitigated; on the 4-qubit linear-topology `CalibratedHardwareTwinBackend` (Example 5), RMSE drops from `0.0375` to `0.0006`.

### Azure Quantum (`AzureQuantumBackend`)
- **Offline features**: `prepare_qir_job_payload()` compiles authentic QIR LLVM IR via Microsoft's Q# compiler for `TargetProfile.Base` (IonQ/Rigetti) or `TargetProfile.Adaptive_RI` (Quantinuum) and validates qubit limits.
- **Live execution**: Install optional `pip install 'burgq[azure]'`, set `AZURE_QUANTUM_RESOURCE_ID` (and `AZURE_QUANTUM_LOCATION`), and authenticate with Azure CLI / `DefaultAzureCredential`.
- **Current limitation**: External cloud QPU credentials are not present in this local environment; live QPU job execution is therefore implemented and offline-verified via transpilation/QIR compilation, but unexecuted against physical QPUs here.
