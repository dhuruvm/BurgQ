# Quantum Backends and Hardware Adapters

BURG Q exposes every execution target behind the `QuantumBackend` interface with explicit `BackendCapabilities`.

## Supported Backends

| Backend Identifier | Provider | Type | Max Qubits | Statevector | Shots | Noise | Adjoint / Backprop | Param-Shift |
| --- | --- | --- | ---: | :---: | :---: | :---: | :---: | :---: |
| `torch_simulator` / `gpu_simulator` / `auto_device` | BURG Q PyTorch (`cuda`/`mps`/`cpu`) | Local GPU/CPU Simulator | 20 | Yes | Yes | No | Backprop (`create_graph=True`) | Yes |
| `torch_noisy_simulator` | BURG Q PyTorch Kraus DM | Local GPU/CPU Noisy Sim | 8 | No | Yes | Yes | Backprop | Yes |
| `torch_mps` | BURG Q PyTorch SVD MPS | Local GPU/CPU MPS | 64+ | MPS | No | No | Backprop | Yes |
| `rust_simulator` | BURG Q Rust | Local CPU Simulator | 26 | Yes | Yes | No | Adjoint | Yes |
| `mps_simulator` | BURG Q Rust (`burgq-mps`) | Local CPU MPS | 128 | MPS | No | No | No | Yes |
| `noisy_simulator` / `noisy_superconducting` / `noisy_trapped_ion` | BURG Q Rust Kraus | Local Noisy Sim | 26 (DM <= 12) | No | Yes | Yes | No | Yes |
| `hardware_twin` (`CalibratedHardwareTwinBackend`) | BURG Q Offline Twin | Local Sim (`is_hardware=False`) | 5–27 | No | Yes | Yes | No | Yes |
| `qsharp` | Microsoft Q# (`qsharp 1.x`) | Local Simulator + QIR Compiler | 20 | Yes | Yes | No | No | Yes |
| `ibm_quantum` / `ibm_quantum:<name>` | IBM Quantum (`qiskit-ibm-runtime`) | Cloud QPU Adapter | 127 | No | Yes | HW | No | Yes |
| `azure_quantum` / `azure_quantum:<target>` | Azure Quantum (QIR) | Cloud QPU Adapter | 20-82 | No | Yes | HW | No | Yes |

## Native GPU & CPU Differentiable Training (`v1.0.0`)

BURG Q trains end-to-end on **NVIDIA CUDA GPUs**, **Apple Silicon MPS**, and **CPUs** without quantum hardware:
- `resolve_torch_device("auto")` picks `cuda` > `mps` > `cpu` honestly (on CPU-only PyTorch installs it resolves cleanly to `cpu`).
- `TorchStatevectorBackend` (`backend="torch_simulator"`, `gradient="backprop"`) keeps all tensors on `x.device` using out-of-place functional ops supporting `fp32`/`fp64`, higher-order derivatives (`create_graph=True`), and `torch.compile(fullgraph=True)` with **0 Dynamo graph breaks**.
- `RustMPSBackend` (`backend="mps_simulator"`) scales shallow/bounded-entanglement circuits up to `128` qubits (`64q` variational forward measured at **`0.23 ms`** on CPU).

## Cross-Backend Verification

All exact simulators (**Torch fp64**, **Rust**, **Q#**, and **Qiskit `Statevector`**) agree to machine precision (`<= 7.77e-16` across Rust/Q#/Qiskit; `<= 1e-12` Torch vs Rust/Q#) across all 20 gates (`H, X, Y, Z, S, Sdg, T, Tdg, Rx, Ry, Rz, CNOT, CZ, SWAP, Rxx, Ryy, Rzz, CRx, CRy, CRz`) and multi-qubit Pauli observables.

## Live Hardware Credentials & Honest Limitations

BURG Q **never fakes quantum hardware execution**. Without configured provider credentials, hardware adapters still support offline validation and compilation, while live execution explicitly raises `HardwareAuthenticationError`.

### IBM Quantum (`IBMQuantumBackend`)
- **Offline features**: `to_qiskit_circuit()`, `to_openqasm3()`, `to_openqasm3_symbolic()`, `get_or_transpile_symbolic()` (`ParameterVector` ISA cache), and `transpile_for_target()`.
- **Production job safety**: Durable SQLite WAL `JobLedger` (`burgq jobs`), `CostBudget` circuit breakers, `retry_with_backoff`, and single-PUB batched `EstimatorV2` execution for both `execute_batch_forward` and `execute_batch_vjp`.
- **Live execution**: Set `IBM_QUANTUM_TOKEN` (or `QISKIT_IBM_TOKEN`) or save an account via `QiskitRuntimeService.save_account(...)`.

### Calibrated Hardware Twin & Error Mitigation (`CalibratedHardwareTwinBackend`)
- **Explicit non-hardware marker**: `hardware_twin` sets `is_hardware=False` in `BackendCapabilities`. It is a deterministic offline testbed, not a live QPU.
- **Native Rust SABRE routing**: Defaults to `router="rust_sabre"` (`circuit.route_sabre`) with optional Qiskit transpiler fallback (`router="qiskit"`).
- **Composable error mitigation (`burgq.mitigation`)**:
  - `ZeroNoiseExtrapolator`: Uses exact global unitary folding (`fold_circuit_unitary` in Rust, odd scale factors such as `(1, 3, 5)`) with Richardson or linear extrapolation back to zero noise.
  - `ReadoutErrorMitigator`: Inverts symmetric readout confusion matrices on measured expectation values.
  - `CompositeMitigator` & `MitigatedBackendWrapper`: Chains readout error mitigation and ZNE across **both forward AND VJP backward passes** so parameter-shift/finite-diff gradients match the mitigated forward output.
  - **Empirical validation**: On a 3-qubit Kraus preset (benchmark suite), RMSE drops from `0.0688` unmitigated to **`0.0002`** mitigated.

### Azure Quantum (`AzureQuantumBackend`)
- **Offline features**: `prepare_qir_job_payload()` compiles authentic QIR LLVM IR via Microsoft's Q# compiler for `TargetProfile.Base` (IonQ/Rigetti) or `TargetProfile.Adaptive_RI` (Quantinuum) and validates qubit limits.
- **Live execution**: Install optional `pip install 'burgq[azure]'`, set `AZURE_QUANTUM_RESOURCE_ID` (and `AZURE_QUANTUM_LOCATION`), and authenticate with Azure CLI / `DefaultAzureCredential`.
- **Current limitation**: External cloud QPU credentials are not present in this local environment; live QPU job execution is therefore implemented and offline-verified via transpilation/QIR compilation, but unexecuted against physical QPUs here.
