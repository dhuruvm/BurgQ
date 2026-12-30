# Python API Reference

This reference summarizes the public Python modules exported under `burgq` (`v0.2.0`).

---

## `burgq.layers`

### `QuantumLayer`

Differentiable PyTorch `nn.Module` bridging `torch.autograd` to BURG Q's Rust, Q#, noisy simulator, hardware twin, or cloud QPU backends.

```python
QuantumLayer(
    qubits: int = 4,
    circuit: str | CircuitSpec = "variational",
    *,
    n_layers: int = 2,
    encoding: str | AngleEncoding = "angle_ry",
    entangler: str = "linear",
    measurements: str | list[str] = "expectation",
    shots: int | None = None,
    backend: str | QuantumBackend = "rust_simulator",
    gradient: str = "auto",
    in_features: int | None = None,
    auto_project_inputs: bool = True,
    scale_inputs: bool = False,
    optimize_circuit: bool = True,
    fd_epsilon: float = 1e-6,
    spsa_perturbation: float = 0.05,
    spsa_samples: int = 4,
    init_strategy: str = "uniform",           # "uniform" | "identity_block" | "small_normal" | "zeros"
    trainable_scaling: bool = False,
    trainable_output_scale: bool = False,
    micro_batch_size: int | None = 256,
    mitigator: Any | None = None,
    seed: int = 42,
    dtype: torch.dtype = torch.float32,
)
```

### Attention & Classical Layers

- `Dense(out_features, in_features=None, activation=None)` — Classical linear layer (supports lazy input inference).
- `QuantumFeatureTransform(d_model, qubits=4, n_layers=1, circuit="variational", ...)` — Placement 1 gated residual embedding transform.
- `QuantumFeatureMixer(d_model, qubits=4, n_layers=1, circuit="data_reuploading", ...)` — Placement 2 quantum FFN replacement.
- `QuantumMultiHeadAttention(d_model, n_heads=2, qubits=4, n_layers=1, ...)` — Placement 3 quantum Q/K feature-mapped attention.
- `QuantumClassificationHead(d_model, num_classes, qubits=4, n_layers=2, ...)` — Placement 4 quantum classification head.
- `QuantumLinearAttention(d_model, n_heads=2, qubits=4, n_layers=1, causal=False, segment_quantum=True, ...)` — `O(T·d)` positive-kernel associative attention with `O(1)` quantum context modulation per segment.
- `QuantumMemoryCell(d_model, qubits=4, n_layers=1, ...)` — Dual-input recurrent quantum memory compressor.

---

## `burgq.models`

### `HybridModel` / `HybridSequential`

```python
HybridModel(
    *,
    classical: nn.Module | None = None,
    quantum: nn.Module | None = None,
    output: nn.Module | None = None,
    layers: Sequence[nn.Module] | None = None,
    name: str = "hybrid_model",
)
```

Methods: `forward(x)`, `quantum_layers()`, `compile(sample_input) -> HybridGraph`, `parameter_summary()`.

### `HybridQuantumTransformer`

```python
HybridQuantumTransformer(
    *,
    placement: str = "classification_head",   # VALID_PLACEMENTS: classical_baseline, feature_transform,
                                              # projection_mixer, quantum_attention, classification_head
    vocab_size: int | None = 16,
    input_dim: int | None = None,
    d_model: int = 16,
    n_heads: int = 2,
    n_layers: int = 2,
    d_ff: int = 32,
    max_seq_len: int = 32,
    num_classes: int = 2,
    qubits: int = 4,
    q_layers: int = 1,
    dropout: float = 0.1,
    backend: str | QuantumBackend = "rust_simulator",
    gradient: str = "auto",
    shots: int | None = None,
    seed: int = 42,
)
```

### `LongContextQuantumTransformer`

Processes arbitrarily long sequences in bounded windows without `O(T²)` attention matrices:

```python
LongContextQuantumTransformer(
    *,
    vocab_size: int | None = 16,
    input_dim: int | None = None,
    d_model: int = 24,
    n_heads: int = 2,
    n_layers: int = 1,
    d_ff: int = 48,
    window_size: int = 32,
    num_memory_tokens: int = 4,
    num_classes: int = 2,
    qubits: int = 4,
    q_layers: int = 1,
    dropout: float = 0.05,
    activation_checkpointing: bool = True,
    use_quantum_memory: bool = True,
    episodic_store: EpisodicContextStore | None = None,
    backend: str | QuantumBackend = "rust_simulator",
    gradient: str = "auto",
    shots: int | None = None,
    seed: int = 42,
)
```

---

## `burgq.adapters`

- `QuantumLoRALayer(base_linear, *, qubits=4, q_layers=1, alpha=4.0, circuit="data_reuploading", zero_init_head=True, ...)` — Wraps a frozen `nn.Linear` with `base(x) + (alpha / qubits) * lora_B(PQC(tanh(lora_A(x)) * pi))`.
- `inject_quantum_lora(model, target_modules=None, *, qubits=4, q_layers=1, alpha=4.0, ...)` — Freezes `model` and injects `QuantumLoRALayer` adapters into matching `nn.Linear` submodules.
- `adapter_summary(model) -> dict[str, Any]` — Counts total, trainable, and frozen parameters plus adapter modules.
- `adapter_state_dict(model) -> dict[str, torch.Tensor]` — Extracts only trainable adapter parameters.

---

## `burgq.memory`

- `memory_budget(max_mb)` — Context manager enforcing the Rust `burgq-memory` allocator limit.
- `get_memory_stats() / reset_memory_stats() / clear_memory_pool()` — Arena reuse, peak bytes, budget rejections, and exact cache telemetry.
- `estimate_circuit_memory_mb(qubits, density_matrix=False)` — Exact RAM footprint estimation.
- `recommend_execution_plan(...)` — Suggests simulation mode (`statevector`, `density_matrix`, `trajectory`) for a given budget.
- `EpisodicContextStore(key_dim, value_dim, *, capacity=2048, decay=0.995)` — Bounded CPU-resident key-value store with importance-weighted decay eviction (`write`, `retrieve`, `clear`).

---

## `burgq.mitigation`

- `ReadoutErrorMitigator(readout_error=0.0)` — Symmetric readout attenuation inversion with `calibrate(backend, num_qubits, shots=2048, seed=42)` and `apply(circuit, expectations)`.
- `ZeroNoiseExtrapolator(scale_factors=(1, 3, 5), *, method="richardson")` — Global unitary-folding ZNE (`method`: `"richardson"` or `"linear"`).
- `CompositeMitigator(*, zne=None, readout=None)` — Composes readout mitigation and ZNE via `execute_forward(...)`.

---

## `burgq.optim`

- `HybridOptimizer(model, optimizer="adam", learning_rate=0.005, quantum_learning_rate=None, weight_decay=0.0, gradient_clip=1.0)` — Separate parameter groups (`weight_decay=0` on periodic quantum angles).
- `QuantumNaturalGradientOptimizer(model, *, learning_rate=0.02, quantum_learning_rate=None, weight_decay=0.0, damping=0.02, ema_decay=0.8, metric_samples=16, gradient_clip=1.0)` — Preconditions quantum gradients with Rust's exact forward-tangent Fubini-Study metric tensor.
- `BarrenPlateauMonitor(threshold=1e-6, window=5)` — Tracks quantum gradient norm and variance history.

---

## `burgq.training`

- `Trainer(model, *, optimizer="adam", learning_rate=0.005, quantum_learning_rate=None, loss="auto", weight_decay=0.0, gradient_clip=1.0, device="cpu", seed=42, log_interval=1, grad_accum_steps=1, amp_dtype=None, lr_scheduler=None, memory_budget_mb=None, telemetry_path=None, verbose=True)`
- Methods: `fit(train_data, val_data=None, *, epochs=10, batch_size=32, checkpoint_dir=None, early_stopping_patience=None)`, `evaluate(data, batch_size=64)`, `predict(x)`.
- Checkpointing: `save_checkpoint(...)`, `load_checkpoint(...)`, `inspect_checkpoint(path)` (`BQCKPT01` binary envelope + SHA-256 verification).
- Gradients: `verify_layer_gradients(layer, atol=1e-5, epsilon=1e-6)`.

---

## `burgq.backends`

- Registry: `list_backends()`, `get_backend(name)`.
- Registered names: `rust_simulator` (`simulator`), `noisy_simulator`, `noisy_superconducting`, `noisy_trapped_ion`, `hardware_twin` (`CalibratedHardwareTwinBackend`, `is_hardware=False`), `qsharp` (`QSharpBackend`), `ibm_quantum` (`IBMQuantumBackend`), `azure_quantum` (`AzureQuantumBackend`).

---

## `burgq.compiler`

- `build_circuit_spec(template, qubits, n_layers=1, encoding="angle_ry", entangler="linear", observables=None)`
- `compile_circuit(spec, gradient_method="auto", shots=None, has_noise=False, backend_name="rust_simulator", max_qubits=24, optimize=True) -> CompiledCircuitArtifact`
- `CompiledCircuitArtifact`: exposes `.circuit`, `.bhir_json`, `.mlir_text`, `.to_openqasm3(inputs, weights)`.

---

## `burgq.data`

- `make_quantum_moons(n_samples=300, noise=0.15, test_size=0.25, seed=42)` (pure-NumPy fallback without `scikit-learn`)
- `make_parity_dataset(n_bits=4, n_samples=256, noise=0.08, test_size=0.25, seed=42)`
- `load_iris_dataset(test_size=0.25, seed=42)` (requires `burgq[ml]`)
- `make_symbolic_sequence_dataset(n_samples=480, seq_len=8, vocab_size=12, test_size=0.25, seed=42)`
- `make_long_context_recall_dataset(n_samples=320, seq_len=128, vocab_size=16, signal_tokens=4, test_size=0.25, seed=42)`
- `to_dataloader(data, batch_size=32, shuffle=True, seed=42)`
