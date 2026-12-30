# BURG Q Empirical Benchmark Report

- **Timestamp (UTC):** 2026-12-30T11:10:22.463542+00:00
- **Python:** 3.13.17 | **Platform:** Windows-11-10.0.26300-SP0
- **Rust Core:** v1.0.0 (24 Rayon threads)

## 1. Correctness & Cross-Backend Equivalence

- Rust vs Q# exact max |diff|: `7.772e-16`
- Rust vs Qiskit exact max |diff|: `1.110e-16`
- Q# vs Qiskit exact max |diff|: `7.772e-16`
- Adjoint gradient max error (weight / input): `3.800e-10` / `2.763e-10`
- Parameter-Shift gradient max error (weight / input): `3.800e-10` / `2.763e-10`

## 2. Hybrid vs Classical Training (Two Moons)

| Model | Total Params | Quantum Params | Test Acc | Macro F1 | Circuits | Time (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| classical_mlp_small | 42 | 0 | 0.909 | 0.909 | 0 | 0.69 |
| hybrid_moons_4q | 86 | 16 | 1.000 | 1.000 | 7700 | 0.96 |
| classical_mlp_matched | 82 | 0 | 0.982 | 0.982 | 0 | 0.65 |

## 3. Qubit Scaling Performance (Batch Size = 4)

| Qubits | Weights | Depth | Forward (ms) | Adjoint VJP (ms) | Param-Shift VJP (ms) | PS Circuits |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 4 | 4 | 0.22 | 0.16 | 2.13 | 48 |
| 4 | 8 | 6 | 0.24 | 0.11 | 0.15 | 96 |
| 6 | 12 | 8 | 0.09 | 0.12 | 0.40 | 144 |
| 8 | 16 | 10 | 0.15 | 0.24 | 2.28 | 192 |
| 10 | 20 | 12 | 0.45 | 0.88 | n/a | n/a |
| 12 | 24 | 14 | 1.17 | 3.88 | n/a | n/a |

## 4. Shot Noise, Kraus Noise, IBM Transpilation & QIR

| Shots | Mean RMSE vs Exact | Std RMSE |
| ---: | ---: | ---: |
| 4096 | 0.0134 | 0.0016 |
| 1024 | 0.0302 | 0.0057 |
| 256 | 0.0561 | 0.0107 |
| 64 | 0.1142 | 0.0129 |

- Superconducting Kraus preset RMSE vs exact: `0.0285`
- Trapped-ion Kraus preset RMSE vs exact: `0.0065`
- IBM ISA transpilation (GenericBackendV2, opt=2): depth `10 -> 19`, 2Q gates `6`
- QIR Base Profile compile: `430.6 ms`, `4820 bytes`, `__quantum__qis__` present: `True`

## 5. Experimental Quantum Transformer Ablation

| Placement | Params | Quantum Params | Test Acc | Macro F1 | Circuits | Time (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| classical_baseline | 4962 | 0 | 0.487 | 0.487 | 0 | 1.52 |
| feature_transform | 5151 | 8 | 0.525 | 0.459 | 44800 | 2.08 |
| projection_mixer | 4047 | 8 | 0.500 | 0.405 | 44800 | 1.81 |
| quantum_attention | 4704 | 14 | 0.537 | 0.468 | 179200 | 2.22 |
| classification_head | 5050 | 12 | 0.550 | 0.436 | 5600 | 1.90 |

## 6. Memory Arena, Long-Context Recall & Zero-GPU Scaling

- Cache miss vs hit latency (6q): `0.073 ms` -> `0.024 ms` (hits=1)
- Rust thread-local scratch pool reuses: `17` | Peak Rust buffer: `0.0039 MB`
- Long-context recall (`T=128`, `window=16`, 8 segments, CPU only): accuracy `1.000` in `54.31 s` (`205920` circuits)
- Forward latency scaling (batch=2, CPU): `T=128: 63.4 ms`, `T=256: 117.7 ms`, `T=512: 236.3 ms`

## 7. Qubit Training Quality (QNG), Error Mitigation & QuantumLoRA

- Two Moons (`identity_block` + trainable scaling): Adam acc `0.925` vs **QNG** acc `0.950`
- Kraus noise error mitigation: unmitigated RMSE `0.0688` -> **ZNE + Readout Mitigated** RMSE `0.0002`
- QuantumLoRA frozen backbone adaptation: `268/1486` trainable (`18.0%`), test acc `0.900`

## 8. Reproducibility

- Deterministic replay max loss diff (2 independent runs, seed=99): `0.000e+00`

> Note: Live QPU execution benchmarks are omitted when cloud credentials are unconfigured; no hardware results are simulated or fabricated.
