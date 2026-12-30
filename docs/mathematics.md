# Mathematical Foundation

## 1. Conventions & Qubit Ordering

BURG Q enforces one strict convention across **Rust**, **Q#**, and **Qiskit**:

- **Little-endian qubit indexing**: Qubit `q` (`0 <= q < n`) corresponds to bit `(idx >> q) & 1` of statevector amplitude index `idx`.
- **Single-qubit rotations**:
  $$R_P(\theta) = \exp\!\left(-i \frac{\theta}{2} P\right), \quad P \in \{X, Y, Z\}$$
- **Two-qubit Ising rotations**:
  $$R_{PP}(\theta) = \exp\!\left(-i \frac{\theta}{2} (P \otimes P)\right), \quad P \in \{X, Y, Z\}$$
- **Controlled Pauli rotations**:
  $$CR_P(\theta) = |0\rangle\langle 0| \otimes I + |1\rangle\langle 1| \otimes R_P(\theta)$$
- **Affine parameter bindings (`ParamExpr`)**:
  $$\theta_g = s \cdot p_k + b$$
  where $p_k$ is either a classical input $x_k$ or a trainable quantum weight $\theta_k$, enabling scaled encoding and data re-uploading.

## 2. State Preparation & Observable Measurement

A parameterized circuit prepares:
$$|\psi(x, \theta)\rangle = U(x, \theta)|0\rangle^{\otimes n}$$

Each output feature is the expectation value of a Hermitian observable $O_m = \sum_t c_{m,t} P_{m,t}$:
$$z_m(x, \theta) = \langle \psi(x, \theta) | O_m | \psi(x, \theta) \rangle$$

For finite-shot execution, Pauli terms across all observables are grouped into **qubit-wise commuting (QWC)** bases (e.g., $Z_0, Z_1, Z_0 Z_1$ are estimated from a single $Z$-basis measurement batch), reducing circuit execution overhead.

## 3. Differentiation Engines

Given upstream cotangent $g_m = \frac{\partial \mathcal{L}}{\partial z_m}$, define $H = \sum_m g_m O_m$ and $\mathcal{E}(x, \theta) = \langle \psi | H | \psi \rangle$.

### 3.1 Exact Reverse-Mode Adjoint Differentiation (`gradient="adjoint"`)
Supported on noiseless exact `rust_simulator` (`shots=None`):
- Single forward evolution produces $|\psi_L\rangle$.
- Initialize co-state $|\lambda_L\rangle = H|\psi_L\rangle$.
- For each gate $g$ in reverse order ($L \to 1$):
  1. Uncompute $U_g^\dagger$ on both $|\psi\rangle$ and $|\lambda\rangle$.
  2. If gate $g$ depends on $p_k$ with affine scale $s$, accumulate:
     $$\frac{\partial \mathcal{E}}{\partial p_k} \mathrel{+}= 2\,\mathrm{Re}\!\left(\langle \lambda_{g-1} | G_g | \psi_{g-1} \rangle\right) \cdot s$$
     where $G_g = \frac{\partial U_g}{\partial \theta_g} U_g^\dagger$ is the anti-Hermitian gate generator.

### 3.2 Exact Parameter-Shift Rule (`gradient="parameter_shift"`)
Compatible with shot-sampled simulators, noisy simulators, Q#, and real QPUs:

- **2-term shift** for $R_x, R_y, R_z, R_{xx}, R_{yy}, R_{zz}$:
  $$\frac{\partial \mathcal{E}}{\partial \theta_g} = \frac{\mathcal{E}(\theta_g + \pi/2) - \mathcal{E}(\theta_g - \pi/2)}{2}$$
- **4-term generalized shift** for $CR_x, CR_y, CR_z$ (eigenvalue gaps $\{0, \pm \frac{1}{2}, \pm 1\}$):
  $$\frac{\partial \mathcal{E}}{\partial \theta_g} = \frac{\sqrt{2}+1}{4\sqrt{2}}\left[\mathcal{E}\!\left(\theta_g + \frac{\pi}{2}\right) - \mathcal{E}\!\left(\theta_g - \frac{\pi}{2}\right)\right] - \frac{\sqrt{2}-1}{4\sqrt{2}}\left[\mathcal{E}\!\left(\theta_g + \frac{3\pi}{2}\right) - \mathcal{E}\!\left(\theta_g - \frac{3\pi}{2}\right)\right]$$
- Derivatives are multiplied by affine scale $s$ and summed across every gate occurrence referencing the same parameter $p_k$ (exact for data re-uploading circuits).

### 3.3 SPSA (`gradient="spsa"`) & Central Finite Differences (`gradient="finite_diff"`)
- **SPSA** perturbs all parameters simultaneously using Rademacher vectors $\Delta \in \{-1, +1\}^P$, estimating gradients in $2K$ circuit evaluations independent of parameter count $P$.
- **Finite differences** evaluate $\frac{\mathcal{E}(p_k + \epsilon) - \mathcal{E}(p_k - \epsilon)}{2\epsilon}$ for reference verification.

## 4. Noise Channels (Kraus Operators)

For $n \le 8$ qubits, `NoisySimulatorBackend` evolves the exact density matrix $\rho \mapsto \sum_k K_k \rho K_k^\dagger$:
- **1Q Depolarizing** ($p$): $\{ \sqrt{1 - \frac{3}{4}p}\,I, \sqrt{\frac{p}{4}}\,X, \sqrt{\frac{p}{4}}\,Y, \sqrt{\frac{p}{4}}\,Z \}$.
- **2Q Depolarizing** ($p$): uniform Pauli twirling over the 15 non-identity two-qubit Pauli pairs with probability $p/16$ each.
- **Phase Damping** ($\gamma$): $\{ \mathrm{diag}(1, \sqrt{1-\gamma}), \mathrm{diag}(0, \sqrt{\gamma}) \}$.
- **Amplitude Damping** ($\gamma$): $\{ \begin{pmatrix}1 & 0\\0 & \sqrt{1-\gamma}\end{pmatrix}, \begin{pmatrix}0 & \sqrt{\gamma}\\0 & 0\end{pmatrix} \}$.
- **Symmetric Readout Error** ($e$): attenuates each $k$-local Pauli expectation by $(1 - 2e)^k$ in exact density-matrix mode and applies independent per-qubit bit-flip noise with probability $e$ during shot sampling.

For $n > 8$ qubits, the runtime switches to Monte Carlo Kraus quantum trajectories.

## 5. Quantum Natural Gradient (Fubini-Study Metric Tensor)

For pure state $|\psi(\theta)\rangle = U(x, \theta)|0\rangle$, the Fubini-Study Quantum Geometric Tensor (metric tensor) is:
$$F_{ij} = \mathrm{Re}\!\left(\langle \partial_i \psi | \partial_j \psi \rangle - \langle \partial_i \psi | \psi \rangle \langle \psi | \partial_j \psi \rangle\right)$$

`QuantumNaturalGradientOptimizer` (`optimizer="qng"`) computes $F$ in Rust via exact forward tangent evolution ($\frac{\partial U_g}{\partial \theta} = G_g U_g(\theta)$), applies exponential moving average smoothing $F_{\text{ema}}$, and solves the damped linear system:
$$(F_{\text{ema}} + \lambda I)\,g_{\text{nat}} = g$$

## 6. Error Mitigation (Unitary Folding ZNE & Readout Inversion)

- **Global Unitary Folding:** For odd noise scale factor $k \in \{1, 3, 5, \dots\}$, replaces $U$ with $U (U^\dagger U)^{(k-1)/2}$. In noiseless simulation the output is invariant to machine precision; under depolarizing/damping noise, the effective error scales approximately linearly/polynomially with $k$.
- **Richardson Extrapolation (ZNE):** Evaluates noisy expectations $\{E(k_i)\}$ and computes $E(0) = \sum_i w_i E(k_i)$ using Lagrange coefficients $w_i = \prod_{j \ne i} \frac{-k_j}{k_i - k_j}$.
- **Readout Mitigation:** Empirically estimates per-qubit symmetric assignment error $e_q$ from $|0\rangle^{\otimes n}$ and $|1\rangle^{\otimes n}$ calibration circuits and rescales each $k$-local Pauli term by $\prod_{q \in S} (1 - 2e_q)^{-1}$ clamped to $[-1, 1]$.
