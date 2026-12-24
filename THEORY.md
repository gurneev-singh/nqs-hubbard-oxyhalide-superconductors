# Theoretical & Algorithmic Foundation — Periodic Hubbard NQS Discovery Pipeline

This document records the complete mathematical, physical, and algorithmic framework implemented in the repository (`src/nqs_hubbard/` and `scripts/`), together with all verified results obtained on `$0` compute (`GTX 1650 4 GB` + `Kaggle T4 x2`).

---

## 1. Physical Model & Lattice Geometry

### 1.1 The 2D $t\text{–}t'\text{–}U$ Hubbard Hamiltonian
On an $L_x \times L_y$ periodic square torus with $N = L_x L_y$ spatial sites (`src/nqs_hubbard/lattice.py`, `src/nqs_hubbard/hamiltonian.py`), we study the single-band Fermi-Hubbard model (`build_hubbard_operator`):

$$H = -t \sum_{\langle i,j \rangle, \sigma \in \{\uparrow,\downarrow\}} \left( c^\dagger_{i\sigma} c_{j\sigma} + c^\dagger_{j\sigma} c_{i\sigma} \right) - t' \sum_{\langle\langle i,j \rangle\rangle, \sigma \in \{\uparrow,\downarrow\}} \left( c^\dagger_{i\sigma} c_{j\sigma} + c^\dagger_{j\sigma} c_{i\sigma} \right) + U \sum_{i=1}^{N} n_{i\uparrow} n_{i\downarrow}$$

* **Geometry (`build_square_torus`):** Site $(x, y)$ maps to index $i = (x \bmod L_x) L_y + (y \bmod L_y)$. Unique undirected nearest-neighbor (`nn_edges`, shifts $(\pm 1, 0), (0, \pm 1)$) and next-nearest-neighbor (`nnn_edges`, shifts $(\pm 1, \pm 1)$) bond sets avoid double-counting wrap-around bonds on small tori; for all $L_x, L_y \ge 3$, `assert_full_coordination` verifies exactly $2N$ NN bonds and $2N$ NNN bonds.
* **Hilbert Space & Spin-Sector Convention (`build_hubbard_hilbert`):** Fixed fermion-number sector $(N_\uparrow, N_\downarrow)$ using NetKet `SpinOrbitalFermions(n_orbitals=N, s=0.5, n_fermions_per_spin=(n_dn, n_up))`. In NetKet's convention, $s_z = -1$ ($\downarrow$) occupies orbitals $[0, N)$ and $s_z = +1$ ($\uparrow$) occupies orbitals $[N, 2N)$.
* **Hilbert Space Dimension Wall:** For the `8×8` doped benchmark ($28\uparrow, 28\downarrow$, filling $n = 56/64 = 0.875$),
  $$\dim \mathcal{H} = \binom{64}{28}^2 \approx 2.34 \times 10^{36},$$
  making exact diagonalization impossible beyond $\sim 4\times 4$ and making unbiased auxiliary-field QMC suffer the fermionic sign problem when doped ($n \neq 1$) with $U/t \approx 8$ and $t' \neq 0$.

### 1.2 Peierls Boundary Flux Extension
For twisted-boundary / stiffness probing (`bond_peierls_phase`, `build_twisted_hubbard_operator`), directed hopping $u \to v$ acquires a Peierls phase under boundary twist $\mathbf{\Phi} = (\Phi_x, \Phi_y)$ (requiring $L_x \ge 3$ if $\Phi_x \neq 0$, $L_y \ge 3$ if $\Phi_y \neq 0$):

$$\theta_{u\to v} = \Phi_x \frac{\Delta x}{L_x} + \Phi_y \frac{\Delta y}{L_y}, \qquad H_{\text{hop}}(u \leftrightarrow v) = -t_{\text{bond}} \left( e^{i\theta_{u\to v}} c^\dagger_v c_u + e^{-i\theta_{u\to v}} c^\dagger_u c_v \right)$$

where $(\Delta x, \Delta y)$ are minimum-image signed displacements in $[-L/2, L/2]$.

---

## 2. Neural Quantum State Architecture: `PeriodicRelPairTransformer`

Implemented in `src/nqs_hubbard/models/relpair_transformer.py` (with `FactoredTorusBlock` in `src/nqs_hubbard/models/transformer_pairing.py`), the wavefunction combines:
1. exact fermion antisymmetry via multi-determinant spin-singlet **Geminal (AGP) pairing**,
2. exact **2D torus translation equivariance**,
3. **zero-saddle configuration-dependent pair backflow**, and
4. **two-body + neural multi-body Jastrow correlation factors**.

### 2.1 Translation-Equivariant Site Tokenization (`_encode_tokens`)
Each configuration $\mathbf{n} = (\mathbf{n}_\downarrow, \mathbf{n}_\uparrow) \in \{0,1\}^{2N}$ is mapped to $N$ site tokens $\mathbf{x}_i \in \mathbb{R}^4$:

$$\mathbf{x}_i = \Bigl[\; (n_{i\uparrow} + n_{i\downarrow}) - 1, \quad n_{i\uparrow} - n_{i\downarrow}, \quad n_{i\uparrow} n_{i\downarrow}, \quad (1 - n_{i\uparrow})(1 - n_{i\downarrow}) \;\Bigr]$$

encoding net site charge fluctuation, local spin polarization, doublon presence, and holon presence.

### 2.2 Relative-Bias 2D Torus Self-Attention (`FactoredTorusBlock`)
After linear embedding (`d_model=64`), $L=3$ Pre-LN residual transformer blocks apply multi-head attention (`n_heads=4`, `mlp_ratio=2`, SiLU MLP) across all $N$ sites using the torus relative-displacement lookup table:

$$\text{rel\_table}[i, j] = \bigl((x_i - x_j) \bmod L_x\bigr) L_y + \bigl((y_i - y_j) \bmod L_y\bigr)$$

$$\alpha^{(h)}_{ij} = \operatorname{softmax}_j\!\left( \frac{\mathbf{q}^{(h)}_i \cdot \mathbf{k}^{(h)}_j}{\sqrt{d_{\text{head}}}} + B^{(h)}_{\text{rel\_table}[i,j]} \right)$$

Because attention logits depend only on $\mathbf{x}_i$, $\mathbf{x}_j$, and periodic displacement $\Delta\mathbf{r}_{ij}$, translating any electron configuration by torus shift $\mathbf{a}$ translates the hidden site features $\mathbf{h}_i \mapsto \mathbf{h}_{i+\mathbf{a}}$ identically.

### 2.3 $d+is$ BCS Relative Geminal + Zero-Saddle Pair Backflow
For $K = n_{\text{det}}$ determinant sectors ($K=4$), base relative pairing vectors $g^{(0)}_k(\Delta\mathbf{r})$ are initialized (`bcs_relative_geminal`) from the non-interacting $t\text{–}t'$ dispersion and $d+is$ pairing gap ($\Delta_0 \approx 0.50$, $s_0 \approx 0.05$):

$$\varepsilon(\mathbf{k}) = -2t(\cos k_x + \cos k_y) - 4t'\cos k_x \cos k_y, \qquad \Delta(\mathbf{k}) = \Delta_0(\cos k_x - \cos k_y) + s_0$$

$$g_k(\mathbf{k}) = \frac{\sqrt{(\varepsilon(\mathbf{k})-\mu)^2 + \Delta(\mathbf{k})^2 + 10^{-4}} - (\varepsilon(\mathbf{k})-\mu)}{\Delta(\mathbf{k})}, \qquad g^{(0)}_k(\Delta\mathbf{r}) = \frac{1}{N} \sum_{\mathbf{k}} g_k(\mathbf{k}) \cos(\mathbf{k}\cdot\Delta\mathbf{r})$$

From the final transformer hidden states $\mathbf{h}_i$, spin-resolved projections over $C = n_{\text{pair\_channels}} = 8$ symmetry basis kernels $R_{kc}(\Delta\mathbf{r})$ (`build_relative_pair_kernels`: base BCS, onsite doublon, NN $s$/$d$-wave, NNN diagonal, damped Néel polaron $(-1)^{\Delta x + \Delta y}e^{-r/2}$, and $x/y$ stripes) generate configuration-dependent backflow modulations bounded by $\beta = \text{backflow\_scale} = 0.50$:

$$u_{kc,i}(\mathbf{n}) = \beta \tanh\!\bigl((W_{\uparrow}\mathbf{h}_i)_{kc}\bigr), \qquad v_{kc,j}(\mathbf{n}) = \beta \tanh\!\bigl((W_{\downarrow}\mathbf{h}_j)_{kc}\bigr)$$

$$\delta G_{k,ij}(\mathbf{n}) = \sum_{c=1}^{C} \bigl(u_{kc,i} + v_{kc,j} + u_{kc,i} v_{kc,j}\bigr) R_{kc,\text{rel\_table}[i,j]}$$

Including both linear ($u + v$) and bilinear ($uv$) terms eliminates the zero-gradient saddle point at zero backflow initialization, while determinant-wise **Frobenius normalization** removes the radial scale null mode from the Quantum Geometric Tensor:

$$G^{\text{bf}}_{k,ij}(\mathbf{n}) = \frac{\sqrt{N_{\text{elec}}}}{\sqrt{\sum_{a,b}\bigl(G^{(0)}_{k,ab} + \delta G_{k,ab}(\mathbf{n})\bigr)^2 + 10^{-8}}} \bigl(G^{(0)}_{k,ij} + \delta G_{k,ij}(\mathbf{n})\bigr)$$

### 2.4 Jastrow Factors & Multi-Determinant Antisymmetry
1. **Two-body relative Jastrow (`log_j`):**
   $$\log J_2(\mathbf{n}) = \frac{1}{2}\mathbf{n}_\downarrow^\top J_{\text{same}} \mathbf{n}_\downarrow + \frac{1}{2}\mathbf{n}_\uparrow^\top J_{\text{same}} \mathbf{n}_\uparrow + \mathbf{n}_\downarrow^\top J_{\text{opp}} \mathbf{n}_\uparrow$$
   initialized with Gutzwiller onsite penalty $J_{\text{opp}}(0,0) = -0.80$.
2. **Multi-body neural Jastrow (`log_nj`):**
   $$\log J_N(\mathbf{n}) = \sum_{i=1}^{N} W_{\text{out}} \operatorname{SiLU}\!\bigl(W_{\text{in}}\mathbf{h}_i\bigr)$$
3. **Total wavefunction (`eval_with_indices`):** Extracting sorted occupied site lists $i_\uparrow = \{r_1 < \dots < r_{N_\uparrow}\}$, $i_\downarrow = \{s_1 < \dots < s_{N_\downarrow}\}$,

$$\Psi(\mathbf{n}) = \exp\!\bigl(\log J_2(\mathbf{n}) + \log J_N(\mathbf{n})\bigr) \sum_{k=1}^{K} \det\!\Bigl( G^{\text{bf}}_{k}[i_\uparrow, i_\downarrow] \Bigr)$$

evaluated in log-space via `_combine_signed_logdet` using $C^\infty$-smooth $\log\sqrt{S^2 + \varepsilon}$ (`float32` throughout training/eval on GPU).

### 2.5 Complex Peierls Extension (`PeriodicComplexRelPairTransformer`)
In `src/nqs_hubbard/models/complex_relpair.py`, imaginary pairing parameters (`g_rel_imag`), imaginary backflow projections (`pair_proj_up_imag`, `pair_proj_dn_imag`), and a site-summed Jastrow phase (`njastrow_phase_out`) are kept strictly real-valued (`float32`/`float64`) and zero-initialized so that:
* at $\mathbf{\Phi} = (0,0)$ or zero imaginary weights, it reproduces `PeriodicRelPairTransformer` bit-for-bit;
* under $\mathbf{\Phi} \neq (0,0)$, it supports arbitrary time-reversal-breaking complex wavefunction phases without fragile complex-weight optimizers.

---

## 3. Variational Optimization: VMC & Clip-Consistent SPRING

### 3.1 Variational Principle & MCMC Sampling
Minimizing the variational Rayleigh quotient
$$E(\theta) = \frac{\langle \Psi_\theta | H | \Psi_\theta \rangle}{\langle \Psi_\theta | \Psi_\theta \rangle} = \mathbb{E}_{\mathbf{n} \sim |\Psi_\theta|^2}\!\bigl[E_{\text{loc}}(\mathbf{n})\bigr], \qquad E_{\text{loc}}(\mathbf{n}) = \sum_{\mathbf{n}'} H_{\mathbf{n}\mathbf{n}'} \frac{\Psi_\theta(\mathbf{n}')}{\Psi_\theta(\mathbf{n})}$$
uses `MetropolisFermionHop` (`spin_symmetric=True`, `n_chains=16`) over the combined NN + NNN torus graph (`build_sampler_graph`), preventing walkers from getting kinetically trapped by Mott repulsion at $U/t = 8$.

### 3.2 Stochastic Reconfiguration (SPRING) & Clip-Consistent Momentum
`scripts/train_stage5a.py` uses NetKet's `VMC_SR` (SPRING min-SR formulation) with cosine-annealed learning rate $\eta_t$ and diagonal QGT shift $\lambda_t$. When global parameter-step clipping (`optax.clip_by_global_norm(max_dp_norm)`) activates before `sgd(lr)` (`build_clip_first_optimizer`), `ClipConsistentSPRINGCallback` (`src/nqs_hubbard/optimizers.py`) rescales the internal SPRING history vector `_old_updates` by the exact clip factor:

$$\text{if } \|\Delta p\| > \Delta_{\max}: \quad \Delta p_{\text{old}} \leftarrow \frac{\Delta_{\max}}{\|\Delta p\|}\, \Delta p_{\text{old}}$$

preventing SPRING momentum wind-up across clipped steps.

### 3.3 Empirical Coupling-Scale Step-Size Law
QGT curvature scales strongly with interaction strength $U/t$:
* **Strong coupling ($U/t = 8$):** `lr_start=0.02`, `shift=1e-2 -> 1e-3`, `max_dp_norm=15.0` converges smoothly.
* **Weak coupling ($U/t = 2$, metallic regime):** The flatter potential causes `lr=0.02` to overshoot determinant nodal boundaries (`||dp||` spiked to `1,087` on `8×8` `weak_u2`), whereas scaling step size down (`lr_start=0.005 -> 0.0004`, `shift=2e-2 -> 3e-3`, `max_dp_norm=5.0`) cured the divergence cleanly (`||dp|| = 7.08`, monotonic descent).

---

## 4. Cross-Lattice Relative-Kernel Transfer

In `src/nqs_hubbard/transfer.py` (`transfer_torus_relative_array`, `transfer_relpair_variables`):
* All MLP, attention projection, LayerNorm, and backflow projection tensors are **independent of lattice size $(L_x, L_y)$** and transfer identically across `8×8 -> 12×12 -> 16×16`.
* Displacement-indexed parameters (`g_rel`, `g_rel_imag`, `jastrow_same`, `jastrow_opp`, `R_rel`, `rel_bias`) map from signed source offsets $s \in [-L_{\text{src}}/2, L_{\text{src}}/2]$ into the target torus grid, splitting Nyquist boundary sites ($|s| = L_{\text{src}}/2$ for even $L_{\text{src}}$) symmetrically with weight $0.5$.
* Unseen long-range target displacements beyond $|s| > L_{\text{src}}/2$ are zero-padded for pairing/Jastrow vectors (`'zero'`) and filled with the boundary ring average for attention relative bias (`'ring_mean'`), preserving Frobenius norm identically when no unseen weights are initially nonzero.

---

## 5. Physical Observables & Anti-Artifact Controls

All observables are implemented in `src/nqs_hubbard/observables.py`:

1. **Double Occupancy:** $D = \frac{1}{N} \sum_i \langle n_{i\uparrow} n_{i\downarrow} \rangle$ (measures Mott localization vs metallic uncorrelated occupation).
2. **Spin Structure Factor:**
   $$S^z(\mathbf{q}) = \frac{1}{N} \sum_{i,j} e^{-i\mathbf{q}\cdot(\mathbf{r}_i - \mathbf{r}_j)} \langle S^z_i S^z_j \rangle$$
   checks antiferromagnetic order at $\mathbf{q} = (\pi,\pi)$ vs competing stripe peaks $\mathbf{q} \neq (\pi,\pi)$.
3. **Charge Structure Factor & Phase-Separation Guard:**
   $$N(\mathbf{q}) = \frac{1}{N} \sum_{i,j} e^{-i\mathbf{q}\cdot(\mathbf{r}_i - \mathbf{r}_j)} \bigl\langle (n_i - \bar{n})(n_j - \bar{n}) \bigr\rangle$$
   Low long-wavelength $N(\mathbf{q}_{\min})$ at $\mathbf{q}_{\min} = (2\pi/L_x, 0)$ rules out macroscopic hole clumping / phase separation.
4. **One-Body Green's Function & Momentum Occupancy:**
   $$G(\Delta\mathbf{r}) = \frac{1}{4N} \sum_{i,\sigma} \bigl\langle c^\dagger_{i\sigma} c_{i+\Delta\mathbf{r},\sigma} + \text{h.c.} \bigr\rangle, \qquad n(\mathbf{k}) = \frac{1}{N} \sum_{i,j,\sigma} \cos\bigl(\mathbf{k}\cdot(\mathbf{r}_i-\mathbf{r}_j)\bigr) \langle c^\dagger_{i\sigma} c_{j\sigma} \rangle$$
   Note $G(0,0) = n/2$ (per-spin occupation normalized); suppressed $G(2,0)$ diagnoses Mott insulating arrest, while sharp drops between $(0,0), (\pi,0)$ and $(\pi/2,\pi/2), (\pi,\pi)$ diagnose the Fermi surface.
5. **$d$-Wave Singlet Pairing & Disconnected Wick Subtraction (`P_dd_vertex`):**
   Defining singlet bond operator $\Delta_{ij} = \frac{1}{\sqrt{2}}(c_{i\uparrow} c_{j\downarrow} - c_{i\downarrow} c_{j\uparrow})$ and $d$-wave combination $\Delta^d_i = \Delta_{i,i+\hat{x}} - \Delta_{i,i+\hat{y}}$,

   $$P_{dd}(\mathbf{r}) = \frac{1}{N} \sum_i \bigl\langle (\Delta^d_i)^\dagger \Delta^d_{i+\mathbf{r}} \bigr\rangle$$

   Because a plain non-interacting metal already produces positive $P_{dd}(\mathbf{r})$ from chance Fermion exchange, `compute_dwave_disconnected_wick` computes the exact uncorrelated Wick background from measured canonical $G(\Delta\mathbf{r})$ offsets (with bond directions $\mathbf{a}, \mathbf{b} \in \{(1,0), (0,1)\}$ and $d$-wave signs $s_a, s_b \in \{+1, -1\}$):

   $$P_{dd}^{\text{disc}}(\mathbf{r}) = \sum_{\mathbf{a},\mathbf{b}} s_a s_b \Bigl[ G(\mathbf{r})\,G(\mathbf{r} + \mathbf{b} - \mathbf{a}) + G(\mathbf{r} + \mathbf{b})\,G(\mathbf{r} - \mathbf{a}) \Bigr]$$

   $$P_{dd}^{\text{vertex}}(\mathbf{r}) = P_{dd}(\mathbf{r}) - P_{dd}^{\text{disc}}(\mathbf{r})$$

   Only non-zero long-range $P_{dd}^{\text{vertex}}(\mathbf{r})$ ($r \ge 2.8$) proves genuine interaction-driven Cooper pair correlations beyond a Fermi gas.

---

## 6. Verified Benchmarks & Measured Results (Observed in Code & Logs)

### 6.1 Exact Unit Verification (`scripts/verify_stage5a.py`)
* Twisted Hamiltonian (`flux != 0`) matches exact diagonalization to `2.22e-16`.
* Jordan-Wigner fermionic sign checks match to `(4.06e-16, 1.24e-15)` and `1.477e-15`.
* Pure closed-shell `(2up, 2dn)` Slater determinant Wick cancellation gives exact `max|P_dd - P_dd_disc| = 5.551e-17`.
* `8×8 -> 12×12 -> 16×16` kernel transfer preserves Frobenius norms identically (`7.9373 / 7.9373` and `10.5830 / 10.5830`).

### 6.2 `4×4` Calibrated Physics Controls (`GTX 1650`, 4,096 eval samples)
| Regime (`4×4`, `t'=-0.2`) | $E/N$ ($t$) | $D$ | $N(\mathbf{q}_{\min})$ | $S^z_{\text{peak}}$ | $G(2,0)$ | $P_{dd}^{\text{vertex}}$ Highlights |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`doped_u8`** ($7\uparrow/7\downarrow, U=8$) | `-0.747289` | `0.04408` | `0.1632` | `0.3152` | `0.09178` | `(2,1)=+0.01255`, `(2,2)=+0.00574` |
| **`mott_u8`** ($8\uparrow/8\downarrow, n=1.0, U=8$) | `-0.384014` | `0.04596` | `0.0621` | `0.4467` | `0.01315` *(7× choked)* | `(2,2)=-0.00242` *(suppressed)* |
| **`weak_u2`** ($7\uparrow/7\downarrow, U=2$) | `-1.265087` | `0.14613` | `0.3146` | `0.2020` | `0.17578` | `(2,0)=-0.00132` *(Fermi step `1.913→0.051`)* |

### 6.3 `8×8` & `12×12` Full-Scale Results (`Kaggle T4 x2`)
| Regime (`t'=-0.2`) | $E/N$ ($t$) | $D$ | $S^z(\pi,\pi)$ / `peak` | $N(\mathbf{q}_{\min})$ | $P_{dd}(r \ge 2.8)$ | **$P_{dd}^{\text{vertex}}(r \ge 2.8)$** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`8×8` Stage 4 Doped** (`28↑/28↓, U=8`, `525` steps, `8k` eval) | `-0.736594 ± 0.000445` | `0.04010` | `0.5715` (`0.5732`) | `0.0876` | `+0.01174 ± 0.00035` | **`+0.01132 ± 0.00035` (`32.3σ`)** |
| **`8×8` `tp_-0.30`** (`28↑/28↓, U=8, t'=-0.3`, `250` steps, `8k` eval) | `-0.736001 ± 0.000483` | `0.03985` | `0.6023` (`0.6023`) | `0.0874` | `+0.01055 ± 0.00039` | **`+0.01014 ± 0.00039` (`26.0σ`)** |
| **`8×8` `tp_0.00`** (`28↑/28↓, U=8, t'=0.0`, `250` steps, `8k` eval) | `-0.748559 ± 0.000357` | `0.04168` | `0.7116` (`0.7116`) | `0.0971` | `+0.01320 ± 0.00042` | **`+0.01275 ± 0.00042` (`30.4σ`)** |
| **`8×8` `tp_+0.20`** (`28↑/28↓, U=8, t'=+0.2`, `250` steps, `8k` eval) | `-0.768716 ± 0.000459` | `0.04390` | `0.6827` (`0.6827`) | `0.1016` | `+0.01590 ± 0.00099` | **`+0.01543 ± 0.00099` (`15.6σ`)** |
| **`8×8` `u6_tp-0.20`** (`28↑/28↓, U=6, t'=-0.2`, `250` steps, `8k` eval) | `-0.835521 ± 0.000394` | `0.05953` | `0.6035` (`0.6035`) | `0.1005` | `+0.01502 ± 0.00057` | **`+0.01429 ± 0.00057` (`25.1σ`)** |
| **`8×8` `u10_tp-0.20`** (`28↑/28↓, U=10, t'=-0.2`, `250` steps, `8k` eval) | `-0.671043 ± 0.000426` | `0.02721` | `0.6577` (`0.6577`) | `0.0815` | `+0.00806 ± 0.00042` | **`+0.00779 ± 0.00042` (`18.5σ`)** |
| **`8×8` `mott_u8_n1.0`** (`32↑/32↓, U=8`, `150` steps, `8k` eval) | `-0.449920 ± 0.001188` | `0.05221` | **`1.6389` (`1.6389`)** | **`0.0308`** | `+0.00144 ± 0.00097` | **`+0.00139 ± 0.00097` (`1.4σ`, zero)** |
| **`8×8` `weak_u2`** (`28↑/28↓, U=2`, `Slater+SPRING`, `200` steps, `8k` eval) | `-1.225244 ± 0.000247` | `0.15036` | `0.2438` (`0.2438`) | `0.1852` | `+0.00445 ± 0.00031` | **`+0.00002 ± 0.00031` (`0.06σ`, zero)** |
| **`12×12` `stage5a_12x12_u8.0_tp-0.2`** (`63↑/63↓, U=8`, `400` transfer steps, `1k` eval) | `-0.72047` | `0.0405` | `Sz_peak = 0.782` | `0.0701` | — (`G(2,0)=0.0165`) | **`+0.00688 ± 0.00061` (`11.3σ`, survives)** |

* **Hardware & Scaling:** `8×8 -> 12×12` (`63↑/63↓`, `114,208` params) converged smoothly from `-0.552714 -> -0.722028` (`best`) across `400` transfer steps on `Kaggle T4 x2` (`94.2 s/step`, `5,409 / 4,667 MiB` VRAM, `R_hat = 1.0115`) and retained `~61%` of the `8×8` connected pairing amplitude (`+0.00688 ± 0.00061`, `11.3σ`) at long range with `N(q_min) = 0.0701`; `12×12 -> 16×16` (`112↑/112↓`, `119,808` params) also compiled cleanly inside `1,684 MiB` VRAM on `GTX 1650`.
* **Completed Stage 5a $(U/t, t'/t)$ Pairing Trends (`8×8`, $n=0.875$):** At fixed $t'/t = -0.2$, vertex pairing rises from zero at $U/t = 2$ (`+0.00002`) to `+0.01429` at $U/t = 6$ ($D=0.05953$), stays strong at $U/t = 8$ (`+0.01132`, $D=0.04010$), and drops to `+0.00779` at $U/t = 10$ ($D=0.02721$) as Mott correlation squeezes double occupancy and enhances $S^z(\pi,\pi)$ (`0.6577`). Across $t'/t \in [-0.3, +0.2]$ at $U/t = 8$, connected pairing rises monotonically from `+0.01014` (`-0.3`) through `+0.01132` (`-0.2`) and `+0.01275` (`0.0`) to `+0.01543` (`+0.2`), while $N(\mathbf{q}_{\min}) \in [0.0815, 0.1016]$ rules out phase separation across every doped run.

---

## 7. Real-Material Funnel (Stage 5b) & Scope Boundaries

### 7.1 From Hubbard Parameters to Real `1 atm` Crystals
1. **Stage 5a Complete:** Full `8×8` calibration (`weak_u2 = +0.00002`, `mott_u8_n1.0 = +0.00139`), full `(U/t, t'/t)` sweep (`U = 2, 6, 8, 10` at `t' = -0.2` and `t' = -0.3, -0.2, 0.0, +0.2` at `U = 8`, identifying peak `8×8` pairing in `U/t ≈ 6–8` and `t'/t ∈ [0.0, +0.2]`), and `12×12` finite-size survival (`+0.00688 ± 0.00061`, `11.3σ`) are verified and recorded.
2. **Stage 5b Phase 1 Complete (`src/nqs_hubbard/materials/`, `scripts/verify_stage5b_anchors.py`):**
   * **Strict Redox / `d⁹` Chemistry (`smact_screen.py`):** Enforces closed-shell anions (`O²⁻`, `F⁻`, etc.) and target $d^{9\pm\delta}$ valence windows (`8/8` checks passed, rejecting unphysical hyperoxides like `La2CuO10` and `d⁰` `SrTiO3`).
   * **Electronic Sublattice Topology (`topology.py`):** Isolates equatorial `M–X` bonds before periodic rank analysis (`dim=2`, `4`-fold square plaquette, `ap_rat`, `M–X–M` angle, inter-sheet spacing) so `3D` ionic crystals with `2D` active sheets pass (`HgBa2CuO4`, `La2CuO4`, `NdNiO2`) while `1D` chains (`Sr2CuO3`, `dim=1`) and `3D` rocksalts (`NiO`, `dim=3`) fail (`6/6` exact classification).
   * **`0 GPa` GPU Relaxation & Stability (`relax_mace.py`):** Verified `MACE medium-mpa-0` (`float64` on `GTX 1650`, `1,707 MiB` peak RAM) relaxes `HgBa2CuO4` (`min_gamma=+1.31 THz`), `NdNiO2` (`+2.94 THz`), and `La2CuO4` (`+0.80 THz`, plus `HTT -> LTO` $\sqrt{2}\times\sqrt{2}$ tilt `169.7°` lowering energy by `-12.6 meV/atom` while preserving `2D` sheets).
   * **Wannier90 + Stage 5a Scoring (`dft_wannier.py`):** Generates `pw.x` + `wannier90.x` decks, parses `*_hr.dat` shells cleanly even when $c < a$ (`NdNiO2`), and maps `(U/t, t'/t, t_z/t, t)` onto the measured Stage 5a pairing dome.
3. **Stage 5b Phase 2 Complete (`scripts/screen_stage5b_candidates.py`, `scripts/run_stage5b_oxhal_sweep.py`, `data/stage5b/`):**
   * **Materials Project `d⁹` Sweep:** Screened `803` SMACT-valid `d⁹` entries down to `102` `2D` square-planar sheets (`95 Cu`, `5 Ag`, `1 Ni`, `1 Au`; `35` experimental, `67` theoretical), then relaxed top `40` at `0 GPa` with `MACE medium-mpa-0` (`gamma_stable` theoretical standouts include `mp-996990 BaAgO2`, `mp-2014274 SrAgO2`, `mp-1147649 LiNiH2`, `mp-1147542 Ba2Cu(SBr)2`, `mp-1214336 BaSmCuBO5`, `mp-1232326 La2AuO4`).
   * **Layered Oxide/Oxyhalide Prototype Sweep & Disorder Filtering:** Screened `89` `1201`/`214_T` candidates (`25/89` retained `2D` sheets), recovering known cuprate/silverate parents (`Ca2Cu(ClO)2`, `Ca2Cu(OF)2`, `Ba2Ag(ClO)2`, `Sr2Ag(ClO)2`, `Sr2Ag(OF)2` at `E_hull ≤ 0.015 eV/at`). A `2×2×1` supercell and cation-swap stress test caught thermodynamic `Zn` antisite disorder in `Ba2ZnCuO4` (`-31.1 meV/swap`) and `Ba2ZnAgO4` (`-569.4 meV/swap`), while `AgPb2(ClO)2` retained its `2D` sheet with octahedral/sheet buckling to `150.0°`.
4. **Stage 5b Phase 3 Batch 1 Executed (Kaggle `31.3 GiB` CPU `QE 7.6 + Wannier90 4.0.4 + SSSP 1.3.0`, recorded in `data/stage5b/dft_results_batch1.json`):**
   * **`HgBa2CuO4` (Calibrated `94 K` Single-Layer Anchor):** Reproduces literature cuprate tight-binding parameters cleanly from scratch (`|t| = 0.430 eV`, `t'/t = -0.198`, `|t_z/t| = 0.004`, `n_EF = 1`, Stage 5a score `4.929 meV` at placeholder `U_Cu = 3.4 eV`, `U/t = 7.91`).
   * **`214_T` Silver Oxyhalides (`Ba2Ag(ClO)2`, `Sr2Ag(ClO)2`, `Sr2Ag(OF)2`):** All three keep isolated single-band `n_EF = 1` Fermi surfaces (`±0.75 eV` frozen window) and razor-thin `2D` confinement (`|t_z/t| = 0.000–0.018`), with hopping rising monotonically as cation/anion size tightens (`0.500 -> 0.565 -> 0.602 eV`, up to `+40%` vs `HgBa2CuO4`).
   * **Matched `hp.x` Linear-Response `U` Calibration (`nq = 2×2×1`, `Cu`/`Ag` atom #1):** Measured bare ortho-atomic linear response on all three: `HgBa2CuO4` (`Cu-3d`) = `9.8774 eV` (`1705.5 s`), `Sr2Ag(OF)2` (`Ag-4d`) = `8.0984 eV` (`3343.8 s`), and `Ba2Ag(ClO)2` (`Ag-4d`) = `7.7256 eV` (`4920.5 s`), directly confirming less dielectric screening from `F⁻` than `Cl⁻`. Scaling 1-band effective `U` relative to `HgBa2CuO4` (`U_eff = 3.40 eV`), both silver oxyhalides move inside the Stage 5a target dome: **`Ba2Ag(ClO)2` hits `U/t = 5.32 -> 6.523 meV` (`132.2%` of `HgBa2CuO4`!)** and **`Sr2Ag(OF)2` hits `U/t = 4.63 -> 5.819 meV` (`118.0%` of `HgBa2CuO4`!)**, while `Sr2Ag(ClO)2` (`t = 0.565 eV`, `4.843 meV` at placeholder `U = 2.4 eV`) awaits its `hp.x` run alongside Batch 2 (`batch2_remaining`).
5. **Stage 5b Phase 4 Complete (`scripts/run_stage5b_doped_and_novel.py`, `data/stage5b/doped_ag_results.json`, `data/stage5b/novel_candidates_ranked.json`):**
   * **Explicit `n = 0.875` Supercell Doping (`2×2×1`, `nat = 28`, `MACE medium-mpa-0`, `0 GPa`):** All `5/5` alkali-substituted `214_T` silver oxyhalides remained dynamically stable (`gamma_stable`), quasi-flat (`mxm = 169.5°–176.1°`), and strongly resistant to dopant–`Ag` antisite mixing (`+700.7` to `+2420.6 meV/swap`). Standout doped host: `KBa7Ag4(ClO)8` (`Ba1.75K0.25AgO2Cl2`, `E_hull = 0.0000 eV/at`, `γ = +1.613 THz`, `mxm = 174.9°`, `apical_ratio = 1.408`, `dopant_swap = +1884.0 meV`), alongside `Ba7NaAg4(ClO)8` (`0.0000`, `+1.539 THz`, `+700.7 meV`) and `RbBa7Ag4(ClO)8` (`0.0000`, `+1.562 THz`, `+2420.6 meV`).
   * **Fresh Zero-Prior-Art Layered Prototype Sweep (`228` SMACT-balanced prototypes -> `178` flat `2D` -> `37` low-hull `≤ 0.08 eV/at` stress-tested with Gamma phonons + `2×2×1` + cation-swap wall):** `35/37` passed positive `γ > 0 THz`, `2×2×1` sheet retention, and positive cation-swap resistance (`31/37` with `mxm_2x2 ≥ 175°`). Alongside rediscovering known cuprate parents (`Sr2Cu(ClO)2`, `Sr2Cu(BrO)2`, `Ca2Cu(BrO)2`, `Ba2Cu(ClO)2`, `Ba2Cu(BrO)2`, `Ba2Cu(OF)2`), this uncovered unindexed (`0` literature/database hits) mixed-halide/mixed-spacer Janus `214_T` and chalcohalide candidates led by `Sr2CuBrClO2` (`E_hull = 0.0000`, `+2.062 THz`, `178.7°`), `Ca2CuBrClO2` (`0.0058`, `+2.199 THz`, `179.7°`), `Ba2AgBrClO2` (`0.0000`, `+1.530 THz`, `179.7°`), `Ba2Ag(BrO)2` (`0.0000`, `+1.554 THz`, `179.7°`), `BaSrAg(ClO)2` (`0.0159`, `+1.444 THz`, `178.9°`), `SrCaCuBrClO2` (`0.0197`, `+2.089 THz`, `179.8°`), `SrCaCu(ClO)2` (`0.0265`, `+2.783 THz`, `179.9°`), and `Ba2Ag(SBr)2` (`0.0059`, `+0.811 THz`, `179.7°`), queued for Kaggle DFT + Wannier90 + `projwfc.x` (`d–p` multi-band) + `hp.x` + hole-doped `tot_charge = +0.125` confirmation.
6. **Stage 5b Phase 5 Complete — Kaggle `Batch 2 + hp.x` (`hp_final5`), `projwfc.x` PDOS & Dedicated `Ag²⁺` Inventor (`data/stage5b/stage5b_master_candidates.csv`, `data/stage5b/ag_novel_ranked.json`):**
   * **All `5/5` Cell 5 Finalists Cleared `n_EF = 1` + `DOME_OK` + Beat `HgBa2CuO4` (`4.933 meV`):**
     * **`Ba2AgBrClO2`** (**`0` prior art**, `E_hull = 0.0000`): `|t| = 0.550 eV`, `t'/t = +0.005`, `|t_z/t| = 0.001`, `36/56%` (`Ag-d / lig-p`), `U_hp = 7.6517 eV` (`U/t = 4.79`) -> **`5.990 meV` (`121.4%` of `HgBa2CuO4`)**.
     * **`Sr2Ag(ClO)2`** (*Batch 1 completion*, `E_hull = 0.0029`): `|t| = 0.565 eV`, `t'/t = -0.015`, `|t_z/t| = 0.002`, `39/52%` (`Ag-d / lig-p`), `U_hp = 7.7032 eV` (`U/t = 4.69`) -> **`5.870 meV` (`119.0%` of `HgBa2CuO4`)**.
     * **`Ca2CuBrClO2`** (**`0` prior art**, `E_hull = 0.0058`): `|t| = 0.446 eV`, `t'/t = -0.105`, `|t_z/t| = 0.002`, `53/41%` (`Cu-d / lig-p`), `U_hp = 9.9535 eV` (`U/t = 7.68`) -> **`5.577 meV` (`113.1%` of `HgBa2CuO4`)**.
     * **`BaSrAg(ClO)2`** (**`0` prior art**, `E_hull = 0.0159`): `|t| = 0.540 eV`, `t'/t = -0.026`, `|t_z/t| = 0.003`, `36/58%` (`Ag-d / lig-p`), `U_hp = 7.1472 eV` (`U/t = 4.56`) -> **`5.284 meV` (`107.1%` of `HgBa2CuO4`)**.
     * **`SrCaCu(ClO)2`** (**`0` prior art**, `E_hull = 0.0265`, `+2.78 THz`): `|t| = 0.432 eV`, `t'/t = -0.114`, `|t_z/t| = 0.002`, `52/43%` (`Cu-d / lig-p`), `U/t = 7.88` (ref. `3.40 eV`) -> **`5.237 meV` (`106.2%` of `HgBa2CuO4`)**.
   * **`projwfc.x` False-Positive Guard & Hole-Doping Verification:** `Ba2Ag(SBr)2` showed `n_EF = 1` (`5.23 meV` single-band), **but** `projwfc.x` flagged `Ag-d = 20.0%` vs `ligand-p = 77.8%` (`gap_dp = -1.447 eV`), catching heavy `S-3p` hole dilution. Explicit hole doping of `Ba2Ag(ClO)2` (`tot_charge = +0.125`) maintained `n_EF = 1` and `87.9%` `Ag-d + lig-p` weight (`t` narrowing to `0.228`, `t'/t = +0.828` awaits `.wout` window inspection). `Sr2CuBrClO2` (`4.65 meV`, `95.1%` sheet) and `SrCaCuBrClO2` (`4.59 meV`, `94.4%` sheet) passed as secondary `Cu` backups.
   * **Dedicated `Ag²⁺` Inventor (`scripts/run_stage5b_ag_inventor.py`, `168 -> 93 -> 30` at `E_hull ≤ 0.08`, all `30/30` `gamma_stable`):** Uncovered `0`-prior-art `Sr`-spaced **`2`-layer Silver bilayers** (`Ba2SrAg2BrClO4`, `Ba2SrAg2(BrO2)2`, `Sr3Ag2(BrO2)2` at `E_hull = 0.0000`, `γ = +0.78–0.82 THz`; pure-Cl `Ba2SrAg2(ClO2)2` at `0.0059`, `+0.86 THz`) plus `5`-coordinate pyramid `CsCaAgO2F` (`0.0412`) and `I`-variants (`I⁻ -> AgI` redox risk caveat), queued next for bilayer `QE + Wannier` verification and compiled in `data/stage5b/stage5b_master_candidates.csv`.
7. **Stage 5b Phase 6 Complete — Kaggle Batch 3 (`ag_new_batch3`: Bilayers & Pyramid `CsCaAgO2F` + `hp.x`, updated `data/stage5b/stage5b_master_candidates.csv`):**
   * **All `3/3` Top Batch 3 Finalists Cleared `hp.x` + `DOME_OK` + Surpassed `130%` of `HgBa2CuO4` (`4.933 meV`):**
     * **`Ba2SrAg2(ClO2)2`** (**`0` prior art**, `2`-layer pure `Cl⁻`, `E_hull = 0.0059`, `γ = +0.857 THz`): `n_EF = 2`, `|t| = 0.503 eV`, `t'/t = -0.051`, `|t_z/t| = 0.001`, `t_perp/t = 0.231`, `sheet_split = 0.000 eV`, `37.3/56.9%` (`Ag-d / lig-p`), `gap_dp = -1.109 eV`, `U_hp = 8.2282 eV` (`9592.7 s`, `U/t = 5.63`) -> **`7.082 meV` (`143.6%` of `HgBa2CuO4`)** (#1 overall).
     * **`CsCaAgO2F`** (**`0` prior art**, `1`-layer pyramid oxyfluoride, `E_hull = 0.0412`, `γ = +1.056 THz`): `n_EF = 1`, `|t| = 0.468 eV`, `t'/t = -0.178`, `|t_z/t| = 0.001`, `35.9/59.3%` (`Ag-d / lig-p`), `gap_dp = -0.366 eV`, `U_hp = 8.0384 eV` (`1570.7 s`, `U/t = 5.92`) -> **`6.633 meV` (`134.5%` of `HgBa2CuO4`)** (#1 zero-prior-art `1`-layer).
     * **`BaSrAg(BrO)2`** (**`0` prior art**, `1`-layer pure `Br⁻`, `E_hull = 0.0000`, `γ = +1.68 THz`): `n_EF = 1`, `|t| = 0.482 eV`, `t'/t = -0.037`, `|t_z/t| = 0.037`, `35.0/58.1%` (`Ag-d / lig-p`), `gap_dp = -0.905 eV`, `U_hp = 7.6238 eV` (`2603.2 s`, `U/t = 5.44`) -> **`6.458 meV` (`130.9%` of `HgBa2CuO4`)**.
   * **Additional `0.0000`-Hull Batch 3 Structures (All `n_EF = 1–2`, `91–94%` Active Character, Pre-`hp.x` at `U_est = 2.40 eV`):** `Ba2SrAg2BrClO4` (`5.285 meV`, `107.1%`, `t_perp/t = 0.221`, `split = 0.033 eV`), `Ba2SrAg2(BrO2)2` (`5.235 meV`, `106.1%`, `t_perp/t = 0.221`, `split = 0.000 eV`), `Ba2Ag(BrO)2` (`5.164 meV`, `104.7%`, placeholder `U/t = 4.45`), and `Sr3Ag2(BrO2)2` (`5.125 meV`, `103.9%`, `t_perp/t = 0.206`, `split = 0.000 eV`).

### 7.2 Known Current Limitations (Honest Scope)
1. Single-band effective square-lattice approximation omits multi-orbital physics ($d\text{–}p$ hybridization, Hund's $J_H$, apical-oxygen / phonon interplay) until extended to 2–5 band NQS architectures.
2. Stage 4 `8×8` energy (`-0.7366 t`) lies `~1.9%` above full point-group symmetry-projected Neural Pfaffian SOTA (`-0.75058 t`), and `mott_u8_n1.0` (`150` steps, `-0.450 t`) awaits a clean `400`-step convergence polish for full publication parity.
3. Computational Hubbard + DFT candidacy requires independent physical synthesis, X-ray diffraction, zero-resistance transport, and Meissner-effect confirmation to establish superconductivity in nature.
