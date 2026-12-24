# Ab-Initio and Neural-Quantum-State Discovery of Zero-Prior-Art Layered Copper and Silver Oxyhalides Approaching the Cuprate Pairing Regime

**Author:** Gurneev Singh *(Independent Researcher, Uttar Pradesh, India — Computational Materials & Quantum Many-Body Discovery)*  
**DOI:** [10.5281/zenodo.25609628](https://doi.org/10.5281/zenodo.25609628) (`v1.0.0`, archived on CERN Zenodo)  
**Status:** Open-Science Preprint (`Computational Discovery Complete; Experimental Collaboration Sought`)

---

## Abstract

We present an end-to-end, zero-budget (`$0` cloud/workstation) computational discovery pipeline uniting a translation-equivariant **Neural Quantum State (`PeriodicRelPairTransformer`)** trained on the periodic 2D $t\text{–}t'\text{–}U$ Hubbard model (`4×4`, `8×8`, `12×12` tori), machine-learning interatomic potentials (**MACE `medium-mpa-0`**) for $0\text{ GPa}$ convex-hull and $\Gamma$-phonon stress testing, and first-principles **Quantum ESPRESSO + Wannier90 + `projwfc.x` + `hp.x`** linear-response calibration. Across our `8×8` doped ($n = 0.875$) calibration sweep, disconnected-Wick-subtracted $d$-wave vertex correlations $P_{dd}^{\text{vertex}}(r \ge 2.8)$ vanish cleanly in both the non-interacting-like `U/t = 2` (`+0.00002 ± 0.00031`, $0.06\sigma$) and half-filled Mott `n = 1.0` (`+0.00139 ± 0.00097`, $1.4\sigma$) negative controls, peak strongly in correlated doped regimes (`+0.01429` at $U/t = 6$; `+0.01132`, $32.3\sigma$ at $U/t = 8$), and survive finite-size transfer to `12×12` (`+0.00688 ± 0.00061`, $11.3\sigma$). Screening over `1,300` SMACT-valid and newly constructed layered transition-metal oxides, oxyhalides, oxyfluorides, and chalcohalides—while rejecting anion-hole decoys via `projwfc.x` (`Ba2Ag(SBr)2`: $77.8\%$ S-$p$ vs. $20.0\%$ Ag-$d$)—we identify **eight zero-prior-art `Cu²⁺` and `Ag²⁺` candidates** inside the strong-pairing dome (`0.0000–0.0412 eV/atom` hull, all $\Gamma$-phonon positive). Calibrated against `HgBa2CuO4` ($U_{\text{hp}} = 9.8774\text{ eV}$, $4.933\text{ meV} \equiv 100\%$), our top candidates reach **`7.083 meV` (`143.6%`)** in a two-layer pure-chloride silver bilayer (`Ba2SrAg2(ClO2)2`), **`6.630 meV` (`134.4%`)** in a pyramidal silver oxyfluoride (`CsCaAgO2F`), **`6.459 meV` (`130.9%`)** in a $0.0000$-hull single-layer silver oxybromide (`BaSrAg(BrO)2`), **`5.989 meV` (`121.4%`)** in pure-Ba `Ba2AgBrClO2` ($0.0000$ hull), and **`5.575 meV` (`113.0%`)** in a near-term cuprate validation target (`Ca2CuBrClO2`). We release all standardized `.cif` crystal coordinates, simulated Cu $K\alpha$ powder XRD fingerprints (`120` reflections), balanced solid-state precursor equations, and literature high-pressure synthesis routes to accelerate experimental verification, while emphasizing that computational scores are pairing-scale proxies—not direct $T_c$ guarantees—requiring physical synthesis, XRD, four-probe resistivity, and SQUID Meissner confirmation.

---

## 1. Introduction & Physical Motivation

Unconventional cuprate superconductors owe their high transition temperatures to nearly two-dimensional `CuO2` planes containing spin-$1/2$ $d^9$ `Cu²⁺` ions tuned between weak metallicity and a Mott insulating ground state. Two open bottlenecks motivate this study:
1. **Copper-free `d⁹` chemistry:** Divalent silver (`Ag²⁺`, $4d^9$) sits directly below copper in Group 11 and exhibits large oxygen hybridization, yet no bulk `Ag²⁺` high-$T_c$ superconductor has been experimentally confirmed to date due to extreme oxidizing requirements (`AgO` decomposes above $\sim 123\ ^\circ\text{C}$ and `Ag2O` above $\sim 405\ ^\circ\text{C}$ in ambient air) and lattice buckling in compounds like `AgF2`.
2. **High-cost screening barriers:** Discovering viable layered candidates traditionally combines expensive quantum many-body solvers (`QMC/DMRG`) with slow ab-initio `cRPA` downfolding.

We bridge this gap on consumer and free-tier compute (`4 GB GTX 1650` + `Kaggle T4/CPU`) by training a neural variational solver on periodic Hubbard tori, verifying exact negative controls with Wick-background subtraction, and coupling the resulting parameter map directly to `MACE`, `Quantum ESPRESSO 7.6`, `Wannier90 4.0.4`, `projwfc.x`, and linear-response `hp.x`.

---

## 2. Computational Methods

### 2.1 Neural Quantum State Solver (`PeriodicRelPairTransformer`)
Full mathematical details appear in [THEORY.md](THEORY.md). Briefly, on periodic $L_x \times L_y$ square tori ($H = -t\sum_{\langle i,j\rangle,\sigma} c^\dagger_{i\sigma} c_{j\sigma} - t'\sum_{\langle\langle i,j\rangle\rangle,\sigma} c^\dagger_{i\sigma} c_{j\sigma} + U\sum_i n_{i\uparrow}n_{i\downarrow}$):
* **Architecture:** `PeriodicRelPairTransformer` (`114k–120k` parameters) encodes charge/spin/doublon/holon occupation tokens into $L=3$ torus-translation-equivariant self-attention blocks (`d_model=64`, `n_heads=4`), generating $8$-channel configuration-dependent pair backflow ($\beta = 0.50$) over $K = 4$ Frobenius-normalized $d+is$ BCS geminal determinants multiplied by two-body and neural multi-body Jastrow factors.
* **Optimization & Transfer:** Trained with NetKet `VMC_SR` (SPRING) and clip-consistent momentum rescaling (`ClipConsistentSPRINGCallback`), with coupling-scaled step sizes for `U/t = 2` vs `U/t = 6–10`. Displacement-indexed tables transfer continuously across `8×8 -> 12×12 -> 16×16`.
* **Anti-Artifact Observable:** Genuine interaction-driven pairing is isolated by subtracting the exact uncorrelated Fermi-gas exchange background (`compute_dwave_disconnected_wick`) computed from measured one-body Green's functions $G(\Delta\mathbf{r})$:
  $$P_{dd}^{\text{vertex}}(\mathbf{r}) = P_{dd}(\mathbf{r}) - P_{dd}^{\text{disc}}(\mathbf{r}).$$

### 2.2 Stage 5a Verified Benchmarks (`GTX 1650` & `Kaggle T4 x2`)
| System ($t' = -0.2$ unless noted) | $E/N$ ($t$) | $D$ | $N(\mathbf{q}_{\min})$ | $S^z(\pi,\pi)$ | **$P_{dd}^{\text{vertex}}(r \ge 2.8)$** | Role |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `4×4` Slater Closed Shell `(2↑,2↓)` | Exact ED (`2.22e-16` flux match) | — | — | — | `max \|P - P_disc\| = 5.551e-17` | Exact analytical baseline |
| `8×8` `weak_u2` ($28\uparrow/28\downarrow, U=2$) | `-1.225244 ± 0.000247` | `0.15036` | `0.1852` | `0.2438` | **`+0.00002 ± 0.00031` (`0.06σ`)** | Weak-metal zero control |
| `8×8` `mott_u8_n1.0` ($32\uparrow/32\downarrow, U=8$) | `-0.449920 ± 0.001188` | `0.05221` | `0.0308` | `1.6389` | **`+0.00139 ± 0.00097` (`1.4σ`)** | Half-filled Mott zero control |
| `8×8` `u6_tp-0.20` ($28\uparrow/28\downarrow, U=6$) | `-0.835521 ± 0.000394` | `0.05953` | `0.1005` | `0.6035` | **`+0.01429 ± 0.00057` (`25.1σ`)** | Peak doped $U/t$ window |
| `8×8` Stage 4 Doped ($U=8$) | `-0.736594 ± 0.000445` | `0.04010` | `0.0876` | `0.5715` | **`+0.01132 ± 0.00035` (`32.3σ`)** | Primary `8×8` doped point |
| `8×8` `u10_tp-0.20` ($U=10$) | `-0.671043 ± 0.000426` | `0.02721` | `0.0815` | `0.6577` | **`+0.00779 ± 0.00042` (`18.5σ`)** | High-$U$ suppression trend |
| `12×12` Transfer ($63\uparrow/63\downarrow, U=8$) | `-0.72047` (`-0.72203` best) | `0.0405` | `0.0701` | `0.782` | **`+0.00688 ± 0.00061` (`11.3σ`)** | Finite-size survival check |

Across $t'/t \in [-0.30, +0.20]$ at `8×8`, $U/t = 8$, connected pairing grows monotonically from `+0.01014` (`-0.30`) to `+0.01543` (`+0.20`) while keeping $N(\mathbf{q}_{\min}) \in [0.0815, 0.1016]$ (no phase separation). Mapping $(U/t, t'/t, t_z/t, t)$ yields our surrogate score `pairing_energy_meV` $= 1000\,|t|\,P_{dd}(U/t, t'/t)\,\exp[-2.5(|t_z/t|/0.15)^2]$ (`in_stage5a_dome`: $U/t \in [4.5, 10.5]$, $t'/t \in [-0.35, 0.25]$, $|t_z/t| \le 0.15$, $|t| \ge 0.20\text{ eV}$).

### 2.3 Materials Screening, DFT Downfolding & `hp.x` Calibration
1. **Redox, Topology & MACE (`0 GPa`):** `smact_screen.py` enforces formal $d^{9\pm\delta}$ valence rules; `topology.py` checks 2D square-planar sheet dimensionality; `MACE medium-mpa-0` evaluates $0\text{ GPa}$ convex-hull distance $E_{\text{hull}}$, $\Gamma$-point minimum phonon frequency ($\gamma > 0\text{ THz}$), and `2×2`/`2×1` supercell + cation-antisite walls. Sweeps covered `803` Materials Project `d⁹` entries, `89` layered oxyhalides, `228` Janus/chalcohalide prototypes, `5` doped `28`-atom `Ag` supercells, and `168` dedicated `Ag²⁺` prototypes (`30/30` $\Gamma$-stable at $E_{\text{hull}} \le 0.08\text{ eV/at}$).
2. **Quantum ESPRESSO 7.6 + Wannier90 4.0.4 + `projwfc.x` (`SSSP 1.3.0`):** Single-band/bilayer Wannier projections extract $(t, t', t_z, t_\perp, \text{sheet split})$, while `projwfc.x` measures active $d$-orbital vs. ligand-$p$ Fermi-level fractions to guard against anion-hole decoys.
3. **Linear-Response `hp.x` (`nq = 2×2×1`):** Self-consistent ortho-atomic perturbation (`nosym=.true., noinv=.true.` symmetry fallback where q-meshes break symmetry) extracts bare $U_{\text{hp}}$, scaled cleanly to single-band $U_{1\text{band}} = 3.40\text{ eV} \times \bigl(U_{\text{hp}} / U_{\text{hp}}(\text{HgBa}_2\text{CuO}_4)\bigr)$ with $U_{\text{hp}}(\text{HgBa}_2\text{CuO}_4) = 9.8774\text{ eV}$ (`4.933 meV` anchor).

---

## 3. Results & Top Zero-Prior-Art Candidates

### 3.1 Verification Against Known Anchors & False-Positive Filtering
* **Cuprate Control:** `HgBa2CuO4` (`P4/mmm`, `a=3.9304 Å`, `c=9.8500 Å`) reproduces $|t| = 0.430\text{ eV}$, $t'/t = -0.198$, $|t_z/t| = 0.004$, $U_{\text{hp}} = 9.8774\text{ eV}$, scoring `4.933 meV` (`100.0%`).
* **Known `Ag²⁺` Benchmarks:** `Ba2Ag(ClO)2` scores `6.523 meV` (`132.2%`, $U_{\text{hp}} = 7.7256\text{ eV}$), `Sr2Ag(ClO)2` scores `5.868 meV` (`119.0%`, $U_{\text{hp}} = 7.7032\text{ eV}$), and `Sr2Ag(OF)2` scores `5.819 meV` (`118.0%`, $U_{\text{hp}} = 8.0984\text{ eV}$, confirming weaker `F⁻` dielectric screening).
* **`projwfc.x` Decoy Rejection (`Ba2Ag(SBr)2`):** Although `Ba2Ag(SBr)2` exhibited a single $E_F$ band scoring `5.23 meV` (`106.0%`), `projwfc.x` revealed `77.8%` S-$3p$ vs. only `20.0%` Ag-$4d$ weight (`gap_dp = -1.447 eV`), flagging severe sulfur hole dilution and excluding it from top candidates.

### 3.2 Top 8 Zero-Prior-Art `DOME_OK` Candidates
Targeted literature and patent database checks (Google Patents, web/preprint queries across notation variants) found zero prior reports for the `8` `DOME_OK` finalists summarized in [CANDIDATES_MASTER_TABLE.md](data/stage5b/ip_pack/CANDIDATES_MASTER_TABLE.md) and [IP_MASTER_CANDIDATE_DOSSIER.csv](data/stage5b/ip_pack/IP_MASTER_CANDIDATE_DOSSIER.csv):

| Rank | Formula | Motif | SG (`#`) | $a / c$ (`Å`) | $E_{\text{hull}}$ | $\gamma_{\min}$ (`THz`) | `d%/p%` | $|t|$ (`eV`) | $t'/t$ | $|t_z/t|$ | $U_{\text{hp}}$ (`eV`) | $U/t$ | `Pdd·t` (`meV`) | vs `Hg1201` |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **`Ba2SrAg2(ClO2)2`** | 2-layer pure `Cl⁻` | `P4/mmm` (123) | `4.2792 / 14.6171` | `0.0059` | `0.857` | `37.3 / 56.9` | `0.503` | `-0.051` | `0.001` | `8.2282` | `5.63` | **`7.083`** | **`143.6%`** |
| **2** | **`CsCaAgO2F`** | 1-layer pyramid | `I4mm` (107) | `4.3061 / 13.8343` | `0.0412` | `1.056` | `35.9 / 59.3` | `0.468` | `-0.178` | `0.001` | `8.0384` | `5.91` | **`6.630`** | **`134.4%`** |
| **3** | **`BaSrAg(BrO)2`** | 1-layer pure `Br⁻` | `I4mm` (107) | `4.3477 / 17.3336` | **`0.0000`** | `1.680` | `35.0 / 58.1` | `0.482` | `-0.037` | `0.037` | `7.6238` | `5.44` | **`6.459`** | **`130.9%`** |
| **4** | **`Ba2AgBrClO2`** | 1-layer pure `Ba` | `I4mm` (107) | `4.3839 / 17.3329` | **`0.0000`** | `1.530` | `36.2 / 55.7` | `0.550` | `+0.005` | `0.001` | `7.6517` | `4.79` | **`5.989`** | **`121.4%`** |
| **5** | **`Ca2CuBrClO2`** | 1-layer `Cu` control | `I4mm` (107) | `3.8746 / 17.1442` | `0.0058` | `2.199` | `52.9 / 41.1` | `0.446` | `-0.105` | `0.002` | `9.9535` | `7.68` | **`5.575`** | **`113.0%`** |
| **6** | **`Ba2SrAg2BrClO4`** | 2-layer pre-`hp.x` | `P4mm` (99) | `4.2873 / 15.0891` | **`0.0000`** | `0.823` | `37.2 / 56.6` | `0.508` | `-0.041` | `0.001` | *est 2.4* | `4.72` | **`5.285`** | **`107.1%`** |
| **7** | **`BaSrAg(ClO)2`** | 1-layer pure `Cl⁻` | `I4mm` (107) | `4.2975 / 16.3796` | `0.0159` | `1.444` | `36.3 / 57.6` | `0.540` | `-0.026` | `0.003` | `7.1472` | `4.56` | **`5.281`** | **`107.1%`** |
| **8** | **`SrCaCu(ClO)2`** | 1-layer `Cu` pre-`hp.x` | `I4mm` (107) | `3.9248 / 16.0893` | `0.0265` | `2.783` | `51.6 / 42.7` | `0.432` | `-0.114` | `0.002` | *est 3.4* | `7.87` | **`5.240`** | **`106.2%`** |

*(Note: Kaggle's unrounded `t_eV` evaluation prints `6.633 meV / 134.5%` on `CsCaAgO2F`, `7.082` on `Ba2SrAg2(ClO2)2`, and `6.458` on `BaSrAg(BrO)2`; bilayer `Ba2SrAg2(ClO2)2` also exhibits symmetric intra-bilayer hopping `t_perp/t = 0.231` with `0.000 eV` sheet split.)*

![Simulated Powder XRD Fingerprints](data/stage5b/ip_pack/figures/fig1_simulated_xrd_patterns.png)
![Crystal Layer Architectures](data/stage5b/ip_pack/figures/fig2_crystal_layer_architectures.png)
![Calibrated Benchmarks and Dome Placement](data/stage5b/ip_pack/figures/fig3_electronic_dome_and_scores.png)

---

## 4. Proposed Experimental Roadmap & Literature-Anchored Synthesis Routes

All parent structures above represent **undoped $d^9$ insulators (`0 K`)** requiring $\sim 10\%\text{–}20\%$ hole/electron doping (`supported in MACE 28-atom supercells such as KBa7Ag4(ClO)8, E_hull = 0.0000, +1.613 THz, +1884.0 meV antisite wall`). Experimental phase-formation temperatures, yields, and `TGA/DSC` curves remain **unmeasured** prior to physical synthesis; we propose a risk-ordered two-tier validation campaign:

1. **Tier 1 Near-Term Platform Proof (`Ca2CuBrClO2`, `113.0%`):**
   * **Balanced Parent Reaction:** $\text{Ca}_2\text{CuO}_3 + \text{CuO} + \text{CaCl}_2 + \text{CaBr}_2 \to 2\,\text{Ca}_2\text{CuBrClO}_2$.
   * **Literature Baseline Route (`Ca2CuO2Cl2 -> Ca_{2-x}Na_xCuO2Cl2` analog):** Calcine `Ca2CuO3` ($\sim 900\text{–}950\ ^\circ\text{C}$); handle hygroscopic chlorides/bromides inside a dry Ar/N2 glovebox; anneal pellets under dry Argon flow ($\sim 750\text{–}900\ ^\circ\text{C}$) and confirm `I4mm` Bragg peaks via **Powder XRD** (`34.943° (105), 32.685° (110), 10.320° (002)`). Introduce Na doping via dry `NaClO4 + NaCl` inside welded **Pt capsules** (`3.0–5.5 GPa`, `1050–1250 °C`) before 4-probe **PPMS** resistivity & **SQUID** (`ZFC/FC` Meissner) tests.
2. **Tier 2 Copper-Free `Ag²⁺` Frontier (`Ba2AgBrClO2`, `BaSrAg(BrO)2`, `BaSrAg(ClO)2`, `Ba2SrAg2(ClO2)2`, `CsCaAgO2F`):**
   * **Why Sealed Oxidizing High-Pressure Synthesis Is Mandatory:** Commercial `AgO` decomposes to `Ag2O` near $\sim 123\ ^\circ\text{C}$ and metallic `Ag + O2` near $\sim 405\ ^\circ\text{C}$ in air, while `Ag²⁺` attacks glass/quartz. Reactions require strictly anhydrous handling in welded **`Au` or `Pt` capsules** (`Au` preferred under extreme fluorinating/oxidizing conditions for `CsCaAgO2F`) with internal peroxide/perchlorate oxidizers (`BaO2`, `SrO2`, `CaO2`, `KClO4`), scanning literature **HPLT-oxy (`400–600 °C` at `2–5 GPa`)** and **Bulk HPHT (`900–1200 °C` at `2–8 GPa`)** windows:
     * `Ba2SrAg2(ClO2)2`: $\text{Ag}_2\text{O} + \text{BaO}_2 + \text{SrO} + \text{BaCl}_2 \to \text{Ba}_2\text{SrAg}_2(\text{ClO}_2)_2$ (`XRD: 6.046° (001), 32.213° (104), 29.521° (110)`).
     * `BaSrAg(BrO)2`: $\text{AgO} + \text{BaO} + \text{SrBr}_2 \to \text{BaSrAg(BrO)}_2$ (`XRD: 33.048° (105), 29.046° (110), 54.078° (215)`).
     * `Ba2AgBrClO2`: $\text{Ag}_2\text{O} + \text{BaO} + \text{BaO}_2 + \text{BaCl}_2 + \text{BaBr}_2 \to 2\,\text{Ba}_2\text{AgBrClO}_2$ (`XRD: 32.940° (105), 28.800° (110), 53.711° (215)`).
     * `CsCaAgO2F`: $\text{AgO} + \text{CaO} + \text{CsF} \to \text{CsCaAgO}_2\text{F}$ (`XRD: 28.357° (103), 29.332° (110), 51.421° (213)`).

---

## 5. Honest Scope & Limitations

1. **Electronic proxy $\neq$ exact $T_c$:** Single-band `pairing_energy_meV` (`143.6%` of `HgBa2CuO4`) must **not** be linearly multiplied into a Kelvin claim (`94 K × 1.436 ≈ 135 K`). Actual $T_c$ depends sensitively on multi-band $d\text{–}p$ physics, competing stripe/CDW orders, impurity scattering, and clean carrier doping.
2. **Bilayer & screening approximations:** Stage 5a's 1-band scorer omits explicit bilayer interlayer hopping (`t_perp/t = 0.231` in `Ba2SrAg2(ClO2)2`), and $U_{\text{1band}}$ relies on linear `hp.x` calibration relative to `HgBa2CuO4` rather than full constrained RPA (`cRPA`).
3. **Phonon & doping checks:** Dynamic stability used MACE $\Gamma$-phonons (`q = 0`) and small supercells rather than full-Brillouin-zone DFPT (`ph.x`); explicit hole-doped `Ba2Ag(ClO)2` (`tot_charge = +0.125`) kept $n_{EF} = 1$ (`87.9%` active character) but narrowed Wannier `t` (`0.228 eV, t'/t = +0.828`), requiring `.wout` spread/disentanglement polish.
4. **Physical validation required:** Superconductivity can only be established experimentally via physical synthesis, XRD phase purity, zero electrical resistance, and bulk Meissner diamagnetism.
