<div align="center">

# Zero-Budget Discovery of Layered `Cu²⁺` & `Ag²⁺` Oxyhalide Superconductor Candidates

**Neural Quantum States (`PeriodicRelPairTransformer`) + MACE + Quantum ESPRESSO + Wannier90 + `hp.x`**  
*Built from scratch on a 4 GB GTX 1650 laptop & free-tier Kaggle compute ($0 hardware budget).*

![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue)
![Code License: MIT](https://img.shields.io/badge/Code-MIT-green)
![Manuscript & Data: CC BY 4.0](https://img.shields.io/badge/Data%20%26%20Preprint-CC%20BY%204.0-lightgrey)
![Compute Budget: $0](https://img.shields.io/badge/Cloud%20Budget-%240-orange)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25609628.svg)](https://doi.org/10.5281/zenodo.25609628)

[Read the Full Preprint (`PREPRINT.md`)](PREPRINT.md) · [Math & Model Theory (`THEORY.md`)](THEORY.md) · [Top-8 Synthesis Table](data/stage5b/ip_pack/CANDIDATES_MASTER_TABLE.md) · [Full 91-Candidate CSV](data/stage5b/stage5b_master_candidates.csv)

</div>

---

## Why This Project Exists

High-$T_c$ cuprates owe their superconductivity to nearly two-dimensional `CuO₂` sheets. Directly below copper in Group 11 sits **divalent silver (`Ag²⁺`, $4d^9$)**—chemistry's closest electronic twin to `Cu²⁺`, with strong oxygen hybridization—yet **no bulk `Ag²⁺` high-$T_c$ superconductor has ever been confirmed experimentally**, largely because silver oxides decompose easily in air (`AgO -> Ag₂O` near `123 °C`, `Ag₂O -> Ag` near `405 °C`) unless stabilized under sealed, high-pressure oxidizing conditions.

I wanted to see whether an independent researcher on consumer hardware could build a **strictly falsifiable, physics-first discovery pipeline** that hunts for new layered `Cu²⁺` and `Ag²⁺` oxyhalides without falling for common machine-learning illusions.

Instead of blindly scoring crystal formulas, every step was built to **try to kill false positives**:
1. **No fake NQS pairing signals:** We subtract the exact uncorrelated Fermi-gas exchange background (`P_dd - P_dd_disc`) via Wick's theorem. On an `8×8` torus, our `PeriodicRelPairTransformer` drops cleanly to zero at both weak coupling (`U/t = 2`: `0.06σ`) and the half-filled Mott insulator (`n = 1.0`: `1.4σ`), peaks across the doped correlated window (`U/t = 6–8`, up to `32.3σ`), and survives transfer to `12×12` (`11.3σ`).
2. **Real `0 GPa` stability screening:** Candidates pass strict formal valence checks, 2D square-sheet topology, and `MACE medium-mpa-0` convex-hull relaxation + $\Gamma$-point phonon stability.
3. **First-principles DFT downfolding + `projwfc.x` honesty:** `Quantum ESPRESSO 7.6`, `Wannier90 4.0.4`, and linear-response `hp.x` extract $(t, t', t_z, U)$ calibrated against **`HgBa₂CuO₄` (`4.933 meV ≡ 100%`)**, while `projwfc.x` catches anion-hole decoys (for example, `Ba₂Ag(SBr)₂` looked great until orbital projection exposed `77.8%` S-$3p$ vs. only `20.0%` Ag-$4d$ weight).

Out of more than `1,300` screened candidates, **eight zero-prior-art crystals** survived every filter inside the strong-pairing dome.

---

## Top Candidates at a Glance (Calibrated vs. `HgBa₂CuO₄ = 100%`)

| Rank | Formula | Why It Stands Out | Space Group | $E_{\text{hull}}$ (`eV/at`) | `U/t` (`hp.x`) | Pairing Score (`Pdd·t`) | vs. `Hg1201` |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **1** | **`Ba₂SrAg₂(ClO₂)₂`** | Pure-chloride `Ag²⁺` bilayer (`0.000 eV` sheet split) | `P4/mmm` | `0.0059` | `5.63` | **`7.083 meV`** | **`143.6%`** |
| **2** | **`CsCaAgO₂F`** | 1-layer pyramidal silver oxyfluoride | `I4mm` | `0.0412` | `5.91` | **`6.630 meV`** | **`134.4%`** |
| **3** | **`BaSrAg(BrO)₂`** | Ground-state (`0.0000` hull) pure-bromide `Ag²⁺` sheet | `I4mm` | **`0.0000`** | `5.44` | **`6.459 meV`** | **`130.9%`** |
| **4** | **`Ba₂AgBrClO₂`** | Ground-state (`0.0000` hull) single-cation `Ba` host | `I4mm` | **`0.0000`** | `4.79` | **`5.989 meV`** | **`121.4%`** |
| **5** | **`Ca₂CuBrClO₂`** | **Tier-1 lab validation host** (closest analog to `Ca₂CuO₂Cl₂`) | `I4mm` | `0.0058` | `7.68` | **`5.575 meV`** | **`113.0%`** |

> Full **Top-8 synthesis pack** (including `Ba₂SrAg₂BrClO₄`, `BaSrAg(ClO)₂`, `SrCaCu(ClO)₂`, balanced solid-state precursor equations, and simulated Cu $K\alpha$ XRD peaks): [CANDIDATES_MASTER_TABLE.md](data/stage5b/ip_pack/CANDIDATES_MASTER_TABLE.md) & [IP_MASTER_CANDIDATE_DOSSIER.csv](data/stage5b/ip_pack/IP_MASTER_CANDIDATE_DOSSIER.csv).

---

## Visual Overview

| Simulated Cu Kα XRD Fingerprints | Crystal Layer Architectures | Calibrated Benchmarks & Hubbard Dome |
| :---: | :---: | :---: |
| ![XRD Fingerprints](data/stage5b/ip_pack/figures/fig1_simulated_xrd_patterns.png) | ![Crystal Layers](data/stage5b/ip_pack/figures/fig2_crystal_layer_architectures.png) | ![Hubbard Dome](data/stage5b/ip_pack/figures/fig3_electronic_dome_and_scores.png) |

---

## What These Numbers Are — and What They Aren't

Transparency matters more than hype:
* **Electronic proxy $\neq$ Kelvin $T_c$:** A `143.6%` pairing-energy proxy relative to `HgBa₂CuO₄` does **not** linearly translate to $94\text{ K} \times 1.436 \approx 135\text{ K}$. Real $T_c$ depends on multi-band charge-transfer physics, stripe competition, disorder, and successful carrier doping (`~10–20%` hole/electron doping via `Na/K` or vacancies).
* **Single-band & `0 K` limits:** Bilayer hopping (`t_perp/t = 0.231` in `Ba₂SrAg₂(ClO₂)₂`) goes beyond the single-band Stage 5a scorer, and dynamical checks used `MACE` $\Gamma$-point phonons rather than full-BZ DFPT.
* **Experiment decides:** Until someone bakes these powders and measures **Powder XRD**, **zero resistance**, and **SQUID Meissner diamagnetism**, they remain rigorously screened *predictions*.

---

## For Solid-State & High-Pressure (`HPHT`) Labs: Ready to Test?

Everything an experimental group needs to evaluate or attempt synthesis is already packed inside [`data/stage5b/ip_pack/`](data/stage5b/ip_pack/):
* **Tier 1 (Lowest-Risk Validation Target — `Ca₂CuBrClO₂`, `113.0%`):** Direct mixed-halide analog of classic `Ca₂CuO₂Cl₂` (`Ca₂CuO₃ + CuO + CaCl₂ + CaBr₂ -> 2 Ca₂CuBrClO₂`), annealed in dry Ar (`~750–900 °C`) followed by `NaClO₄/NaCl` high-pressure doping (`Pt` capsule, `3.0–5.5 GPa`).
* **Tier 2 (`Ag²⁺` Frontier):** Sealed `Au/Pt` oxidizing capsule `HPLT/HPHT` routes (`peroxide/perchlorate` internal oxygen pressure) for `BaSrAg(BrO)₂`, `Ba₂AgBrClO₂`, `Ba₂SrAg₂(ClO₂)₂`, and `CsCaAgO₂F`.
* **Ready-to-use files:** `24` standardized [`.cif` structures](data/stage5b/ip_pack/cifs/), `120` indexed Cu $K\alpha$ [XRD peaks](data/stage5b/ip_pack/xrd_top_peaks.csv), and `85/91` atom-conserved precursor routes.

If your group has `HPHT / glovebox / SQUID` capabilities and wants extra DFT checks, doping supercells, or collaboration on a physical synthesis follow-up, reach out anytime at **`singh.gurneev140@gmail.com`**.

---

## Inside the Repo & Reproducing Checks Locally

```text
├── PREPRINT.md                        # Full scientific manuscript & synthesis roadmap
├── THEORY.md                          # Exact Hamiltonian, NQS equations & calibration logs
├── src/nqs_hubbard/                   # Hubbard builder, PeriodicRelPairTransformer, Wick observables & materials screen
├── scripts/                           # Training, verification, DFT queue runners & dataset exporters
├── notebooks/                         # Kaggle Stage 4, Stage 5a & Stage 5b notebooks
└── data/stage5b/
    ├── stage5b_master_candidates.csv  # Full 91-candidate archive
    └── ip_pack/                       # 24 CIFs, 120 XRD peaks, Top-8 dossier & publication figures
```

```bash
# 1. Exact Stage 5a physics, Wick cancellation, and lattice-transfer checks
python scripts/verify_stage5a.py --suite exact

# 2. Stage 5b chemistry, topology, and MACE baseline checks
python scripts/verify_stage5b_anchors.py

# 3. Regenerate the 91-row master CSV and Top-8 CIF / XRD / reaction dossier
python scripts/export_stage5b_csv.py
python scripts/export_stage5b_ip_pack.py
```

---

## Author, License & Citation

* **Author:** Gurneev Singh — Independent Researcher, Uttar Pradesh, India (`singh.gurneev140@gmail.com`)
* **License:** Code (`src/`, `scripts/`, `notebooks/`) is released under the **MIT License**; manuscripts (`PREPRINT.md`, `THEORY.md`) and curated crystallographic/XRD datasets (`data/stage5b/`) are released under **CC BY 4.0** (see [LICENSE](LICENSE)).
* **Citation:** Gurneev Singh (2026). *NQS-Hubbard: Zero-Budget Discovery of Layered Cu²⁺ & Ag²⁺ Oxyhalide Superconductor Candidates* (`v1.0.0`). Zenodo. https://doi.org/10.5281/zenodo.25609628
