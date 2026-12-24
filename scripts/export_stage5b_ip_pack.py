"""Generate Form-2 patent disclosure assets: standardized CIFs, simulated XRD, and crystal/dome figures."""

from __future__ import annotations

import csv
from fractions import Fraction
import json
import sys
from math import gcd
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pymatgen.analysis.diffraction.xrd import XRDCalculator
from pymatgen.core import Composition, Structure
from pymatgen.io.cif import CifWriter
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from nqs_hubbard.materials.dft_wannier import orient_structure_for_dx2y2  # noqa: E402

DATA_DIR = REPO_ROOT / "data" / "stage5b"
OUT_DIR = DATA_DIR / "ip_pack"
CIF_DIR = OUT_DIR / "cifs"
FIG_DIR = OUT_DIR / "figures"

TARGET_SEEDS: list[tuple[str, str]] = [
    ("ba2srag2clo2", "0_prior_art"),
    ("cscaago2f", "0_prior_art"),
    ("basragbro2", "0_prior_art"),
    ("ba2agbrclo2", "0_prior_art"),
    ("ca2cubrclo2", "0_prior_art"),
    ("basragclo2", "0_prior_art"),
    ("ba2srag2brclo4", "0_prior_art_pre_hp"),
    ("ba2srag2bro2", "0_prior_art_pre_hp"),
    ("ba2agbro2", "0_prior_art_pre_hp"),
    ("sr3ag2bro2", "0_prior_art_pre_hp"),
    ("hgba2cuo4", "reference_anchor"),
    ("ba2ago2cl2", "reference_known_parent"),
]

ATOM_STYLE: dict[str, tuple[str, float]] = {
    "Ag": ("#1f77b4", 210),
    "Cu": ("#d95f02", 210),
    "O": ("#d62728", 85),
    "Cl": ("#2ca02c", 145),
    "Br": ("#8c564b", 160),
    "F": ("#17becf", 120),
    "Ba": ("#6b6ecf", 240),
    "Sr": ("#bcbd22", 210),
    "Ca": ("#9467bd", 180),
    "Cs": ("#e377c2", 260),
    "K": ("#ff9896", 200),
    "Hg": ("#7f7f7f", 220),
}


def _load_records() -> tuple[dict[str, dict], dict[str, dict], dict[str, dict], list[dict], dict[str, dict]]:
    dft_list = json.loads((DATA_DIR / "dft_candidates.json").read_text(encoding="utf-8"))
    dop_list = json.loads((DATA_DIR / "doped_ag_results.json").read_text(encoding="utf-8"))
    nov_list = json.loads((DATA_DIR / "novel_candidates_ranked.json").read_text(encoding="utf-8"))
    ag_list = json.loads((DATA_DIR / "ag_novel_ranked.json").read_text(encoding="utf-8"))

    dft_map = {r["seed"]: r for r in dft_list}
    dop_map = {r["name"]: r for r in dop_list}
    struct_lookup: dict[str, dict] = {}
    for src in (nov_list, ag_list):
        for r in src:
            struct_lookup[r["candidate_id"]] = r
    for r in dop_list:
        struct_lookup[r["name"]] = r
    for r in dft_list:
        struct_lookup[r["seed"]] = r

    with (DATA_DIR / "stage5b_master_candidates.csv").open("r", encoding="utf-8") as fh:
        csv_rows = list(csv.DictReader(fh))
    csv_map = {row["seed_or_id"]: row for row in csv_rows}
    return dft_map, dop_map, csv_map, csv_rows, struct_lookup


def _precursors_for_formula(formula: str, active_el: str) -> str:
    """List anhydrous 4N binary oxide/halide/chalcogenide precursors matching exact formula elements."""
    elems = set(Composition(formula).get_el_amt_dict().keys())
    parts: list[str] = []
    if active_el == "Cu":
        parts.append("CuO / Cu2O")
    elif active_el == "Ag":
        parts.append("AgO / Ag2O")
    elif active_el == "Ni":
        parts.append("NiO / Ni")
    elif active_el == "Au":
        parts.append("Au2O3 / Au")

    for sym, label in (
        ("Ba", "BaO/BaO2 + Ba-halide"),
        ("Sr", "SrO/SrO2 + Sr-halide"),
        ("Ca", "CaO/Ca2CuO3 + Ca-halide"),
        ("Cs", "Cs2O2/CsF"),
        ("La", "La2O3"),
        ("Nd", "Nd2O3"),
        ("Sm", "Sm2O3"),
        ("Hg", "HgO"),
        ("Pb", "PbO"),
        ("Li", "LiH"),
        ("K", "KClO4/KO2/KF"),
        ("Na", "NaClO4/NaCl"),
        ("Rb", "RbClO4/Rb2O2"),
        ("B", "B2O3"),
        ("S", "dry sulfide/M-S"),
        ("Se", "dry selenide/M-Se"),
    ):
        if sym in elems and sym != active_el:
            parts.append(label)

    halides = [h for h in ("Cl", "Br", "F", "I") if h in elems]
    if halides:
        parts.append("dry " + "/".join(f"{h}-" for h in halides) + " salts")
    if active_el == "Ag":
        parts.append("internal oxidizer (KClO4 / O2)")
    return "; ".join(dict.fromkeys(parts))


def _balanced_reaction(formula: str, active_el: str) -> str:
    """Solve an exact atom-conserved solid-state synthesis equation from standard anhydrous precursors."""
    from scipy.optimize import LinearConstraint, Bounds, milp

    target = {el: Fraction(amt).limit_denominator(100) for el, amt in Composition(formula).get_el_amt_dict().items()}
    scale = 1
    for v in target.values():
        scale = (scale * v.denominator) // gcd(scale, v.denominator)
    prod = {el: int(v * scale) for el, v in target.items()}
    elems = sorted(prod.keys())

    reagents: list[tuple[str, dict[str, int]]] = []
    if active_el == "Cu":
        for a in ("Ca", "Sr", "Ba"):
            if a in prod:
                reagents.append((f"{a}2CuO3", {a: 2, "Cu": 1, "O": 3}))
        reagents.extend([("CuO", {"Cu": 1, "O": 1}), ("Cu2O", {"Cu": 2, "O": 1})])
    elif active_el == "Ag":
        reagents.extend([("Ag2O", {"Ag": 2, "O": 1}), ("AgO", {"Ag": 1, "O": 1})])
    elif active_el == "Ni":
        reagents.extend([("NiO", {"Ni": 1, "O": 1}), ("Ni", {"Ni": 1})])
    elif active_el == "Au":
        reagents.append(("Au2O3", {"Au": 2, "O": 3}))

    base_catalog = [
        ("BaO", {"Ba": 1, "O": 1}), ("BaO2", {"Ba": 1, "O": 2}),
        ("SrO", {"Sr": 1, "O": 1}), ("SrO2", {"Sr": 1, "O": 2}),
        ("CaO", {"Ca": 1, "O": 1}), ("CaO2", {"Ca": 1, "O": 2}),
        ("CsF", {"Cs": 1, "F": 1}), ("Cs2O2", {"Cs": 2, "O": 2}), ("Cs2O", {"Cs": 2, "O": 1}),
        ("KO2", {"K": 1, "O": 2}), ("K2O2", {"K": 2, "O": 2}), ("KCl", {"K": 1, "Cl": 1}), ("KF", {"K": 1, "F": 1}),
        ("Na2O2", {"Na": 2, "O": 2}), ("NaCl", {"Na": 1, "Cl": 1}), ("NaF", {"Na": 1, "F": 1}),
        ("Rb2O2", {"Rb": 2, "O": 2}), ("RbCl", {"Rb": 1, "Cl": 1}),
        ("CaCl2", {"Ca": 1, "Cl": 2}), ("CaBr2", {"Ca": 1, "Br": 2}), ("CaF2", {"Ca": 1, "F": 2}),
        ("SrCl2", {"Sr": 1, "Cl": 2}), ("SrBr2", {"Sr": 1, "Br": 2}), ("SrF2", {"Sr": 1, "F": 2}),
        ("BaCl2", {"Ba": 1, "Cl": 2}), ("BaBr2", {"Ba": 1, "Br": 2}), ("BaF2", {"Ba": 1, "F": 2}),
        ("BaI2", {"Ba": 1, "I": 2}), ("SrI2", {"Sr": 1, "I": 2}), ("AgI", {"Ag": 1, "I": 1}),
        ("BaS", {"Ba": 1, "S": 1}), ("SrS", {"Sr": 1, "S": 1}), ("BaSe", {"Ba": 1, "Se": 1}),
        ("CuS", {"Cu": 1, "S": 1}), ("CuSe", {"Cu": 1, "Se": 1}), ("Ag2S", {"Ag": 2, "S": 1}), ("Ag2Se", {"Ag": 2, "Se": 1}),
        ("HgO", {"Hg": 1, "O": 1}), ("PbO", {"Pb": 1, "O": 1}),
        ("La2O3", {"La": 2, "O": 3}), ("Nd2O3", {"Nd": 2, "O": 3}), ("Sm2O3", {"Sm": 2, "O": 3}),
        ("B2O3", {"B": 2, "O": 3}), ("LiH", {"Li": 1, "H": 1}), ("Ni", {"Ni": 1}),
    ]
    for name, comp in base_catalog:
        if set(comp.keys()).issubset(prod.keys()) and not any(r[0] == name for r in reagents):
            reagents.append((name, comp))

    reagents = [(n, c) for n, c in reagents if set(c.keys()).issubset(prod.keys())]
    if not reagents:
        return ""

    def _solve(cur_reagents: list[tuple[str, dict[str, int]]]):
        n_el = len(elems)
        n_r = len(cur_reagents)
        A = np.zeros((n_el, n_r + 1), dtype=float)
        for i, el in enumerate(elems):
            for j, (_, comp) in enumerate(cur_reagents):
                A[i, j] = float(comp.get(el, 0))
            A[i, n_r] = -float(prod[el])

        costs = np.ones(n_r + 1, dtype=float)
        for j, (name, _) in enumerate(cur_reagents):
            if name.endswith("CuO3"):
                costs[j] = 0.70
            elif name in {"Cu2O", "AgO"}:
                costs[j] = 1.90
            elif name == "O2":
                costs[j] = 1.50
            elif name in {"BaO", "SrO", "CaO", "Ag2O", "CuO"}:
                costs[j] = 0.90
        costs[n_r] = 2.0

        return milp(
            c=costs,
            integrality=np.ones(n_r + 1),
            bounds=Bounds(lb=np.array([0.0] * n_r + [1.0]), ub=np.array([24.0] * n_r + [12.0])),
            constraints=LinearConstraint(A, lb=np.zeros(n_el), ub=np.zeros(n_el)),
        )

    res = _solve(reagents)
    if not res.success and "O" in prod:
        reagents.append(("O2", {"O": 2}))
        res = _solve(reagents)
    if not res.success:
        return ""

    coeffs = [int(round(v)) for v in res.x]
    g = 0
    for c in coeffs:
        if c > 0:
            g = gcd(g, c)
    if g > 1:
        coeffs = [c // g for c in coeffs]

    k_prod = coeffs[-1] * scale
    lhs_terms = [f"{'' if c == 1 else str(c) + ' '}{name}" for c, (name, _) in zip(coeffs[:-1], reagents) if c > 0]
    rhs_str = f"{'' if k_prod == 1 else str(k_prod) + ' '}{formula}"

    lhs_sum: dict[str, int] = {el: 0 for el in elems}
    for c, (_, comp) in zip(coeffs[:-1], reagents):
        for el, amt in comp.items():
            lhs_sum[el] += c * amt
    for el in elems:
        assert lhs_sum[el] == coeffs[-1] * prod[el], f"Unbalanced reaction for {formula}: {el}"

    return f"{' + '.join(lhs_terms)} -> {rhs_str}"


def _synthesis_profile(row: dict) -> dict[str, str]:
    """Generate transparent prophetic synthesis conditions and chemical caveats per candidate class."""
    formula = str(row["formula"])
    elems = set(Composition(formula).get_el_amt_dict().keys())
    act = str(row["active_el"])
    seed = str(row["seed_or_id"])
    prior = str(row["prior_art"])
    notes = str(row.get("notes", ""))
    gamma_str = str(row.get("gamma_THz", ""))
    has_neg_gamma = bool(gamma_str and float(gamma_str) < 0.0)

    if seed == "ba2srag2clo2" or ("Ag2" in formula and ("O2)2" in formula or "BrClO4" in formula or "ClO4F" in formula or "BrO4F" in formula)):
        arch = "2-layer bilayer Ag oxyhalide"
    elif "CsCaAgO2F" in formula:
        arch = "1-layer pyramid oxyfluoride"
    elif "28atom" in str(row.get("U_source", "")) or "hole125" in seed:
        arch = f"Explicit doped {act} host"
    elif "S" in elems or "Se" in elems:
        arch = f"1-layer chalcohalide ({act})"
    elif seed in {"ndnio2", "srcuo2", "cacuo2", "linih2"}:
        arch = f"Infinite-layer {act}"
    else:
        arch = f"1-layer 214 {act}"

    prec = _precursors_for_formula(formula, act)
    rxn = _balanced_reaction(formula, act)

    if prior == "known_or_mp":
        route = "Literature / Materials Project reference baseline (published or known stoichiometry control)"
        thermal = "See published literature reference (not a 0-prior-art IP claim)"
    elif has_neg_gamma:
        route = "HOLD — Soft phonon mode (< 0 THz) detected; requires stabilization check before furnace work"
        thermal = "Unmeasured experimentally; computationally flagged soft tilt mode"
    elif "I" in elems:
        route = "LOW PRIORITY — I- tends to oxidize to I2 / precipitate AgI instead of holding Ag2+"
        thermal = "Unmeasured experimentally; AgI redox instability risk"
    elif seed == "ba2ags2br2":
        route = "HOLD — DFT projwfc.x caught S-3p hole dilution (77.8% S-p vs 20.0% Ag-d decoy)"
        thermal = "Unmeasured experimentally; filtered out electronically"
    elif act == "Cu":
        f_note = " (Pt/Au capsule — no quartz if F present)" if "F" in elems else ""
        route = (
            f"Prophetic analog of Ca2CuO2Cl2: precursor A2CuO3 ~900-950 C -> drybox weigh (<5 ppm H2O) -> "
            f"dry Ar tube furnace ~750-900 C (parent) -> XRD check -> HPHT Pt capsule + NaClO4/NaCl at 3.0-5.5 GPa, 1050-1250 C (doping){f_note}"
        )
        thermal = "Unmeasured experimentally (prophetic). Analog Ca2CuO2Cl2 forms ~750-900 C Ar; doped 1050-1250 C @ 3.0-5.5 GPa. Run TGA/DSC before Month 12."
    elif act == "Ag":
        f_note = "; strictly welded Au capsule (Au preferred over Pt at extreme F/oxidizing potential; no quartz)" if ("F" in elems or "Cs" in elems) else "; welded Au or Pt capsule (no glass/quartz — Ag2+ oxidizes SiO2)"
        bi_note = "; slow ramp/HPHT stoichiometric control to prevent 1-layer side phase" if "2-layer" in arch else ""
        route = (
            f"Prophetic literature HPHT/HPLT oxidizing analog (NOT open-air): drybox weigh (<5 ppm H2O) -> "
            f"internal oxidizer (BaO2/KClO4) -> test HPLT-oxy 400-600 C @ 2-5 GPa and Bulk HPHT 900-1200 C @ 2-8 GPa{f_note}{bi_note}; dope 10-20% K/Na"
        )
        thermal = "Unmeasured experimentally (prophetic). Precursor AgO->Ag2O ~123 C, Ag2O->Ag+O2 ~405 C in air; requires sealed Au/Pt HPHT TGA/XRD scan before Month 12."
    else:
        route = "Computational screening entry; verify precursors & sealed solid-state route"
        thermal = "Unmeasured experimentally"

    if notes:
        route = f"{route} | Note: {notes}"
    return {
        "architecture": arch,
        "precursors": prec,
        "balanced_reaction": rxn,
        "synthesis_route": route,
        "melting_thermal_status": thermal,
    }


def _conventional_cell(struct: Structure, symprec: float = 0.1) -> tuple[Structure, str, int, str]:
    """Return conventional standard structure plus space-group metadata."""
    sga = SpacegroupAnalyzer(struct, symprec=symprec)
    conv = sga.get_conventional_standard_structure()
    return conv, sga.get_space_group_symbol(), int(sga.get_space_group_number()), sga.get_crystal_system()


def _format_hkl(hkls: list[dict]) -> str:
    if not hkls:
        return ""
    hkl = hkls[0].get("hkl", ())
    return f"({''.join(str(x) for x in hkl)})" if all(abs(int(x)) < 10 for x in hkl) else f"({hkl[0]} {hkl[1]} {hkl[2]})"


def _compute_xrd_peaks(struct: Structure, xrd_calc: XRDCalculator, top_k: int = 10) -> list[dict]:
    """Compute sorted Cu-Kalpha peaks below 70 degrees 2-theta."""
    pattern = xrd_calc.get_pattern(struct, two_theta_range=(5.0, 70.0))
    peaks = [
        {
            "two_theta": round(float(tt), 3),
            "intensity": round(float(inten), 2),
            "d_A": round(float(d_hkl), 4),
            "hkl": _format_hkl(hkls),
        }
        for tt, inten, hkls, d_hkl in zip(pattern.x, pattern.y, pattern.hkls, pattern.d_hkls)
    ]
    peaks.sort(key=lambda p: p["intensity"], reverse=True)
    return peaks[:top_k]


def _gaussian_profile(two_theta_grid: np.ndarray, xs: np.ndarray, ys: np.ndarray, fwhm: float = 0.22) -> np.ndarray:
    sigma = fwhm / 2.35482
    diffs = (two_theta_grid[:, None] - xs[None, :]) / sigma
    prof = np.sum(ys[None, :] * np.exp(-0.5 * diffs * diffs), axis=1)
    max_val = float(np.max(prof)) if prof.size else 1.0
    return 100.0 * prof / max(max_val, 1e-6)


def _plot_xrd_panel(
    entries: list[dict],
    xrd_calc: XRDCalculator,
    out_path: Path,
) -> None:
    """Plot stacked Cu K-alpha simulated Powder XRD patterns for the 6 calibrated 0-prior-art finalists."""
    fig, axes = plt.subplots(len(entries), 1, figsize=(11.5, 13.5), sharex=True)
    grid = np.linspace(5.0, 65.0, 2400)
    colors = ["#0b4f6c", "#145c43", "#8b2635", "#5a189a", "#b5651d", "#2c6e49"]

    for ax, entry, col in zip(axes, entries, colors):
        pat = xrd_calc.get_pattern(entry["conv"], two_theta_range=(5.0, 65.0))
        xs = np.asarray(pat.x, dtype=float)
        ys = np.asarray(pat.y, dtype=float)
        prof = _gaussian_profile(grid, xs, ys)
        ax.plot(grid, prof, color=col, linewidth=1.35)
        ax.vlines(xs, 0.0, ys, color=col, alpha=0.28, linewidth=0.9)

        top_idxs = np.argsort(ys)[::-1][:4]
        labeled_x: list[float] = []
        for idx in top_idxs:
            px, py = float(xs[idx]), float(ys[idx])
            if py < 12.0 or any(abs(px - lx) < 2.1 for lx in labeled_x):
                continue
            labeled_x.append(px)
            lbl = _format_hkl(pat.hkls[idx])
            ax.annotate(
                f"{lbl}\n{px:.1f}°",
                xy=(px, py),
                xytext=(px, min(py + 10.0, 108.0)),
                ha="center",
                fontsize=7.6,
                color="#222222",
            )

        title_lbl = (
            f"{entry['formula']}  |  {entry['sg_symbol']}  |  "
            f"Hull={entry['e_hull']:.4f} eV/at  |  Score={entry['score_meV']} meV ({entry['vs_pct']}%)"
        )
        ax.set_title(title_lbl, loc="left", fontsize=9.2, fontweight="bold", color="#111111", pad=4)
        ax.set_ylim(0, 128)
        ax.set_yticks([0, 50, 100])
        ax.set_ylabel("Rel. Int.", fontsize=8)
        ax.grid(alpha=0.22, linestyle="--")

    axes[-1].set_xlabel(r"2$\theta$ (degrees, Cu $K\alpha$, $\lambda$ = 1.5406 Å)", fontsize=10.5, fontweight="bold")
    fig.suptitle(
        "Simulated Powder XRD Fingerprints — Top Verified Zero-Prior-Art Superconductor Candidates",
        fontsize=12.5,
        fontweight="bold",
        y=0.992,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.978))
    fig.savefig(out_path, dpi=240)
    plt.close(fig)


def _plot_crystal_architectures(arch_entries: list[dict], out_path: Path) -> None:
    """Plot clean crystallographic [010] projections comparing 1-layer, pyramid, and 2-layer structures."""
    fig, axes = plt.subplots(1, len(arch_entries), figsize=(13.5, 6.2))
    seen_legend: dict[str, tuple[str, float]] = {}

    for ax, entry in zip(axes, arch_entries):
        act = entry["active_el"]
        # Use conventional cell when orthorhombic/tetragonal, rotated so sheet normal runs vertically along z.
        raw = entry["conv"]
        alpha, beta, gamma = raw.lattice.angles
        is_ortho = all(abs(ang - 90.0) < 1.5 for ang in (alpha, beta, gamma))
        base = raw if is_ortho else orient_structure_for_dx2y2(entry["raw"], act)
        sc = base * (2, 2, 1)

        lat_a, _, lat_c = base.lattice.abc
        if abs(base.lattice.matrix[2, 2]) < 0.7 * lat_c:
            base = orient_structure_for_dx2y2(entry["raw"], act)
            sc = base * (2, 2, 1)

        pts = sc.cart_coords
        species = [s.specie.symbol for s in sc]
        x_lo, x_hi = -0.3, 1.55 * lat_a
        y_lo, y_hi = -0.3, 1.55 * lat_a

        # Select clean vertical slice through two active columns along x, full z repeat.
        mask = [
            (x_lo <= x <= x_hi) and (y_lo <= y <= y_hi)
            for x, y, _ in pts
        ]
        slice_idx = [i for i, keep in enumerate(mask) if keep]

        # Draw equatorial M-O bonds and vertical apical M-halide/F coordination bonds inside the slab.
        for i in slice_idx:
            if species[i] not in {"Ag", "Cu"}:
                continue
            for j in slice_idx:
                if species[j] not in {"O", "F", "Cl", "Br"}:
                    continue
                delta = pts[j] - pts[i]
                dist = float(np.linalg.norm(delta))
                d_xy = float(np.hypot(delta[0], delta[1]))
                if species[j] == "O" and 1.4 <= dist <= 2.65:
                    ax.plot([pts[i, 0], pts[j, 0]], [pts[i, 2], pts[j, 2]], color="#444444", linestyle="-", linewidth=2.1, zorder=1)
                elif species[j] in {"F", "Cl", "Br"} and d_xy < 0.45 and 1.6 <= dist <= 3.6:
                    ax.plot([pts[i, 0], pts[j, 0]], [pts[i, 2], pts[j, 2]], color="#555555", linestyle=":", linewidth=1.35, zorder=1)

        # Plot atoms sorted so smaller oxygens stay visible.
        order = sorted(slice_idx, key=lambda idx: ATOM_STYLE.get(species[idx], ("#999999", 100))[1], reverse=True)
        for i in order:
            sym = species[i]
            col, sz = ATOM_STYLE.get(sym, ("#888888", 120))
            seen_legend[sym] = (col, sz)
            ax.scatter(pts[i, 0], pts[i, 2], s=sz, color=col, edgecolors="#111111", linewidths=0.8, zorder=3)

        z_vals = pts[slice_idx, 2]
        z_min, z_max = float(np.min(z_vals)), float(np.max(z_vals))
        ag_zs = sorted({round(float(pts[i, 2]), 2) for i in slice_idx if species[i] == act})
        layer_info = f"c ≈ {base.lattice.c:.2f} Å | d_eq ≈ {entry['d_eq']:.2f} Å"
        if len(ag_zs) >= 2:
            diffs = [abs(b - a) for a, b in zip(ag_zs, ag_zs[1:]) if 2.0 < abs(b - a) < 5.5]
            if diffs:
                layer_info += f"\nBilayer spacing ≈ {min(diffs):.2f} Å"

        ax.set_title(f"{entry['formula']}\n({entry['arch_label']})", fontsize=10.5, fontweight="bold")
        ax.set_xlabel(f"{layer_info}\nScore: {entry['score_meV']} meV ({entry['vs_pct']}%)", fontsize=8.5)
        ax.set_xlim(x_lo - 0.8, x_hi + 0.8)
        ax.set_ylim(z_min - 1.4, z_max + 1.4)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xticks([])
        ax.set_yticks([])

    handles = [
        plt.Line2D([0], [0], marker="o", color="w", label=sym, markerfacecolor=col, markeredgecolor="#111111", markersize=9)
        for sym, (col, _) in sorted(seen_legend.items())
    ]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=True, fontsize=9.5, bbox_to_anchor=(0.5, 0.01))
    fig.suptitle(
        "Crystallographic Layer Architectures (Relaxed Coordinates) — 1-Layer vs Pyramid vs 2-Layer",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=(0.01, 0.07, 0.99, 0.94))
    fig.savefig(out_path, dpi=240)
    plt.close(fig)


def _plot_electronic_dome(csv_map: dict[str, dict], out_path: Path) -> None:
    """Plot hp.x-calibrated pairing scores and Stage 5a dome parameter placement."""
    seeds_order = [
        "ba2srag2clo2", "cscaago2f", "ba2ago2cl2", "basragbro2",
        "ba2agbrclo2", "sr2ago2cl2", "sr2ago2f2", "ca2cubrclo2",
        "basragclo2", "hgba2cuo4",
    ]
    rows = [csv_map[s] for s in seeds_order if s in csv_map]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.6))

    y_pos = np.arange(len(rows))[::-1]
    scores = [float(r["score_meV"]) for r in rows]
    pcts = [float(r["vs_Hg1201_pct"]) for r in rows]
    labels = [f"{r['formula']} ({r['active_el']})" for r in rows]
    bar_colors = [
        "#1b7f5c" if r["prior_art"] == "0_prior_art_candidate" else "#8c96a6"
        for r in rows
    ]

    ax1.barh(y_pos, scores, color=bar_colors, edgecolor="#111111", height=0.66)
    ax1.axvline(4.933, color="#b22222", linestyle="--", linewidth=1.2, label="HgBa2CuO4 anchor (4.933 meV = 100%)")
    for yp, sc, pct in zip(y_pos, scores, pcts):
        ax1.text(sc + 0.08, yp, f"{sc:.2f} ({pct:.1f}%)", va="center", fontsize=8.3, fontweight="bold")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, fontsize=8.8)
    ax1.set_xlim(0, 8.85)
    ax1.set_xlabel("Calibrated Stage 5a Pairing Scale Pdd * t (meV)", fontsize=9.5, fontweight="bold")
    ax1.set_title("hp.x-Calibrated Pairing Score vs Hg1201", fontsize=10.5, fontweight="bold")
    legend_handles = [
        plt.Rectangle((0, 0), 1, 1, color="#1b7f5c", label="0-Prior-Art Candidate"),
        plt.Rectangle((0, 0), 1, 1, color="#8c96a6", label="Known Literature Benchmark"),
        plt.Line2D([0], [0], color="#b22222", linestyle="--", label="Hg1201 Baseline (100%)"),
    ]
    ax1.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.48, -0.14), ncol=2, fontsize=8.0, frameon=True)
    ax1.grid(axis="x", alpha=0.25)

    # Panel 2: (t'/t, U/t) inside Stage 5a target dome box
    ax2.axvspan(4.5, 10.5, ymin=0.0, ymax=1.0, color="#e6f4ea", alpha=0.65, label="Stage 5a Strong-Pairing Window")
    ax2.axvline(4.5, color="#1b7f5c", linestyle=":", linewidth=1.0)
    ax2.axvline(10.5, color="#1b7f5c", linestyle=":", linewidth=1.0)
    ax2.axhline(-0.35, color="#1b7f5c", linestyle=":", linewidth=1.0)
    ax2.axhline(0.25, color="#1b7f5c", linestyle=":", linewidth=1.0)

    offsets = {
        "ba2agbrclo2": (0.22, 0.055),
        "sr2ago2cl2": (-0.58, 0.050),
        "basragclo2": (-0.42, -0.055),
        "ba2ago2cl2": (0.25, 0.025),
        "basragbro2": (0.38, -0.015),
        "ba2srag2clo2": (0.35, -0.065),
        "sr2ago2f2": (0.14, -0.012),
        "cscaago2f": (0.14, -0.010),
        "ca2cubrclo2": (0.14, 0.014),
        "hgba2cuo4": (0.14, 0.014),
    }

    for r in rows:
        ut = float(r["U_over_t"])
        tpt = float(r["tp_over_t"])
        is_novel = r["prior_art"] == "0_prior_art_candidate"
        col = "#1b7f5c" if is_novel else "#64748b"
        marker = "o" if r["active_el"] == "Ag" else "s"
        ax2.scatter(ut, tpt, s=110 if is_novel else 75, color=col, marker=marker, edgecolors="#111111", zorder=4)
        dx, dy = offsets.get(r["seed_or_id"], (0.12, 0.015))
        ax2.annotate(
            r["formula"],
            (ut, tpt),
            xytext=(ut + dx, tpt + dy),
            fontsize=7.8,
            arrowprops={"arrowstyle": "-", "color": "#777777", "lw": 0.7, "shrinkA": 0, "shrinkB": 4},
        )

    ax2.set_xlim(3.9, 9.2)
    ax2.set_ylim(-0.28, 0.14)
    ax2.set_xlabel("Calibrated U / t (hp.x anchored to HgBa2CuO4)", fontsize=9.5, fontweight="bold")
    ax2.set_ylabel("Next-Nearest-Neighbor Ratio (t' / t)", fontsize=9.5, fontweight="bold")
    ax2.set_title("Stage 5a Hubbard Parameter Dome Placement", fontsize=10.5, fontweight="bold")
    ax2.grid(alpha=0.25)

    fig.suptitle(
        "Calibrated Electronic Benchmarks & Dome Placement (All Verified via Quantum ESPRESSO + Wannier90 + hp.x)",
        fontsize=11.5,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=(0, 0.08, 1, 0.94))
    fig.savefig(out_path, dpi=240)
    plt.close(fig)


def main() -> None:
    CIF_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    dft_map, dop_map, csv_map, csv_rows, struct_lookup = _load_records()
    xrd_calc = XRDCalculator(wavelength="CuKa")

    peak_rows: list[dict] = []
    summary_lines: list[str] = [
        "# Form 2 Patent Disclosure Data Summary (Generated from Verified DFT/MACE Structures)",
        "",
        "## 1. Crystal Structures, Space Groups, and Simulated Cu K-alpha XRD Fingerprints",
        "",
    ]

    xrd_plot_entries: list[dict] = []
    arch_entries: list[dict] = []
    arch_labels = {
        "basragbro2": "1-Layer Oxysalt (0.0000 hull)",
        "cscaago2f": "1-Layer Pyramid Oxyfluoride",
        "ba2srag2clo2": "2-Layer Bilayer Pure Cl-",
    }

    for seed, category in TARGET_SEEDS:
        rec = dft_map[seed]
        raw_struct = Structure.from_dict(rec["structure_dict"])
        conv_struct, sg_sym, sg_num, cryst_sys = _conventional_cell(raw_struct)

        cif_path = CIF_DIR / f"{seed}_{rec['formula'].replace('(', '').replace(')', '')}.cif"
        CifWriter(conv_struct, symprec=0.1).write_file(str(cif_path))

        peaks = _compute_xrd_peaks(conv_struct, xrd_calc, top_k=10)
        lat = conv_struct.lattice
        csv_row = csv_map.get(seed, {})
        score_mev = csv_row.get("score_meV", "")
        vs_pct = csv_row.get("vs_Hg1201_pct", "")

        # Measure shortest M-O distance cleanly from raw structure.
        act = rec["active_element"]
        m_site = next(s for s in raw_struct if s.specie.symbol == act)
        o_neighs = [nb.nn_distance for nb in raw_struct.get_neighbors(m_site, 2.8) if nb.specie.symbol == "O"]
        d_eq = min(o_neighs) if o_neighs else 0.0

        info = {
            "seed": seed,
            "formula": rec["formula"],
            "category": category,
            "active_el": act,
            "e_hull": float(rec["e_above_hull_eV_at"]),
            "raw": raw_struct,
            "conv": conv_struct,
            "sg_symbol": sg_sym,
            "sg_num": sg_num,
            "cryst_sys": cryst_sys,
            "score_meV": score_mev,
            "vs_pct": vs_pct,
            "d_eq": d_eq,
        }
        if category == "0_prior_art":
            xrd_plot_entries.append(info)
        if seed in arch_labels:
            info["arch_label"] = arch_labels[seed]
            arch_entries.append(info)

        top3_str = "; ".join(f"{p['two_theta']} deg {p['hkl']} ({p['intensity']}%)" for p in peaks[:3])
        summary_lines.append(
            f"### {rec['formula']} (`{seed}` | `{category}`)\n"
            f"- **Space Group:** `{sg_sym}` (#{sg_num}, {cryst_sys}) | **Conventional Cell:** `a = {lat.a:.4f} Å`, `b = {lat.b:.4f} Å`, `c = {lat.c:.4f} Å`, `V = {lat.volume:.2f} Å^3`\n"
            f"- **Eq. M-O Bond:** `{d_eq:.3f} Å` | **Hull:** `{rec['e_above_hull_eV_at']:.4f} eV/atom` | **Min Gamma Phonon:** `{rec['min_gamma_thz']:.3f} THz`\n"
            f"- **Top Simulated Cu Kα XRD Peaks:** {top3_str}\n"
            f"- **CIF File:** `{cif_path.relative_to(REPO_ROOT)}`\n"
        )

        for rank, p in enumerate(peaks, start=1):
            peak_rows.append({
                "seed": seed,
                "formula": rec["formula"],
                "category": category,
                "space_group": sg_sym,
                "sg_number": sg_num,
                "a_A": round(lat.a, 4),
                "b_A": round(lat.b, 4),
                "c_A": round(lat.c, 4),
                "peak_rank": rank,
                "two_theta_deg": p["two_theta"],
                "d_spacing_A": p["d_A"],
                "hkl": p["hkl"],
                "rel_intensity_pct": p["intensity"],
            })

    # Also export top explicit alkali-doped Ag supercell CIF (KBa7Ag4(ClO)8)
    if "ba2ago2cl2_K" in dop_map:
        drec = dop_map["ba2ago2cl2_K"]
        dstruct = Structure.from_dict(drec["structure_dict"])
        dconv, dsg, dnum, dsys = _conventional_cell(dstruct)
        dcif = CIF_DIR / "ba2ago2cl2_K_KBa7Ag4Cl8O8.cif"
        CifWriter(dconv, symprec=0.1).write_file(str(dcif))
        summary_lines.append(
            f"### {drec['formula']} (`ba2ago2cl2_K` | `explicit_n0875_doped`)\n"
            f"- **Space Group:** `{dsg}` (#{dnum}, {dsys}) | `E_hull = {drec['mace_e_above_hull']:.4f} eV/at` | `γ = {drec['min_gamma_thz']:.3f} THz` | `swap = +{drec['dopant_antisite_meV']:.1f} meV`\n"
            f"- **CIF File:** `{dcif.relative_to(REPO_ROOT)}`\n"
        )

    peaks_csv = OUT_DIR / "xrd_top_peaks.csv"
    with peaks_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(peak_rows[0].keys()))
        writer.writeheader()
        writer.writerows(peak_rows)

    (OUT_DIR / "IP_FORM2_DATA_SUMMARY.md").write_text("\n".join(summary_lines), encoding="utf-8")

    # Sort architecture panels consistently: 1-layer -> Pyramid -> 2-layer
    arch_order = ["basragbro2", "cscaago2f", "ba2srag2clo2"]
    arch_sorted = [next(x for x in arch_entries if x["seed"] == s) for s in arch_order]

    _plot_xrd_panel(xrd_plot_entries, xrd_calc, FIG_DIR / "fig1_simulated_xrd_patterns.png")
    _plot_crystal_architectures(arch_sorted, FIG_DIR / "fig2_crystal_layer_architectures.png")
    _plot_electronic_dome(csv_map, FIG_DIR / "fig3_electronic_dome_and_scores.png")

    # Export remaining DFT & explicit doped CIFs so every top material has a standardized .cif
    seen_seeds = {s for s, _ in TARGET_SEEDS}
    for extra_seed in [r["seed_or_id"] for r in csv_rows if r["stage_group"].startswith(("1_", "2_", "3_"))]:
        if extra_seed in seen_seeds or extra_seed == "ba2ago2cl2_hole125":
            continue
        rec = struct_lookup.get(extra_seed)
        if not rec or "structure_dict" not in rec:
            continue
        try:
            conv, _, _, _ = _conventional_cell(Structure.from_dict(rec["structure_dict"]))
        except Exception:
            conv = Structure.from_dict(rec["structure_dict"])
        fname = f"{extra_seed}_{str(rec['formula']).replace('(', '').replace(')', '')}.cif"
        CifWriter(conv, symprec=0.1).write_file(str(CIF_DIR / fname))

    # Build full 91-candidate Master IP & Synthesis Dossier (CSV + Markdown cheat-sheet)
    dossier_rows: list[dict] = []
    for row in csv_rows:
        sid = str(row["seed_or_id"])
        rec = struct_lookup.get(sid)
        sg_sym, sg_num, a_val, b_val, c_val, vol_val, mo_val, top3_xrd = "", "", "", "", "", "", "", ""
        if rec and "structure_dict" in rec:
            raw_s = Structure.from_dict(rec["structure_dict"])
            try:
                conv_s, sg_sym, sg_num, _ = _conventional_cell(raw_s)
            except Exception:
                conv_s, sg_sym, sg_num = raw_s, "P1", 1
            lat_s = conv_s.lattice
            a_val, b_val, c_val, vol_val = round(lat_s.a, 4), round(lat_s.b, 4), round(lat_s.c, 4), round(lat_s.volume, 2)
            act = str(row["active_el"])
            m_sites = [s for s in raw_s if s.specie.symbol == act]
            if m_sites:
                ligs = [nb.nn_distance for nb in raw_s.get_neighbors(m_sites[0], 2.9) if nb.specie.symbol in {"O", "F", "S", "Se", "H"}]
                mo_val = round(min(ligs), 3) if ligs else ""
            p3 = _compute_xrd_peaks(conv_s, xrd_calc, top_k=3)
            top3_xrd = "; ".join(f"{p['two_theta']} {p['hkl']} ({p['intensity']}%)" for p in p3)

        synth = _synthesis_profile(row)
        dossier_rows.append({
            "stage_group": row["stage_group"],
            "seed_or_id": sid,
            "formula": row["formula"],
            "prior_art": row["prior_art"],
            "active_el": row["active_el"],
            "architecture": synth["architecture"],
            "space_group": sg_sym,
            "sg_number": sg_num,
            "a_A": a_val,
            "b_A": b_val,
            "c_A": c_val,
            "vol_A3": vol_val,
            "M_ligand_A": mo_val,
            "e_hull_eV_at": row["e_hull_eV_at"],
            "gamma_THz": row["gamma_THz"],
            "n_EF": row["n_EF"],
            "active_d_pct": row["active_d_pct"],
            "ligand_p_pct": row["ligand_p_pct"],
            "t_eV": row["t_eV"],
            "tp_over_t": row["tp_over_t"],
            "tz_over_t": row["tz_over_t"],
            "U_hp_eV": row["U_hp_eV"],
            "U_over_t": row["U_over_t"],
            "score_meV": row["score_meV"],
            "vs_Hg1201_pct": row["vs_Hg1201_pct"],
            "in_dome": row["in_dome"],
            "top3_CuKa_XRD": top3_xrd,
            "balanced_reaction": synth["balanced_reaction"],
            "proposed_precursors": synth["precursors"],
            "proposed_synthesis_route": synth["synthesis_route"],
            "melting_thermal_status": synth["melting_thermal_status"],
        })

    # Keep strictly the Top 8 zero-prior-art, Stage-5a-dome-passing DFT candidates (full 91 archive stays in stage5b_master_candidates.csv)
    top8_rows = [
        r for r in dossier_rows
        if r["stage_group"].startswith(("1_", "2_"))
        and r["prior_art"] == "0_prior_art_candidate"
        and str(r["in_dome"]).lower() == "true"
    ]
    top8_rows.sort(key=lambda r: float(r["score_meV"]), reverse=True)
    top8_rows = top8_rows[:8]

    dossier_csv = OUT_DIR / "IP_MASTER_CANDIDATE_DOSSIER.csv"
    with dossier_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(top8_rows[0].keys()))
        w.writeheader()
        w.writerows(top8_rows)

    md_lines: list[str] = [
        "# Top 8 Zero-Prior-Art Candidates — IP, Crystallography, XRD & Synthesis Sheet",
        "",
        "> **Scope:** Strictly the **Top 8 `0`-prior-art, `DOME_OK` DFT/Wannier candidates** (`excluding literature benchmarks and rejected decoys`). Full `91`-candidate research archive remains untouched in `data/stage5b/stage5b_master_candidates.csv`. Experimental melting/TGA curves and lab XRD/SQUID traces remain **Unmeasured** until Months 1–11 synthesis.",
        "",
        "| Rank | Formula | SG | `a / c` (Å) | `E_hull` | `γ` (THz) | `d%/p%` | `U/t` | `U_source` | `Score` (`%Hg1201`) | Top-3 `Cu Kα` XRD Peaks | Balanced Reaction & Prophetic Lab Route |",
        "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :--- |",
    ]

    def _fmt(val: object, dec: int = 4) -> str:
        if val == "" or val is None:
            return "-"
        try:
            return f"{float(val):.{dec}f}"
        except (ValueError, TypeError):
            return str(val)

    for rank, r in enumerate(top8_rows, start=1):
        dp = f"{r['active_d_pct']}/{r['ligand_p_pct']}%"
        u_src = "hp.x" if r["U_hp_eV"] != "" else "pre-hp"
        sc = f"**{r['score_meV']}** ({r['vs_Hg1201_pct']}%)"
        route_md = r["proposed_synthesis_route"].replace(" | ", "; ")
        rxn_md = f"`{r['balanced_reaction']}`"
        md_lines.append(
            f"| **{rank}** | `{r['formula']}` | `{r['space_group']}` | `{r['a_A']} / {r['c_A']}` | `{_fmt(r['e_hull_eV_at'], 4)}` | `{_fmt(r['gamma_THz'], 3)}` | `{dp}` | `{r['U_over_t']}` | {u_src} | {sc} | {r['top3_CuKa_XRD']} | {rxn_md} — {route_md} |"
        )

    (OUT_DIR / "CANDIDATES_MASTER_TABLE.md").write_text("\n".join(md_lines), encoding="utf-8")

    print(f"Exported {len(list(CIF_DIR.glob('*.cif')))} CIFs, {len(peak_rows)} XRD peaks, Top {len(top8_rows)} 0-prior-art IP rows, and 3 figures to {OUT_DIR}")


if __name__ == "__main__":
    main()
