"""Stage 5b dedicated Ag2+ crystal inventor sweep (local GTX 1650 MACE + 2x2 + swap).

Generates and screens genuinely unexplored Ag2+ archetypes not covered in earlier Stage 5b sweeps:
  1. pyr_214:       5-coordinate pyramidal A+ B2+ Ag2+ O2 X- (K/Na/Rb/Cs + Ba/Sr/Ca + F/Cl/Br, nat=6)
  2. hyd_214:       Silver oxyhydrides A1 A2 Ag O2 H X (X = H/F/Cl/Br, nat=7)
  3. onit_214:      5-coordinate oxynitrides A3+ B2+ Ag O2 N3- (La/Y/Nd/Bi + Ba/Sr/Ca, nat=6)
  4. hal_214_extra: Untested heavy-halide / Nd-based 214 variants (I/F/Cl/Br, Nd/Ce/Bi/Sm + Ag)
  5. ca_bilayer_ag: 2-layer Ca-intercalated A1 A2 Ca Ag2 O4 X1 X2 sheets (nat=11)
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path

import numpy as np
from pymatgen.core import Composition, Lattice, Structure

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (REPO_ROOT / "src", REPO_ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from nqs_hubbard.materials import (  # noqa: E402
    analyze_active_sublattice,
    compute_mace_e_above_hull,
    relax_structure_mace,
    screen_d9_layered_composition,
)
from nqs_hubbard.materials.candidates import _bond_length_guess  # noqa: E402
from run_stage5b_doped_and_novel import (  # noqa: E402
    _build_asymmetric_214,
    _check_2x2_and_cation_swap,
    _load_existing_reduced_formulas,
    _load_hull_cache,
    _save_hull_cache,
)

DATA_DIR = REPO_ROOT / "data" / "stage5b"
OUT_RAW = DATA_DIR / "ag_novel_hull_raw.json"
OUT_FINAL = DATA_DIR / "ag_novel_ranked.json"


def _load_all_seen_formulas() -> set[str]:
    """Exclude all formulas already screened across MP, oxhal, doped, hull_raw, and novel runs."""
    seen = _load_existing_reduced_formulas()
    for fname in ("novel_candidates_hull_raw.json", "novel_candidates_ranked.json", "doped_ag_results.json", "dft_candidates.json"):
        p = DATA_DIR / fname
        if not p.exists():
            continue
        for row in json.loads(p.read_text(encoding="utf-8")):
            if "formula" in row:
                try:
                    seen.add(Composition(row["formula"]).reduced_formula)
                except Exception:
                    pass
    return seen


def _build_pyramidal_214(sp_apical: str, sp_open: str, x_eq: str, x_ap: str) -> Structure:
    """Build a 6-atom 5-coordinated square-pyramidal Ag2+ cell (apical site kept on sp_apical side)."""
    st = _build_asymmetric_214("Ag", x_eq, sp_apical, sp_open, x_ap, x_ap)
    m_idx = next(i for i, s in enumerate(st) if s.specie.symbol == "Ag")
    open_idx = next(i for i, s in enumerate(st) if s.specie.symbol == sp_open)
    ap_cands = sorted(
        [
            (i, float(st.get_distance(open_idx, i)))
            for i, s in enumerate(st)
            if i != m_idx and s.specie.symbol == x_ap and float(st.get_distance(m_idx, i)) > _bond_length_guess("Ag", x_eq) * 1.15
        ],
        key=lambda kv: kv[1],
    )
    if ap_cands:
        st.remove_sites([ap_cands[0][0]])
    return st


def _build_bilayer_ag_oxyhalide(a_top: str, a_bot: str, sp_mid: str, x_top: str, x_bot: str) -> Structure:
    """Build an 11-atom 2-layer sp_mid-spaced Ag2O4 sheet capped asymmetrically by A + X rock-salt layers."""
    d_eq = _bond_length_guess("Ag", "O")  # ~2.18 A
    a = 2.0 * d_eq
    dz_sheet = 1.65
    d_ap_t = _bond_length_guess("Ag", x_top) * 1.25
    d_ap_b = _bond_length_guess("Ag", x_bot) * 1.25
    d_a_t = _bond_length_guess(a_top, x_top)
    d_a_b = _bond_length_guess(a_bot, x_bot)
    c = max(14.8, 2.0 * dz_sheet + max(d_ap_t, d_a_t) + max(d_ap_b, d_a_b) + 2.6)

    species: list[str] = ["Ag", "Ag", sp_mid, "O", "O", "O", "O", a_top, a_bot, x_top, x_bot]
    z_top_ag = 0.5 + dz_sheet / c
    z_bot_ag = 0.5 - dz_sheet / c
    z_top_a = z_top_ag + 2.15 / c
    z_bot_a = z_bot_ag - 2.15 / c
    z_top_x = z_top_ag + d_ap_t / c
    z_bot_x = z_bot_ag - d_ap_b / c
    coords = [
        [0.0, 0.0, z_top_ag],
        [0.0, 0.0, z_bot_ag],
        [0.5, 0.5, 0.5],
        [0.5, 0.0, z_top_ag],
        [0.0, 0.5, z_top_ag],
        [0.5, 0.0, z_bot_ag],
        [0.0, 0.5, z_bot_ag],
        [0.5, 0.5, z_top_a],
        [0.5, 0.5, z_bot_a],
        [0.0, 0.0, z_top_x],
        [0.0, 0.0, z_bot_x],
    ]
    return Structure(Lattice.tetragonal(a, float(c)), species, coords)


def _generate_ag_inventor_pool(seen: set[str]) -> list[tuple[str, str, str, Structure]]:
    """Build fresh Ag2+ candidate structures across pyramidal, oxyhydride, oxynitride, halide, and bilayer motifs."""
    pool: list[tuple[str, str, str, Structure]] = []
    local_seen: set[str] = set()

    def _try_add(cid: str, family: str, swap_spacer: str, st: Structure) -> None:
        red = st.composition.reduced_formula
        if red in seen or red in local_seen:
            return
        if not st.is_valid(tol=1.1):
            return
        sc = screen_d9_layered_composition(red, allow_doped_deviation=0.05)
        if not sc.passed or "Ag" not in sc.active_elements:
            return
        topo0 = analyze_active_sublattice(st, active_elements=frozenset({"Ag"}))
        if not topo0.passed:
            return
        local_seen.add(red)
        pool.append((cid, family, swap_spacer, st))

    alkalis = ("Na", "K", "Rb", "Cs")
    alk_earths = ("Ba", "Sr", "Ca")
    hals = ("F", "Cl", "Br")

    # 1. Pyramidal 5-coord A+ B2+ Ag2+ O2 X- (test both X on B2+ side and X on A+ side)
    for a1 in alkalis:
        for b2 in alk_earths:
            for x in hals:
                st1 = _build_pyramidal_214(b2, a1, "O", x)
                _try_add(f"pyrB_{a1}{b2}AgO2{x}", "pyr_214", b2, st1)
                st2 = _build_pyramidal_214(a1, b2, "O", x)
                _try_add(f"pyrA_{a1}{b2}AgO2{x}", "pyr_214", b2, st2)

    # 2. Silver oxyhydrides: A1 A2 Ag O2 H X (X in H, F, Cl, Br)
    for a1 in alk_earths:
        for a2 in alk_earths:
            if a1 > a2:
                continue
            for x in ("H", "F", "Cl", "Br"):
                st = _build_asymmetric_214("Ag", "O", a1, a2, "H", x)
                _try_add(f"hyd214_{a1}{a2}AgO2H{x}", "hyd_214", a1, st)

    # 3. Pyramidal +3/+2 oxynitrides A3+ B2+ Ag O2 N3-
    for b3 in ("La", "Y", "Nd", "Gd", "Bi"):
        for b2 in alk_earths:
            st1 = _build_pyramidal_214(b3, b2, "O", "N")
            _try_add(f"onit_{b3}{b2}AgO2N", "onit_214", b3, st1)
            st2 = _build_pyramidal_214(b2, b3, "O", "N")
            _try_add(f"onitB_{b3}{b2}AgO2N", "onit_214", b3, st2)

    # 4. Untested heavy-halide (I) & Nd/Gd/Pb heterovalent 214 oxyhalides
    for a1 in alk_earths:
        for a2 in alk_earths:
            if a1 > a2:
                continue
            for x1 in ("F", "Cl", "Br"):
                st = _build_asymmetric_214("Ag", "O", a1, a2, x1, "I")
                _try_add(f"iod214_{a1}{a2}AgO2{x1}I", "hal_214_extra", a1, st)
            st_ii = _build_asymmetric_214("Ag", "O", a1, a2, "I", "I")
            _try_add(f"iod214_{a1}{a2}AgO2I2", "hal_214_extra", a1, st_ii)
    for b3 in ("Nd", "Gd", "Sm"):
        for a2 in alk_earths:
            for x in ("F", "Cl", "Br"):
                st = _build_asymmetric_214("Ag", "O", b3, a2, "O", x)
                _try_add(f"het214_{b3}{a2}AgO3{x}", "hal_214_extra", b3, st)

    # 5. Ca-intercalated 2-layer A1 A2 Ca Ag2 O4 X1 X2
    for a1 in ("Ba", "Sr"):
        for a2 in ("Ba", "Sr", "Ca"):
            if a1 > a2:
                continue
            for sp_mid in ("Ca", "Sr"):
                for x1 in hals:
                    for x2 in hals:
                        if x1 > x2:
                            continue
                        st = _build_bilayer_ag_oxyhalide(a1, a2, sp_mid, x1, x2)
                        _try_add(f"biAg_{a1}{a2}{sp_mid}Ag2O4{x1}{x2}", "ca_bilayer_ag", a1, st)

    return pool


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 5b dedicated Ag2+ crystal inventor sweep.")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--max-hull", type=float, default=0.08)
    args = parser.parse_args()

    seen = _load_all_seen_formulas()
    pool = _generate_ag_inventor_pool(seen)
    fams: dict[str, int] = {}
    for _, fam, _, _ in pool:
        fams[fam] = fams.get(fam, 0) + 1

    if args.dry_run:
        print(f"AG INVENTOR DRY RUN OK | fresh Ag pool={len(pool)} | families={fams}")
        return

    print(f"=== AG INVENTOR SWEEP: {len(pool)} brand-new Ag2+ structures {fams} ===", flush=True)
    hull_cache = _load_hull_cache()

    kept_2d: list[tuple[str, str, str, object]] = []
    for idx, (cid, fam, swap_sp, st) in enumerate(pool, start=1):
        res = relax_structure_mace(
            st,
            model_name="medium-mpa-0",
            default_dtype="float64",
            fmax=0.025,
            max_steps=100,
            check_gamma_phonons=False,
        )
        topo = res.topology_after
        mxm = float(topo.mxm_angle_mean_deg or 0.0)
        if topo.passed and mxm >= 165.0:
            kept_2d.append((cid, fam, swap_sp, res))
        if idx % 20 == 0 or idx == len(pool):
            print(f"  Relaxed {idx}/{len(pool)} | flat 2D kept: {len(kept_2d)}", flush=True)
            gc.collect()

    print(f"\nComputing 0 GPa MACE hull for {len(kept_2d)} flat 2D Ag survivors...", flush=True)
    hull_ranked: list[dict] = []
    for h_idx, (cid, fam, swap_sp, res) in enumerate(kept_2d, start=1):
        assert res.relaxed_structure is not None
        ehull = compute_mace_e_above_hull(res.relaxed_structure, res.energy_eV, hull_cache=hull_cache)
        topo = res.topology_after
        rec = {
            "candidate_id": cid,
            "family": fam,
            "formula": res.relaxed_structure.composition.reduced_formula,
            "active_element": "Ag",
            "swap_spacer": swap_sp,
            "nat": len(res.relaxed_structure),
            "mace_e_above_hull": round(float(ehull), 4),
            "mxm_deg": round(float(topo.mxm_angle_mean_deg or 0.0), 2),
            "d_eq": round(float(topo.d_eq_mean or 0.0), 4),
            "apical_ratio": round(float(topo.apical_elongation_ratio), 3) if topo.apical_elongation_ratio else None,
            "inter_intra": round(float(topo.inter_intra_ratio or 0.0), 3),
            "structure_dict": res.relaxed_structure.as_dict(),
        }
        hull_ranked.append(rec)
        if ehull <= args.max_hull:
            print(f"  [AG HIT {h_idx}/{len(kept_2d)}] {rec['formula']:16s} ({fam}) | E_hull={ehull:.4f} | mxm={rec['mxm_deg']:.1f}", flush=True)
        if h_idx % 10 == 0 or h_idx == len(kept_2d):
            _save_hull_cache(hull_cache)
            OUT_RAW.write_text(json.dumps(hull_ranked, indent=2), encoding="utf-8")
            gc.collect()

    hull_ranked.sort(key=lambda r: r["mace_e_above_hull"])
    print(f"\nStress-testing low-hull Ag survivors (E_hull <= {args.max_hull:.2f}):", flush=True)
    final_rows: list[dict] = []
    for rec in hull_ranked:
        if rec["mace_e_above_hull"] > args.max_hull:
            rec["stability_status"] = "skipped_high_hull"
            final_rows.append(rec)
            continue
        st = Structure.from_dict(rec["structure_dict"])
        res_ph = relax_structure_mace(
            st,
            model_name="medium-mpa-0",
            default_dtype="float64",
            fmax=0.015,
            max_steps=80,
            check_gamma_phonons=True,
        )
        assert res_ph.relaxed_structure is not None
        if len(res_ph.relaxed_structure) <= 8:
            kept_sc, mxm_sc, swap_mev = _check_2x2_and_cation_swap(res_ph.relaxed_structure, "Ag", rec["swap_spacer"])
            sc_label = "2x2"
        else:
            sc2 = res_ph.relaxed_structure.copy()
            sc2.make_supercell([2, 1, 1])
            res_sc = relax_structure_mace(sc2, model_name="medium-mpa-0", default_dtype="float64", fmax=0.025, max_steps=70, rattle_std=0.02, check_gamma_phonons=False)
            kept_sc = bool(res_sc.topology_after.passed)
            mxm_sc = float(res_sc.topology_after.mxm_angle_mean_deg or 0.0)
            swap_mev = float("nan")
            sc_label = "2x1"
        rec["min_gamma_thz"] = round(float(res_ph.min_gamma_freq_thz or 0.0), 3)
        rec["stability_status"] = res_ph.stability_status
        rec["supercell_mode"] = sc_label
        rec["kept_supercell"] = kept_sc
        rec["mxm_supercell_deg"] = round(mxm_sc, 2)
        rec["antisite_swap_meV"] = round(swap_mev, 1) if np.isfinite(swap_mev) else None
        rec["structure_dict"] = res_ph.relaxed_structure.as_dict()
        final_rows.append(rec)
        print(
            f"  {rec['formula']:16s} | {rec['family']:13s} | E_hull={rec['mace_e_above_hull']:.4f} | "
            f"gamma={rec['min_gamma_thz']:+6.2f} THz | {sc_label}={kept_sc} ({rec['mxm_supercell_deg']:.1f} deg) | swap={rec['antisite_swap_meV']} meV",
            flush=True,
        )
        OUT_FINAL.write_text(json.dumps(final_rows, indent=2), encoding="utf-8")
        gc.collect()

    OUT_FINAL.write_text(json.dumps(final_rows, indent=2), encoding="utf-8")
    _save_hull_cache(hull_cache)
    print(f"\nSaved {len(final_rows)} Ag-inventor rows to {OUT_FINAL}", flush=True)


if __name__ == "__main__":
    main()
