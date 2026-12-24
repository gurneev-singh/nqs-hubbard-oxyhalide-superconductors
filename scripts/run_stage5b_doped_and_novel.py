"""Stage 5b Step 1 & Step 2: Doped Ag2+ oxyhalide checks + zero-prior-art novel candidate screen."""

from __future__ import annotations

import argparse
import gc
import gzip
import json
import sys
from pathlib import Path

import numpy as np
from pymatgen.core import Composition, Lattice, Structure

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from nqs_hubbard.materials import (  # noqa: E402
    analyze_active_sublattice,
    compute_mace_e_above_hull,
    relax_structure_mace,
    screen_d9_layered_composition,
)
from nqs_hubbard.materials.candidates import (  # noqa: E402
    _bond_length_guess,
    _build_layered_prototype_structure,
)

DATA_DIR = REPO_ROOT / "data" / "stage5b"


def _load_existing_reduced_formulas() -> set[str]:
    """Collect formulas already present in MP d9 cache or oxhal sweep so Step 2 tests fresh ones."""
    seen: set[str] = set()
    mp_cache = DATA_DIR / "mp_d9_cache.json.gz"
    if mp_cache.exists():
        with gzip.open(mp_cache, "rt", encoding="utf-8") as fh:
            for doc in json.load(fh):
                if "formula" in doc:
                    try:
                        seen.add(Composition(doc["formula"]).reduced_formula)
                    except Exception:
                        pass
    ox_path = DATA_DIR / "oxhal_mace_ranked.json"
    if ox_path.exists():
        for doc in json.loads(ox_path.read_text(encoding="utf-8")):
            if "formula" in doc:
                try:
                    seen.add(Composition(doc["formula"]).reduced_formula)
                except Exception:
                    pass
    return seen


def _make_doped_supercell(parent: Structure, host_el: str, dopant_el: str) -> Structure:
    """Create a 2x2x1 supercell replacing 1 of 8 host spacer ions (p=0.125, n=0.875)."""
    sc = parent.copy()
    sc.make_supercell([2, 2, 1])
    for idx, site in enumerate(sc):
        if site.specie.symbol == host_el:
            sc.replace(idx, dopant_el)
            break
    return sc


def _check_dopant_antisite(
    relaxed_doped: Structure,
    dopant_el: str,
    active_el: str,
    base_energy_eV: float,
) -> float:
    """Energy cost (meV) to swap in-layer active metal with spacer dopant (>0 favors clean sheets)."""
    dop_idxs = [i for i, s in enumerate(relaxed_doped) if s.specie.symbol == dopant_el]
    act_idxs = [i for i, s in enumerate(relaxed_doped) if s.specie.symbol == active_el]
    if not dop_idxs or not act_idxs:
        return 0.0
    di = dop_idxs[0]
    ai = min(act_idxs, key=lambda j: float(relaxed_doped.get_distance(di, j)))
    swapped = relaxed_doped.copy()
    swapped.replace(di, active_el)
    swapped.replace(ai, dopant_el)
    res_sw = relax_structure_mace(
        swapped,
        model_name="medium-mpa-0",
        default_dtype="float64",
        fmax=0.03,
        max_steps=60,
        check_gamma_phonons=False,
    )
    return float((res_sw.energy_eV - base_energy_eV) * 1000.0)


def _check_2x2_and_cation_swap(
    relaxed: Structure,
    active_el: str,
    spacer_el: str,
) -> tuple[bool, float, float]:
    """Verify 2x2x1 buckling/retention and active<->spacer antisite stability."""
    sc = relaxed.copy()
    sc.make_supercell([2, 2, 1])
    res_sc = relax_structure_mace(
        sc,
        model_name="medium-mpa-0",
        default_dtype="float64",
        fmax=0.025,
        max_steps=80,
        rattle_std=0.02,
        check_gamma_phonons=False,
    )
    act_idxs = [i for i, s in enumerate(sc) if s.specie.symbol == active_el]
    sp_idxs = [i for i, s in enumerate(sc) if s.specie.symbol == spacer_el]
    swap_mev = float("nan")
    if act_idxs and sp_idxs:
        ai = act_idxs[0]
        si = min(sp_idxs, key=lambda j: float(sc.get_distance(ai, j)))
        sw = sc.copy()
        sw.replace(ai, spacer_el)
        sw.replace(si, active_el)
        res_sw = relax_structure_mace(
            sw,
            model_name="medium-mpa-0",
            default_dtype="float64",
            fmax=0.03,
            max_steps=60,
            check_gamma_phonons=False,
        )
        swap_mev = float((res_sw.energy_eV - res_sc.energy_eV) * 1000.0)
    mxm = float(res_sc.topology_after.mxm_angle_mean_deg or 0.0)
    return bool(res_sc.topology_after.passed), mxm, swap_mev


def run_step1_doping(hull_cache: dict) -> list[dict]:
    """Step 1: Test K/Na/Rb hole doping (n=0.875) on Ba2Ag(ClO)2 and Sr2Ag(OF)2."""
    print("=== STEP 1: Doping Stability & Antisite Check (n=0.875 in 2x2x1) ===", flush=True)
    catalog = {r["seed"]: r for r in json.loads((DATA_DIR / "dft_candidates.json").read_text(encoding="utf-8"))}

    targets = [
        ("ba2ago2cl2_K", "ba2ago2cl2", "Ba", "K"),
        ("ba2ago2cl2_Na", "ba2ago2cl2", "Ba", "Na"),
        ("ba2ago2cl2_Rb", "ba2ago2cl2", "Ba", "Rb"),
        ("sr2ago2f2_K", "sr2ago2f2", "Sr", "K"),
        ("sr2ago2f2_Na", "sr2ago2f2", "Sr", "Na"),
    ]
    rows: list[dict] = []
    for name, parent_seed, host_el, dop_el in targets:
        parent = Structure.from_dict(catalog[parent_seed]["structure_dict"])
        doped_init = _make_doped_supercell(parent, host_el, dop_el)
        res = relax_structure_mace(
            doped_init,
            model_name="medium-mpa-0",
            default_dtype="float64",
            fmax=0.02,
            max_steps=120,
            check_gamma_phonons=True,
        )
        assert res.relaxed_structure is not None
        ehull = compute_mace_e_above_hull(res.relaxed_structure, res.energy_eV, hull_cache=hull_cache)
        antisite_mev = _check_dopant_antisite(res.relaxed_structure, dop_el, "Ag", res.energy_eV)
        topo = res.topology_after
        rec = {
            "name": name,
            "formula": res.relaxed_structure.composition.reduced_formula,
            "nat": len(res.relaxed_structure),
            "topo_kept": bool(topo.passed),
            "mxm_deg": round(float(topo.mxm_angle_mean_deg or 0.0), 2),
            "d_eq": round(float(topo.d_eq_mean or 0.0), 4),
            "apical_ratio": round(float(topo.apical_elongation_ratio), 3) if topo.apical_elongation_ratio else None,
            "min_gamma_thz": round(float(res.min_gamma_freq_thz or 0.0), 3),
            "stability_status": res.stability_status,
            "mace_e_above_hull": round(float(ehull), 4),
            "dopant_antisite_meV": round(float(antisite_mev), 1),
            "structure_dict": res.relaxed_structure.as_dict(),
        }
        rows.append(rec)
        (DATA_DIR / "doped_ag_results.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
        _save_hull_cache(hull_cache)
        print(
            f"  {name:16s} ({rec['formula']:18s}) | E_hull={rec['mace_e_above_hull']:.4f} eV/at | "
            f"gamma={rec['min_gamma_thz']:+6.2f} THz ({rec['stability_status']:19s}) | "
            f"mxm={rec['mxm_deg']:6.1f} deg | dop_swap={rec['dopant_antisite_meV']:+7.1f} meV",
            flush=True,
        )
        gc.collect()

    (DATA_DIR / "doped_ag_results.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return rows


def _build_asymmetric_214(
    m_el: str,
    x_eq: str,
    a_top: str,
    a_bot: str,
    x_top: str,
    x_bot: str,
) -> Structure:
    """Build 7-atom I4/mmm-derived asymmetric 214_T sheet without symmetry collision."""
    base = _build_layered_prototype_structure("214_T", m_el, x_eq, a_top, x_ap=x_top).get_primitive_structure()
    # Identify the two spacer sites (species == a_top) and two apical sites (if x_ap != x_eq else furthest from M)
    m_idx = next(i for i, s in enumerate(base) if s.specie.symbol == m_el)
    a_idxs = [i for i, s in enumerate(base) if s.specie.symbol == a_top]
    x_ap_idxs = [
        i
        for i, s in enumerate(base)
        if i != m_idx and i not in a_idxs and float(base.get_distance(m_idx, i)) > _bond_length_guess(m_el, x_eq) * 1.15
    ]
    if len(a_idxs) == 2 and a_bot != a_top:
        base.replace(a_idxs[1], a_bot)
    if len(x_ap_idxs) >= 2 and x_bot != x_top:
        base.replace(x_ap_idxs[1], x_bot)
    elif len(x_ap_idxs) < 2 and x_bot != x_top:
        # Pick the 2 furthest non-M non-A ligands along c
        ligs = sorted(
            [i for i, s in enumerate(base) if i != m_idx and i not in a_idxs],
            key=lambda j: float(base.get_distance(m_idx, j)),
            reverse=True,
        )
        if ligs:
            base.replace(ligs[0], x_bot)
    return base


def _build_1201_f(b_el: str, a_el: str, m_el: str, ap_f: str = "F") -> Structure:
    """Build 9-atom P4/mmm B^{3+} A2^{2+} M^{2+} O4 F fluorinated 1201 cell."""
    base = _build_layered_prototype_structure("1201", m_el, "O", a_el, x_ap="O", spacer_b=b_el)
    st = base.copy()
    st.append(ap_f, [0.5, 0.5, 0.5], coords_are_cartesian=False)
    return st


def _generate_novel_candidates(existing: set[str]) -> list[tuple[str, str, str, Structure, str]]:
    """Build deduplicated candidate pool spanning Janus 214, +3/+2 oxohalides, S/Se, and 1201-F/Sn/Cd."""
    pool: list[tuple[str, str, str, Structure, str]] = []
    seen_local: set[str] = set()

    def _try_add(cid: str, family: str, active_el: str, spacer_swap_el: str, st: Structure) -> None:
        comp = st.composition
        red = comp.reduced_formula
        if red in existing or red in seen_local:
            return
        sc = screen_d9_layered_composition(red, allow_doped_deviation=0.05)
        if not sc.passed or active_el not in sc.active_elements:
            return
        topo0 = analyze_active_sublattice(st, active_elements=frozenset({active_el}))
        if not topo0.passed:
            return
        seen_local.add(red)
        pool.append((cid, family, active_el, st, spacer_swap_el))

    # 1. Mixed-halide / hetero-alkaline-earth Janus 214_T (O2 sheets)
    cats = ("Ba", "Sr", "Ca")
    hals = ("F", "Cl", "Br")
    for m_el in ("Cu", "Ag"):
        for a1 in cats:
            for a2 in cats:
                for x1 in hals:
                    for x2 in hals:
                        if (a1, x1) > (a2, x2):
                            continue
                        st = _build_asymmetric_214(m_el, "O", a1, a2, x1, x2)
                        _try_add(f"janus214_{a1}{a2}{m_el}O2{x1}{x2}", "janus_214", m_el, a2, st)

    # 2. Heterovalent +3/+2 asymmetric 214_T: A3+ A2+ M2+ O3 X-
    for m_el in ("Cu", "Ag"):
        for a3 in ("La", "Y", "Bi"):
            for a2 in ("Ba", "Sr", "Ca"):
                for x_bot in ("F", "Cl", "Br"):
                    st = _build_asymmetric_214(m_el, "O", a3, a2, "O", x_bot)
                    _try_add(f"het214_{a3}{a2}{m_el}O3{x_bot}", "het_214", m_el, a3, st)

    # 3. Chalcohalide 214_T: A1 A2 M (S/Se)2 X1 X2
    for m_el in ("Cu", "Ag"):
        for ch in ("S", "Se"):
            for a1 in ("Ba", "Sr", "Ca", "Pb"):
                for x1 in ("F", "Cl", "Br", "I"):
                    st = _build_asymmetric_214(m_el, ch, a1, a1, x1, x1)
                    _try_add(f"ch214_{a1}2{m_el}{ch}2{x1}2", "chalco_214", m_el, a1, st)
                for a2 in ("Ba", "Sr", "Ca", "Pb"):
                    if a1 < a2:
                        st = _build_asymmetric_214(m_el, ch, a1, a2, "Br", "Cl")
                        _try_add(f"ch214_{a1}{a2}{m_el}{ch}2BrCl", "chalco_214", m_el, a1, st)

    # 4. Fluorinated 1201-F (B3+ A2 M O4 F) and non-Zn 1201 (Cd/Sn replacing Hg)
    for m_el in ("Cu", "Ag"):
        for b3 in ("La", "Y", "Bi", "In"):
            for a2 in ("Ba", "Sr", "Ca"):
                for x_int in ("F", "Cl"):
                    st = _build_1201_f(b3, a2, m_el, ap_f=x_int)
                    _try_add(f"f1201_{b3}{a2}2{m_el}O4{x_int}", "1201_hal", m_el, b3, st)
        for b2 in ("Cd", "Sn"):
            for a2 in ("Ba", "Sr"):
                st = _build_layered_prototype_structure("1201", m_el, "O", a2, x_ap="O", spacer_b=b2)
                _try_add(f"s1201_{b2}{a2}2{m_el}O4", "1201_2p", m_el, b2, st)

    return pool


def run_step2_novel(hull_cache: dict) -> list[dict]:
    """Step 2: Screen unindexed compositions via MACE relaxation -> fast E_hull -> phonons + swap."""
    existing = _load_existing_reduced_formulas()
    pool = _generate_novel_candidates(existing)
    print(f"\n=== STEP 2: Novel Candidate Screen ({len(pool)} fresh SMACT+2D prototypes not in MP/oxhal) ===", flush=True)

    kept_2d: list[tuple[str, str, str, str, object]] = []
    for idx, (cid, fam, act_el, st, swap_el) in enumerate(pool, start=1):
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
            kept_2d.append((cid, fam, act_el, swap_el, res))
        if idx % 20 == 0 or idx == len(pool):
            print(f"  Relaxed {idx}/{len(pool)} | flat 2D kept so far: {len(kept_2d)}", flush=True)
            gc.collect()

    print(f"\nEvaluating MACE convex hull on {len(kept_2d)} flat 2D survivors...", flush=True)
    hull_ranked: list[dict] = []
    for h_idx, (cid, fam, act_el, swap_el, res) in enumerate(kept_2d, start=1):
        assert res.relaxed_structure is not None
        ehull = compute_mace_e_above_hull(res.relaxed_structure, res.energy_eV, hull_cache=hull_cache)
        topo = res.topology_after
        rec = {
            "candidate_id": cid,
            "family": fam,
            "formula": res.relaxed_structure.composition.reduced_formula,
            "active_element": act_el,
            "swap_spacer": swap_el,
            "nat": len(res.relaxed_structure),
            "mace_e_above_hull": round(float(ehull), 4),
            "mxm_deg": round(float(topo.mxm_angle_mean_deg or 0.0), 2),
            "d_eq": round(float(topo.d_eq_mean or 0.0), 4),
            "apical_ratio": round(float(topo.apical_elongation_ratio), 3) if topo.apical_elongation_ratio else None,
            "inter_intra": round(float(topo.inter_intra_ratio or 0.0), 3),
            "structure_dict": res.relaxed_structure.as_dict(),
        }
        hull_ranked.append(rec)
        if ehull <= 0.08:
            print(f"  [HIT {h_idx}/{len(kept_2d)}] {rec['formula']:16s} ({fam}) | E_hull={ehull:.4f} | mxm={rec['mxm_deg']:.1f}", flush=True)
        if h_idx % 10 == 0 or h_idx == len(kept_2d):
            _save_hull_cache(hull_cache)
            (DATA_DIR / "novel_candidates_hull_raw.json").write_text(json.dumps(hull_ranked, indent=2), encoding="utf-8")
            gc.collect()

    hull_ranked.sort(key=lambda r: r["mace_e_above_hull"])
    print("\nLow-hull survivors (running Gamma phonons + 2x2x1 + antisite check on E_hull <= 0.08 eV/at):", flush=True)
    final_rows: list[dict] = []
    for rec in hull_ranked:
        if rec["mace_e_above_hull"] > 0.08:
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
        kept_2x2, mxm_2x2, swap_mev = _check_2x2_and_cation_swap(
            res_ph.relaxed_structure, rec["active_element"], rec["swap_spacer"]
        )
        rec["min_gamma_thz"] = round(float(res_ph.min_gamma_freq_thz or 0.0), 3)
        rec["stability_status"] = res_ph.stability_status
        rec["kept_2x2"] = kept_2x2
        rec["mxm_2x2_deg"] = round(mxm_2x2, 2)
        rec["antisite_swap_meV"] = round(swap_mev, 1) if np.isfinite(swap_mev) else None
        rec["structure_dict"] = res_ph.relaxed_structure.as_dict()
        final_rows.append(rec)
        print(
            f"  {rec['formula']:16s} | {rec['family']:10s} | E_hull={rec['mace_e_above_hull']:.4f} | "
            f"gamma={rec['min_gamma_thz']:+6.2f} THz ({rec['stability_status']:19s}) | "
            f"2x2={kept_2x2} ({rec['mxm_2x2_deg']:.1f} deg) | swap={rec['antisite_swap_meV']} meV",
            flush=True,
        )
        gc.collect()

    (DATA_DIR / "novel_candidates_ranked.json").write_text(json.dumps(final_rows, indent=2), encoding="utf-8")
    return final_rows


def _load_hull_cache() -> dict[str, tuple[Composition, float]]:
    p = DATA_DIR / "mace_hull_cache.json"
    if not p.exists():
        return {}
    raw = json.loads(p.read_text(encoding="utf-8"))
    return {k: (Composition.from_dict(v[0]), float(v[1])) for k, v in raw.items()}


def _save_hull_cache(cache: dict[str, tuple[Composition, float]]) -> None:
    p = DATA_DIR / "mace_hull_cache.json"
    out = {k: [v[0].as_dict(), float(v[1])] for k, v in cache.items()}
    p.write_text(json.dumps(out), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 5b Step 1 (doping) and Step 2 (novel zero-prior-art screen).")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-step1", action="store_true")
    args = parser.parse_args()

    if args.dry_run:
        catalog = {r["seed"]: r for r in json.loads((DATA_DIR / "dft_candidates.json").read_text(encoding="utf-8"))}
        st_k = _make_doped_supercell(Structure.from_dict(catalog["ba2ago2cl2"]["structure_dict"]), "Ba", "K")
        assert len(st_k) == 28 and analyze_active_sublattice(st_k, active_elements=frozenset({"Ag"})).passed
        existing = _load_existing_reduced_formulas()
        pool = _generate_novel_candidates(existing)
        fams: dict[str, int] = {}
        for _, fam, _, _, _ in pool:
            fams[fam] = fams.get(fam, 0) + 1
        print(f"DRY RUN OK | Step 1 supercell nat={len(st_k)} ({st_k.composition.reduced_formula}) | Step 2 fresh pool={len(pool)} {fams}")
        return

    hull_cache = _load_hull_cache()
    if not args.skip_step1:
        run_step1_doping(hull_cache)
    run_step2_novel(hull_cache)
    _save_hull_cache(hull_cache)


if __name__ == "__main__":
    main()
