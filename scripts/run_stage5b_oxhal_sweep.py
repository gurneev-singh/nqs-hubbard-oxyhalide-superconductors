"""Focused 89-crystal Cu/Ag oxide and oxyhalide Stage 5b sweep (GTX 1650 MACE + calibrated convex hull)."""

from __future__ import annotations

import gc
import gzip
import json
import time
from pathlib import Path

import torch
from pymatgen.core import Composition, Structure

from nqs_hubbard.materials import (
    analyze_active_sublattice,
    compute_mace_e_above_hull,
    generate_layered_prototypes,
    relax_structure_mace,
    write_qe_wannier_deck,
)
from nqs_hubbard.materials.relax_mace import check_gamma_phonons_mace, get_mace_calculator

ALLOWED_OXHAL_ELS = frozenset(
    {
        "Cu", "Ag", "O", "F", "Cl",
        "Li", "Na", "K", "Rb", "Cs",
        "Mg", "Ca", "Sr", "Ba",
        "Sc", "Y", "La", "Nd", "Gd",
        "Bi", "Pb", "Zn", "B", "Al", "Ga", "In", "Sn",
    }
)


def main() -> None:
    t0 = time.perf_counter()
    data_dir = Path("data/stage5b")
    data_dir.mkdir(parents=True, exist_ok=True)
    out_path = data_dir / "oxhal_mace_ranked.json"

    mp_formulas: set[str] = set()
    cache_raw = data_dir / "mp_d9_cache.json.gz"
    if cache_raw.exists():
        with gzip.open(cache_raw, "rt", encoding="utf-8") as f:
            mp_formulas = {Composition(r["formula"]).reduced_formula for r in json.load(f)}

    all_protos = generate_layered_prototypes(exclude_formulas=mp_formulas, max_candidates=2500)
    cohort: list[tuple[object, Structure]] = []
    for rec in all_protos:
        els = {el.symbol for el in Composition(rec.formula).elements}
        if not (els & {"Cu", "Ag"}) or not els.issubset(ALLOWED_OXHAL_ELS):
            continue
        st = Structure.from_dict(rec.structure_dict)
        if analyze_active_sublattice(st).passed:
            cohort.append((rec, st))

    print(f"[OxHal Sweep] Cohort size = {len(cohort)} clean Cu/Ag O/F/Cl prototypes (not in MP cache)")

    # Tier 1: 0 GPa MACE medium-mpa-0 relaxation (float64)
    survivors: list[dict] = []
    for idx, (rec, st) in enumerate(cohort, start=1):
        rel = relax_structure_mace(
            st,
            model_name="medium-mpa-0",
            default_dtype="float64",
            fmax=0.02,
            max_steps=90,
            rattle_std=0.02,
            check_gamma_phonons=False,
        )
        if not rel.converged or not rel.topology_after.passed or abs(rel.volume_change_pct) > 22.0:
            continue
        row = {
            "candidate_id": rec.candidate_id,
            "source": rec.source,
            "formula": rec.formula,
            "active_element": rel.topology_after.active_elements[0],
            "energy_per_atom_eV": round(rel.energy_per_atom_eV, 5),
            "energy_eV": float(rel.energy_eV),
            "vol_change_pct": round(rel.volume_change_pct, 2),
            "d_eq": round(rel.topology_after.d_eq_mean, 4),
            "apical_ratio": round(rel.topology_after.apical_elongation_ratio, 4) if rel.topology_after.apical_elongation_ratio else None,
            "mxm_deg": round(rel.topology_after.mxm_angle_mean_deg, 2),
            "inter_intra": round(rel.topology_after.inter_intra_ratio, 3) if rel.topology_after.inter_intra_ratio else None,
            "stability_status": "geo_kept",
            "min_gamma_thz": None,
            "mace_e_above_hull": None,
            "relaxed_structure_dict": rel.relaxed_structure.as_dict() if rel.relaxed_structure else None,
        }
        survivors.append(row)
        print(f"  [T1 {idx:2d}/{len(cohort)} | keep #{len(survivors):2d}] {rec.candidate_id:24s} | d_eq={row['d_eq']:.3f} ap={row['apical_ratio']} mxm={row['mxm_deg']} dV={row['vol_change_pct']:+.1f}%")
        if idx % 15 == 0:
            out_path.write_text(json.dumps(survivors, indent=2), encoding="utf-8")
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    print(f"[Tier 1 Complete] {len(survivors)}/{len(cohort)} retained 2D square sheets cleanly ({time.perf_counter()-t0:.1f}s)")
    survivors.sort(
        key=lambda x: (
            0 if x["active_element"] == "Cu" else 1,
            -x["mxm_deg"],
            -(x["apical_ratio"] if x["apical_ratio"] is not None else 1.45),
        )
    )

    # Tier 2: Gamma-point dynamic check on all geometry survivors (<= 40)
    calc = get_mace_calculator(model_name="medium-mpa-0", default_dtype="float64")
    print(f"\n[Tier 2 Phonons] Checking Gamma vibrations on all {len(survivors)} survivors...")
    for row in survivors:
        st_rel = Structure.from_dict(row["relaxed_structure_dict"])
        min_f, dyn_ok = check_gamma_phonons_mace(st_rel, calc)
        row["min_gamma_thz"] = round(min_f, 3)
        if dyn_ok:
            row["stability_status"] = "gamma_stable"
        elif min_f >= -4.5:
            row["stability_status"] = "soft_tilt_candidate"
        else:
            row["stability_status"] = "unstable_collapse"
        print(f"  {row['candidate_id']:24s} | {row['stability_status']:20s} ({row['min_gamma_thz']:+.3f} THz)")

    non_collapse = [r for r in survivors if r["stability_status"] != "unstable_collapse"]
    non_collapse.sort(
        key=lambda x: (
            0 if x["stability_status"] == "gamma_stable" else 1,
            -x["mxm_deg"],
            -(x["apical_ratio"] if x["apical_ratio"] is not None else 1.45),
        )
    )
    out_path.write_text(json.dumps(non_collapse, indent=2), encoding="utf-8")

    # Tier 3: Calibrated MACE E_above_hull on top 20 non-collapse survivors
    n_hull = min(20, len(non_collapse))
    print(f"\n[Tier 3 Convex Hull] Computing MACE E_above_hull on top {n_hull} survivors...")
    hull_cache: dict[str, tuple[Composition, float]] = {}
    qe_root = data_dir / "qe_decks"
    for idx, row in enumerate(non_collapse[:n_hull], start=1):
        st_rel = Structure.from_dict(row["relaxed_structure_dict"])
        try:
            ehull = compute_mace_e_above_hull(
                st_rel,
                candidate_energy_eV=float(row["energy_eV"]),
                hull_cache=hull_cache,
                model_name="medium-mpa-0",
            )
            row["mace_e_above_hull"] = round(ehull, 4)
            tag = "NEAR-HULL!" if ehull <= 0.08 else ("METASTABLE" if ehull <= 0.15 else "high-hull")
            print(f"  [{idx:2d}/{n_hull}] {row['candidate_id']:24s} -> mace_E_hull={ehull:.4f} eV/at ({tag}) | {row['stability_status']}")
            if ehull <= 0.15:
                write_qe_wannier_deck(st_rel, qe_root / row["candidate_id"], seed=row["candidate_id"], active_symbol=row["active_element"])
        except Exception as exc:
            print(f"  [{idx:2d}/{n_hull}] {row['candidate_id']:24s} -> hull check failed: {exc}")
        out_path.write_text(json.dumps(non_collapse, indent=2), encoding="utf-8")

    print(f"\n[OxHal Sweep Done in {time.perf_counter()-t0:.1f}s] Saved {out_path}")


if __name__ == "__main__":
    main()
