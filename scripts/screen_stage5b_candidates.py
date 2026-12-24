"""Stage 5b crystal screening CLI: Materials Project pull, 2D topology sieve, MACE 0 GPa relax, and prototype swaps."""

from __future__ import annotations

import argparse
import gc
import gzip
import json
import time
from dataclasses import asdict
from pathlib import Path

import torch
from pymatgen.core import Composition, Structure

from nqs_hubbard.materials import (
    CandidateRecord,
    analyze_active_sublattice,
    compute_mace_e_above_hull,
    fetch_mp_d9_candidates,
    generate_layered_prototypes,
    relax_structure_mace,
    write_qe_wannier_deck,
)


def _rank_key_topology(entry: dict) -> tuple[float, float, float]:
    ehull = entry["mp_e_above_hull"] if entry.get("mp_e_above_hull") is not None else 0.0
    ap = entry["apical_elongation_ratio"] if entry.get("apical_elongation_ratio") is not None else 2.0
    ii = entry["inter_intra_ratio"] if entry.get("inter_intra_ratio") is not None else 1.5
    # Lower ehull is better; higher apical isolation and higher 2D separation are better
    return (float(ehull), -float(ap), -float(ii))


def run_mp_pull(data_dir: Path, max_e_hull: float, max_sites: int, refresh: bool) -> list[dict]:
    t0 = time.perf_counter()
    cache_raw = data_dir / "mp_d9_cache.json.gz"
    records = fetch_mp_d9_candidates(
        cache_path=cache_raw,
        max_e_hull=max_e_hull,
        max_sites=max_sites,
        force_refresh=refresh,
    )
    print(f"[MP Pull] Loaded {len(records)} SMACT-valid d^9 candidates (cache={cache_raw.name}, {time.perf_counter()-t0:.1f}s)")

    passed_2d: list[dict] = []
    fail_reasons: dict[str, int] = {}
    for rec in records:
        st = Structure.from_dict(rec.structure_dict).get_primitive_structure()
        topo = analyze_active_sublattice(st)
        if topo.passed:
            passed_2d.append(
                {
                    "candidate_id": rec.candidate_id,
                    "source": rec.source,
                    "formula": rec.formula,
                    "space_group": rec.space_group,
                    "theoretical": rec.theoretical,
                    "mp_e_above_hull": rec.mp_e_above_hull,
                    "mp_band_gap": rec.mp_band_gap,
                    "mp_is_metal": rec.mp_is_metal,
                    "smact_reason": rec.smact_reason,
                    "formal_active_valence": rec.formal_active_valence,
                    "doping_delta": rec.doping_delta,
                    "active_elements": list(topo.active_elements),
                    "nat_prim": len(st),
                    "d_eq_mean": round(topo.d_eq_mean, 4),
                    "apical_elongation_ratio": round(topo.apical_elongation_ratio, 4) if topo.apical_elongation_ratio else None,
                    "mxm_angle_mean_deg": round(topo.mxm_angle_mean_deg, 2),
                    "d_mm_intra": round(topo.d_mm_intra, 4) if topo.d_mm_intra else None,
                    "d_mm_inter": round(topo.d_mm_inter, 4) if topo.d_mm_inter else None,
                    "inter_intra_ratio": round(topo.inter_intra_ratio, 3) if topo.inter_intra_ratio else None,
                    "structure_dict": st.as_dict(),
                }
            )
        else:
            key = topo.reason.split(";")[0]
            fail_reasons[key] = fail_reasons.get(key, 0) + 1

    passed_2d.sort(key=_rank_key_topology)
    out_2d = data_dir / "mp_layered_2d.json.gz"
    with gzip.open(out_2d, "wt", encoding="utf-8") as f:
        json.dump(passed_2d, f)

    print(f"[Topology Sieve] {len(passed_2d)}/{len(records)} passed 2D square-plaquette filter -> saved {out_2d.name}")
    print("  Top rejection reasons:", sorted(fail_reasons.items(), key=lambda x: -x[1])[:5])
    print("\nTop 25 Materials Project 2D Square-Plaquette Candidates:")
    print(f"{'ID':12s} | {'Formula':16s} | {'SG':16s} | {'Theo':5s} | {'Ehull':6s} | {'Gap':5s} | {'El':4s} | {'d_eq':5s} | {'ApRat':6s} | {'MXM':6s} | {'d_z/a':5s}")
    print("-" * 112)
    for item in passed_2d[:25]:
        eh = f"{item['mp_e_above_hull']:.3f}" if item["mp_e_above_hull"] is not None else "  -  "
        bg = f"{item['mp_band_gap']:.2f}" if item["mp_band_gap"] is not None else "  -  "
        ap = f"{item['apical_elongation_ratio']:.2f}" if item["apical_elongation_ratio"] is not None else " none"
        ii = f"{item['inter_intra_ratio']:.2f}" if item["inter_intra_ratio"] is not None else "  -  "
        el_str = ",".join(item["active_elements"])
        theo_str = str(item["theoretical"])[:5]
        print(
            f"{item['candidate_id']:12s} | {item['formula']:16s} | {item['space_group']:16s} | "
            f"{theo_str:5s} | {eh:6s} | {bg:5s} | {el_str:4s} | {item['d_eq_mean']:5.3f} | "
            f"{ap:6s} | {item['mxm_angle_mean_deg']:6.1f} | {ii:5s}"
        )
    return passed_2d


def run_mp_relax(data_dir: Path, limit: int, check_phonons: bool, model_name: str) -> None:
    in_2d = data_dir / "mp_layered_2d.json.gz"
    if not in_2d.exists():
        raise FileNotFoundError(f"{in_2d} missing; run --mode mp-pull first.")
    with gzip.open(in_2d, "rt", encoding="utf-8") as f:
        items = json.load(f)

    # Prioritize all non-Cu d^9 candidates plus top lowest-hull Cu structures up to limit.
    non_cu = [it for it in items if it.get("active_elements") != ["Cu"]]
    cu_items = [it for it in items if it.get("active_elements") == ["Cu"]]
    subset = (non_cu + cu_items)[:limit]

    out_path = data_dir / "mp_mace_ranked.json"
    ranked: list[dict] = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else []
    done_ids = {r["candidate_id"] for r in ranked}
    pending = [it for it in subset if it["candidate_id"] not in done_ids]

    print(f"[MACE Relax] Relaxing {len(pending)} pending ({len(done_ids)} cached) of {len(subset)} prioritized / {len(items)} total 2D candidates using {model_name} (float64)...")
    for idx, item in enumerate(pending, start=1):
        st = Structure.from_dict(item["structure_dict"])
        rel = relax_structure_mace(
            st,
            model_name=model_name,
            default_dtype="float64",
            fmax=0.015,
            rattle_std=0.02,
            check_gamma_phonons=check_phonons,
            relax_soft_modes=False,
        )
        row = dict(item)
        row.pop("structure_dict", None)
        row.update(
            {
                "mace_energy_per_atom_eV": round(rel.energy_per_atom_eV, 5),
                "mace_pressure_GPa": round(rel.pressure_GPa, 4),
                "mace_vol_change_pct": round(rel.volume_change_pct, 2),
                "mace_converged": rel.converged,
                "topo_kept_after_mace": rel.topology_after.passed,
                "after_d_eq": round(rel.topology_after.d_eq_mean, 4),
                "after_apical_ratio": round(rel.topology_after.apical_elongation_ratio, 4) if rel.topology_after.apical_elongation_ratio else None,
                "after_mxm_deg": round(rel.topology_after.mxm_angle_mean_deg, 2),
                "min_gamma_thz": round(rel.min_gamma_freq_thz, 3) if rel.min_gamma_freq_thz is not None else None,
                "stability_status": rel.stability_status,
                "relaxed_structure_dict": rel.relaxed_structure.as_dict() if rel.relaxed_structure else None,
            }
        )
        ranked.append(row)
        print(
            f"  [{idx:2d}/{len(pending)}] {item['candidate_id']:12s} {item['formula']:15s} | "
            f"ehull={item['mp_e_above_hull']:.3f} | kept={str(rel.topology_after.passed):5s} | "
            f"dV={rel.volume_change_pct:+.1f}% | ap={row['after_apical_ratio']} | mxm={row['after_mxm_deg']} | "
            f"{rel.stability_status} ({row['min_gamma_thz']})"
        )
        out_path.write_text(json.dumps(ranked, indent=2), encoding="utf-8")
        if idx % 8 == 0:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    print(f"[Saved] {out_path} ({len(ranked)} total relaxed)")


def _stratified_proto_sample(
    protos: list[CandidateRecord],
    max_candidates: int,
) -> list[tuple[CandidateRecord, Structure]]:
    """Pre-screen topology on CPU and sample round-robin across scaffold x active metal."""
    buckets: dict[tuple[str, str], list[tuple[CandidateRecord, Structure]]] = {}
    for rec in protos:
        # Deprioritize toxic heavy Br/Tl/Cd slightly after lighter O/F/Cl/H/N/S options
        st = Structure.from_dict(rec.structure_dict)
        topo = analyze_active_sublattice(st)
        if not topo.passed:
            continue
        active_el = topo.active_elements[0] if topo.active_elements else "?"
        buckets.setdefault((rec.source, active_el), []).append((rec, st))

    def _light_score(pair: tuple[CandidateRecord, Structure]) -> tuple[int, str]:
        els = {el.symbol for el in pair[1].composition.elements}
        penalty = int("Br" in els) + int("Tl" in els) + int("Cd" in els) + int("Hg" in els)
        return (penalty, pair[0].candidate_id)

    for key in buckets:
        buckets[key].sort(key=_light_score)

    selected: list[tuple[CandidateRecord, Structure]] = []
    keys = sorted(buckets.keys())
    idx = 0
    while len(selected) < max_candidates:
        added = False
        for k in keys:
            if idx < len(buckets[k]):
                selected.append(buckets[k][idx])
                added = True
                if len(selected) >= max_candidates:
                    break
        if not added:
            break
        idx += 1
    return selected


def run_proto_sweep(data_dir: Path, max_candidates: int, check_hull_top: int, model_name: str) -> None:
    cache_raw = data_dir / "mp_d9_cache.json.gz"
    mp_formulas: set[str] = set()
    if cache_raw.exists():
        with gzip.open(cache_raw, "rt", encoding="utf-8") as f:
            mp_formulas = {Composition(r["formula"]).reduced_formula for r in json.load(f)}

    all_protos = generate_layered_prototypes(exclude_formulas=mp_formulas, max_candidates=2500)
    cohort = _stratified_proto_sample(all_protos, max_candidates=max_candidates)
    print(f"[Proto Gen] Generated {len(all_protos)} novel prototypes -> stratified CPU-topo cohort = {len(cohort)} across (motif x Cu/Ni/Ag/Pd)")

    # Tier 1: Fast MACE 0 GPa cell relaxation (without phonon overhead) across full cohort.
    geo_survivors: list[dict] = []
    for idx, (rec, st) in enumerate(cohort, start=1):
        rel = relax_structure_mace(
            st,
            model_name=model_name,
            default_dtype="float64",
            fmax=0.025,
            max_steps=80,
            rattle_std=0.02,
            check_gamma_phonons=False,
        )
        if not rel.converged or not rel.topology_after.passed or abs(rel.volume_change_pct) > 22.0:
            continue
        geo_survivors.append(
            {
                "candidate_id": rec.candidate_id,
                "source": rec.source,
                "formula": rec.formula,
                "energy_per_atom_eV": rel.energy_per_atom_eV,
                "energy_eV": rel.energy_eV,
                "vol_change_pct": round(rel.volume_change_pct, 2),
                "d_eq": round(rel.topology_after.d_eq_mean, 4),
                "apical_ratio": round(rel.topology_after.apical_elongation_ratio, 4) if rel.topology_after.apical_elongation_ratio else None,
                "mxm_deg": round(rel.topology_after.mxm_angle_mean_deg, 2),
                "inter_intra": round(rel.topology_after.inter_intra_ratio, 3) if rel.topology_after.inter_intra_ratio else None,
                "stability_status": "geo_kept",
                "min_gamma_thz": None,
                "relaxed_structure_dict": rel.relaxed_structure.as_dict() if rel.relaxed_structure else None,
            }
        )
        if idx % 15 == 0:
            print(f"  [Relax {idx:3d}/{len(cohort)}] geo_survivors={len(geo_survivors)} (latest={rec.candidate_id})")
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    print(f"[Tier 1 Done] {len(geo_survivors)}/{len(cohort)} retained 2D square geometry cleanly after 0 GPa MACE relaxation.")
    geo_survivors.sort(
        key=lambda x: (
            -(x["apical_ratio"] if x["apical_ratio"] is not None else 1.8),
            -x["mxm_deg"],
            -(x["inter_intra"] if x["inter_intra"] is not None else 1.5),
        )
    )

    # Tier 2: Gamma-point dynamic check on top geometry survivors, then self-consistent MACE E_hull.
    n_phon = min(30, len(geo_survivors))
    if n_phon > 0:
        from nqs_hubbard.materials.relax_mace import check_gamma_phonons_mace, get_mace_calculator

        calc = get_mace_calculator(model_name=model_name, default_dtype="float64")
        print(f"[Tier 2 Phonons] Running Gamma-point MACE stability on top {n_phon} survivors...")
        for row in geo_survivors[:n_phon]:
            st_rel = Structure.from_dict(row["relaxed_structure_dict"])
            min_f, dyn_ok = check_gamma_phonons_mace(st_rel, calc)
            row["min_gamma_thz"] = round(min_f, 3)
            if dyn_ok:
                row["stability_status"] = "gamma_stable"
            elif min_f >= -4.5:
                row["stability_status"] = "soft_tilt_candidate"
            else:
                row["stability_status"] = "unstable_collapse"
            print(f"  {row['candidate_id']:26s} | d_eq={row['d_eq']:.3f} | ap={row['apical_ratio']} | mxm={row['mxm_deg']} | {row['stability_status']} ({row['min_gamma_thz']} THz)")

    # Keep dynamically promising rows at top for convex-hull check
    survivors = [r for r in geo_survivors if r["stability_status"] != "unstable_collapse"]
    survivors.sort(
        key=lambda x: (
            0 if x["stability_status"] == "gamma_stable" else (1 if x["stability_status"] == "soft_tilt_candidate" else 2),
            -(x["apical_ratio"] if x["apical_ratio"] is not None else 1.8),
            -x["mxm_deg"],
        )
    )

    if check_hull_top > 0 and survivors:
        print(f"\n[Tier 3 Convex Hull] Computing self-consistent MACE E_above_hull on top {min(check_hull_top, len(survivors))} novel survivors...")
        hull_cache: dict[str, tuple[Composition, float]] = {}
        qe_root = data_dir / "qe_decks"
        for row in survivors[:check_hull_top]:
            st_rel = Structure.from_dict(row["relaxed_structure_dict"])
            try:
                ehull = compute_mace_e_above_hull(
                    st_rel,
                    candidate_energy_eV=float(row["energy_eV"]),
                    hull_cache=hull_cache,
                    model_name=model_name,
                )
                row["mace_e_above_hull"] = round(ehull, 4)
                active_el = analyze_active_sublattice(st_rel).active_elements[0]
                if ehull <= 0.15:
                    write_qe_wannier_deck(st_rel, qe_root / row["candidate_id"], seed=row["candidate_id"], active_symbol=active_el)
                print(f"  {row['candidate_id']:26s} -> mace_E_hull = {ehull:.4f} eV/atom ({'DFT-ready' if ehull <= 0.15 else 'high-hull'})")
            except Exception as exc:
                row["mace_e_above_hull"] = None
                print(f"  {row['candidate_id']:26s} -> hull check warning: {exc}")

    out_path = data_dir / "proto_mace_ranked.json"
    out_path.write_text(json.dumps(survivors, indent=2), encoding="utf-8")
    print(f"[Saved] {out_path} ({len(survivors)} surviving novel candidates)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 5b crystal screening funnel.")
    parser.add_argument("--mode", choices=["mp-pull", "mp-relax", "proto-sweep"], required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data/stage5b"))
    parser.add_argument("--max-e-hull", type=float, default=0.10)
    parser.add_argument("--max-sites", type=int, default=24)
    parser.add_argument("--limit", type=int, default=30)
    parser.add_argument("--max-candidates", type=int, default=120)
    parser.add_argument("--check-hull-top", type=int, default=10)
    parser.add_argument("--model", type=str, default="medium-mpa-0")
    parser.add_argument("--check-phonons", action="store_true")
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()

    args.data_dir.mkdir(parents=True, exist_ok=True)
    if args.mode == "mp-pull":
        run_mp_pull(args.data_dir, args.max_e_hull, args.max_sites, args.refresh)
    elif args.mode == "mp-relax":
        run_mp_relax(args.data_dir, args.limit, args.check_phonons, args.model)
    elif args.mode == "proto-sweep":
        run_proto_sweep(args.data_dir, args.max_candidates, args.check_hull_top, args.model)


if __name__ == "__main__":
    main()
