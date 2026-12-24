"""Export unified Stage 5b Excel-ready master candidate table to data/stage5b/stage5b_master_candidates.csv."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from nqs_hubbard.materials.dft_wannier import score_hubbard_material  # noqa: E402

DATA_DIR = REPO_ROOT / "data" / "stage5b"
OUT_CSV = DATA_DIR / "stage5b_master_candidates.csv"
HG1201_SCORE_MEV = 4.933
HG1201_U_HP = 9.8774

KNOWN_LITERATURE = {
    "HgBa2CuO4", "NdNiO2", "La2CuO4", "CaCuO2", "SrCuO2", "BaAgO2", "SrAgO2",
    "LiNiH2", "Ba2Cu(SBr)2", "La2AuO4", "BaSmCuBO5", "Ca2Cu(ClO)2", "Ca2Cu(OF)2",
    "Ba2Ag(ClO)2", "Sr2Ag(ClO)2", "Sr2Ag(OF)2", "Sr2Cu(ClO)2", "Sr2Cu(BrO)2",
    "Ca2Cu(BrO)2", "Ba2Cu(ClO)2", "Ba2Cu(BrO)2", "Ba2Cu(OF)2",
}

# Verified Batch 2 Kaggle Wannier + projwfc.x + hp.x measurements logged directly in session
VERIFIED_BATCH2_LIVE: dict[str, dict] = {
    "ba2agbrclo2": {
        "formula": "Ba2AgBrClO2", "active_element": "Ag", "e_hull": 0.0, "min_gamma_thz": 1.53,
        "n_ef": 1, "active_d_pct": 36.2, "ligand_p_pct": 55.7, "dp_gap_eV": -0.847,
        "t_eV": 0.550, "tp_over_t": 0.005, "tz_over_t": 0.001, "U_hp_eV": 7.6517,
    },
    "ca2cubrclo2": {
        "formula": "Ca2CuBrClO2", "active_element": "Cu", "e_hull": 0.0058, "min_gamma_thz": 2.199,
        "n_ef": 1, "active_d_pct": 52.9, "ligand_p_pct": 41.1, "dp_gap_eV": 0.957,
        "t_eV": 0.446, "tp_over_t": -0.105, "tz_over_t": 0.002, "U_hp_eV": 9.9535,
    },
    "basragclo2": {
        "formula": "BaSrAg(ClO)2", "active_element": "Ag", "e_hull": 0.0159, "min_gamma_thz": 1.444,
        "n_ef": 1, "active_d_pct": 36.3, "ligand_p_pct": 57.6, "dp_gap_eV": -0.582,
        "t_eV": 0.540, "tp_over_t": -0.026, "tz_over_t": 0.003, "U_hp_eV": 7.1472,
    },
    "srcacuclo2": {
        "formula": "SrCaCu(ClO)2", "active_element": "Cu", "e_hull": 0.0265, "min_gamma_thz": 2.783,
        "n_ef": 1, "active_d_pct": 51.6, "ligand_p_pct": 42.7, "dp_gap_eV": 1.075,
        "t_eV": 0.432, "tp_over_t": -0.114, "tz_over_t": 0.002, "U_est_eV": 3.4, "score_reported": 5.24,
    },
    "ba2ags2br2": {
        "formula": "Ba2Ag(SBr)2", "active_element": "Ag", "e_hull": 0.0059, "min_gamma_thz": 0.811,
        "n_ef": 1, "active_d_pct": 20.0, "ligand_p_pct": 77.8, "dp_gap_eV": -1.447,
        "t_eV": 0.548, "tp_over_t": 0.069, "tz_over_t": 0.003, "U_est_eV": 2.4, "score_reported": 5.23,
        "note": "Cautious: 77.8% S-p / 20.0% Ag-d",
    },
    "sr2ago2cl2": {
        "formula": "Sr2Ag(ClO)2", "active_element": "Ag", "e_hull": 0.0029, "min_gamma_thz": 1.689,
        "n_ef": 1, "active_d_pct": 39.3, "ligand_p_pct": 52.2, "dp_gap_eV": -0.467,
        "t_eV": 0.565, "tp_over_t": -0.015, "tz_over_t": 0.002, "U_hp_eV": 7.7032,
    },
    "sr2cubrclo2": {
        "formula": "Sr2CuBrClO2", "active_element": "Cu", "e_hull": 0.0, "min_gamma_thz": 2.062,
        "n_ef": 1, "active_d_pct": 49.1, "ligand_p_pct": 46.0, "dp_gap_eV": 0.767,
        "t_eV": 0.411, "tp_over_t": -0.134, "tz_over_t": 0.002, "U_est_eV": 3.4, "score_reported": 4.65,
    },
    "srcacubrclo2": {
        "formula": "SrCaCuBrClO2", "active_element": "Cu", "e_hull": 0.0197, "min_gamma_thz": 2.089,
        "n_ef": 1, "active_d_pct": 51.1, "ligand_p_pct": 43.3, "dp_gap_eV": 0.87,
        "t_eV": 0.410, "tp_over_t": -0.138, "tz_over_t": 0.012, "U_est_eV": 3.4, "score_reported": 4.59,
    },
    "ba2ago2cl2_hole125": {
        "formula": "Ba2Ag(ClO)2", "active_element": "Ag", "e_hull": 0.0, "min_gamma_thz": 1.69,
        "n_ef": 1, "active_d_pct": 35.0, "ligand_p_pct": 52.9, "dp_gap_eV": -0.931,
        "t_eV": 0.228, "tp_over_t": 0.828, "tz_over_t": 0.001, "U_est_eV": 2.4, "score_reported": 2.25,
        "note": "Explicit q=+0.125 doped check; inspect .wout spread",
    },
}

# Verified Batch 3 Kaggle Wannier + projwfc.x + hp.x (ag_new_batch3) measurements logged directly in session
VERIFIED_BATCH3_LIVE: dict[str, dict] = {
    "ba2srag2clo2": {
        "formula": "Ba2SrAg2(ClO2)2", "active_element": "Ag", "e_hull": 0.0059, "min_gamma_thz": 0.857,
        "n_ef": 2, "active_d_pct": 37.3, "ligand_p_pct": 56.9, "dp_gap_eV": -1.109,
        "t_eV": 0.503, "tp_over_t": -0.051, "tz_over_t": 0.001, "U_hp_eV": 8.2282,
        "note": "2-layer pure Cl-; t_perp/t=0.231, split=0.000 eV; inside Stage 5a target dome",
    },
    "cscaago2f": {
        "formula": "CsCaAgO2F", "active_element": "Ag", "e_hull": 0.0412, "min_gamma_thz": 1.056,
        "n_ef": 1, "active_d_pct": 35.9, "ligand_p_pct": 59.3, "dp_gap_eV": -0.366,
        "t_eV": 0.468, "tp_over_t": -0.178, "tz_over_t": 0.001, "U_hp_eV": 8.0384,
        "note": "1-layer pyramid oxyfluoride; inside Stage 5a target dome",
    },
    "basragbro2": {
        "formula": "BaSrAg(BrO)2", "active_element": "Ag", "e_hull": 0.0, "min_gamma_thz": 1.68,
        "n_ef": 1, "active_d_pct": 35.0, "ligand_p_pct": 58.1, "dp_gap_eV": -0.905,
        "t_eV": 0.482, "tp_over_t": -0.037, "tz_over_t": 0.037, "U_hp_eV": 7.6238,
        "note": "1-layer pure Br-; inside Stage 5a target dome",
    },
    "ba2srag2brclo4": {
        "formula": "Ba2SrAg2BrClO4", "active_element": "Ag", "e_hull": 0.0, "min_gamma_thz": 0.823,
        "n_ef": 2, "active_d_pct": 37.2, "ligand_p_pct": 56.6, "dp_gap_eV": -1.194,
        "t_eV": 0.508, "tp_over_t": -0.041, "tz_over_t": 0.001, "U_est_eV": 2.4, "score_reported": 5.285,
        "note": "2-layer bilayer pre-hp.x; t_perp/t=0.221, split=0.033 eV; inside Stage 5a target dome",
    },
    "ba2srag2bro2": {
        "formula": "Ba2SrAg2(BrO2)2", "active_element": "Ag", "e_hull": 0.0, "min_gamma_thz": 0.784,
        "n_ef": 2, "active_d_pct": 36.9, "ligand_p_pct": 56.5, "dp_gap_eV": -1.276,
        "t_eV": 0.514, "tp_over_t": -0.039, "tz_over_t": 0.002, "U_est_eV": 2.4, "score_reported": 5.235,
        "note": "2-layer bilayer pre-hp.x; t_perp/t=0.221, split=0.000 eV; inside Stage 5a target dome",
    },
    "ba2agbro2": {
        "formula": "Ba2Ag(BrO)2", "active_element": "Ag", "e_hull": 0.0, "min_gamma_thz": 1.554,
        "n_ef": 1, "active_d_pct": 34.0, "ligand_p_pct": 58.1, "dp_gap_eV": -0.989,
        "t_eV": 0.539, "tp_over_t": 0.020, "tz_over_t": 0.001, "U_est_eV": 2.4, "score_reported": 5.164,
        "note": "1-layer pre-hp.x; U/t=4.45 at placeholder U=2.4 eV",
    },
    "sr3ag2bro2": {
        "formula": "Sr3Ag2(BrO2)2", "active_element": "Ag", "e_hull": 0.0, "min_gamma_thz": 0.794,
        "n_ef": 2, "active_d_pct": 38.0, "ligand_p_pct": 53.2, "dp_gap_eV": -1.150,
        "t_eV": 0.525, "tp_over_t": -0.049, "tz_over_t": 0.004, "U_est_eV": 2.4, "score_reported": 5.125,
        "note": "2-layer bilayer pre-hp.x; t_perp/t=0.206, split=0.000 eV; inside Stage 5a target dome",
    },
}


def _prior_art_label(formula: str, seed: str = "") -> str:
    if seed == "ba2ago2cl2_hole125":
        return "doped_known_parent"
    return "known_or_mp" if formula in KNOWN_LITERATURE else "0_prior_art_candidate"


def main() -> None:
    rows: list[dict[str, object]] = []
    seen_keys: set[tuple[str, str]] = set()

    def _add(rec: dict[str, object]) -> None:
        key = (str(rec["seed_or_id"]), str(rec["formula"]))
        if key in seen_keys:
            return
        seen_keys.add(key)
        rows.append(rec)

    # 1. Batch 1 full DFT+hp.x (HgBa2CuO4, Ba2Ag(ClO)2, Sr2Ag(OF)2)
    b1_p = DATA_DIR / "dft_results_batch1.json"
    if b1_p.exists():
        for r in json.loads(b1_p.read_text(encoding="utf-8")):
            if r["seed"] == "sr2ago2cl2":
                continue  # richer Batch 2 entry includes PDOS
            pct = round(100.0 * float(r["pairing_energy_meV"]) / HG1201_SCORE_MEV, 1)
            act_el = r.get("active_element") or ("Cu" if "Cu" in r["formula"] else ("Ni" if "Ni" in r["formula"] else "Ag"))
            in_dome = r.get("in_stage5a_dome", r.get("status") == "DOME_OK")
            _add({
                "stage_group": "1_DFT_hp_confirmed" if r.get("U_hp_atomic_eV") else "2_DFT_measured",
                "seed_or_id": r["seed"],
                "formula": r["formula"],
                "prior_art": _prior_art_label(r["formula"], r["seed"]),
                "active_el": act_el,
                "e_hull_eV_at": r["e_above_hull_eV_at"],
                "gamma_THz": r.get("min_gamma_thz"),
                "supercell_deg": "",
                "swap_meV": "",
                "n_EF": r.get("n_bands_ef"),
                "active_d_pct": "",
                "ligand_p_pct": "",
                "dp_gap_eV": "",
                "t_eV": r["t_eV"],
                "tp_over_t": r["tp_over_t"],
                "tz_over_t": r["tz_over_t"],
                "U_hp_eV": r.get("U_hp_atomic_eV", ""),
                "U_eff_eV": r["U_eV"],
                "U_over_t": r["U_over_t"],
                "U_source": r["U_source"],
                "score_meV": r["pairing_energy_meV"],
                "vs_Hg1201_pct": pct,
                "in_dome": in_dome,
                "notes": r.get("score_note", r.get("status", "")),
            })

    # 2. Optional full Kaggle summary file if user drops it in data/stage5b/stage5b_dft_summary.json later
    summary_p = DATA_DIR / "stage5b_dft_summary.json"
    if summary_p.exists():
        for r in json.loads(summary_p.read_text(encoding="utf-8")):
            pct = round(100.0 * float(r["pairing_energy_meV"]) / HG1201_SCORE_MEV, 1)
            _add({
                "stage_group": "1_DFT_hp_confirmed" if r.get("U_hp_atomic_eV") else "2_DFT_measured",
                "seed_or_id": r["seed"],
                "formula": r["formula"],
                "prior_art": _prior_art_label(r["formula"], r["seed"]),
                "active_el": r["active_element"],
                "e_hull_eV_at": r.get("e_above_hull_eV_at"),
                "gamma_THz": r.get("min_gamma_thz"),
                "supercell_deg": "",
                "swap_meV": "",
                "n_EF": r.get("n_bands_ef"),
                "active_d_pct": round(100.0 * float(r["active_d_frac_ef"]), 1) if r.get("active_d_frac_ef") is not None else "",
                "ligand_p_pct": round(100.0 * float(r["ligand_p_frac_ef"]), 1) if r.get("ligand_p_frac_ef") is not None else "",
                "dp_gap_eV": r.get("dp_centroid_gap_eV", ""),
                "t_eV": r["t_eV"],
                "tp_over_t": r["tp_over_t"],
                "tz_over_t": r["tz_over_t"],
                "U_hp_eV": r.get("U_hp_atomic_eV", ""),
                "U_eff_eV": r["U_eV"],
                "U_over_t": r["U_over_t"],
                "U_source": r["U_source"],
                "score_meV": r["pairing_energy_meV"],
                "vs_Hg1201_pct": pct,
                "in_dome": r["in_stage5a_dome"],
                "notes": r.get("score_note", ""),
            })

    # 3. Verified Batch 2 & Batch 3 measurements from session
    for seed, d in {**VERIFIED_BATCH2_LIVE, **VERIFIED_BATCH3_LIVE}.items():
        if any(r["seed_or_id"] == seed for r in rows):
            continue
        if "U_hp_eV" in d:
            u_eff = 3.4 * (float(d["U_hp_eV"]) / HG1201_U_HP)
            sc = score_hubbard_material(d["t_eV"], d["tp_over_t"], u_eff / d["t_eV"], d["tz_over_t"])
            score_mev = round(sc.pairing_energy_meV, 3)
            pct = round(100.0 * score_mev / HG1201_SCORE_MEV, 1)
            in_dome = sc.in_stage5a_dome
            u_src = "hp_scaled_vs_hg1201"
            u_hp_val = d["U_hp_eV"]
            u_eff_val = round(u_eff, 4)
            u_t_val = round(sc.U_over_t, 2)
            grp = "1_DFT_hp_confirmed"
            note = d.get("note", sc.note)
        else:
            u_eff = float(d["U_est_eV"])
            sc = score_hubbard_material(d["t_eV"], d["tp_over_t"], u_eff / d["t_eV"], d["tz_over_t"])
            score_mev = round(float(d.get("score_reported", sc.pairing_energy_meV)), 3)
            pct = round(100.0 * score_mev / HG1201_SCORE_MEV, 1)
            in_dome = sc.in_stage5a_dome
            u_src = "placeholder_est"
            u_hp_val = ""
            u_eff_val = u_eff
            u_t_val = round(u_eff / d["t_eV"], 2)
            grp = "2_DFT_measured"
            note = d.get("note", sc.note)
        _add({
            "stage_group": grp,
            "seed_or_id": seed,
            "formula": d["formula"],
            "prior_art": _prior_art_label(d["formula"], seed),
            "active_el": d["active_element"],
            "e_hull_eV_at": d["e_hull"],
            "gamma_THz": d["min_gamma_thz"],
            "supercell_deg": "",
            "swap_meV": "",
            "n_EF": d["n_ef"],
            "active_d_pct": d["active_d_pct"],
            "ligand_p_pct": d["ligand_p_pct"],
            "dp_gap_eV": d["dp_gap_eV"],
            "t_eV": d["t_eV"],
            "tp_over_t": d["tp_over_t"],
            "tz_over_t": d["tz_over_t"],
            "U_hp_eV": u_hp_val,
            "U_eff_eV": u_eff_val,
            "U_over_t": u_t_val,
            "U_source": u_src,
            "score_meV": score_mev,
            "vs_Hg1201_pct": pct,
            "in_dome": in_dome,
            "notes": note,
        })

    # 4. Step 1 doped supercells (MACE verified)
    dop_p = DATA_DIR / "doped_ag_results.json"
    if dop_p.exists():
        for r in json.loads(dop_p.read_text(encoding="utf-8")):
            _add({
                "stage_group": "3_MACE_step1_doped",
                "seed_or_id": r["name"],
                "formula": r["formula"],
                "prior_art": "0_prior_art_doped",
                "active_el": "Ag",
                "e_hull_eV_at": r["mace_e_above_hull"],
                "gamma_THz": r["min_gamma_thz"],
                "supercell_deg": r["mxm_deg"],
                "swap_meV": r["dopant_antisite_meV"],
                "n_EF": "", "active_d_pct": "", "ligand_p_pct": "", "dp_gap_eV": "",
                "t_eV": "", "tp_over_t": "", "tz_over_t": "", "U_hp_eV": "", "U_eff_eV": "", "U_over_t": "",
                "U_source": "MACE_28atom_supercell", "score_meV": "", "vs_Hg1201_pct": "", "in_dome": "",
                "notes": f"n=0.875 explicit dopant test; {r['stability_status']}",
            })

    # 5. Step 2 novel MACE stress-tested survivors (not already in DFT above)
    dft_formulas = {r["formula"] for r in rows if str(r["stage_group"]).startswith(("1_", "2_"))}
    nov_p = DATA_DIR / "novel_candidates_ranked.json"
    if nov_p.exists():
        for r in json.loads(nov_p.read_text(encoding="utf-8")):
            if r.get("min_gamma_thz") is None or r["formula"] in dft_formulas:
                continue
            _add({
                "stage_group": "4_MACE_step2_novel",
                "seed_or_id": r["candidate_id"],
                "formula": r["formula"],
                "prior_art": _prior_art_label(r["formula"]),
                "active_el": r["active_element"],
                "e_hull_eV_at": r["mace_e_above_hull"],
                "gamma_THz": r["min_gamma_thz"],
                "supercell_deg": f"{r.get('mxm_2x2_deg', '')} (2x2={r.get('kept_2x2')})",
                "swap_meV": r.get("antisite_swap_meV", ""),
                "n_EF": "", "active_d_pct": "", "ligand_p_pct": "", "dp_gap_eV": "",
                "t_eV": "", "tp_over_t": "", "tz_over_t": "", "U_hp_eV": "", "U_eff_eV": "", "U_over_t": "",
                "U_source": "MACE_only", "score_meV": "", "vs_Hg1201_pct": "", "in_dome": "",
                "notes": r.get("family", ""),
            })

    # 6. Dedicated Ag-inventor MACE stress-tested survivors (<= 0.08 eV/at)
    ag_p = DATA_DIR / "ag_novel_ranked.json"
    if ag_p.exists():
        for r in json.loads(ag_p.read_text(encoding="utf-8")):
            if r.get("min_gamma_thz") is None or r["formula"] in dft_formulas:
                continue
            caution = "Iodide AgI redox risk; " if "I" in r["formula"] else ""
            _add({
                "stage_group": "5_MACE_ag_inventor",
                "seed_or_id": r["candidate_id"],
                "formula": r["formula"],
                "prior_art": "0_prior_art_candidate",
                "active_el": "Ag",
                "e_hull_eV_at": r["mace_e_above_hull"],
                "gamma_THz": r["min_gamma_thz"],
                "supercell_deg": f"{r.get('mxm_supercell_deg', '')} ({r.get('supercell_mode')}={r.get('kept_supercell')})",
                "swap_meV": r.get("antisite_swap_meV", "") if r.get("antisite_swap_meV") is not None else "",
                "n_EF": "", "active_d_pct": "", "ligand_p_pct": "", "dp_gap_eV": "",
                "t_eV": "", "tp_over_t": "", "tz_over_t": "", "U_hp_eV": "", "U_eff_eV": "", "U_over_t": "",
                "U_source": "MACE_only", "score_meV": "", "vs_Hg1201_pct": "", "in_dome": "",
                "notes": f"{caution}{r.get('family', '')}",
            })

    # 7. Remaining untouched catalog baselines/MP entries
    cat_p = DATA_DIR / "dft_candidates.json"
    if cat_p.exists():
        existing_seeds = {str(r["seed_or_id"]) for r in rows}
        for r in json.loads(cat_p.read_text(encoding="utf-8")):
            if r["seed"] in existing_seeds or r["formula"] in {str(x["formula"]) for x in rows}:
                continue
            _add({
                "stage_group": "6_Catalog_queued",
                "seed_or_id": r["seed"],
                "formula": r["formula"],
                "prior_art": _prior_art_label(r["formula"], r["seed"]),
                "active_el": r["active_element"],
                "e_hull_eV_at": r.get("e_above_hull_eV_at", ""),
                "gamma_THz": r.get("min_gamma_thz", ""),
                "supercell_deg": "", "swap_meV": "",
                "n_EF": "", "active_d_pct": "", "ligand_p_pct": "", "dp_gap_eV": "",
                "t_eV": "", "tp_over_t": "", "tz_over_t": "", "U_hp_eV": "", "U_eff_eV": "", "U_over_t": "",
                "U_source": "queued_for_DFT", "score_meV": "", "vs_Hg1201_pct": "", "in_dome": "",
                "notes": r.get("note", ""),
            })

    fieldnames = [
        "stage_group", "seed_or_id", "formula", "prior_art", "active_el",
        "e_hull_eV_at", "gamma_THz", "supercell_deg", "swap_meV",
        "n_EF", "active_d_pct", "ligand_p_pct", "dp_gap_eV",
        "t_eV", "tp_over_t", "tz_over_t", "U_hp_eV", "U_eff_eV", "U_over_t",
        "U_source", "score_meV", "vs_Hg1201_pct", "in_dome", "notes",
    ]
    rows.sort(key=lambda r: (
        str(r["stage_group"]),
        -(float(r["score_meV"]) if r["score_meV"] != "" else -1.0),
        float(r["e_hull_eV_at"]) if r["e_hull_eV_at"] != "" and r["e_hull_eV_at"] is not None else 9.9,
    ))
    with OUT_CSV.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Exported {len(rows)} rows to {OUT_CSV}")


if __name__ == "__main__":
    main()
