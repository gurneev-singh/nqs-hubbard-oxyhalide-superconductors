"""Build the Stage 5b Kaggle 30 GB CPU Quantum ESPRESSO + Wannier90 bundle and notebook."""

from __future__ import annotations

import ast
import gzip
import json
import py_compile
import tempfile
import zipfile
from pathlib import Path

from pymatgen.core import Lattice, Structure

from nqs_hubbard.materials import (
    extract_fermi_energy_eV,
    load_sssp_metadata,
    orient_structure_for_dx2y2,
    parse_projwfc_ef_weights,
    parse_wannier90_hr,
    relax_structure_mace,
    write_qe_wannier_deck,
)

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "stage5b"
DIST_DIR = ROOT / "dist"
NB_PATH = ROOT / "notebooks" / "kaggle_stage5b_dft_wannier.ipynb"
BUNDLE_PATH = DIST_DIR / "nqs_stage5b_dft_bundle.zip"
CATALOG_PATH = DATA_DIR / "dft_candidates.json"


def _make_hgba2cuo4_initial() -> Structure:
    lat = Lattice.tetragonal(3.875, 9.51)
    species = ["Hg", "Ba", "Ba", "Cu", "O", "O", "O", "O"]
    coords = [
        [0.0, 0.0, 0.0],
        [0.5, 0.5, 0.298],
        [0.5, 0.5, 0.702],
        [0.0, 0.0, 0.5],
        [0.5, 0.0, 0.5],
        [0.0, 0.5, 0.5],
        [0.0, 0.0, 0.207],
        [0.0, 0.0, 0.793],
    ]
    return Structure(lat, species, coords)


def _make_ndnio2_initial() -> Structure:
    lat = Lattice.tetragonal(3.92, 3.28)
    return Structure(lat, ["Nd", "Ni", "O", "O"], [[0.5, 0.5, 0.5], [0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.0, 0.5, 0.0]])


def run_internal_self_tests() -> None:
    """Verify updated dft_wannier helpers (&CONTROL placement, axis alignment, multi-center parse)."""
    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        # 1. Rotated c-along-x BaAgO2-style cell (mirrors mp-996990 orientation)
        lat_rot = Lattice([[3.727, 0.0, 0.0], [0.0, 4.342, 0.0], [0.0, 0.0, 4.342]])
        baago2_rot = Structure(lat_rot, ["Ba", "Ag", "O", "O"], [[0.5, 0.5, 0.5], [0.0, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 0.5]])
        canon = orient_structure_for_dx2y2(baago2_rot, active_symbol="Ag")
        d_canon = np.abs(canon.lattice.matrix)
        assert abs(float(canon.lattice.volume) - float(baago2_rot.lattice.volume)) < 1e-6
        assert float(d_canon[0, 2]) > 3.5, f"Expected sheet normal rotated onto z, got {canon.lattice.matrix}"

        deck_dir = write_qe_wannier_deck(
            baago2_rot,
            td / "deck",
            seed="baago2_test",
            active_symbol="Ag",
            ecutwfc=60.0,
            ecutrho=480.0,
            nbnd=24,
            efermi_eV=12.345,
        )
        scf_txt = (deck_dir / "baago2_test.scf.in").read_text(encoding="utf-8")
        ctrl_block = scf_txt.split("&SYSTEM")[0]
        assert "calculation = 'scf'" in ctrl_block, "calculation='scf' must live inside &CONTROL, not &SYSTEM"
        sys_block = scf_txt.split("&SYSTEM")[1].split("&ELECTRONS")[0]
        assert "calculation =" not in sys_block
        first_sp = scf_txt.split("ATOMIC_SPECIES")[1].strip().splitlines()[0].split()[0]
        first_pos = scf_txt.split("ATOMIC_POSITIONS crystal")[1].strip().splitlines()[0].split()[0]
        assert first_sp == "Ag" and first_pos == "Ag", "Active element must be first for QE hp.x"
        assert (deck_dir / "baago2_test.projwfc.in").exists()

        doped_dir = write_qe_wannier_deck(
            baago2_rot,
            td / "deck_doped",
            seed="baago2_doped",
            active_symbol="Ag",
            ecutwfc=60.0,
            ecutrho=480.0,
            nbnd=24,
            efermi_eV=12.345,
            tot_charge=0.125,
        )
        assert "tot_charge = 0.1250" in (doped_dir / "baago2_doped.scf.in").read_text(encoding="utf-8")
        (td / "fake.pdos_atm#1(Cu)_wfc#1(d)").write_text("# E ldos\n 9.9 1.5\n10.0 3.0\n", encoding="utf-8")
        (td / "fake.pdos_atm#2(O)_wfc#1(p)").write_text("# E ldos\n 9.9 0.5\n10.0 1.0\n", encoding="utf-8")
        pdos = parse_projwfc_ef_weights(td, "fake", "Cu", efermi_eV=10.0, halfwidth_eV=0.25)
        assert abs(float(pdos["active_d_frac_ef"]) - 0.75) < 1e-4 and abs(float(pdos["ligand_p_frac_ef"]) - 0.25) < 1e-4

        # 2. extract_fermi_energy_eV + load_sssp_metadata
        fake_scf_out = td / "fake.scf.out"
        fake_scf_out.write_text("iteration 1\n     the Fermi energy is     9.8765 ev\nJOB DONE.\n", encoding="utf-8")
        assert abs((extract_fermi_energy_eV(fake_scf_out) or 0.0) - 9.8765) < 1e-6

        (td / "Cu.upf").write_text('<UPF version="2.0.1"><PP_HEADER z_valence="11.0"/></UPF>', encoding="utf-8")
        (td / "sssp.json").write_text(json.dumps({"Cu": {"filename": "Cu.upf", "cutoff_wfc": 55, "cutoff_rho": 440}}), encoding="utf-8")
        pmap, cuts, zval = load_sssp_metadata(td / "sssp.json", td)
        assert pmap["Cu"] == "Cu.upf" and cuts["Cu"] == (55.0, 440.0) and zval["Cu"] == 11.0

        # 3. Multi-center Wannier90 parser check (2-Cu sqrt(2)xsqrt(2) cell)
        lat2 = Lattice([[5.4, 0.0, 0.0], [0.0, 5.4, 0.0], [0.0, 0.0, 10.0]])
        s2 = Structure(lat2, ["Cu", "Cu"], [[0.0, 0.0, 0.5], [0.5, 0.5, 0.5]])
        hr_lines = ["test", "2", "4", " 1 1 1 1"]
        for rx, ry, rz in ((0, 0, 0), (-1, 0, 0), (0, -1, 0), (-1, -1, 0)):
            for n in (1, 2):
                for m in (1, 2):
                    val = -0.42 if (m == 1 and n == 2) or (m == 2 and n == 1) else 0.0
                    hr_lines.append(f"{rx:5d}{ry:5d}{rz:5d}{m:5d}{n:5d} {val:12.6f} 0.000000")
        hr_path = td / "s2_hr.dat"
        hr_path.write_text("\n".join(hr_lines) + "\n", encoding="utf-8")
        w2 = parse_wannier90_hr(hr_path, orbital_index=1, structure=s2, active_symbol="Cu")
        assert abs(w2.t_eV - 0.42) < 1e-4, f"Expected multi-center t=0.42, got {w2}"

        # 4. Stacked 2-layer bilayer Wannier90 parser check (t_perp vs outer tz separation)
        lat_bi = Lattice([[4.2, 0.0, 0.0], [0.0, 4.2, 0.0], [0.0, 0.0, 15.2]])
        s_bi = Structure(lat_bi, ["Ag", "Ag"], [[0.0, 0.0, 0.61], [0.0, 0.0, 0.39]])
        bi_lines = ["test_bi", "2", "7", " 1 1 1 1 1 1 1"]
        bi_rvecs = ((0, 0, 0), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))
        for rx, ry, rz in bi_rvecs:
            for n in (1, 2):
                for m in (1, 2):
                    val = 0.0
                    if rz == 0 and m == 1 and n == 1 and abs(rx) + abs(ry) == 1:
                        val = -0.52
                    elif (rx, ry, rz) == (0, 0, 0) and m == 1 and n == 2:
                        val = -0.14
                    elif (rx, ry, rz) == (0, 0, 1) and m == 1 and n == 1:
                        val = -0.004
                    bi_lines.append(f"{rx:5d}{ry:5d}{rz:5d}{m:5d}{n:5d} {val:12.6f} 0.000000")
        bi_path = td / "bi_hr.dat"
        bi_path.write_text("\n".join(bi_lines) + "\n", encoding="utf-8")
        w_bi = parse_wannier90_hr(bi_path, orbital_index=1, structure=s_bi, active_symbol="Ag")
        assert abs(w_bi.t_eV - 0.52) < 1e-4 and abs(w_bi.t_perp_eV - 0.14) < 1e-4 and w_bi.tz_over_t < 0.02, f"Unexpected bilayer parse: {w_bi}"


import numpy as np  # noqa: E402


def build_dft_candidates_catalog() -> list[dict]:
    """Assemble curated baselines, doped Batch-1 host, Batch-2 finalists, and zero-prior-art hits."""
    mp_rows = {r["candidate_id"]: r for r in json.loads((DATA_DIR / "mp_mace_ranked.json").read_text(encoding="utf-8"))}
    ox_rows = {r["candidate_id"]: r for r in json.loads((DATA_DIR / "oxhal_mace_ranked.json").read_text(encoding="utf-8"))}
    nov_path = DATA_DIR / "novel_candidates_ranked.json"
    nov_rows = {r["candidate_id"]: r for r in json.loads(nov_path.read_text(encoding="utf-8"))} if nov_path.exists() else {}
    ag_path = DATA_DIR / "ag_novel_ranked.json"
    ag_rows = {r["candidate_id"]: r for r in json.loads(ag_path.read_text(encoding="utf-8"))} if ag_path.exists() else {}

    catalog: list[dict] = []

    def _add_entry(
        seed: str,
        candidate_id: str,
        formula: str,
        tier: str,
        active_element: str,
        e_hull: float | None,
        min_gamma_thz: float | None,
        struct: Structure,
        note: str,
        tot_charge: float = 0.0,
    ) -> None:
        prim = struct.get_primitive_structure()
        canon = orient_structure_for_dx2y2(prim, active_symbol=active_element)
        n_act = sum(1 for s in canon if s.specie.symbol == active_element)
        catalog.append(
            {
                "seed": seed,
                "candidate_id": candidate_id,
                "formula": formula,
                "tier": tier,
                "active_element": active_element,
                "tot_charge": float(tot_charge),
                "nat": len(canon),
                "n_active": n_act,
                "e_above_hull_eV_at": e_hull,
                "min_gamma_thz": min_gamma_thz,
                "note": note,
                "structure_dict": canon.as_dict(),
            }
        )

    # Calibrated experimental anchors requiring MACE relaxation here
    hg_res = relax_structure_mace(_make_hgba2cuo4_initial(), model_name="medium-mpa-0", check_gamma_phonons=True)
    nd_res = relax_structure_mace(_make_ndnio2_initial(), model_name="medium-mpa-0", check_gamma_phonons=True)
    assert hg_res.relaxed_structure is not None and nd_res.relaxed_structure is not None
    _add_entry("hgba2cuo4", "anchor_hg1201", "HgBa2CuO4", "baseline", "Cu", 0.0, hg_res.min_gamma_freq_thz, hg_res.relaxed_structure, "Experimental single-layer cuprate record (Tc=94K)")
    _add_entry("ndnio2", "anchor_ndnio2", "NdNiO2", "baseline", "Ni", 0.0, nd_res.min_gamma_freq_thz, nd_res.relaxed_structure, "Experimental infinite-layer nickelate parent (Tc~15K doped)")

    # MP calibrated baselines + clean finalists
    mp_specs = [
        ("la2cuo4", "mp-1077929", "baseline", "Cu", "Experimental 214 cuprate parent (Tc~38K doped)"),
        ("cacuo2", "mp-4826", "baseline", "Cu", "Experimental infinite-layer cuprate parent"),
        ("baago2", "mp-996990", "fast_finalist", "Ag", "Theoretical MP hull=0.000 gamma=+2.53 THz d9 silverate"),
        ("srago2", "mp-2014274", "fast_finalist", "Ag", "Theoretical MP hull=0.000 gamma=+2.00 THz d9 silverate"),
        ("linih2", "mp-1147649", "fast_finalist", "Ni", "Theoretical MP hull=0.004 gamma=+8.07 THz hydride (watch IAE/dz2 crossing)"),
        ("ba2cus2br2", "mp-1147542", "fast_finalist", "Cu", "Theoretical MP hull=0.013 gamma=+1.79 THz flat CuS2-Br sheet"),
        ("la2auo4", "mp-1232326", "fast_finalist", "Au", "Theoretical MP hull=0.093 gamma=+0.42 THz gold 214 analog"),
        ("srcuo2", "mp-37514", "stretch", "Cu", "Theoretical MP hull=0.000 infinite-layer CuO2"),
        ("basmcubo5", "mp-1214336", "stretch", "Cu", "Theoretical MP hull=0.002 borate cuprate (18 atoms, heavier CPU)"),
    ]
    for seed, cid, tier, act, note in mp_specs:
        r = mp_rows[cid]
        _add_entry(
            seed,
            cid,
            r["formula"],
            tier,
            act,
            float(r["mp_e_above_hull"]),
            float(r["min_gamma_thz"]) if r.get("min_gamma_thz") is not None else None,
            Structure.from_dict(r["relaxed_structure_dict"]),
            note,
        )

    # OxHal baselines + clean Stage 5b novel finalists (Zn antisite compounds intentionally excluded)
    ox_specs = [
        ("ca2cuo2cl2", "proto_214_T_Ca2Cu(ClO)2", "baseline", "Cu", "Experimental oxychloride cuprate parent (Tc~28-43K doped)"),
        ("ca2cuo2f2", "proto_214_T_Ca2Cu(OF)2", "fast_finalist", "Cu", "Known oxyfluoride cuprate (hull=0.015, gamma=+3.64 THz)"),
        ("ba2ago2cl2", "proto_214_T_Ba2Ag(ClO)2", "fast_finalist", "Ag", "Rediscovered hull=0.000 gamma=+1.69 THz d9 silver oxychloride"),
        ("sr2ago2cl2", "proto_214_T_Sr2Ag(ClO)2", "fast_finalist", "Ag", "Clean hull=0.0029 gamma=+1.69 THz d9 silver oxychloride"),
        ("sr2ago2f2", "proto_214_T_Sr2Ag(OF)2", "fast_finalist", "Ag", "Clean hull=0.0057 gamma=+1.42 THz d9 silver oxyfluoride"),
        ("ba2ago2f2", "proto_214_T_Ba2Ag(OF)2", "stretch", "Ag", "Metastable hull=0.0552 soft_tilt (-1.43 THz)"),
        ("pb2ago2cl2", "proto_214_T_AgPb2(ClO)2", "stretch", "Ag", "Novel hull=0.0784 (note: 150 deg buckling in 2x2x1 check)"),
    ]
    for seed, cid, tier, act, note in ox_specs:
        r = ox_rows[cid]
        _add_entry(
            seed,
            cid,
            r["formula"],
            tier,
            act,
            float(r["mace_e_above_hull"]) if r.get("mace_e_above_hull") is not None else None,
            float(r["min_gamma_thz"]) if r.get("min_gamma_thz") is not None else None,
            Structure.from_dict(r["relaxed_structure_dict"]),
            note,
        )

    # Explicitly hole-doped (n=0.875, tot_charge=+0.125) Batch-1 champion
    ba_cl = ox_rows["proto_214_T_Ba2Ag(ClO)2"]
    _add_entry(
        "ba2ago2cl2_hole125",
        "doped_214_T_Ba2Ag(ClO)2_q+0.125",
        ba_cl["formula"],
        "doped_finalist",
        "Ag",
        0.0,
        float(ba_cl["min_gamma_thz"]) if ba_cl.get("min_gamma_thz") is not None else None,
        Structure.from_dict(ba_cl["relaxed_structure_dict"]),
        "Hole-doped (tot_charge=+0.125, n=0.875) check of Batch-1 132% champion Ba2Ag(ClO)2",
        tot_charge=0.125,
    )

    # Top Step-2 zero-prior-art mixed-halide / mixed-spacer / chalcohalide finalists
    novel_specs = [
        ("sr2cubrclo2", "janus214_SrSrCuO2BrCl", "novel_finalist", "Cu", "0-prior-art Janus mixed-halide cuprate (hull=0.000, gamma=+2.06 THz, 178.7 deg 2x2)"),
        ("ca2cubrclo2", "janus214_CaCaCuO2BrCl", "novel_finalist", "Cu", "0-prior-art Janus mixed-halide cuprate (hull=0.0058, gamma=+2.20 THz, 179.7 deg 2x2)"),
        ("ba2agbrclo2", "janus214_BaBaAgO2BrCl", "novel_finalist", "Ag", "0-prior-art Janus silver oxybromide-chloride (hull=0.000, gamma=+1.53 THz, 179.7 deg 2x2)"),
        ("ba2agbro2", "janus214_BaBaAgO2BrBr", "novel_finalist", "Ag", "0-prior-art Ba2Ag(BrO)2 oxybromide (hull=0.000, gamma=+1.55 THz, 179.7 deg 2x2)"),
        ("basragclo2", "janus214_BaSrAgO2ClCl", "novel_finalist", "Ag", "0-prior-art mixed-spacer BaSrAg(ClO)2 (hull=0.0159, gamma=+1.44 THz, 178.9 deg 2x2)"),
        ("srcacuclo2", "janus214_CaSrCuO2ClCl", "novel_finalist", "Cu", "0-prior-art mixed-spacer SrCaCu(ClO)2 (hull=0.0265, gamma=+2.78 THz, 179.9 deg 2x2)"),
        ("srcacubrclo2", "janus214_CaSrCuO2ClBr", "novel_finalist", "Cu", "0-prior-art double-Janus SrCaCuBrClO2 (hull=0.0197, gamma=+2.09 THz, 179.8 deg 2x2)"),
        ("ba2ags2br2", "ch214_Ba2AgS2Br2", "novel_finalist", "Ag", "0-prior-art chalcohalide Ba2Ag(SBr)2 (hull=0.0059, gamma=+0.81 THz, 179.7 deg 2x2)"),
        ("ba2cuse2br2", "ch214_Ba2CuSe2Br2", "novel_stretch", "Cu", "0-prior-art selenide-bromide Ba2Cu(SeBr)2 (hull=0.0274, gamma=+0.77 THz, 179.4 deg 2x2)"),
        ("basragbro2", "janus214_BaSrAgO2BrBr", "novel_finalist", "Ag", "0-prior-art BaSrAg(BrO)2 oxybromide (hull=0.000, gamma=+1.68 THz, 178.5 deg 2x2)"),
    ]
    for seed, cid, tier, act, note in novel_specs:
        if cid not in nov_rows:
            continue
        r = nov_rows[cid]
        _add_entry(
            seed,
            cid,
            r["formula"],
            tier,
            act,
            float(r["mace_e_above_hull"]) if r.get("mace_e_above_hull") is not None else None,
            float(r["min_gamma_thz"]) if r.get("min_gamma_thz") is not None else None,
            Structure.from_dict(r["structure_dict"]),
            note,
        )

    # Top Ag-inventor Batch 3 hits (0-prior-art 2-layer Sr-spaced bilayers + pyramidal wildcard)
    ag_inv_specs = [
        ("cscaago2f", "pyrB_CsCaAgO2F", "ag_pyr_wildcard", "Ag", "0-prior-art 5-coord pyramidal CsCaAgO2F (hull=0.0412, gamma=+1.06 THz)"),
        ("ba2srag2clo2", "biAg_BaBaSrAg2O4ClCl", "ag_bilayer", "Ag", "0-prior-art pure-Cl 2-layer Sr-spaced Ag bilayer (hull=0.0059, gamma=+0.86 THz)"),
        ("ba2srag2brclo4", "biAg_BaBaSrAg2O4BrCl", "ag_bilayer", "Ag", "0-prior-art 2-layer Sr-spaced Ag bilayer (hull=0.0000, gamma=+0.82 THz)"),
        ("ba2srag2bro2", "biAg_BaBaSrAg2O4BrBr", "ag_bilayer", "Ag", "0-prior-art 2-layer Sr-spaced Ag oxybromide (hull=0.0000, gamma=+0.78 THz)"),
        ("sr3ag2bro2", "biAg_SrSrSrAg2O4BrBr", "ag_bilayer", "Ag", "0-prior-art 2-layer Sr3Ag2(BrO2)2 bilayer (hull=0.0000, gamma=+0.79 THz)"),
    ]
    for seed, cid, tier, act, note in ag_inv_specs:
        if cid not in ag_rows:
            continue
        r = ag_rows[cid]
        _add_entry(
            seed,
            cid,
            r["formula"],
            tier,
            act,
            float(r["mace_e_above_hull"]) if r.get("mace_e_above_hull") is not None else None,
            float(r["min_gamma_thz"]) if r.get("min_gamma_thz") is not None else None,
            Structure.from_dict(r["structure_dict"]),
            note,
        )

    CATALOG_PATH.write_text(json.dumps(catalog, indent=2), encoding="utf-8")
    return catalog


def build_bundle() -> None:
    """Package lightweight Stage 5b materials code + DFT candidate catalog (no Stage 4 files touched)."""
    DIST_DIR.mkdir(parents=True, exist_ok=True)
    include_files = [
        ROOT / "pyproject.toml",
        ROOT / "src" / "nqs_hubbard" / "__init__.py",
        ROOT / "src" / "nqs_hubbard" / "materials" / "__init__.py",
        ROOT / "src" / "nqs_hubbard" / "materials" / "candidates.py",
        ROOT / "src" / "nqs_hubbard" / "materials" / "dft_wannier.py",
        ROOT / "src" / "nqs_hubbard" / "materials" / "relax_mace.py",
        ROOT / "src" / "nqs_hubbard" / "materials" / "smact_screen.py",
        ROOT / "src" / "nqs_hubbard" / "materials" / "topology.py",
        ROOT / "scripts" / "run_stage5b_dft_queue.py",
        CATALOG_PATH,
        DATA_DIR / "dft_results_batch1.json",
    ]
    with zipfile.ZipFile(BUNDLE_PATH, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in include_files:
            if path.suffix == ".py":
                py_compile.compile(str(path), doraise=True)
            rel = path.relative_to(ROOT).as_posix()
            zf.write(path, arcname=rel)


def _code_cell(cell_id: str, code: str) -> dict:
    ast.parse(code)
    lines = [ln + "\n" for ln in code.strip().splitlines()]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {
        "cell_type": "code",
        "execution_count": None,
        "id": cell_id,
        "metadata": {},
        "outputs": [],
        "source": lines,
    }


def _md_cell(cell_id: str, md: str) -> dict:
    lines = [ln + "\n" for ln in md.strip().splitlines()]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {
        "cell_type": "markdown",
        "id": cell_id,
        "metadata": {},
        "source": lines,
    }


CELL_1_SETUP = r'''
import json
import os
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMPI_ALLOW_RUN_AS_ROOT"] = "1"
os.environ["OMPI_ALLOW_RUN_AS_ROOT_CONFIRM"] = "1"

REPO_DIR = Path("/kaggle/working/nqs_repo")
QE_PREFIX = Path("/opt/qe_env")
SSSP_DIR = Path("/kaggle/working/sssp_pbe_efficiency")
SSSP_UPF_DIR = SSSP_DIR / "upfs"

# 1. Unpack dist/nqs_stage5b_dft_bundle.zip from /kaggle/input
input_root = Path("/kaggle/input")
bundle_zip = None
repo_src = None
if input_root.exists():
    for zp in sorted(input_root.rglob("*.zip")):
        with zipfile.ZipFile(zp, "r") as zf:
            if "data/stage5b/dft_candidates.json" in set(zf.namelist()):
                bundle_zip = zp
                break
    if bundle_zip is None:
        for cat in sorted(input_root.rglob("dft_candidates.json")):
            if cat.parent.name == "stage5b" and cat.parent.parent.name == "data":
                repo_src = cat.parents[2]
                break

if bundle_zip is not None:
    REPO_DIR.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(bundle_zip, "r") as zf:
        zf.extractall(REPO_DIR)
    print(f"Extracted Stage 5b DFT bundle: {bundle_zip} -> {REPO_DIR}")
elif repo_src is not None:
    shutil.copytree(repo_src, REPO_DIR, dirs_exist_ok=True)
    print(f"Synced Stage 5b DFT bundle: {repo_src} -> {REPO_DIR}")

assert (REPO_DIR / "data" / "stage5b" / "dft_candidates.json").exists(), (
    "Stage 5b DFT bundle not found! Attach dist/nqs_stage5b_dft_bundle.zip via Add Input."
)
if str(REPO_DIR / "src") not in sys.path:
    sys.path.insert(0, str(REPO_DIR / "src"))

# 2. Install Quantum ESPRESSO + Wannier90 via micromamba into /opt/qe_env
pw_bin = QE_PREFIX / "bin" / "pw.x"
if not pw_bin.exists():
    mm_bin = Path("/tmp/bin/micromamba")
    if not mm_bin.exists():
        print("Downloading micromamba...")
        subprocess.run(
            "curl -fsSL https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xvj -C /tmp bin/micromamba",
            shell=True,
            check=True,
        )
    print("Installing conda-forge qe + wannier90 + pymatgen (~2-3 min)...")
    subprocess.run(
        [
            str(mm_bin),
            "create",
            "-y",
            "-p",
            str(QE_PREFIX),
            "-c",
            "conda-forge",
            "qe",
            "wannier90",
            "pymatgen",
            "numpy",
            "openmpi",
        ],
        check=True,
    )

qe_python = QE_PREFIX / "bin" / "python"
os.environ["PATH"] = f"{QE_PREFIX / 'bin'}:{os.environ.get('PATH', '')}"

# 3. Download SSSP 1.3.0 PBE Efficiency pseudopotentials & JSON metadata
SSSP_DIR.mkdir(parents=True, exist_ok=True)
SSSP_UPF_DIR.mkdir(parents=True, exist_ok=True)
sssp_json = SSSP_DIR / "SSSP_1.3.0_PBE_efficiency.json"
sssp_tar = SSSP_DIR / "SSSP_1.3.0_PBE_efficiency.tar.gz"
BASE_MC = "https://archive.materialscloud.org/api/records/rcyfm-68h65/files"

def _download(url: str, dest: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=180) as resp, dest.open("wb") as out:
        shutil.copyfileobj(resp, out)

if not sssp_json.exists():
    print("Downloading SSSP 1.3.0 PBE efficiency JSON...")
    _download(f"{BASE_MC}/SSSP_1.3.0_PBE_efficiency.json/content", sssp_json)
if not any(SSSP_UPF_DIR.rglob("*.upf")) and not any(SSSP_UPF_DIR.rglob("*.UPF")):
    print("Downloading SSSP 1.3.0 PBE efficiency UPFs (~150 MB)...")
    _download(f"{BASE_MC}/SSSP_1.3.0_PBE_efficiency.tar.gz/content", sssp_tar)
    subprocess.run(["tar", "-xzf", str(sssp_tar), "-C", str(SSSP_UPF_DIR)], check=True)
    for upf in list(SSSP_UPF_DIR.rglob("*.[uU][pP][fF]")):
        if upf.parent != SSSP_UPF_DIR:
            shutil.move(str(upf), str(SSSP_UPF_DIR / upf.name))
    sssp_tar.unlink(missing_ok=True)

mem_gib = 0.0
try:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemTotal:"):
            mem_gib = int(line.split()[1]) / (1024.0 * 1024.0)
except OSError:
    pass

print(f"CPU cores available: {os.cpu_count()} | System RAM: {mem_gib:.1f} GiB")
for exe in ("pw.x", "pw2wannier90.x", "wannier90.x", "projwfc.x", "hp.x"):
    found = shutil.which(exe)
    print(f"  {exe:16s} -> {found}")
    assert found is not None, f"Missing executable {exe}"
subprocess.run(
    [str(qe_python), "-c", "import sys; sys.path.insert(0, '/kaggle/working/nqs_repo/src'); import pymatgen; from nqs_hubbard.materials import write_qe_wannier_deck, parse_projwfc_ef_weights, parse_wannier90_hr, score_hubbard_material; print('QE Python + pymatgen + dft_wannier OK')"],
    check=True,
)
print(f"SSSP UPF count: {len(list(SSSP_UPF_DIR.glob('*')))}")
'''

CELL_2_CONFIG = r'''
import json
import os
from pathlib import Path

catalog = json.loads(Path("/kaggle/working/nqs_repo/data/stage5b/dft_candidates.json").read_text(encoding="utf-8"))
by_seed = {row["seed"]: row for row in catalog}

print(f"{'Seed':14s} | {'Formula':14s} | {'Tier':13s} | {'Act':3s} | {'Nat':3s} | {'E_hull':7s} | {'Gamma':7s}")
print("-" * 78)
for row in catalog:
    eh = f"{row['e_above_hull_eV_at']:.4f}" if row["e_above_hull_eV_at"] is not None else "  None "
    gm = f"{row['min_gamma_thz']:+6.2f}" if row["min_gamma_thz"] is not None else "   None"
    print(f"{row['seed']:14s} | {row['formula']:14s} | {row['tier']:13s} | {row['active_element']:3s} | {row['nat']:3d} | {eh:7s} | {gm:7s}")

# Preset selection:
#   "ag_new_batch3"               -> Brand-new 0-prior-art Ag Batch 3 (3 1-layer/pyramid + 4 2-layer Sr-spaced bilayers!)
#   "hp_final5"                   -> Top 4 Batch-2 oxyhalides + Sr2Ag(ClO)2
#   "confirm_top_novel_and_doped" -> Full 9-crystal confirmation batch
#   "smoke_hg1201"                -> ~20 min: calibrates HgBa2CuO4 + La2CuO4 first!
#   "baselines_and_oxhal"         -> HgBa2CuO4 + Ba2Ag(ClO)2 + Sr2Ag(ClO)2 + Sr2Ag(OF)2 (~40 min fast!)
#   "batch2_remaining"            -> Remaining Batch-1/2 finalists: Ca2Cu(ClO)2, Ca2Cu(OF)2, BaAgO2, SrAgO2, Ba2Cu(SBr)2, LiNiH2, La2AuO4, CaCuO2, NdNiO2
#   "clean_finalists_all"         -> All baselines + all fast_finalist candidates
#   "custom"                      -> Explicit CUSTOM_SEEDS list below
RUN_PRESET = "ag_new_batch3"
CUSTOM_SEEDS = ["hgba2cuo4", "ca2cuo2cl2", "ba2ago2cl2", "sr2ago2cl2", "sr2ago2f2"]

# Mesh preset: "fast" (65/520 Ry, ~5x5x3, ~10 min/crystal) or "dense" (full SSSP ecut, 32/36 A, 1e-9, paper-grade)
K_PRESET = "fast"

# Number of MPI ranks for pw.x / pw2wannier90.x
N_MPI_RANKS = max(1, min(int(os.cpu_count() or 2), 4))
MAX_WALL_HOURS = 10.5

if RUN_PRESET == "ag_new_batch3":
    SELECTED_SEEDS = [
        "cscaago2f",
        "ba2agbro2",
        "basragbro2",
        "ba2srag2clo2",
        "ba2srag2brclo4",
        "ba2srag2bro2",
        "sr3ag2bro2",
    ]
elif RUN_PRESET == "hp_final5":
    SELECTED_SEEDS = [
        "ca2cubrclo2",
        "srcacuclo2",
        "basragclo2",
        "ba2agbrclo2",
        "sr2ago2cl2",
    ]
elif RUN_PRESET == "confirm_top_novel_and_doped":
    SELECTED_SEEDS = [
        "ba2ago2cl2_hole125",
        "ba2agbrclo2",
        "basragclo2",
        "ba2ags2br2",
        "ca2cubrclo2",
        "sr2cubrclo2",
        "srcacuclo2",
        "srcacubrclo2",
        "sr2ago2cl2",
    ]
elif RUN_PRESET == "smoke_hg1201":
    SELECTED_SEEDS = ["hgba2cuo4", "la2cuo4"]
elif RUN_PRESET == "baselines_and_oxhal":
    SELECTED_SEEDS = ["hgba2cuo4", "ba2ago2cl2", "sr2ago2cl2", "sr2ago2f2"]
elif RUN_PRESET == "batch2_remaining":
    SELECTED_SEEDS = ["ca2cuo2cl2", "ca2cuo2f2", "baago2", "srago2", "ba2cus2br2", "linih2", "la2auo4", "cacuo2", "ndnio2"]
elif RUN_PRESET == "clean_finalists_all":
    SELECTED_SEEDS = [r["seed"] for r in catalog if r["tier"] in ("baseline", "fast_finalist")]
else:
    SELECTED_SEEDS = list(CUSTOM_SEEDS)

print("\nSelected queue:", SELECTED_SEEDS)
print(f"Settings: N_MPI_RANKS={N_MPI_RANKS}, K_PRESET={K_PRESET}, MAX_WALL_HOURS={MAX_WALL_HOURS}")
'''

CELL_3_RUN_DFT = r'''
import os
import subprocess

env = os.environ.copy()
env["OMP_NUM_THREADS"] = "1"
env["OPENBLAS_NUM_THREADS"] = "1"
env["MKL_NUM_THREADS"] = "1"
env["OMPI_ALLOW_RUN_AS_ROOT"] = "1"
env["OMPI_ALLOW_RUN_AS_ROOT_CONFIRM"] = "1"
env["PATH"] = f"/opt/qe_env/bin:{env.get('PATH', '')}"

cmd = [
    "/opt/qe_env/bin/python", "-u", "/kaggle/working/nqs_repo/scripts/run_stage5b_dft_queue.py",
    "--mode", "wannier",
    "--catalog", "/kaggle/working/nqs_repo/data/stage5b/dft_candidates.json",
    "--out-dir", "/kaggle/working/dft_runs",
    "--sssp-dir", "/kaggle/working/sssp_pbe_efficiency",
    "--k-preset", str(K_PRESET),
    "--n-ranks", str(N_MPI_RANKS),
    "--max-hours", str(MAX_WALL_HOURS),
    "--seeds", *SELECTED_SEEDS,
]
print("Running:", " ".join(cmd), flush=True)
proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
assert proc.stdout is not None
for line in proc.stdout:
    print(line, end="", flush=True)
assert proc.wait() == 0, "DFT + Wannier90 runner failed; inspect log above."
'''

CELL_4_HP_U = r'''
import os
import subprocess

# DFPT linear-response U via hp.x (auto-selects top K from Cell 3 cleanly within Commit wall time!)
RUN_HP_U = True
HP_TOP_K = 3
HP_SEEDS = []
HP_Q_MESH = (2, 2, 1)

if not RUN_HP_U:
    print("RUN_HP_U is False (skipping optional hp.x linear-response U; using calibrated DEFAULT_U_EV in Cell 5).")
else:
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OMPI_ALLOW_RUN_AS_ROOT"] = "1"
    env["OMPI_ALLOW_RUN_AS_ROOT_CONFIRM"] = "1"
    env["PATH"] = f"/opt/qe_env/bin:{env.get('PATH', '')}"
    cmd = [
        "/opt/qe_env/bin/python", "-u", "/kaggle/working/nqs_repo/scripts/run_stage5b_dft_queue.py",
        "--mode", "hp",
        "--out-dir", "/kaggle/working/dft_runs",
        "--n-ranks", str(N_MPI_RANKS),
        "--hp-top-k", str(HP_TOP_K),
        "--hp-qmesh", str(HP_Q_MESH[0]), str(HP_Q_MESH[1]), str(HP_Q_MESH[2]),
    ]
    if HP_SEEDS:
        cmd.extend(["--seeds", *HP_SEEDS])
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    assert proc.wait() == 0
'''

CELL_5_SUMMARY = r'''
import json
import shutil
from pathlib import Path

DFT_ROOT = Path("/kaggle/working/dft_runs")
rows = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(DFT_ROOT.rglob("*_dft_result.json"))]

if not rows:
    print("No completed DFT + Wannier90 runs found under", DFT_ROOT)
else:
    rows.sort(key=lambda r: r["pairing_energy_meV"], reverse=True)
    hg_score = next((r["pairing_energy_meV"] for r in rows if r["seed"] == "hgba2cuo4"), None)
    if hg_score is None:
        b1_p = Path("/kaggle/working/nqs_repo/data/stage5b/dft_results_batch1.json")
        if b1_p.exists():
            b1_rows = json.loads(b1_p.read_text(encoding="utf-8"))
            hg_score = next((r["pairing_energy_meV"] for r in b1_rows if r["seed"] == "hgba2cuo4"), None)

    header = (
        f"{'Seed':17s} | {'Formula':15s} | {'Tier':14s} | {'Hull':6s} | {'|t|(eV)':7s} | {'tp/t':6s} | "
        f"{'|tz/t|':6s} | {'tperp':5s} | {'U/t':5s} | {'nEF':3s} | {'d%/p%':7s} | {'Pdd*t(meV)':10s} | {'vsHg1201':8s} | {'Status'}"
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        eh = f"{r['e_above_hull_eV_at']:.4f}" if r["e_above_hull_eV_at"] is not None else "  None"
        ratio = f"{100.0 * r['pairing_energy_meV'] / hg_score:6.1f}%" if hg_score and hg_score > 0 else "   n/a  "
        nef = str(r["n_bands_ef"]) if r["n_bands_ef"] is not None else "?"
        df = r.get("active_d_frac_ef")
        pf = r.get("ligand_p_frac_ef")
        dp_str = f"{int(round(100*df)):2d}/{int(round(100*pf)):2d}%" if (df is not None and pf is not None) else "  n/a  "
        tp2 = f"{float(r.get('t_perp_over_t', 0.0)):5.3f}" if int(r.get("n_wann", 1)) > 1 else "  -  "
        print(
            f"{r['seed']:17s} | {r['formula']:15s} | {r['tier']:14s} | {eh:6s} | {abs(r['t_eV']):7.3f} | "
            f"{r['tp_over_t']:+6.3f} | {r['tz_over_t']:6.3f} | {tp2:5s} | {r['U_over_t']:5.2f} | {nef:>3s} | {dp_str:7s} | "
            f"{r['pairing_energy_meV']:10.3f} | {ratio:8s} | {'DOME_OK' if r['in_stage5a_dome'] else r['score_note']}"
        )

    (DFT_ROOT / "stage5b_dft_summary.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")

    # Strip heavy scratch tmp_qe before archiving so download zip stays small (<50 MB)
    for tmp_dir in DFT_ROOT.glob("*/tmp_qe"):
        shutil.rmtree(tmp_dir, ignore_errors=True)
    archive = shutil.make_archive("/kaggle/working/stage5b_dft_outputs", "zip", root_dir=DFT_ROOT)
    print("\nSaved summary:", DFT_ROOT / "stage5b_dft_summary.json")
    print("Archived Stage 5b DFT outputs for download:", archive)
'''

INTRO_MD = """# NQS Hubbard Stage 5b — First-Principles Quantum ESPRESSO + Wannier90 Downfolding

Screens our Stage 5b `1 atm` (`0 GPa`) `2D d^9` finalists alongside calibrated experimental cuprate/nickelate anchors (`HgBa2CuO4`, `La2CuO4`, `CaCuO2`, `Ca2CuO2Cl2`, `NdNiO2`) on a **free Kaggle `30 GB` CPU** session, mapping `Wannier90` `(t, t'/t, t_z/t)` and `(U/t)` directly onto our **Stage 5a NQS $P_{dd}^{\\text{vertex}}$ pairing dome**.

### Before Running
1. **Accelerator:** **None (`CPU` — 30 GB RAM)** works great and preserves your weekly GPU quota!
2. **Internet:** Toggle **ON** in Session Options (Cell 1 downloads `micromamba` + `qe`/`wannier90` + `SSSP 1.3.0 PBE efficiency` pseudopotentials).
3. **Input Dataset:** Upload and attach **`dist/nqs_stage5b_dft_bundle.zip`** (contains the Stage 5b Python package + `dft_candidates.json` relaxed structures).
4. **Unattended Runs (Laptop Off / Overnight):** Use Kaggle **Save Version -> Save & Run All (Commit)** so Kaggle executes up to 12 hours in the cloud and permanently saves `/kaggle/working/stage5b_dft_outputs.zip` even if you close your laptop!
5. **Batch 1 Already Measured:** `hgba2cuo4` (`4.929 meV`), `ba2ago2cl2` (`5.428 meV`), `sr2ago2cl2` (`4.843 meV`), and `sr2ago2f2` (`4.364 meV`, `U_hp = 8.0984 eV`) are archived in `data/stage5b/dft_results_batch1.json`; `RUN_PRESET = "batch2_remaining"` picks up cleanly from the rest of the shortlist!"""


def build_notebook() -> None:
    nb = {
        "cells": [
            _md_cell("stage5b-dft-intro", INTRO_MD),
            _code_cell("cell-1-setup-qe", CELL_1_SETUP),
            _code_cell("cell-2-config", CELL_2_CONFIG),
            _code_cell("cell-3-run-dft-wannier", CELL_3_RUN_DFT),
            _code_cell("cell-4-optional-hp-u", CELL_4_HP_U),
            _code_cell("cell-5-summary-archive", CELL_5_SUMMARY),
        ],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.11",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    NB_PATH.parent.mkdir(parents=True, exist_ok=True)
    NB_PATH.write_text(json.dumps(nb, indent=1) + "\n", encoding="utf-8")


def main() -> None:
    run_internal_self_tests()
    print("Internal dft_wannier self-tests passed cleanly.")
    catalog = build_dft_candidates_catalog()
    print(f"Built catalog at {CATALOG_PATH} with {len(catalog)} entries:")
    for row in catalog:
        print(f"  {row['seed']:14s} | {row['formula']:14s} | {row['tier']:13s} | nat={row['nat']:2d} n_act={row['n_active']} | E_hull={row['e_above_hull_eV_at']}")
    build_bundle()
    print(f"Built bundle {BUNDLE_PATH} ({BUNDLE_PATH.stat().st_size / 1024.0:.1f} KiB)")
    build_notebook()
    print(f"Built notebook {NB_PATH} ({len(json.loads(NB_PATH.read_text(encoding='utf-8'))['cells'])} cells)")


if __name__ == "__main__":
    main()
