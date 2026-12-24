"""Kaggle / Linux CPU runner for Stage 5b Quantum ESPRESSO + Wannier90 + optional hp.x downfolding."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from pymatgen.core import Structure

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from nqs_hubbard.materials import (  # noqa: E402
    extract_fermi_energy_eV,
    load_sssp_metadata,
    parse_projwfc_ef_weights,
    parse_wannier90_hr,
    score_hubbard_material,
    write_qe_wannier_deck,
)

DEFAULT_U_EV = {"Cu": 3.4, "Ag": 2.4, "Ni": 3.1, "Au": 1.8}
CHANNEL_MAP = {"Cu": "3d", "Ag": "4d", "Ni": "3d", "Au": "5d"}


def _run_cmd(cmd: list[str], cwd: Path, log_path: Path, stdin_path: Path | None = None) -> float:
    t0 = time.time()
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OMPI_ALLOW_RUN_AS_ROOT"] = "1"
    env["OMPI_ALLOW_RUN_AS_ROOT_CONFIRM"] = "1"
    stdin_handle = stdin_path.open("r", encoding="utf-8") if stdin_path is not None else None
    try:
        with log_path.open("w", encoding="utf-8") as log_f:
            proc = subprocess.run(cmd, cwd=str(cwd), env=env, stdin=stdin_handle, stdout=log_f, stderr=subprocess.STDOUT)
    finally:
        if stdin_handle is not None:
            stdin_handle.close()
    dt = time.time() - t0
    if proc.returncode != 0:
        tail = "\n".join(log_path.read_text(encoding="utf-8", errors="ignore").splitlines()[-25:])
        raise RuntimeError(f"Command {' '.join(cmd)} failed (rc={proc.returncode}):\n{tail}")
    return dt


def inspect_nscf_bands(
    nscf_out: Path,
    wout_path: Path,
    efermi: float,
    n_wann: int,
    ef_window_ev: float = 0.18,
) -> tuple[int | None, float | None, bool, float]:
    """Parse NSCF eigenvalues to measure Fermi-surface bands & choose a safe Wannier90 frozen window."""
    text = nscf_out.read_text(encoding="utf-8", errors="ignore")
    blocks = re.findall(
        r"k\s*=\s*[-+\d.]+\s*[-+\d.]+\s*[-+\d.]+\s*(?:\(\s*\d+\s*PWs\)\s*)?bands\s*\(ev\):\s*([\s\S]*?)(?:\n\s*\n|\Z)",
        text,
    )
    k_bands: list[list[float]] = []
    band_mins: dict[int, float] = {}
    band_maxs: dict[int, float] = {}
    for blk in blocks:
        vals = [float(x) for x in re.findall(r"[-+]?\d+\.\d+", blk)]
        if not vals:
            continue
        k_bands.append(vals)
        for i, v in enumerate(vals):
            band_mins[i] = min(band_mins.get(i, v), v)
            band_maxs[i] = max(band_maxs.get(i, v), v)

    n_cross = None
    use_froz = True
    froz_hw = 0.75
    if band_mins:
        n_cross = sum(1 for i in band_mins if band_mins[i] <= efermi + ef_window_ev and band_maxs[i] >= efermi - ef_window_ev)
        # Ensure at NO k-point are there more Kohn-Sham states inside dis_froz than num_wann!
        chosen = None
        for hw in (0.75, 0.45, 0.25):
            if all(sum(1 for v in kb if (efermi - hw) <= v <= (efermi + hw)) <= n_wann for kb in k_bands):
                chosen = hw
                break
        if chosen is not None:
            use_froz = True
            froz_hw = chosen
        else:
            use_froz = False
            froz_hw = 0.0

    omega_tot = None
    if wout_path.exists():
        wtxt = wout_path.read_text(encoding="utf-8", errors="ignore")
        m_tot = re.findall(r"Omega\s+Total\s*=\s*([-+]?\d+\.\d+)", wtxt)
        if m_tot:
            omega_tot = float(m_tot[-1])
    return n_cross, omega_tot, use_froz, froz_hw


def run_wannier_queue(args: argparse.Namespace) -> None:
    catalog = json.loads(Path(args.catalog).read_text(encoding="utf-8"))
    by_seed = {r["seed"]: r for r in catalog}
    seeds = args.seeds or [r["seed"] for r in catalog]

    is_fast = args.k_preset == "fast"
    k_scf_dens = 20.0 if is_fast else 32.0
    k_nscf_dens = 19.0 if is_fast else 36.0
    conv_thr = "1.0d-7" if is_fast else "1.0d-9"
    n_pools = 2 if (args.n_ranks >= 2 and args.n_ranks % 2 == 0) else 1

    if args.dry_run:
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            for seed in seeds:
                row = by_seed[seed]
                tot_charge = float(row.get("tot_charge", 0.0))
                struct = Structure.from_dict(row["structure_dict"])
                species = list(dict.fromkeys(s.specie.symbol for s in struct))
                pseudo_map = {el: f"{el}_dry.upf" for el in species}
                deck_dir = write_qe_wannier_deck(
                    struct,
                    td / seed,
                    seed=seed,
                    active_symbol=row["active_element"],
                    pseudo_map=pseudo_map,
                    pseudo_dir="/fake/pseudos",
                    ecutwfc=60.0,
                    ecutrho=480.0,
                    nbnd=36,
                    efermi_eV=10.0,
                    k_density_scf=k_scf_dens,
                    k_density_nscf=k_nscf_dens,
                    orient_for_dx2y2=True,
                    tot_charge=tot_charge,
                )
                scf_txt = (deck_dir / f"{seed}.scf.in").read_text(encoding="utf-8")
                nscf_txt = (deck_dir / f"{seed}.nscf.in").read_text(encoding="utf-8")
                win_txt = (deck_dir / f"{seed}.win").read_text(encoding="utf-8")
                assert "calculation = 'scf'" in scf_txt.split("&SYSTEM")[0]
                assert "calculation = 'nscf'" in nscf_txt.split("&SYSTEM")[0]
                assert "nosym = .true." in nscf_txt
                assert f"num_wann = {max(row['n_active'], 1)}" in win_txt
                first_sp = scf_txt.split("ATOMIC_SPECIES")[1].strip().splitlines()[0].split()[0]
                first_pos = scf_txt.split("ATOMIC_POSITIONS crystal")[1].strip().splitlines()[0].split()[0]
                assert first_sp == row["active_element"] and first_pos == row["active_element"]
                if abs(tot_charge) > 1e-6:
                    assert f"tot_charge = {tot_charge:.4f}" in scf_txt
                assert (deck_dir / f"{seed}.pw2wan.in").exists()
                assert (deck_dir / f"{seed}.projwfc.in").exists()
        print(f"DRY RUN PASSED cleanly for all {len(seeds)} candidates (preset={args.k_preset}).")
        return

    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    sssp_dir = Path(args.sssp_dir)
    pseudo_map, sssp_cutoffs, z_valence_map = load_sssp_metadata(
        sssp_dir / "SSSP_1.3.0_PBE_efficiency.json",
        sssp_dir / "upfs",
    )
    mpi_prefix = ["mpirun", "--allow-run-as-root", "--oversubscribe", "-np", str(args.n_ranks)]
    session_start = time.time()

    for idx, seed in enumerate(seeds, start=1):
        row = by_seed[seed]
        work_dir = out_root / seed
        result_file = work_dir / f"{seed}_dft_result.json"
        if result_file.exists():
            saved = json.loads(result_file.read_text(encoding="utf-8"))
            print(
                f"[{idx}/{len(seeds)}] {seed}: cached (t={saved['t_eV']:.3f} eV, "
                f"t'/t={saved['tp_over_t']:+.3f}, Pdd*t={saved['pairing_energy_meV']:.2f} meV)",
                flush=True,
            )
            continue

        elapsed_hr = (time.time() - session_start) / 3600.0
        if elapsed_hr > args.max_hours:
            print(f"Reached max_hours={args.max_hours:.1f}h before {seed}; stopping safely.", flush=True)
            break

        struct = Structure.from_dict(row["structure_dict"])
        species = list(dict.fromkeys(s.specie.symbol for s in struct))
        missing_upf = [el for el in species if el not in pseudo_map]
        if missing_upf:
            print(f"[{idx}/{len(seeds)}] {seed}: skipped (missing SSSP UPF for {missing_upf})", flush=True)
            continue

        tot_charge = float(row.get("tot_charge", 0.0))
        ecutwfc = (
            min(65.0, max(55.0, max(sssp_cutoffs[el][0] for el in species)))
            if is_fast
            else max(55.0, max(sssp_cutoffs[el][0] for el in species))
        )
        ecutrho = (
            min(520.0, max(8.0 * ecutwfc, max(sssp_cutoffs[el][1] for el in species)))
            if is_fast
            else max(8.0 * ecutwfc, max(sssp_cutoffs[el][1] for el in species))
        )
        n_elec = sum(z_valence_map.get(s.specie.symbol, 8.0) for s in struct) - tot_charge
        n_occ = int(round(n_elec / 2.0))
        nbnd = n_occ + max(16, int(round(0.35 * n_occ)))

        charge_tag = f", q={tot_charge:+.3f}" if abs(tot_charge) > 1e-6 else ""
        print(
            f"\n[{idx}/{len(seeds)}] Running {seed} ({row['formula']}{charge_tag}, nat={len(struct)}, "
            f"n_elec={n_elec:.2f}, nbnd={nbnd}, ecut={ecutwfc:.0f}/{ecutrho:.0f} Ry)...",
            flush=True,
        )
        write_qe_wannier_deck(
            struct,
            out_dir=work_dir,
            seed=seed,
            active_symbol=row["active_element"],
            pseudo_map=pseudo_map,
            pseudo_dir=str(sssp_dir / "upfs"),
            ecutwfc=ecutwfc,
            ecutrho=ecutrho,
            nbnd=nbnd,
            efermi_eV=None,
            k_density_scf=k_scf_dens,
            k_density_nscf=k_nscf_dens,
            orient_for_dx2y2=True,
            conv_thr=conv_thr,
            tot_charge=tot_charge,
        )

        dt_scf = _run_cmd(mpi_prefix + ["pw.x", "-nk", str(n_pools), "-in", f"{seed}.scf.in"], work_dir, work_dir / f"{seed}.scf.out")
        efermi = extract_fermi_energy_eV(work_dir / f"{seed}.scf.out")
        if efermi is None:
            raise RuntimeError(f"Failed to parse Fermi energy in {seed}.scf.out")
        print(f"  SCF done in {dt_scf:.1f}s | E_F = {efermi:.4f} eV", flush=True)

        # Write NSCF + projwfc first, run both, then auto-select safe dis_froz from exact NSCF eigenvalues
        write_qe_wannier_deck(
            struct,
            out_dir=work_dir,
            seed=seed,
            active_symbol=row["active_element"],
            pseudo_map=pseudo_map,
            pseudo_dir=str(sssp_dir / "upfs"),
            ecutwfc=ecutwfc,
            ecutrho=ecutrho,
            nbnd=nbnd,
            efermi_eV=efermi,
            k_density_scf=k_scf_dens,
            k_density_nscf=k_nscf_dens,
            orient_for_dx2y2=True,
            conv_thr=conv_thr,
            tot_charge=tot_charge,
        )
        dt_nscf = _run_cmd(mpi_prefix + ["pw.x", "-nk", str(n_pools), "-in", f"{seed}.nscf.in"], work_dir, work_dir / f"{seed}.nscf.out")
        n_cross, _, use_froz, froz_hw = inspect_nscf_bands(
            work_dir / f"{seed}.nscf.out",
            work_dir / f"{seed}.wout",
            efermi=efermi,
            n_wann=max(int(row["n_active"]), 1),
        )
        print(f"  NSCF done in {dt_nscf:.1f}s | n_EF={n_cross} | dis_froz={'+-' + str(froz_hw) + 'eV' if use_froz else 'off(multiband)'}", flush=True)

        dt_proj = 0.0
        proj_info: dict[str, object] = {}
        proj_in = work_dir / f"{seed}.projwfc.in"
        if proj_in.exists() and not args.skip_projwfc:
            try:
                dt_proj = _run_cmd(mpi_prefix + ["projwfc.x", "-nk", str(n_pools)], work_dir, work_dir / f"{seed}.projwfc.out", stdin_path=proj_in)
            except RuntimeError:
                try:
                    print("  Retrying projwfc.x single-rank...", flush=True)
                    dt_proj = _run_cmd(["projwfc.x"], work_dir, work_dir / f"{seed}.projwfc.out", stdin_path=proj_in)
                except RuntimeError as exc:
                    print(f"  Warning: projwfc.x failed ({exc}); continuing without PDOS.", flush=True)
            proj_info = parse_projwfc_ef_weights(work_dir, seed, row["active_element"], efermi_eV=efermi)
            if proj_info:
                print(
                    f"  PDOS done in {dt_proj:.1f}s | {row['active_element']}-d={100.0 * float(proj_info['active_d_frac_ef']):.1f}% "
                    f"| lig-p={100.0 * float(proj_info['ligand_p_frac_ef']):.1f}% | gap_dp={proj_info.get('dp_centroid_gap_eV')} eV",
                    flush=True,
                )

        nnkp_path = work_dir / f"{seed}.nnkp"
        dt_pp = 0.0
        last_tol = 5.0e-4
        last_shells = 100
        for shells, tol in ((100, 5.0e-4), (100, 1.0e-3), (100, 2.0e-3), (120, 5.0e-3), (150, 1.0e-2)):
            last_tol = tol
            last_shells = shells
            nnkp_path.unlink(missing_ok=True)
            write_qe_wannier_deck(
                struct,
                out_dir=work_dir,
                seed=seed,
                active_symbol=row["active_element"],
                pseudo_map=pseudo_map,
                pseudo_dir=str(sssp_dir / "upfs"),
                ecutwfc=ecutwfc,
                ecutrho=ecutrho,
                nbnd=nbnd,
                efermi_eV=efermi,
                k_density_scf=k_scf_dens,
                k_density_nscf=k_nscf_dens,
                orient_for_dx2y2=True,
                use_frozen_window=use_froz,
                dis_froz_halfwidth=froz_hw,
                conv_thr=conv_thr,
                kmesh_tol=tol,
                search_shells=shells,
                tot_charge=tot_charge,
            )
            dt_pp += _run_cmd(["wannier90.x", "-pp", seed], work_dir, work_dir / f"{seed}.w90_pp.log")
            if nnkp_path.exists():
                break
        if not nnkp_path.exists():
            tail = ""
            if (work_dir / f"{seed}.wout").exists():
                tail = "\n".join((work_dir / f"{seed}.wout").read_text(encoding="utf-8", errors="ignore").splitlines()[-20:])
            raise RuntimeError(f"wannier90.x -pp failed to create {seed}.nnkp.\n{tail}")
        try:
            dt_pw2w = _run_cmd(mpi_prefix + ["pw2wannier90.x"], work_dir, work_dir / f"{seed}.pw2wan.out", stdin_path=work_dir / f"{seed}.pw2wan.in")
        except RuntimeError:
            print("  Retrying pw2wannier90.x single-rank...", flush=True)
            dt_pw2w = _run_cmd(["pw2wannier90.x"], work_dir, work_dir / f"{seed}.pw2wan.out", stdin_path=work_dir / f"{seed}.pw2wan.in")

        try:
            dt_w90 = _run_cmd(["wannier90.x", seed], work_dir, work_dir / f"{seed}.w90.log")
        except RuntimeError:
            if use_froz:
                print("  Retrying wannier90.x without dis_froz window...", flush=True)
                use_froz = False
                write_qe_wannier_deck(
                    struct,
                    out_dir=work_dir,
                    seed=seed,
                    active_symbol=row["active_element"],
                    pseudo_map=pseudo_map,
                    pseudo_dir=str(sssp_dir / "upfs"),
                    ecutwfc=ecutwfc,
                    ecutrho=ecutrho,
                    nbnd=nbnd,
                    efermi_eV=efermi,
                    k_density_scf=k_scf_dens,
                    k_density_nscf=k_nscf_dens,
                    orient_for_dx2y2=True,
                    use_frozen_window=False,
                    conv_thr=conv_thr,
                    kmesh_tol=last_tol,
                    search_shells=last_shells,
                    tot_charge=tot_charge,
                )
                dt_w90 = _run_cmd(["wannier90.x", seed], work_dir, work_dir / f"{seed}.w90.log")
            else:
                raise

        _, omega_tot, _, _ = inspect_nscf_bands(
            work_dir / f"{seed}.nscf.out",
            work_dir / f"{seed}.wout",
            efermi=efermi,
            n_wann=max(int(row["n_active"]), 1),
        )
        oriented_struct = Structure.from_dict(json.loads((work_dir / f"{seed}.structure.json").read_text(encoding="utf-8")))
        hr_params = parse_wannier90_hr(
            work_dir / f"{seed}_hr.dat",
            orbital_index=1,
            structure=oriented_struct,
            active_symbol=row["active_element"],
        )
        hr_sheet2 = (
            parse_wannier90_hr(
                work_dir / f"{seed}_hr.dat",
                orbital_index=2,
                structure=oriented_struct,
                active_symbol=row["active_element"],
            )
            if hr_params.n_wann > 1
            else None
        )
        t_mean = (
            0.5 * (abs(hr_params.t_eV) + abs(hr_sheet2.t_eV))
            if hr_sheet2 is not None and abs(hr_sheet2.t_eV) > 0.05
            else abs(hr_params.t_eV)
        )
        u_ev = DEFAULT_U_EV.get(row["active_element"], 3.2)
        u_over_t = u_ev / max(t_mean, 1e-6)
        score = score_hubbard_material(
            t_eV=t_mean,
            tp_over_t=hr_params.tp_over_t,
            U_over_t=u_over_t,
            tz_over_t=hr_params.tz_over_t,
        )

        payload = {
            "seed": seed,
            "candidate_id": row["candidate_id"],
            "formula": row["formula"],
            "tier": row["tier"],
            "active_element": row["active_element"],
            "tot_charge": tot_charge,
            "e_above_hull_eV_at": row["e_above_hull_eV_at"],
            "min_gamma_thz": row["min_gamma_thz"],
            "ecutwfc_Ry": ecutwfc,
            "ecutrho_Ry": ecutrho,
            "nbnd": nbnd,
            "efermi_eV": efermi,
            "n_wann": hr_params.n_wann,
            "n_bands_ef": n_cross,
            "single_band_clean": bool(n_cross is not None and n_cross <= max(int(row["n_active"]), 1)),
            "dis_froz_used": use_froz,
            "omega_total_A2": omega_tot,
            "active_d_frac_ef": proj_info.get("active_d_frac_ef"),
            "ligand_p_frac_ef": proj_info.get("ligand_p_frac_ef"),
            "dp_centroid_gap_eV": proj_info.get("dp_centroid_gap_eV"),
            "ef_pdos_shares": proj_info.get("ef_pdos_shares"),
            "t_eV": round(t_mean, 6),
            "t_sheet2_eV": round(abs(hr_sheet2.t_eV), 6) if hr_sheet2 is not None else None,
            "sheet_split_eV": round(abs(hr_params.onsite_eV - hr_sheet2.onsite_eV), 4) if hr_sheet2 is not None else 0.0,
            "t_perp_eV": round(hr_params.t_perp_eV, 6),
            "t_perp_over_t": round(hr_params.t_perp_over_t, 6),
            "tp_over_t": hr_params.tp_over_t,
            "tpp_over_t": hr_params.tpp_over_t,
            "tz_over_t": hr_params.tz_over_t,
            "inplane_anisotropy": hr_params.inplane_anisotropy,
            "U_source": "lit_default",
            "U_eV": u_ev,
            "U_over_t": score.U_over_t,
            "predicted_pdd_vertex": score.predicted_pdd_vertex,
            "pairing_energy_meV": score.pairing_energy_meV,
            "in_stage5a_dome": score.in_stage5a_dome,
            "score_note": score.note,
            "wall_s": round(dt_scf + dt_nscf + dt_proj + dt_pp + dt_pw2w + dt_w90, 1),
        }
        result_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        if not args.keep_tmp_qe:
            shutil.rmtree(work_dir / "tmp_qe", ignore_errors=True)
        perp_tag = f" | t_perp/t={payload['t_perp_over_t']:.3f} split={payload['sheet_split_eV']:.3f}eV" if hr_params.n_wann > 1 else ""
        print(
            f"  Wannier done ({payload['wall_s']}s) | t={payload['t_eV']:.3f} eV | t'/t={payload['tp_over_t']:+.3f} | "
            f"|tz/t|={payload['tz_over_t']:.3f}{perp_tag} | U/t~{payload['U_over_t']:.1f} -> "
            f"score={payload['pairing_energy_meV']:.2f} meV ({payload['score_note']})",
            flush=True,
        )


def run_hp_queue(args: argparse.Namespace) -> None:
    out_root = Path(args.out_dir)
    results = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(out_root.rglob("*_dft_result.json"))]
    results.sort(key=lambda r: r["pairing_energy_meV"], reverse=True)
    if args.seeds:
        by_s = {r["seed"]: r for r in results}
        targets = [by_s[s] for s in args.seeds if s in by_s and abs(by_s[s]["t_eV"]) >= 0.20]
    else:
        targets = [r for r in results if abs(r["t_eV"]) >= 0.20 and abs(float(r.get("tot_charge", 0.0))) < 1e-6][: args.hp_top_k]
    if not targets:
        print("No eligible DFT results found for hp.x linear-response U.", flush=True)
        return

    n_pools = 2 if (args.n_ranks >= 2 and args.n_ranks % 2 == 0) else 1
    mpi_prefix = ["mpirun", "--allow-run-as-root", "--oversubscribe", "-np", str(args.n_ranks)]
    q1, q2, q3 = args.hp_qmesh

    def _run_scf_and_hp(work_dir: Path, seed: str, scf_orig: str, act: str, manifold: str, force_nosym: bool) -> float:
        shutil.rmtree(work_dir / "tmp_qe", ignore_errors=True)
        scf_txt = scf_orig
        if force_nosym and "nosym = .true." not in scf_txt:
            scf_txt = scf_txt.replace("  ibrav = 0,\n", "  ibrav = 0,\n  nosym = .true.,\n  noinv = .true.,\n", 1)
        (work_dir / f"{seed}.scf_hp.in").write_text(
            scf_txt + f"\nHUBBARD (ortho-atomic)\nU {act}-{manifold} 1.0d-8\n",
            encoding="utf-8",
        )
        _run_cmd(mpi_prefix + ["pw.x", "-nk", str(n_pools), "-in", f"{seed}.scf_hp.in"], work_dir, work_dir / f"{seed}.scf_hp.out")
        try:
            return _run_cmd(mpi_prefix + ["hp.x", "-nk", str(n_pools)], work_dir, work_dir / f"{seed}.hp.out", stdin_path=work_dir / f"{seed}.hp.in")
        except RuntimeError as exc_nk:
            if "q-mesh breaks symmetry" in str(exc_nk):
                raise
            print(f"  Retrying {seed} hp.x with -nk 1...", flush=True)
            return _run_cmd(mpi_prefix + ["hp.x", "-nk", "1"], work_dir, work_dir / f"{seed}.hp.out", stdin_path=work_dir / f"{seed}.hp.in")

    for row in targets:
        seed = row["seed"]
        work_dir = out_root / seed
        if row.get("U_hp_atomic_eV") and not getattr(args, "force_hp", False):
            print(f"{seed}: cached bare U_hp = {float(row['U_hp_atomic_eV']):.4f} eV", flush=True)
            continue
        scf_in = work_dir / f"{seed}.scf.in"
        if not scf_in.exists():
            print(f"{seed}: missing {seed}.scf.in; skipping hp.x", flush=True)
            continue
        act = row["active_element"]
        manifold = CHANNEL_MAP.get(act, "3d")
        scf_orig = scf_in.read_text(encoding="utf-8").split("HUBBARD")[0].rstrip()
        hp_in = (
            f"&inputhp\n"
            f"  prefix = '{seed}',\n"
            f"  outdir = './tmp_qe',\n"
            f"  nq1 = {q1}, nq2 = {q2}, nq3 = {q3},\n"
            f"  conv_thr_chi = 1.0d-5,\n"
            f"  iverbosity = 2,\n"
            f"/\n"
        )
        (work_dir / f"{seed}.hp.in").write_text(hp_in, encoding="utf-8")
        print(f"Running DFT+U tiny perturbation SCF + hp.x on {seed} ({act}-{manifold})...", flush=True)
        try:
            dt_hp = _run_scf_and_hp(work_dir, seed, scf_orig, act, manifold, force_nosym=False)
        except RuntimeError as exc:
            if "q-mesh breaks symmetry" not in str(exc):
                raise
            print(f"  {seed}: q-mesh broke symmetry; retrying with nosym=.true., noinv=.true....", flush=True)
            dt_hp = _run_scf_and_hp(work_dir, seed, scf_orig, act, manifold, force_nosym=True)

        hp_params_file = work_dir / f"{seed}.Hubbard_parameters.dat"
        if hp_params_file.exists():
            nums = re.findall(
                r"^\s*\d+\s+\d+\s+" + re.escape(act) + r"\b.*?\s+([-+]?\d+\.\d+)\s*$",
                hp_params_file.read_text(encoding="utf-8"),
                flags=re.MULTILINE,
            )
            if nums:
                vals = [float(x) for x in nums]
                u_hp = round(sum(vals) / len(vals), 4)
                row["U_hp_atomic_eV"] = u_hp
                row["U_hp_sites_eV"] = vals
                row["U_hp_qmesh"] = f"{q1}x{q2}x{q3}"
                (work_dir / f"{seed}_dft_result.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
                print(
                    f"  hp.x done ({dt_hp:.1f}s) | bare U_hp({act}-{manifold}) = {u_hp:.4f} eV",
                    flush=True,
                )
        shutil.rmtree(work_dir / "tmp_qe", ignore_errors=True)

    # Calibrate 1-band effective U relative to HgBa2CuO4 (3.4 eV reference) whenever U_hp_atomic_eV is available
    all_rows = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(out_root.rglob("*_dft_result.json"))]
    hg_row = next((r for r in all_rows if r["seed"] == "hgba2cuo4" and r.get("U_hp_atomic_eV")), None)
    if hg_row is None:
        batch1_path = REPO_ROOT / "data" / "stage5b" / "dft_results_batch1.json"
        if batch1_path.exists():
            b1_rows = json.loads(batch1_path.read_text(encoding="utf-8"))
            hg_row = next((r for r in b1_rows if r["seed"] == "hgba2cuo4" and r.get("U_hp_atomic_eV")), None)
    if hg_row is not None:
        u_hp_ref = float(hg_row["U_hp_atomic_eV"])
        for row in all_rows:
            if not row.get("U_hp_atomic_eV"):
                continue
            u_eff = DEFAULT_U_EV["Cu"] * (float(row["U_hp_atomic_eV"]) / u_hp_ref)
            u_over_t = u_eff / max(abs(row["t_eV"]), 1e-6)
            new_score = score_hubbard_material(row["t_eV"], row["tp_over_t"], u_over_t, row["tz_over_t"])
            row["U_source"] = f"hp_scaled_vs_hg1201({row.get('U_hp_qmesh', 'hp')})"
            row["U_eV"] = round(u_eff, 4)
            row["U_over_t"] = new_score.U_over_t
            row["predicted_pdd_vertex"] = new_score.predicted_pdd_vertex
            row["pairing_energy_meV"] = new_score.pairing_energy_meV
            row["in_stage5a_dome"] = new_score.in_stage5a_dome
            row["score_note"] = new_score.note
            (out_root / row["seed"] / f"{row['seed']}_dft_result.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
            print(f"  Calibrated {row['seed']}: U_1band={u_eff:.2f} eV (U/t={u_over_t:.2f}) -> score={new_score.pairing_energy_meV:.2f} meV", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 5b Quantum ESPRESSO + Wannier90 downfolding queue.")
    parser.add_argument("--mode", choices=["wannier", "hp"], default="wannier")
    parser.add_argument("--catalog", default=str(REPO_ROOT / "data" / "stage5b" / "dft_candidates.json"))
    parser.add_argument("--out-dir", default="/kaggle/working/dft_runs")
    parser.add_argument("--sssp-dir", default="/kaggle/working/sssp_pbe_efficiency")
    parser.add_argument("--seeds", nargs="*", default=None)
    parser.add_argument("--k-preset", choices=["fast", "dense"], default="fast")
    parser.add_argument("--n-ranks", type=int, default=4)
    parser.add_argument("--max-hours", type=float, default=10.5)
    parser.add_argument("--hp-top-k", type=int, default=2)
    parser.add_argument("--hp-qmesh", nargs=3, type=int, default=[2, 2, 1])
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-projwfc", action="store_true")
    parser.add_argument("--keep-tmp-qe", action="store_true")
    args = parser.parse_args()

    if args.mode == "wannier":
        run_wannier_queue(args)
    else:
        run_hp_queue(args)


if __name__ == "__main__":
    main()
