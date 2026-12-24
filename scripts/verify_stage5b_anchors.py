"""Verify Stage 5b chemistry, 2D-sublattice topology, MACE relaxation, and Wannier scoring on 1 atm anchors."""

from __future__ import annotations

import resource
import tempfile
import time
from pathlib import Path

from pymatgen.core import Lattice, Structure

from nqs_hubbard.materials import (
    analyze_active_sublattice,
    parse_wannier90_hr,
    relax_structure_mace,
    score_hubbard_material,
    screen_d9_layered_composition,
    write_qe_wannier_deck,
)


def build_anchors() -> dict[str, tuple[Structure, bool]]:
    """Build known 1 atm superconducting positives and non-SC negative controls."""
    hg1201 = Structure.from_spacegroup(
        "P4/mmm",
        Lattice.tetragonal(3.875, 9.51),
        ["Cu", "Hg", "Ba", "O", "O"],
        [[0.0, 0.0, 0.0], [0.0, 0.0, 0.5], [0.5, 0.5, 0.201], [0.5, 0.0, 0.0], [0.0, 0.0, 0.292]],
    )
    la2cuo4 = Structure.from_spacegroup(
        "I4/mmm",
        Lattice.tetragonal(3.787, 13.225),
        ["Cu", "La", "O", "O"],
        [[0.0, 0.0, 0.0], [0.0, 0.0, 0.361], [0.5, 0.0, 0.0], [0.0, 0.0, 0.182]],
    )
    ndnio2 = Structure.from_spacegroup(
        "P4/mmm",
        Lattice.tetragonal(3.92, 3.28),
        ["Ni", "Nd", "O"],
        [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5], [0.5, 0.0, 0.0]],
    )
    sr2cuo3 = Structure.from_spacegroup(
        "Immm",
        Lattice.orthorhombic(12.69, 3.91, 3.50),
        ["Cu", "Sr", "O", "O"],
        [[0.0, 0.0, 0.0], [0.355, 0.0, 0.0], [0.0, 0.5, 0.0], [0.155, 0.0, 0.0]],
    )
    nio = Structure.from_spacegroup(
        "Fm-3m",
        Lattice.cubic(4.17),
        ["Ni", "O"],
        [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
    )
    srtio3 = Structure.from_spacegroup(
        "Pm-3m",
        Lattice.cubic(3.905),
        ["Ti", "Sr", "O"],
        [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5], [0.5, 0.0, 0.0]],
    )
    return {
        "HgBa2CuO4 (1201 SC)": (hg1201, True),
        "La2CuO4 (214 SC)": (la2cuo4, True),
        "NdNiO2 (inf-layer SC)": (ndnio2, True),
        "Sr2CuO3 (1D chain neg)": (sr2cuo3, False),
        "NiO (3D rocksalt neg)": (nio, False),
        "SrTiO3 (3D d0 neg)": (srtio3, False),
    }


def main() -> None:
    t0 = time.perf_counter()

    # 1. Strict SMACT chemical screen checks (including hyperoxide negative control).
    print("=== 1. Strict d^9 SMACT Chemical Screen ===")
    comp_tests = [
        ("HgBa2CuO4", True),
        ("La2CuO4", True),
        ("La1.85Sr0.15CuO4", True),
        ("NdNiO2", True),
        ("Nd0.8Sr0.2NiO2", True),
        ("Sr2CuO3", True),   # chemically valid Cu2+ -> rejected at topology stage (1D chain!)
        ("La2CuO10", False), # unphysical peroxide/hyperoxide must fail!
        ("SrTiO3", False),   # no target d^9 active ion
    ]
    for formula, expected in comp_tests:
        res = screen_d9_layered_composition(formula)
        print(f"  {formula:18s} -> passed={str(res.passed):5s} (exp={str(expected):5s}) | val={res.formal_active_valence} | {res.reason}")
        assert res.passed == expected, f"SMACT screen mismatch for {formula}: {res}"

    # 2. Electronic active-sublattice topology + MACE-MP 0 GPa relaxation checks.
    print("\n=== 2. Sublattice Topology & 1 atm MACE Relaxation ===")
    anchors = build_anchors()
    for name, (struct, expected_pass) in anchors.items():
        # Convert to primitive cell before topology + relaxation to mirror high-throughput screening.
        prim = struct.get_primitive_structure()
        comp_res = screen_d9_layered_composition(prim.composition)
        topo = analyze_active_sublattice(prim)
        print(
            f"  {name:24s} | nat={len(prim):2d} | sg={topo.space_group:14s} | dim={topo.sublattice_dim}D "
            f"| eq={topo.eq_coord_min}..{topo.eq_coord_max} d_eq={topo.d_eq_mean:.3f}A | ap_rat={topo.apical_elongation_ratio} "
            f"| d_mm={topo.d_mm_intra} inter={topo.d_mm_inter} | smact={comp_res.passed} topo={topo.passed}"
        )
        assert topo.passed == expected_pass, f"Topology mismatch for {name}: {topo}"

        if expected_pass:
            is_hg = "HgBa2CuO4" in name
            # For tilted supercell LTO stability, relax sqrt(2)xsqrt(2) La2CuO4 with rattle symmetry breaking too.
            rel = relax_structure_mace(
                prim,
                model_name="medium-mpa-0",
                default_dtype="float64",
                fmax=0.015,
                rattle_std=0.0 if is_hg else 0.03,
                check_gamma_phonons=True,
                relax_soft_modes=False,
            )
            print(
                f"    -> MACE medium-mpa-0: E/at={rel.energy_per_atom_eV:.4f} eV | steps={rel.n_steps:2d} "
                f"| P={rel.pressure_GPa:+.3f} GPa | dV={rel.volume_change_pct:+.2f}% | fmax={rel.max_force_eV_A:.4f} "
                f"| topo_kept={rel.topology_after.passed} | min_gamma={rel.min_gamma_freq_thz:+.2f} THz ({rel.stability_status})"
            )
            assert rel.converged, f"MACE relaxation did not converge for {name}: {rel}"
            assert rel.topology_after.passed, f"Topology lost after MACE relaxation for {name}: {rel.topology_after}"
            assert rel.stability_status != "unstable_collapse", f"Unexpected collapse mode in {name}: {rel.min_gamma_freq_thz}"
            if is_hg:
                assert rel.dynamically_stable_gamma, f"Expected strict Gamma stability for HgBa2CuO4: {rel.min_gamma_freq_thz}"

    # Verify La2CuO4 HTT -> sqrt(2)xsqrt(2) LTO energy lowering while keeping 2D CuO2 sheet
    lco_htt_prim = anchors["La2CuO4 (214 SC)"][0].get_primitive_structure()
    lco_htt_rel = relax_structure_mace(lco_htt_prim, model_name="medium-mpa-0", fmax=0.015)
    lco_sc = anchors["La2CuO4 (214 SC)"][0].make_supercell([[1, 1, 0], [1, -1, 0], [0, 0, 1]])
    lco_lto_rel = relax_structure_mace(lco_sc, model_name="medium-mpa-0", fmax=0.015, rattle_std=0.05)
    print(
        f"  La2CuO4 HTT->LTO check  | E_HTT={lco_htt_rel.energy_per_atom_eV:.4f} vs E_LTO={lco_lto_rel.energy_per_atom_eV:.4f} eV/at "
        f"| mxm_tilt={lco_lto_rel.topology_after.mxm_angle_mean_deg:.1f} deg | topo_kept={lco_lto_rel.topology_after.passed}"
    )
    assert lco_lto_rel.energy_per_atom_eV < lco_htt_rel.energy_per_atom_eV
    assert lco_lto_rel.topology_after.passed

    # 3. Wannier90 *_hr.dat parser & Stage 5a dome scoring sanity check.
    print("\n=== 3. Wannier90 Tight-Binding Parser & Stage 5a Dome Scoring ===")
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        hr_file = tmp_path / "cuprate_test_hr.dat"
        # Minimal synthetic Wannier90 hr file on simple tetragonal lattice with exact known hoppings:
        # t = 0.43 eV, t' = -0.086 eV (t'/t = -0.20), t'' = 0.043 eV, t_z = 0.02 eV
        r_entries = [
            ((0, 0, 0), 0.150),
            ((1, 0, 0), -0.430),
            ((-1, 0, 0), -0.430),
            ((0, 1, 0), -0.430),
            ((0, -1, 0), -0.430),
            ((1, 1, 0), 0.086),
            ((1, -1, 0), 0.086),
            ((-1, 1, 0), 0.086),
            ((-1, -1, 0), 0.086),
            ((2, 0, 0), -0.043),
            ((-2, 0, 0), -0.043),
            ((0, 2, 0), -0.043),
            ((0, -2, 0), -0.043),
            ((0, 0, 1), -0.020),
            ((0, 0, -1), -0.020),
        ]
        degs = " ".join(["1"] * len(r_entries))
        body = "\n".join(
            f"{rx:5d}{ry:5d}{rz:5d}    1    1{val:14.6f}{0.0:14.6f}"
            for (rx, ry, rz), val in r_entries
        )
        hr_file.write_text(f"synthetic cuprate test\n1\n{len(r_entries)}\n{degs}\n{body}\n", encoding="utf-8")

        tb = parse_wannier90_hr(hr_file)
        assert abs(tb.t_eV - 0.43) < 1e-6 and abs(tb.tp_over_t - (-0.20)) < 1e-6
        nd_prim = anchors["NdNiO2 (inf-layer SC)"][0].get_primitive_structure()
        tb_geom = parse_wannier90_hr(hr_file, structure=nd_prim)
        assert abs(tb_geom.t_eV - 0.43) < 1e-6 and abs(tb_geom.tp_over_t - (-0.20)) < 1e-6 and abs(tb_geom.tz_eV - 0.020) < 1e-6
        sc_opt = score_hubbard_material(t_eV=tb.t_eV, tp_over_t=tb.tp_over_t, U_over_t=8.0, tz_over_t=tb.tz_over_t)
        sc_3d = score_hubbard_material(t_eV=tb.t_eV, tp_over_t=tb.tp_over_t, U_over_t=8.0, tz_over_t=0.45)
        assert sc_opt.in_stage5a_dome and not sc_3d.in_stage5a_dome
        assert abs(sc_opt.predicted_pdd_vertex - 0.01132) < 1e-5
        print(f"  Parsed t={tb.t_eV:.3f} eV, t'/t={tb.tp_over_t:+.3f}, t_z/t={tb.tz_over_t:.3f} -> score={sc_opt.pairing_energy_meV:.2f} meV (in_dome={sc_opt.in_stage5a_dome})")
        print(f"  3D-contaminated control |t_z/t|=0.45 -> score={sc_3d.pairing_energy_meV:.2f} meV (in_dome={sc_3d.in_stage5a_dome}, {sc_3d.note})")

        hg_prim = anchors["HgBa2CuO4 (1201 SC)"][0].get_primitive_structure()
        deck_dir = write_qe_wannier_deck(hg_prim, tmp_path / "qe_hg1201", seed="hg1201")
        assert (deck_dir / "hg1201.scf.in").exists() and (deck_dir / "hg1201.win").exists()
        print(f"  QE+Wannier90 deck generated cleanly at {deck_dir.name}")

    peak_ram = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    print(f"\nALL STAGE 5B ANCHOR CHECKS PASSED cleanly in {time.perf_counter()-t0:.2f}s (peak_RAM={peak_ram:.1f} MiB)")


if __name__ == "__main__":
    main()
