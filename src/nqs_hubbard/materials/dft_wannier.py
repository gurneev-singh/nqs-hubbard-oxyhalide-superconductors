"""Quantum ESPRESSO + Wannier90 downfolding templates and Stage 5a Hubbard dome scoring."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from pymatgen.core import Structure

# Verified Stage 5a 8x8 doped (n=0.875) connected d-wave pairing benchmarks:
# points are (U/t, t'/t, P_dd_vertex(r >= 2.8)) measured at 8,192 samples on Kaggle T4 x2.
STAGE5A_8X8_POINTS: tuple[tuple[float, float, float], ...] = (
    (2.0, -0.20, 0.00002),
    (6.0, -0.20, 0.01429),
    (8.0, -0.30, 0.01014),
    (8.0, -0.20, 0.01132),
    (8.0, 0.00, 0.01275),
    (8.0, 0.20, 0.01543),
    (10.0, -0.20, 0.00779),
)


@dataclass(frozen=True)
class WannierHubbardParams:
    """Single-band tight-binding parameters parsed from wannier90_hr.dat."""

    n_wann: int
    onsite_eV: float
    t_eV: float
    tp_eV: float
    tpp_eV: float
    tz_eV: float
    tp_over_t: float
    tpp_over_t: float
    tz_over_t: float
    inplane_anisotropy: float
    t_perp_eV: float = 0.0
    t_perp_over_t: float = 0.0


@dataclass(frozen=True)
class HubbardMaterialScore:
    """Material-level ranking score combining ab-initio Wannier parameters and Stage 5a NQS dome."""

    t_eV: float
    tp_over_t: float
    U_over_t: float
    tz_over_t: float
    predicted_pdd_vertex: float
    pairing_energy_meV: float
    in_stage5a_dome: bool
    note: str


def estimate_stage5a_pdd_vertex(U_over_t: float, tp_over_t: float) -> float:
    """Interpolate Stage 5a 8x8 connected d-wave pairing smoothly across (U/t, t'/t).

    Uses separable observed trends: U-dome around t'=-0.2 scaled by the observed t' modulation
    factor normalized at (U=8, t'=-0.2), clamped softly at the outer calibrated range.
    """
    u_nodes = np.array([2.0, 6.0, 8.0, 10.0], dtype=float)
    p_u = np.array([0.00002, 0.01429, 0.01132, 0.00779], dtype=float)
    u_clamped = float(np.clip(U_over_t, 2.0, 12.0))
    if u_clamped <= 10.0:
        base_p = float(np.interp(u_clamped, u_nodes, p_u))
    else:
        # Smooth superexchange decay (~ 1/U^1.5 above U=10)
        base_p = float(p_u[-1] * (10.0 / u_clamped) ** 1.5)

    tp_nodes = np.array([-0.30, -0.20, 0.00, 0.20], dtype=float)
    p_tp_mult = np.array([0.01014, 0.01132, 0.01275, 0.01543], dtype=float) / 0.01132
    tp_mult = float(np.interp(float(np.clip(tp_over_t, -0.35, 0.25)), tp_nodes, p_tp_mult))
    # Suppress t' enhancement in the non-interacting U=2 limit
    blend = float(np.clip((u_clamped - 2.0) / 4.0, 0.0, 1.0))
    return max(0.0, base_p * ((1.0 - blend) + blend * tp_mult))


def score_hubbard_material(
    t_eV: float,
    tp_over_t: float,
    U_over_t: float,
    tz_over_t: float = 0.0,
) -> HubbardMaterialScore:
    """Rank a candidate's downfolded Hubbard parameters against the Stage 5a pairing dome."""
    pdd = estimate_stage5a_pdd_vertex(U_over_t=U_over_t, tp_over_t=tp_over_t)
    # Quasi-2D penalty if inter-layer hopping destroys single-plane confinement (|t_z/t| > 0.15)
    iz_penalty = float(np.exp(-max(0.0, (abs(tz_over_t) - 0.10) / 0.15) ** 2))
    pairing_mev = 1000.0 * abs(t_eV) * pdd * iz_penalty
    in_dome = bool(4.5 <= U_over_t <= 10.5 and -0.35 <= tp_over_t <= 0.25 and abs(tz_over_t) <= 0.15 and abs(t_eV) >= 0.20)

    notes: list[str] = []
    if not (4.5 <= U_over_t <= 10.5):
        notes.append(f"U/t={U_over_t:.2f} outside strong-pairing window [4.5, 10.5]")
    if abs(tz_over_t) > 0.15:
        notes.append(f"|t_z/t|={abs(tz_over_t):.2f} too 3D")
    if abs(t_eV) < 0.20:
        notes.append(f"|t|={abs(t_eV):.3f} eV too narrow")

    return HubbardMaterialScore(
        t_eV=float(t_eV),
        tp_over_t=float(tp_over_t),
        U_over_t=float(U_over_t),
        tz_over_t=float(tz_over_t),
        predicted_pdd_vertex=pdd,
        pairing_energy_meV=pairing_mev,
        in_stage5a_dome=in_dome,
        note="inside Stage 5a target dome" if in_dome else "; ".join(notes),
    )


def parse_wannier90_hr(
    hr_path: str | Path,
    orbital_index: int = 1,
    structure: Structure | None = None,
    active_symbol: str | None = None,
) -> WannierHubbardParams:
    """Parse real-space hoppings (t, t', t'', t_z) from a Wannier90 *_hr.dat file.

    When ``structure`` is supplied, lattice shifts R are converted to Cartesian vectors so even
    body-centered (e.g., I4/mmm La2CuO4), rotated, or multi-site cells resolve NN, NNN, and
    out-of-plane shells geometrically rather than assuming orthogonal lattice vectors.
    """
    lines = Path(hr_path).read_text(encoding="utf-8").splitlines()
    if len(lines) < 4:
        raise ValueError(f"Invalid wannier90_hr.dat file: {hr_path}")

    n_wann = int(lines[1].strip())
    n_rpt = int(lines[2].strip())

    idx = 3
    degeneracies: list[int] = []
    while len(degeneracies) < n_rpt:
        degeneracies.extend(int(x) for x in lines[idx].split())
        idx += 1

    hoppings: dict[tuple[int, int, int], float] = {}
    multi_entries: list[tuple[tuple[int, int, int], int, float]] = []
    block_size = n_wann * n_wann
    data_lines = [ln.split() for ln in lines[idx:] if len(ln.split()) >= 7]
    for r_i in range(n_rpt):
        deg = max(degeneracies[r_i], 1)
        start = r_i * block_size
        for entry in data_lines[start : start + block_size]:
            m, n = int(entry[3]), int(entry[4])
            key = (int(entry[0]), int(entry[1]), int(entry[2]))
            val = float(entry[5]) / float(deg)
            if m == orbital_index:
                multi_entries.append((key, n, val))
                if n == orbital_index:
                    hoppings[key] = val

    onsite = hoppings.get((0, 0, 0), 0.0)

    if structure is not None:
        # Resolve Cartesian displacement shells geometrically around the Wannier center.
        lat_mat = structure.lattice.matrix
        active_coords = (
            [np.asarray(s.coords, dtype=float) for s in structure if s.specie.symbol == active_symbol]
            if active_symbol is not None
            else []
        )
        use_multi_center = n_wann > 1 and len(active_coords) == n_wann
        entries_to_scan = (
            multi_entries
            if use_multi_center
            else [(r, orbital_index, val) for r, val in hoppings.items()]
        )
        nonzero = []
        for r, n_orb, val in entries_to_scan:
            if r == (0, 0, 0) and n_orb == orbital_index:
                continue
            delta_site = (
                active_coords[n_orb - 1] - active_coords[orbital_index - 1]
                if use_multi_center
                else np.zeros(3, dtype=float)
            )
            cart = np.asarray(r, dtype=float) @ lat_mat + delta_site
            nonzero.append((r, float(np.linalg.norm(cart)), abs(float(cart[2])), val, n_orb))
        nonzero.sort(key=lambda item: item[1])

        inplane = [item for item in nonzero if item[2] <= 1.5]
        outplane = [item for item in nonzero if item[2] > 1.8]
        d_nn = min((dist for _, dist, _, _, _ in inplane if dist > 1.5), default=0.0)
        d_zmin = min((dist for _, dist, _, _, _ in outplane), default=0.0)

        nn_vals = [val for _, dist, _, val, _ in inplane if d_nn > 0.0 and abs(dist - d_nn) <= 0.12 * d_nn]
        nnn_vals = [val for _, dist, _, val, _ in inplane if d_nn > 0.0 and abs(dist - np.sqrt(2.0) * d_nn) <= 0.12 * d_nn]
        nn3_vals = [val for _, dist, _, val, _ in inplane if d_nn > 0.0 and abs(dist - 2.0 * d_nn) <= 0.12 * d_nn]

        distinct_z = len({round(float(c[2]), 1) for c in active_coords}) if active_coords else 1
        c_norm = float(np.linalg.norm(lat_mat[2]))
        has_short_intra = any(n_orb != orbital_index and abs(dist - d_zmin) <= 1e-3 for _, dist, _, _, n_orb in outplane)
        is_stacked_multilayer = use_multi_center and distinct_z > 1 and d_zmin > 0.0 and has_short_intra and d_zmin < 0.48 * c_norm

        if is_stacked_multilayer:
            t_perp_vals = [
                val
                for _, dist, _, val, n_orb in outplane
                if n_orb != orbital_index and dist <= d_zmin * 1.25
            ]
            t_perp_eV = float(np.sqrt(np.mean(np.square(t_perp_vals)))) if t_perp_vals else 0.0
            outer = [item for item in outplane if item[2] > max(d_zmin * 1.45, 0.50 * c_norm)]
            d_zouter = min((dist for _, dist, _, _, _ in outer), default=0.0)
            inter_vals = [val for _, dist, _, val, _ in outer if d_zouter > 0.0 and dist <= d_zouter * 1.18]
        else:
            t_perp_eV = 0.0
            inter_vals = [val for _, dist, _, val, _ in outplane if d_zmin > 0.0 and dist <= d_zmin * 1.18]

        t_eV = -float(np.mean(nn_vals)) if nn_vals else 0.0
        tp_eV = -float(np.mean(nnn_vals)) if nnn_vals else 0.0
        tpp_eV = -float(np.mean(nn3_vals)) if nn3_vals else 0.0
        tz_eV = float(np.sqrt(np.mean(np.square(inter_vals)))) if inter_vals else 0.0
        aniso = (
            float(max(abs(v) for v in nn_vals) / max(min(abs(v) for v in nn_vals), 1e-6))
            if nn_vals
            else 1.0
        )
    else:
        t_perp_eV = 0.0
        tx_vals = [abs(hoppings.get(r, 0.0)) for r in ((1, 0, 0), (-1, 0, 0))]
        ty_vals = [abs(hoppings.get(r, 0.0)) for r in ((0, 1, 0), (0, -1, 0))]
        tx = float(np.mean(tx_vals))
        ty = float(np.mean(ty_vals))
        raw_nn = [hoppings.get(r, 0.0) for r in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0))]
        t_eV = -float(np.mean(raw_nn))
        raw_nnn = [hoppings.get(r, 0.0) for r in ((1, 1, 0), (1, -1, 0), (-1, 1, 0), (-1, -1, 0))]
        tp_eV = -float(np.mean(raw_nnn))
        raw_3nn = [hoppings.get(r, 0.0) for r in ((2, 0, 0), (-2, 0, 0), (0, 2, 0), (0, -2, 0))]
        tpp_eV = -float(np.mean(raw_3nn))
        tz_candidates = [
            hoppings.get(r, 0.0)
            for r in hoppings
            if r[2] != 0 and abs(r[0]) <= 1 and abs(r[1]) <= 1 and abs(r[2]) == 1
        ]
        tz_eV = float(np.sqrt(np.mean(np.square(tz_candidates)))) if tz_candidates else 0.0
        aniso = max(tx, ty) / max(min(tx, ty), 1e-6) if min(tx, ty) > 1e-6 else 1.0

    denom = t_eV if abs(t_eV) > 1e-6 else 1.0
    return WannierHubbardParams(
        n_wann=n_wann,
        onsite_eV=onsite,
        t_eV=t_eV,
        tp_eV=tp_eV,
        tpp_eV=tpp_eV,
        tz_eV=tz_eV,
        tp_over_t=float(tp_eV / denom),
        tpp_over_t=float(tpp_eV / denom),
        tz_over_t=float(tz_eV / abs(denom)),
        inplane_anisotropy=float(aniso),
        t_perp_eV=float(t_perp_eV),
        t_perp_over_t=float(t_perp_eV / abs(denom)),
    )


_LIGAND_SYMBOLS = frozenset({"O", "F", "Cl", "Br", "I", "S", "Se", "Te", "N", "H"})


def orient_structure_for_dx2y2(structure: Structure, active_symbol: str) -> Structure:
    """Rigidly rotate Cartesian axes so equatorial M-X bonds align with x,y and sheet normal with z."""
    from pymatgen.core import Lattice

    active_sites = [s for s in structure if s.specie.symbol == active_symbol]
    if not active_sites:
        return structure

    center = active_sites[0]
    neighs = [
        nb
        for nb in structure.get_neighbors(center, 2.8)
        if nb.specie.symbol in _LIGAND_SYMBOLS
    ]
    neighs.sort(key=lambda nb: float(nb.nn_distance))
    if len(neighs) < 3:
        return structure

    d_min = float(neighs[0].nn_distance)
    eq_vecs = [
        np.asarray(nb.coords - center.coords, dtype=float)
        for nb in neighs
        if float(nb.nn_distance) <= d_min * 1.18
    ][:4]
    if len(eq_vecs) < 2:
        return structure

    e_x = eq_vecs[0] / float(np.linalg.norm(eq_vecs[0]))
    orth_candidates = sorted(
        eq_vecs[1:],
        key=lambda v: abs(float(np.dot(e_x, v / max(float(np.linalg.norm(v)), 1e-8)))),
    )
    v2 = orth_candidates[0]
    v2_perp = v2 - float(np.dot(v2, e_x)) * e_x
    if float(np.linalg.norm(v2_perp)) < 1e-4:
        return structure
    e_y = v2_perp / float(np.linalg.norm(v2_perp))
    e_z = np.cross(e_x, e_y)
    e_z = e_z / max(float(np.linalg.norm(e_z)), 1e-8)

    Q = np.column_stack([e_x, e_y, e_z])
    new_lat = structure.lattice.matrix @ Q
    if float(np.linalg.det(new_lat)) < 0:
        new_lat[2] = -new_lat[2]
    return Structure(
        lattice=Lattice(new_lat),
        species=structure.species,
        coords=structure.frac_coords,
        coords_are_cartesian=False,
    )


def _auto_kmesh(structure: Structure, k_density_A: float = 30.0) -> tuple[int, int, int]:
    # Reciprocal plane spacings d_i = 2*pi / |b_i| handle sheared body-centered I4/mmm cells cleanly.
    b_norms = np.linalg.norm(structure.lattice.reciprocal_lattice.matrix, axis=1)
    spacings = (2.0 * np.pi) / np.maximum(b_norms, 1e-6)
    return tuple(max(3, int(round(k_density_A / max(float(d), 1.0)))) for d in spacings)  # type: ignore[return-value]


def extract_fermi_energy_eV(scf_out_path: str | Path) -> float | None:
    """Parse Fermi energy (eV) from a Quantum ESPRESSO pw.x output file."""
    import re

    text = Path(scf_out_path).read_text(encoding="utf-8", errors="ignore")
    matches = re.findall(r"the Fermi energy is\s+([-+]?\d+(?:\.\d+)?)\s+ev", text, flags=re.IGNORECASE)
    return float(matches[-1]) if matches else None


def load_sssp_metadata(sssp_json_path: str | Path, upf_dir: str | Path) -> tuple[dict[str, str], dict[str, tuple[float, float]], dict[str, float]]:
    """Parse SSSP Efficiency JSON + UPF headers to return filename map, (ecutwfc, ecutrho), and z_valence."""
    import json
    import re

    meta = json.loads(Path(sssp_json_path).read_text(encoding="utf-8"))
    pseudo_map: dict[str, str] = {}
    cutoffs: dict[str, tuple[float, float]] = {}
    z_valence: dict[str, float] = {}
    upf_root = Path(upf_dir)

    for el, info in meta.items():
        fname = str(info["filename"])
        pseudo_map[el] = fname
        cutoffs[el] = (float(info["cutoff_wfc"]), float(info["cutoff_rho"]))
        upf_file = upf_root / fname
        if upf_file.is_file():
            head = upf_file.read_text(encoding="utf-8", errors="ignore")[:8000]
            m = re.search(r'z_valence\s*=\s*"([^"]+)"', head)
            if m:
                z_valence[el] = float(m.group(1))
    return pseudo_map, cutoffs, z_valence


def write_qe_wannier_deck(
    structure: Structure,
    out_dir: str | Path,
    seed: str,
    active_symbol: str = "Cu",
    pseudo_map: dict[str, str] | None = None,
    pseudo_dir: str = "./pseudos",
    ecutwfc: float = 70.0,
    ecutrho: float = 560.0,
    nbnd: int = 48,
    efermi_eV: float | None = None,
    degauss: float = 0.015,
    k_scf: tuple[int, int, int] | None = None,
    k_nscf: tuple[int, int, int] | None = None,
    k_density_scf: float = 30.0,
    k_density_nscf: float = 34.0,
    orient_for_dx2y2: bool = True,
    use_frozen_window: bool = True,
    dis_froz_halfwidth: float = 0.75,
    conv_thr: str = "1.0d-7",
    mixing_beta: float = 0.25,
    kmesh_tol: float = 2.0e-3,
    search_shells: int = 100,
    tot_charge: float = 0.0,
) -> Path:
    """Write Quantum ESPRESSO (scf/nscf/projwfc) + Wannier90 (.win/.pw2wan) input decks for DFT downfolding."""
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    work_struct = orient_structure_for_dx2y2(structure, active_symbol=active_symbol) if orient_for_dx2y2 else structure
    ordered_sites = sorted(work_struct, key=lambda s: 0 if s.specie.symbol == active_symbol else 1)
    if ordered_sites:
        work_struct = Structure(
            work_struct.lattice,
            [s.specie for s in ordered_sites],
            [s.frac_coords for s in ordered_sites],
        )
    (dest / f"{seed}.structure.json").write_text(work_struct.to_json(), encoding="utf-8")

    species = list(dict.fromkeys(site.specie.symbol for site in work_struct))
    p_map = pseudo_map or {el: f"{el}.upf" for el in species}
    k_scf_mesh = k_scf or _auto_kmesh(work_struct, k_density_A=k_density_scf)
    k_nscf_mesh = k_nscf or _auto_kmesh(work_struct, k_density_A=k_density_nscf)

    cell_lines = "\n".join(f"  {row[0]:14.8f}  {row[1]:14.8f}  {row[2]:14.8f}" for row in work_struct.lattice.matrix)
    pos_lines = "\n".join(
        f"  {s.specie.symbol:4s}  {s.frac_coords[0]:12.8f}  {s.frac_coords[1]:12.8f}  {s.frac_coords[2]:12.8f}"
        for s in work_struct
    )
    from pymatgen.core import Element

    species_lines = "\n".join(
        f"  {el:4s}  {float(Element(el).atomic_mass):8.4f}  {p_map.get(el, f'{el}.upf')}"
        for el in species
    )

    charge_line = f"  tot_charge = {tot_charge:.4f},\n" if abs(tot_charge) > 1e-6 else ""

    def _make_header(calculation: str, extra_system: str = "") -> str:
        return (
            "&CONTROL\n"
            f"  calculation = '{calculation}',\n"
            f"  prefix = '{seed}',\n"
            "  outdir = './tmp_qe',\n"
            f"  pseudo_dir = '{pseudo_dir}',\n"
            "  verbosity = 'high',\n"
            "/\n"
            "&SYSTEM\n"
            "  ibrav = 0,\n"
            f"  nat = {len(work_struct)},\n"
            f"  ntyp = {len(species)},\n"
            f"  ecutwfc = {ecutwfc:.1f},\n"
            f"  ecutrho = {ecutrho:.1f},\n"
            "  occupations = 'smearing',\n"
            "  smearing = 'mv',\n"
            f"  degauss = {degauss:.4f},\n"
            f"{charge_line}"
            f"{extra_system}"
            "/\n"
        )

    scf_text = (
        _make_header("scf")
        + f"&ELECTRONS\n  conv_thr = {conv_thr},\n  mixing_beta = {mixing_beta:.2f},\n/\n"
        + f"CELL_PARAMETERS angstrom\n{cell_lines}\nATOMIC_SPECIES\n{species_lines}\n"
        + f"ATOMIC_POSITIONS crystal\n{pos_lines}\n"
        + f"K_POINTS automatic\n  {k_scf_mesh[0]} {k_scf_mesh[1]} {k_scf_mesh[2]} 0 0 0\n"
    )
    (dest / f"{seed}.scf.in").write_text(scf_text, encoding="utf-8")

    # Explicit uniform k-point list for Wannier90 NSCF + .win
    kx, ky, kz = k_nscf_mesh
    kpts: list[str] = []
    w = 1.0 / float(kx * ky * kz)
    for ix in range(kx):
        for iy in range(ky):
            for iz in range(kz):
                kpts.append(f"  {ix/kx:14.10f}  {iy/ky:14.10f}  {iz/kz:14.10f}  {w:14.10f}")
    kpt_block = "\n".join(kpts)

    nscf_text = (
        _make_header("nscf", extra_system=f"  nbnd = {nbnd},\n  nosym = .true.,\n  noinv = .true.,\n")
        + f"&ELECTRONS\n  conv_thr = {conv_thr},\n/\n"
        + f"CELL_PARAMETERS angstrom\n{cell_lines}\nATOMIC_SPECIES\n{species_lines}\n"
        + f"ATOMIC_POSITIONS crystal\n{pos_lines}\n"
        + f"K_POINTS crystal\n{kx * ky * kz}\n{kpt_block}\n"
    )
    (dest / f"{seed}.nscf.in").write_text(nscf_text, encoding="utf-8")

    n_active = sum(1 for s in work_struct if s.specie.symbol == active_symbol)
    win_kpts = "\n".join(
        f"  {ix/kx:14.10f}  {iy/ky:14.10f}  {iz/kz:14.10f}"
        for ix in range(kx)
        for iy in range(ky)
        for iz in range(kz)
    )
    dis_win_block = ""
    if efermi_eV is not None:
        dis_win_block = (
            f"dis_win_min  = {efermi_eV - 8.5:.4f}\n"
            f"dis_win_max  = {efermi_eV + 4.5:.4f}\n"
        )
        if use_frozen_window:
            dis_win_block += (
                f"dis_froz_min = {efermi_eV - dis_froz_halfwidth:.4f}\n"
                f"dis_froz_max = {efermi_eV + dis_froz_halfwidth:.4f}\n"
            )

    win_text = f"""num_wann = {max(n_active, 1)}
num_bands = {nbnd}
num_iter = 400
dis_num_iter = 400
search_shells = {search_shells}
kmesh_tol = {kmesh_tol:.1e}
{dis_win_block}write_hr = .true.
write_xyz = .true.

begin projections
  {active_symbol}:dx2-y2
end projections

begin unit_cell_cart
angstrom
{cell_lines}
end unit_cell_cart

begin atoms_frac
{pos_lines}
end atoms_frac

mp_grid = {kx} {ky} {kz}
begin kpoints
{win_kpts}
end kpoints
"""
    (dest / f"{seed}.win").write_text(win_text, encoding="utf-8")

    pw2wan_text = f"""&inputpp
  outdir = './tmp_qe'
  prefix = '{seed}'
  seedname = '{seed}'
  write_mmn = .true.
  write_amn = .true.
/
"""
    (dest / f"{seed}.pw2wan.in").write_text(pw2wan_text, encoding="utf-8")

    emin_line = f"  Emin = {efermi_eV - 8.5:.2f},\n  Emax = {efermi_eV + 4.5:.2f},\n" if efermi_eV is not None else ""
    projwfc_text = (
        "&PROJWFC\n"
        "  outdir = './tmp_qe',\n"
        f"  prefix = '{seed}',\n"
        f"  filpdos = '{seed}',\n"
        f"{emin_line}"
        "  DeltaE = 0.02,\n"
        "  ngauss = 0,\n"
        "  degauss = 0.02,\n"
        "/\n"
    )
    (dest / f"{seed}.projwfc.in").write_text(projwfc_text, encoding="utf-8")
    return dest


def parse_projwfc_ef_weights(
    work_dir: str | Path,
    seed: str,
    active_symbol: str,
    efermi_eV: float,
    halfwidth_eV: float = 0.25,
) -> dict[str, object]:
    """Summarize active-d vs ligand-p orbital PDOS shares near E_F from QE projwfc.x output files."""
    files = sorted(Path(work_dir).glob(f"{seed}.pdos_atm#*"))
    if not files:
        return {}

    energy_grid: np.ndarray | None = None
    channel_ldos: dict[str, np.ndarray] = {}
    for fp in files:
        m = re.search(r"pdos_atm#\d+\(([^)]+)\)_wfc#\d+\(([^)]+)\)", fp.name)
        if not m:
            continue
        elem, raw_l = m.group(1), m.group(2)
        l_ch = raw_l[0].lower()
        data = np.loadtxt(fp, comments="#")
        if data.size == 0:
            continue
        if data.ndim == 1:
            data = data.reshape(1, -1)
        if energy_grid is None:
            energy_grid = data[:, 0]
        if data.shape[0] != energy_grid.shape[0]:
            continue
        key = f"{elem}-{l_ch}"
        channel_ldos[key] = channel_ldos.get(key, np.zeros_like(energy_grid)) + data[:, 1]

    if energy_grid is None or not channel_ldos:
        return {}

    ef_mask = np.abs(energy_grid - efermi_eV) <= halfwidth_eV
    if not np.any(ef_mask):
        idx = int(np.argmin(np.abs(energy_grid - efermi_eV)))
        ef_mask = np.zeros_like(energy_grid, dtype=bool)
        ef_mask[idx] = True

    ef_vals = {k: float(np.mean(v[ef_mask])) for k, v in channel_ldos.items()}
    tot_ef = max(sum(ef_vals.values()), 1e-12)
    shares = {k: round(val / tot_ef, 4) for k, val in sorted(ef_vals.items(), key=lambda kv: -kv[1]) if val / tot_ef >= 0.01}

    active_d_key = f"{active_symbol}-d"
    active_d_share = round(ef_vals.get(active_d_key, 0.0) / tot_ef, 4)
    ligand_p_share = round(sum(val for k, val in ef_vals.items() if k.endswith("-p")) / tot_ef, 4)

    band_mask = (energy_grid >= efermi_eV - 8.0) & (energy_grid <= efermi_eV + 2.0)
    dp_gap = None
    if np.any(band_mask) and active_d_key in channel_ldos:
        lig_p = np.sum([v for k, v in channel_ldos.items() if k.endswith("-p") and not k.startswith(f"{active_symbol}-")], axis=0)
        d_arr = channel_ldos[active_d_key]
        e_sub = energy_grid[band_mask]
        w_d = float(np.sum(d_arr[band_mask]))
        w_p = float(np.sum(lig_p[band_mask])) if isinstance(lig_p, np.ndarray) else 0.0
        if w_d > 1e-8 and w_p > 1e-8:
            c_d = float(np.sum(e_sub * d_arr[band_mask]) / w_d)
            c_p = float(np.sum(e_sub * lig_p[band_mask]) / w_p)
            dp_gap = round(c_d - c_p, 3)

    return {
        "active_d_frac_ef": active_d_share,
        "ligand_p_frac_ef": ligand_p_share,
        "dp_centroid_gap_eV": dp_gap,
        "ef_pdos_shares": shares,
    }
