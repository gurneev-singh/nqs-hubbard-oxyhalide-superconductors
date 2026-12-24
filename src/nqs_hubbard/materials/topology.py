"""Electronic sublattice topology analysis for layered quasi-2D square-plaquette crystals."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np
from pymatgen.core import Structure

DEFAULT_ACTIVE_ELEMENTS = frozenset({"Cu", "Ni", "Ag", "Pd", "Au"})
DEFAULT_LIGAND_ELEMENTS = frozenset({"O", "F", "Cl", "Br", "I", "S", "Se", "Te", "N", "H"})


@dataclass(frozen=True)
class SublatticeTopologyResult:
    """Geometric and topological diagnostics of the active transition-metal-ligand network."""

    formula: str
    space_group: str
    active_elements: tuple[str, ...]
    n_active_sites: int
    n_components: int
    sublattice_dim: int
    eq_coord_min: int
    eq_coord_max: int
    d_eq_mean: float
    eq_bond_spread_ratio: float
    d_apical_min: float | None
    apical_elongation_ratio: float | None
    square_angle_max_dev_deg: float
    mxm_angle_mean_deg: float
    d_mm_intra: float | None
    d_mm_inter: float | None
    inter_intra_ratio: float | None
    passed: bool
    reason: str


def _analyze_periodic_components(
    adjacency: dict[int, list[tuple[int, np.ndarray, np.ndarray]]],
    active_nodes: set[int],
) -> tuple[int, list[int], dict[int, int], dict[int, np.ndarray | None]]:
    """Run one BFS to compute per-component periodic dimension, node IDs, and 2D sheet normals."""
    visited_shift: dict[int, np.ndarray] = {}
    comp_id_map: dict[int, int] = {}
    comp_dims: list[int] = []
    comp_normals: dict[int, np.ndarray | None] = {}
    comp_id = 0

    for start in sorted(active_nodes):
        if start in visited_shift:
            continue
        visited_shift[start] = np.zeros(3, dtype=int)
        comp_id_map[start] = comp_id
        queue: deque[int] = deque([start])
        cycle_vecs: list[np.ndarray] = []
        bond_vecs: list[np.ndarray] = []

        while queue:
            u = queue.popleft()
            u_shift = visited_shift[u]
            for v, jimage, cart_vec in adjacency.get(u, []):
                bond_vecs.append(cart_vec)
                candidate_shift = u_shift + jimage
                if v not in visited_shift:
                    visited_shift[v] = candidate_shift
                    comp_id_map[v] = comp_id
                    queue.append(v)
                else:
                    diff = candidate_shift - visited_shift[v]
                    if np.any(diff != 0):
                        cycle_vecs.append(diff)

        if not cycle_vecs:
            comp_dims.append(0)
            comp_normals[comp_id] = None
        else:
            rank = int(np.linalg.matrix_rank(np.asarray(cycle_vecs, dtype=float), tol=1e-6))
            comp_dims.append(rank)
            if rank == 2 and len(bond_vecs) >= 2:
                _, _, vh = np.linalg.svd(np.asarray(bond_vecs, dtype=float), full_matrices=False)
                normal = vh[-1] / max(float(np.linalg.norm(vh[-1])), 1e-12)
                comp_normals[comp_id] = normal
            else:
                comp_normals[comp_id] = None
        comp_id += 1

    return len(comp_dims), comp_dims, comp_id_map, comp_normals


def _angle_deg(v1: np.ndarray, v2: np.ndarray) -> float:
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < 1e-12 or n2 < 1e-12:
        return 0.0
    cos_theta = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
    return float(np.degrees(np.arccos(cos_theta)))


def analyze_active_sublattice(
    structure: Structure,
    active_elements: frozenset[str] = DEFAULT_ACTIVE_ELEMENTS,
    ligand_elements: frozenset[str] = DEFAULT_LIGAND_ELEMENTS,
    max_search_radius: float = 3.6,
    eq_shell_rel_tol: float = 1.12,
    max_eq_bond_spread: float = 1.12,
    min_apical_elongation: float = 1.15,
    max_square_angle_dev_deg: float = 14.0,
    min_mxm_angle_deg: float = 145.0,
) -> SublatticeTopologyResult:
    """Analyze the M-X equatorial bonding topology and 2D sheet isolation in a crystal.

    Separates short equatorial M-X bonds from elongated/absent apical ligands before computing
    periodic graph dimensionality, so 3D ionic cuprates (La2CuO4, HgBa2CuO4) correctly score dim=2
    while 1D chain cuprates (Sr2CuO3 -> dim=1) and isotropic 3D perovskites/rocksalts (dim=3) fail.
    """
    from pymatgen.analysis.structure_analyzer import SpacegroupAnalyzer

    formula = structure.composition.reduced_formula
    try:
        sga = SpacegroupAnalyzer(structure, symprec=0.05)
        sg_symbol = f"{sga.get_space_group_symbol()} (#{sga.get_space_group_number()})"
    except Exception:
        sg_symbol = "unknown"

    active_indices = [i for i, site in enumerate(structure) if site.specie.symbol in active_elements]
    ligand_indices = {i for i, site in enumerate(structure) if site.specie.symbol in ligand_elements}

    if not active_indices:
        return SublatticeTopologyResult(
            formula=formula,
            space_group=sg_symbol,
            active_elements=(),
            n_active_sites=0,
            n_components=0,
            sublattice_dim=0,
            eq_coord_min=0,
            eq_coord_max=0,
            d_eq_mean=0.0,
            eq_bond_spread_ratio=0.0,
            d_apical_min=None,
            apical_elongation_ratio=None,
            square_angle_max_dev_deg=180.0,
            mxm_angle_mean_deg=0.0,
            d_mm_intra=None,
            d_mm_inter=None,
            inter_intra_ratio=None,
            passed=False,
            reason="No active transition-metal sites found",
        )

    found_active_els = tuple(sorted({structure[i].specie.symbol for i in active_indices}))
    all_eq_dists: list[float] = []
    all_apical_dists: list[float] = []
    eq_coords: list[int] = []
    square_angle_devs: list[float] = []

    # Bipartite periodic graph between active M sites and equatorial X sites.
    adjacency: dict[int, list[tuple[int, np.ndarray, np.ndarray]]] = {}
    eq_ligand_to_metals: dict[int, list[tuple[int, np.ndarray, np.ndarray]]] = {}

    for m_idx in active_indices:
        m_site = structure[m_idx]
        nbrs = structure.get_neighbors(m_site, r=max_search_radius)
        lig_nbrs = sorted(
            (n for n in nbrs if n.index in ligand_indices and n.nn_distance > 1e-4),
            key=lambda n: n.nn_distance,
        )
        if not lig_nbrs:
            eq_coords.append(0)
            continue

        d_min = float(lig_nbrs[0].nn_distance)
        eq_cutoff = min(d_min * eq_shell_rel_tol, 2.95)
        eq_nbrs = [n for n in lig_nbrs if n.nn_distance <= eq_cutoff]
        apical_nbrs = [n for n in lig_nbrs if n.nn_distance > eq_cutoff]

        eq_coords.append(len(eq_nbrs))
        all_eq_dists.extend(float(n.nn_distance) for n in eq_nbrs)
        if apical_nbrs:
            all_apical_dists.append(float(apical_nbrs[0].nn_distance))

        # Check square-planar / octahedral equatorial angle geometry when coord == 4
        if len(eq_nbrs) == 4:
            vecs = [np.asarray(n.coords - m_site.coords, dtype=float) for n in eq_nbrs]
            pair_angles = sorted(
                _angle_deg(vecs[a], vecs[b])
                for a in range(4)
                for b in range(a + 1, 4)
            )
            # Four ~90 deg adjacent angles + two ~180 deg opposite angles
            dev_adj = max(abs(theta - 90.0) for theta in pair_angles[:4])
            dev_opp = max(abs(theta - 180.0) for theta in pair_angles[4:])
            square_angle_devs.append(float(max(dev_adj, dev_opp)))
        else:
            square_angle_devs.append(90.0)

        for n in eq_nbrs:
            x_idx = int(n.index)
            jimg = np.asarray(n.image, dtype=int)
            vec_mx = np.asarray(n.coords - m_site.coords, dtype=float)
            adjacency.setdefault(m_idx, []).append((x_idx, jimg, vec_mx))
            adjacency.setdefault(x_idx, []).append((m_idx, -jimg, -vec_mx))
            eq_ligand_to_metals.setdefault(x_idx, []).append((m_idx, -jimg, vec_mx))

    n_components, comp_dims, comp_id_map, comp_normals = _analyze_periodic_components(
        adjacency, set(active_indices)
    )
    sublattice_dim = max(comp_dims) if comp_dims else 0

    # Measure bridging M-X-M angles & intra-component vs inter-component M-M distances
    mxm_angles: list[float] = []
    bridged_mm_pairs: list[float] = []
    for bonds in eq_ligand_to_metals.values():
        if len(bonds) == 2:
            (_, img_a, vec_a), (_, img_b, vec_b) = bonds
            # vec_a points M_a -> X (shift +img), so from X -> M_a is -vec_a
            theta = _angle_deg(-vec_a, -vec_b)
            mxm_angles.append(theta)
            bridged_mm_pairs.append(float(np.linalg.norm(-vec_a - (-vec_b))))

    d_eq_mean = float(np.mean(all_eq_dists)) if all_eq_dists else 0.0
    eq_spread = float(max(all_eq_dists) / min(all_eq_dists)) if all_eq_dists else 0.0
    d_apical_min = float(min(all_apical_dists)) if all_apical_dists else None
    apical_ratio = (
        float(d_apical_min / d_eq_mean)
        if (d_apical_min is not None and d_eq_mean > 0.0)
        else None
    )
    max_sq_dev = float(max(square_angle_devs)) if square_angle_devs else 180.0
    mxm_mean = float(np.mean(mxm_angles)) if mxm_angles else 0.0
    d_mm_intra = float(np.mean(bridged_mm_pairs)) if bridged_mm_pairs else None

    # Estimate nearest inter-sheet M-M distance using sheet component IDs and fitted plane normals.
    d_mm_inter: float | None = None
    if sublattice_dim == 2 and d_mm_intra is not None:
        inter_candidates: list[float] = []
        for m_idx in active_indices:
            m_site = structure[m_idx]
            m_comp = comp_id_map.get(m_idx)
            normal = comp_normals.get(m_comp) if m_comp is not None else None
            for nbr in structure.get_neighbors(m_site, r=14.0):
                if nbr.index not in active_indices or nbr.nn_distance < 1e-4:
                    continue
                same_comp = comp_id_map.get(int(nbr.index)) == m_comp
                if not same_comp:
                    inter_candidates.append(float(nbr.nn_distance))
                elif normal is not None:
                    dv = np.asarray(nbr.coords - m_site.coords, dtype=float)
                    if abs(float(np.dot(dv, normal))) > 2.0:
                        inter_candidates.append(float(nbr.nn_distance))
        if inter_candidates:
            d_mm_inter = float(min(inter_candidates))

    inter_intra_ratio = (
        float(d_mm_inter / d_mm_intra)
        if (d_mm_inter is not None and d_mm_intra is not None and d_mm_intra > 0.0)
        else None
    )

    eq_coord_min = min(eq_coords) if eq_coords else 0
    eq_coord_max = max(eq_coords) if eq_coords else 0

    reasons: list[str] = []
    if sublattice_dim != 2:
        reasons.append(f"active sublattice is {sublattice_dim}D (requires 2D sheet)")
    if eq_coord_min != 4 or eq_coord_max != 4:
        reasons.append(f"equatorial coordination {eq_coord_min}..{eq_coord_max} != 4")
    if eq_spread > max_eq_bond_spread:
        reasons.append(f"equatorial bond spread {eq_spread:.3f} > {max_eq_bond_spread:.2f}")
    if max_sq_dev > max_square_angle_dev_deg:
        reasons.append(f"square angle deviation {max_sq_dev:.1f} deg > {max_square_angle_dev_deg:.1f} deg")
    if not mxm_angles or mxm_mean < min_mxm_angle_deg:
        reasons.append(f"M-X-M bridge angle {mxm_mean:.1f} deg < {min_mxm_angle_deg:.1f} deg")
    if apical_ratio is not None and apical_ratio < min_apical_elongation:
        reasons.append(f"apical elongation {apical_ratio:.3f} < {min_apical_elongation:.2f}")

    passed = len(reasons) == 0
    return SublatticeTopologyResult(
        formula=formula,
        space_group=sg_symbol,
        active_elements=found_active_els,
        n_active_sites=len(active_indices),
        n_components=n_components,
        sublattice_dim=sublattice_dim,
        eq_coord_min=eq_coord_min,
        eq_coord_max=eq_coord_max,
        d_eq_mean=d_eq_mean,
        eq_bond_spread_ratio=eq_spread,
        d_apical_min=d_apical_min,
        apical_elongation_ratio=apical_ratio,
        square_angle_max_dev_deg=max_sq_dev,
        mxm_angle_mean_deg=mxm_mean,
        d_mm_intra=d_mm_intra,
        d_mm_inter=d_mm_inter,
        inter_intra_ratio=inter_intra_ratio,
        passed=passed,
        reason="quasi_2d_square_plaquette" if passed else "; ".join(reasons),
    )
