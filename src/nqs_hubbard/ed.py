"""Pure NumPy/SciPy exact-diagonalization solver for spin-1/2 Hubbard models."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from nqs_hubbard.lattice import Edge, SquareTorusLattice, bond_peierls_phase


@dataclass(frozen=True)
class EDResult:
    """Exact diagonalization outputs for a fixed (n_up, n_dn) spin sector."""

    dim: int
    n_sites: int
    e0: float
    e0_per_site: float
    eigenvalues: np.ndarray
    psi0: np.ndarray
    dense_eigenvalues: np.ndarray | None
    hermiticity_err: float


def spin_sector_masks(n_sites: int, n_particles: int) -> np.ndarray:
    """Return sorted integer bitmasks of length comb(n_sites, n_particles)."""
    if not 0 <= n_particles <= n_sites:
        raise ValueError(f"Invalid particle count {n_particles} for {n_sites} sites")
    masks = [sum(1 << site for site in comb) for comb in combinations(range(n_sites), n_particles)]
    return np.asarray(sorted(masks), dtype=np.int64)


def _jw_sign_between(mask: int, i: int, j: int) -> float:
    """Jordan-Wigner fermion permutation sign for hopping between sites i < j."""
    between_mask = ((1 << j) - 1) ^ ((1 << (i + 1)) - 1)
    parity = (mask & between_mask).bit_count()
    return -1.0 if (parity & 1) else 1.0


def build_spin_hopping_matrix(
    masks: np.ndarray,
    nn_edges: tuple[Edge, ...],
    nnn_edges: tuple[Edge, ...],
    t: float,
    t_prime: float,
) -> sp.csr_matrix:
    """Build sparse single-spin kinetic matrix on canonical sorted bitmasks."""
    dim_s = len(masks)
    mask_to_idx = {int(m): idx for idx, m in enumerate(masks)}

    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []

    weighted_edges: list[tuple[int, int, float]] = []
    for u, v in nn_edges:
        weighted_edges.append((u, v, -float(t)))
    for u, v in nnn_edges:
        weighted_edges.append((u, v, -float(t_prime)))

    for col_idx, mask_val in enumerate(masks):
        m = int(mask_val)
        for i, j, amp in weighted_edges:
            if amp == 0.0:
                continue
            occ_i = (m >> i) & 1
            occ_j = (m >> j) & 1
            if occ_i != occ_j:
                new_m = m ^ ((1 << i) | (1 << j))
                row_idx = mask_to_idx[new_m]
                rows.append(row_idx)
                cols.append(col_idx)
                vals.append(amp * _jw_sign_between(m, i, j))

    return sp.csr_matrix((vals, (rows, cols)), shape=(dim_s, dim_s), dtype=np.float64)


def build_hubbard_sparse_matrix(
    lattice: SquareTorusLattice,
    n_up: int,
    n_dn: int,
    *,
    t: float = 1.0,
    t_prime: float = -0.2,
    u: float = 8.0,
) -> sp.csr_matrix:
    """Construct sparse CSR Hamiltonian matrix H for the periodic t-t' Hubbard model."""
    up_masks = spin_sector_masks(lattice.n_sites, n_up)
    dn_masks = spin_sector_masks(lattice.n_sites, n_dn)

    k_up = build_spin_hopping_matrix(up_masks, lattice.nn_edges, lattice.nnn_edges, t, t_prime)
    k_dn = build_spin_hopping_matrix(dn_masks, lattice.nn_edges, lattice.nnn_edges, t, t_prime)

    id_up = sp.eye(len(up_masks), dtype=np.float64, format="csr")
    id_dn = sp.eye(len(dn_masks), dtype=np.float64, format="csr")
    h_kin = sp.kron(k_up, id_dn, format="csr") + sp.kron(id_up, k_dn, format="csr")

    # Double occupancy diagonal term U * sum_i n_{i,up} n_{i,dn}
    double_occ = np.fromiter(
        (
            int(u_m & d_m).bit_count()
            for u_m in up_masks.tolist()
            for d_m in dn_masks.tolist()
        ),
        dtype=np.float64,
        count=len(up_masks) * len(dn_masks),
    )
    h_int = sp.diags(u * double_occ, offsets=0, format="csr", dtype=np.float64)
    return (h_kin + h_int).tocsr()


def build_twisted_spin_hopping_matrix(
    masks: np.ndarray,
    lattice: SquareTorusLattice,
    t: float,
    t_prime: float,
    flux: tuple[float, float],
) -> sp.csr_matrix:
    """Build sparse single-spin Peierls-twisted kinetic matrix on canonical sorted bitmasks."""
    dim_s = len(masks)
    mask_to_idx = {int(m): idx for idx, m in enumerate(masks)}

    rows: list[int] = []
    cols: list[int] = []
    vals: list[complex] = []

    weighted_edges: list[tuple[int, int, float, complex]] = []
    for u, v in lattice.nn_edges:
        weighted_edges.append((u, v, -float(t), bond_peierls_phase(lattice, u, v, flux)))
    for u, v in lattice.nnn_edges:
        if t_prime != 0.0:
            weighted_edges.append((u, v, -float(t_prime), bond_peierls_phase(lattice, u, v, flux)))

    for col_idx, mask_val in enumerate(masks):
        m = int(mask_val)
        for u, v, amp, phase in weighted_edges:
            if amp == 0.0:
                continue
            occ_u = (m >> u) & 1
            occ_v = (m >> v) & 1
            if occ_u != occ_v:
                # u < v holds for all edges; occ_u=1 -> hop u->v carries `phase`, v->u carries conj(phase).
                hop_phase = phase if occ_u == 1 else phase.conjugate()
                new_m = m ^ ((1 << u) | (1 << v))
                rows.append(mask_to_idx[new_m])
                cols.append(col_idx)
                vals.append(amp * hop_phase * _jw_sign_between(m, u, v))

    return sp.csr_matrix((vals, (rows, cols)), shape=(dim_s, dim_s), dtype=np.complex128)


def build_twisted_hubbard_sparse_matrix(
    lattice: SquareTorusLattice,
    n_up: int,
    n_dn: int,
    *,
    t: float = 1.0,
    t_prime: float = -0.2,
    u: float = 8.0,
    flux: tuple[float, float] = (0.0, 0.0),
) -> sp.csr_matrix:
    """Construct Hermitian sparse CSR Hamiltonian matrix H(flux) for twisted boundaries."""
    if flux[0] == 0.0 and flux[1] == 0.0:
        return build_hubbard_sparse_matrix(lattice, n_up, n_dn, t=t, t_prime=t_prime, u=u)

    up_masks = spin_sector_masks(lattice.n_sites, n_up)
    dn_masks = spin_sector_masks(lattice.n_sites, n_dn)

    k_up = build_twisted_spin_hopping_matrix(up_masks, lattice, t, t_prime, flux)
    k_dn = build_twisted_spin_hopping_matrix(dn_masks, lattice, t, t_prime, flux)

    id_up = sp.eye(len(up_masks), dtype=np.complex128, format="csr")
    id_dn = sp.eye(len(dn_masks), dtype=np.complex128, format="csr")
    h_kin = sp.kron(k_up, id_dn, format="csr") + sp.kron(id_up, k_dn, format="csr")

    double_occ = np.fromiter(
        (
            int(u_m & d_m).bit_count()
            for u_m in up_masks.tolist()
            for d_m in dn_masks.tolist()
        ),
        dtype=np.float64,
        count=len(up_masks) * len(dn_masks),
    )
    h_int = sp.diags(u * double_occ, offsets=0, format="csr", dtype=np.complex128)
    return (h_kin + h_int).tocsr()


def solve_twisted_hubbard_ed(
    lattice: SquareTorusLattice,
    n_up: int,
    n_dn: int,
    *,
    t: float = 1.0,
    t_prime: float = -0.2,
    u: float = 8.0,
    flux: tuple[float, float] = (0.0, 0.0),
    k_states: int = 6,
    dense_max_dim: int = 10000,
) -> EDResult:
    """Solve lowest eigenvalues/ground state for Peierls-twisted t-t' Hubbard Hamiltonian."""
    h_mat = build_twisted_hubbard_sparse_matrix(
        lattice, n_up, n_dn, t=t, t_prime=t_prime, u=u, flux=flux
    )
    dim = h_mat.shape[0]
    diff = h_mat - h_mat.getH()
    hermiticity_err = float(np.max(np.abs(diff.data), initial=0.0))

    k = min(k_states, dim - 2)
    evals, evecs = spla.eigsh(h_mat, k=k, which="SA", tol=1e-13)
    order = np.argsort(np.real(evals))
    evals = np.real(evals[order])
    psi0 = evecs[:, order[0]]
    max_idx = int(np.argmax(np.abs(psi0)))
    if abs(psi0[max_idx]) > 0.0:
        psi0 = psi0 * (np.abs(psi0[max_idx]) / psi0[max_idx])

    dense_evals: np.ndarray | None = None
    if dim <= dense_max_dim:
        dense_evals = np.real(la.eigh(h_mat.toarray(), eigvals_only=True))[:k]

    return EDResult(
        dim=dim,
        n_sites=lattice.n_sites,
        e0=float(evals[0]),
        e0_per_site=float(evals[0] / lattice.n_sites),
        eigenvalues=evals,
        psi0=psi0,
        dense_eigenvalues=dense_evals,
        hermiticity_err=hermiticity_err,
    )


def solve_hubbard_ed(
    lattice: SquareTorusLattice,
    n_up: int,
    n_dn: int,
    *,
    t: float = 1.0,
    t_prime: float = -0.2,
    u: float = 8.0,
    k_states: int = 6,
    dense_max_dim: int = 10000,
) -> EDResult:
    """Solve lowest eigenvalues/ground state via Lanczos and optional dense eigh cross-check."""
    h_mat = build_hubbard_sparse_matrix(lattice, n_up, n_dn, t=t, t_prime=t_prime, u=u)
    dim = h_mat.shape[0]
    diff = h_mat - h_mat.T
    hermiticity_err = float(np.max(np.abs(diff.data), initial=0.0))

    k = min(k_states, dim - 2)
    evals, evecs = spla.eigsh(h_mat, k=k, which="SA", tol=1e-13)
    order = np.argsort(evals)
    evals = evals[order]
    psi0 = evecs[:, order[0]]
    # Deterministic phase fix: largest-magnitude entry positive
    max_idx = int(np.argmax(np.abs(psi0)))
    if psi0[max_idx] < 0.0:
        psi0 = -psi0

    dense_evals: np.ndarray | None = None
    if dim <= dense_max_dim:
        dense_evals = la.eigh(h_mat.toarray(), eigvals_only=True)[:k]

    return EDResult(
        dim=dim,
        n_sites=lattice.n_sites,
        e0=float(evals[0]),
        e0_per_site=float(evals[0] / lattice.n_sites),
        eigenvalues=evals,
        psi0=psi0,
        dense_eigenvalues=dense_evals,
        hermiticity_err=hermiticity_err,
    )
