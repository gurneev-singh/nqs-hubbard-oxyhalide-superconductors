"""Observables for Stage 4/5 Hubbard evaluation: spin structure factor & d-wave pairing."""

from __future__ import annotations

import netket as nk
import netket.operator.fermion as fermion
import numpy as np

from nqs_hubbard.lattice import SquareTorusLattice


def compute_spin_structure_factor(
    samples: np.ndarray,
    lx: int,
    ly: int,
) -> dict:
    """Compute diagonal S^z(q) = (1/N) sum_{i,j} exp(-i q.(r_i-r_j)) <S^z_i S^z_j> via FFT.

    Args:
        samples: Array of shape (n_chains, n_samples_per_chain, 2*N) or (B, 2*N),
                 ordered (n_dn[0:N], n_up[N:2N]).
    """
    n_sites = lx * ly
    arr = np.asarray(samples)
    if arr.ndim == 3:
        n_chains, n_per_chain, _ = arr.shape
        dn = arr[..., :n_sites].reshape(n_chains, n_per_chain, lx, ly).astype(np.float64)
        up = arr[..., n_sites:].reshape(n_chains, n_per_chain, lx, ly).astype(np.float64)
        sz = 0.5 * (up - dn)
        sz_q = np.fft.fft2(sz, axes=(2, 3))
        sq_per_sample = (np.abs(sz_q) ** 2) / n_sites
        chain_means = np.mean(sq_per_sample, axis=1)  # (n_chains, lx, ly)
        sq_mean = np.mean(chain_means, axis=0)
        sq_err = np.std(chain_means, axis=0, ddof=1) / np.sqrt(n_chains)
    else:
        dn = arr[:, :n_sites].reshape(-1, lx, ly).astype(np.float64)
        up = arr[:, n_sites:].reshape(-1, lx, ly).astype(np.float64)
        sz = 0.5 * (up - dn)
        sz_q = np.fft.fft2(sz, axes=(1, 2))
        sq_per_sample = (np.abs(sz_q) ** 2) / n_sites
        sq_mean = np.mean(sq_per_sample, axis=0)
        sq_err = np.std(sq_per_sample, axis=0, ddof=1) / np.sqrt(len(arr))

    pi_x, pi_y = lx // 2, ly // 2
    peak_idx = np.unravel_index(int(np.argmax(sq_mean)), sq_mean.shape)
    return {
        "sz_pi_pi": float(sq_mean[pi_x, pi_y]),
        "sz_pi_pi_err": float(sq_err[pi_x, pi_y]),
        "peak_q_index": [int(peak_idx[0]), int(peak_idx[1])],
        "sz_peak": float(sq_mean[peak_idx]),
        "sz_peak_err": float(sq_err[peak_idx]),
        "sz_q_grid": sq_mean.tolist(),
    }


def _singlet_bond_annihilation(hilbert, i: int, j: int):
    """Singlet pair operator Delta_{ij} = (c_{i,up} c_{j,dn} - c_{i,dn} c_{j,up}) / sqrt(2)."""
    c_i_up = fermion.destroy(hilbert, i, sz=1)
    c_j_dn = fermion.destroy(hilbert, j, sz=-1)
    c_i_dn = fermion.destroy(hilbert, i, sz=-1)
    c_j_up = fermion.destroy(hilbert, j, sz=1)
    return (1.0 / np.sqrt(2.0)) * ((c_i_up @ c_j_dn) - (c_i_dn @ c_j_up))


def _singlet_bond_creation(hilbert, i: int, j: int):
    """Hermitian conjugate Delta^dag_{ij} = (c^dag_{j,dn} c^dag_{i,up} - c^dag_{j,up} c^dag_{i,dn}) / sqrt(2)."""
    cd_j_dn = fermion.create(hilbert, j, sz=-1)
    cd_i_up = fermion.create(hilbert, i, sz=1)
    cd_j_up = fermion.create(hilbert, j, sz=1)
    cd_i_dn = fermion.create(hilbert, i, sz=-1)
    return (1.0 / np.sqrt(2.0)) * ((cd_j_dn @ cd_i_up) - (cd_j_up @ cd_i_dn))


def build_dwave_pair_correlation_operator(
    hilbert: nk.hilbert.SpinOrbitalFermions,
    lattice: SquareTorusLattice,
    dx: int,
    dy: int,
    *,
    conserving: bool = True,
) -> nk.operator.AbstractOperator:
    """Translation-averaged singlet d-wave bond-bond correlation at displacement (dx, dy).

    Uses (Delta_x - Delta_y) on-site horizontal/vertical singlet bonds:
      P_{dd}(r) = (1/N) sum_i <(Delta^dag_{i,i+x} - Delta^dag_{i,i+y})(Delta_{j,j+x} - Delta_{j,j+y})>
    where j = i + (dx, dy) mod (lx, ly).
    """
    lx, ly = lattice.lx, lattice.ly
    op = fermion.zero(hilbert, dtype=float)

    for x in range(lx):
        for y in range(ly):
            i = lattice.site_index(x, y)
            ix = lattice.site_index(x + 1, y)
            iy = lattice.site_index(x, y + 1)

            j = lattice.site_index(x + dx, y + dy)
            jx = lattice.site_index(x + dx + 1, y + dy)
            jy = lattice.site_index(x + dx, y + dy + 1)

            d_i_dag = _singlet_bond_creation(hilbert, i, ix) - _singlet_bond_creation(hilbert, i, iy)
            d_j = _singlet_bond_annihilation(hilbert, j, jx) - _singlet_bond_annihilation(hilbert, j, jy)
            op = op + (d_i_dag @ d_j)

    op = op * (1.0 / lattice.n_sites)
    if conserving:
        return nk.experimental.operator.ParticleNumberAndSpinConservingFermioperator2nd.from_fermionoperator2nd(
            op
        )
    return op


def compute_charge_structure_factor(
    samples: np.ndarray,
    lx: int,
    ly: int,
) -> dict:
    """Compute diagonal N(q) = (1/N) sum_{i,j} exp(-i q.(r_i-r_j)) <(n_i - nbar)(n_j - nbar)> via FFT."""
    n_sites = lx * ly
    arr = np.asarray(samples)
    if arr.ndim == 3:
        n_chains, n_per_chain, _ = arr.shape
        dn = arr[..., :n_sites].reshape(n_chains, n_per_chain, lx, ly).astype(np.float64)
        up = arr[..., n_sites:].reshape(n_chains, n_per_chain, lx, ly).astype(np.float64)
        n_tot = up + dn
        n_fluct = n_tot - np.mean(n_tot, axis=(2, 3), keepdims=True)
        nq_ft = np.fft.fft2(n_fluct, axes=(2, 3))
        nq_per_sample = (np.abs(nq_ft) ** 2) / n_sites
        chain_means = np.mean(nq_per_sample, axis=1)
        nq_mean = np.mean(chain_means, axis=0)
        nq_err = np.std(chain_means, axis=0, ddof=1) / np.sqrt(n_chains)
    else:
        dn = arr[:, :n_sites].reshape(-1, lx, ly).astype(np.float64)
        up = arr[:, n_sites:].reshape(-1, lx, ly).astype(np.float64)
        n_tot = up + dn
        n_fluct = n_tot - np.mean(n_tot, axis=(1, 2), keepdims=True)
        nq_ft = np.fft.fft2(n_fluct, axes=(1, 2))
        nq_per_sample = (np.abs(nq_ft) ** 2) / n_sites
        nq_mean = np.mean(nq_per_sample, axis=0)
        nq_err = np.std(nq_per_sample, axis=0, ddof=1) / np.sqrt(len(arr))

    pi_x, pi_y = lx // 2, ly // 2
    nq_nonzero = nq_mean.copy()
    nq_nonzero[0, 0] = -np.inf
    peak_idx = np.unravel_index(int(np.argmax(nq_nonzero)), nq_nonzero.shape)
    return {
        "n_pi_pi": float(nq_mean[pi_x, pi_y]),
        "n_pi_pi_err": float(nq_err[pi_x, pi_y]),
        "n_qmin": float(nq_mean[1 % lx, 0]),
        "n_qmin_err": float(nq_err[1 % lx, 0]),
        "peak_q_index": [int(peak_idx[0]), int(peak_idx[1])],
        "n_peak": float(nq_mean[peak_idx]),
        "n_peak_err": float(nq_err[peak_idx]),
        "n_q_grid": nq_mean.tolist(),
    }


def unique_torus_pair_displacements(
    lx: int,
    ly: int,
    *,
    min_r: float = 2.0,
) -> list[tuple[int, int, float]]:
    """Return symmetry-distinct (dx, dy, distance) displacements with dx >= dy and r >= min_r."""
    disps: list[tuple[int, int, float]] = []
    if lx == ly:
        for dx in range(1, lx // 2 + 1):
            for dy in range(0, dx + 1):
                r = float(np.hypot(dx, dy))
                if r >= min_r - 1e-12:
                    disps.append((dx, dy, r))
    else:
        for dx in range(0, lx // 2 + 1):
            for dy in range(0, ly // 2 + 1):
                r = float(np.hypot(dx, dy))
                if r >= min_r - 1e-12:
                    disps.append((dx, dy, r))
    disps.sort(key=lambda item: (item[2], item[0], item[1]))
    return disps


def build_momentum_occupancy_operator(
    hilbert: nk.hilbert.SpinOrbitalFermions,
    lattice: SquareTorusLattice,
    kx: float,
    ky: float,
    *,
    conserving: bool = True,
) -> nk.operator.AbstractOperator:
    """Hermitian momentum occupancy operator n(k) = (1/N) sum_{i,j,s} cos(k.(r_i-r_j)) c^dag_{is} c_{js}."""
    n_sites = lattice.n_sites
    op = fermion.zero(hilbert, dtype=float)
    coords = [lattice.coords(i) for i in range(n_sites)]

    for sz in (-1, 1):
        for i in range(n_sites):
            xi, yi = coords[i]
            n_i = fermion.number(hilbert, i, sz=sz)
            op = op + n_i
            for j in range(i + 1, n_sites):
                xj, yj = coords[j]
                coeff = float(np.cos(kx * (xi - xj) + ky * (yi - yj)))
                if abs(coeff) < 1e-12:
                    continue
                cd_i = fermion.create(hilbert, i, sz=sz)
                c_j = fermion.destroy(hilbert, j, sz=sz)
                cd_j = fermion.create(hilbert, j, sz=sz)
                c_i = fermion.destroy(hilbert, i, sz=sz)
                op = op + coeff * (cd_i @ c_j + cd_j @ c_i)

    op = op * (1.0 / n_sites)
    if conserving:
        return nk.experimental.operator.ParticleNumberAndSpinConservingFermioperator2nd.from_fermionoperator2nd(
            op
        )
    return op


def canonical_torus_offset(dx: int, dy: int, lx: int, ly: int) -> tuple[int, int]:
    """Fold torus displacement (dx, dy) under r <-> -r inversion symmetry."""
    a = (dx % lx, dy % ly)
    b = ((-dx) % lx, (-dy) % ly)
    return a if a <= b else b


def build_onebody_greens_operator(
    hilbert: nk.hilbert.SpinOrbitalFermions,
    lattice: SquareTorusLattice,
    dx: int,
    dy: int,
    *,
    conserving: bool = True,
) -> nk.operator.AbstractOperator:
    """Hermitian spin-averaged one-body correlator G(dx,dy) = (1/(4N)) sum_{i,s} <c^dag_{i,s} c_{i+dr,s} + h.c.>."""
    lx, ly = lattice.lx, lattice.ly
    n_sites = lattice.n_sites
    dx_m, dy_m = dx % lx, dy % ly
    op = fermion.zero(hilbert, dtype=float)
    if dx_m == 0 and dy_m == 0:
        for sz in (-1, 1):
            for i in range(n_sites):
                op = op + fermion.number(hilbert, i, sz=sz)
        op = op * (0.5 / n_sites)
    else:
        for sz in (-1, 1):
            for x in range(lx):
                for y in range(ly):
                    i = lattice.site_index(x, y)
                    j = lattice.site_index(x + dx_m, y + dy_m)
                    cd_i = fermion.create(hilbert, i, sz=sz)
                    c_j = fermion.destroy(hilbert, j, sz=sz)
                    cd_j = fermion.create(hilbert, j, sz=sz)
                    c_i = fermion.destroy(hilbert, i, sz=sz)
                    op = op + (cd_i @ c_j + cd_j @ c_i)
        op = op * (0.25 / n_sites)
    if conserving:
        return nk.experimental.operator.ParticleNumberAndSpinConservingFermioperator2nd.from_fermionoperator2nd(
            op
        )
    return op


def required_dwave_greens_offsets(
    displacements: list[tuple[int, int, float]],
    lx: int,
    ly: int,
) -> list[tuple[int, int]]:
    """Return sorted canonical one-body Green's function offsets needed for disconnected P_dd(r)."""
    needed: set[tuple[int, int]] = set()
    bonds = ((1, 0), (0, 1))
    for dx, dy, _ in displacements:
        for ax, ay in bonds:
            for bx, by in bonds:
                needed.add(canonical_torus_offset(dx, dy, lx, ly))
                needed.add(canonical_torus_offset(dx + bx - ax, dy + by - ay, lx, ly))
                needed.add(canonical_torus_offset(dx + bx, dy + by, lx, ly))
                needed.add(canonical_torus_offset(dx - ax, dy - ay, lx, ly))
    return sorted(needed)


def compute_dwave_disconnected_wick(
    dx: int,
    dy: int,
    lx: int,
    ly: int,
    greens_means: dict[tuple[int, int], float],
    greens_errs: dict[tuple[int, int], float] | None = None,
) -> tuple[float, float]:
    """Compute disconnected Wick background P_dd^disc(dx, dy) and linearized err from G(dr)."""
    bonds = [((1, 0), 1.0), ((0, 1), -1.0)]

    def _g(rx: int, ry: int) -> tuple[float, float]:
        key = canonical_torus_offset(rx, ry, lx, ly)
        val = float(greens_means[key])
        err = float(greens_errs[key]) if greens_errs is not None else 0.0
        return val, err

    # Differentiate bilinear Wick sum wrt unique canonical G(key) to propagate correlated/MC err cleanly.
    grads: dict[tuple[int, int], float] = {}
    disc = 0.0
    for (ax, ay), sa in bonds:
        for (bx, by), sb in bonds:
            sign = sa * sb
            for (r1x, r1y), (r2x, r2y) in (
                ((dx, dy), (dx + bx - ax, dy + by - ay)),
                ((dx + bx, dy + by), (dx - ax, dy - ay)),
            ):
                k1 = canonical_torus_offset(r1x, r1y, lx, ly)
                k2 = canonical_torus_offset(r2x, r2y, lx, ly)
                v1, _ = _g(r1x, r1y)
                v2, _ = _g(r2x, r2y)
                disc += sign * v1 * v2
                grads[k1] = grads.get(k1, 0.0) + sign * v2
                grads[k2] = grads.get(k2, 0.0) + sign * v1

    var = 0.0
    if greens_errs is not None:
        for k, grad in grads.items():
            var += (grad * float(greens_errs.get(k, 0.0))) ** 2
    return float(disc), float(np.sqrt(var))
