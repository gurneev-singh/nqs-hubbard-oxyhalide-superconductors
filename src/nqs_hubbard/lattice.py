"""Shared periodic square torus geometry and bond builders for ED and VMC."""

from __future__ import annotations

import math
from dataclasses import dataclass

Edge = tuple[int, int]


@dataclass(frozen=True)
class SquareTorusLattice:
    """Periodic Lx x Ly square lattice with unique undirected NN and NNN bonds."""

    lx: int
    ly: int
    nn_edges: tuple[Edge, ...]
    nnn_edges: tuple[Edge, ...]

    @property
    def n_sites(self) -> int:
        return self.lx * self.ly

    def site_index(self, x: int, y: int) -> int:
        return (x % self.lx) * self.ly + (y % self.ly)

    def coords(self, site: int) -> tuple[int, int]:
        return divmod(site, self.ly)


def build_square_torus(lx: int, ly: int) -> SquareTorusLattice:
    """Construct unique undirected NN and NNN edges on an Lx x Ly periodic torus.

    Using unique undirected pairs avoids double-counting wrap-around bonds when
    Lx == 2 or Ly == 2 (where +x and -x, or (+1,+1) and (-1,+1), land on the same site).
    """
    if lx < 2 or ly < 2:
        raise ValueError(f"Expected lx >= 2 and ly >= 2, got ({lx}, {ly})")

    def site(x: int, y: int) -> int:
        return (x % lx) * ly + (y % ly)

    nn_set: set[Edge] = set()
    nnn_set: set[Edge] = set()
    for x in range(lx):
        for y in range(ly):
            u = site(x, y)
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                v = site(x + dx, y + dy)
                if u != v:
                    nn_set.add((min(u, v), max(u, v)))
            for dx, dy in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
                v = site(x + dx, y + dy)
                if u != v:
                    nnn_set.add((min(u, v), max(u, v)))

    return SquareTorusLattice(
        lx=lx,
        ly=ly,
        nn_edges=tuple(sorted(nn_set)),
        nnn_edges=tuple(sorted(nnn_set)),
    )


def assert_full_coordination(lattice: SquareTorusLattice) -> None:
    """Assert 2N unique NN and 2N unique NNN bonds (holds for all Lx, Ly >= 3)."""
    if lattice.lx < 3 or lattice.ly < 3:
        raise ValueError(
            f"Full coordination requires lx >= 3 and ly >= 3, got ({lattice.lx}, {lattice.ly})"
        )
    expected = 2 * lattice.n_sites
    if len(lattice.nn_edges) != expected:
        raise AssertionError(
            f"Expected {expected} NN edges on {lattice.lx}x{lattice.ly}, got {len(lattice.nn_edges)}"
        )
    if len(lattice.nnn_edges) != expected:
        raise AssertionError(
            f"Expected {expected} NNN edges on {lattice.lx}x{lattice.ly}, got {len(lattice.nnn_edges)}"
        )


def bond_peierls_phase(
    lattice: SquareTorusLattice,
    u: int,
    v: int,
    flux: tuple[float, float] = (0.0, 0.0),
) -> complex:
    """Return Peierls phase exp(i * A . (r_v - r_u)) for directed hop u -> v."""
    phi_x, phi_y = float(flux[0]), float(flux[1])
    if phi_x == 0.0 and phi_y == 0.0:
        return 1.0 + 0.0j
    if phi_x != 0.0 and lattice.lx <= 2:
        raise ValueError(f"Nonzero phi_x={phi_x} requires lx >= 3, got lx={lattice.lx}")
    if phi_y != 0.0 and lattice.ly <= 2:
        raise ValueError(f"Nonzero phi_y={phi_y} requires ly >= 3, got ly={lattice.ly}")
    xu, yu = lattice.coords(u)
    xv, yv = lattice.coords(v)
    dx = (xv - xu) % lattice.lx
    if 2 * dx > lattice.lx:
        dx -= lattice.lx
    dy = (yv - yu) % lattice.ly
    if 2 * dy > lattice.ly:
        dy -= lattice.ly
    angle = phi_x * (dx / float(lattice.lx)) + phi_y * (dy / float(lattice.ly))
    return complex(math.cos(angle), math.sin(angle))

