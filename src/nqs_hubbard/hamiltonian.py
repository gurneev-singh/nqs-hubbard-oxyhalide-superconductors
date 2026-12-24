"""Shared NetKet fermionic Hilbert space and t-t' Hubbard Hamiltonian builder."""

from __future__ import annotations

import netket as nk
import netket.operator.fermion as fermion

from nqs_hubbard.lattice import SquareTorusLattice, bond_peierls_phase


def build_hubbard_hilbert(
    lattice: SquareTorusLattice,
    n_up: int,
    n_dn: int,
) -> nk.hilbert.SpinOrbitalFermions:
    """Construct SpinOrbitalFermions Hilbert space matching (sz=-1, sz=+1) ordering.

    NetKet orders spin sectors in SpinOrbitalFermions(s=0.5) as (dn, up), i.e.,
    sz=-1 occupies orbitals [0, n_sites) and sz=+1 occupies [n_sites, 2*n_sites).
    """
    return nk.hilbert.SpinOrbitalFermions(
        n_orbitals=lattice.n_sites,
        s=0.5,
        n_fermions_per_spin=(n_dn, n_up),
    )


def build_hubbard_operator(
    hilbert: nk.hilbert.SpinOrbitalFermions,
    lattice: SquareTorusLattice,
    *,
    t: float = 1.0,
    t_prime: float = -0.2,
    u: float = 8.0,
    conserving: bool = True,
) -> nk.operator.AbstractOperator:
    """Build second-quantized t-t' Hubbard Hamiltonian matching ED bond conventions."""
    ha = fermion.zero(hilbert, dtype=float)

    for sz in (-1, 1):
        for i, j in lattice.nn_edges:
            cdag_i = fermion.create(hilbert, i, sz=sz)
            c_j = fermion.destroy(hilbert, j, sz=sz)
            cdag_j = fermion.create(hilbert, j, sz=sz)
            c_i = fermion.destroy(hilbert, i, sz=sz)
            ha = ha - float(t) * (cdag_i @ c_j + cdag_j @ c_i)

        if t_prime != 0.0:
            for i, j in lattice.nnn_edges:
                cdag_i = fermion.create(hilbert, i, sz=sz)
                c_j = fermion.destroy(hilbert, j, sz=sz)
                cdag_j = fermion.create(hilbert, j, sz=sz)
                c_i = fermion.destroy(hilbert, i, sz=sz)
                ha = ha - float(t_prime) * (cdag_i @ c_j + cdag_j @ c_i)

    for i in range(lattice.n_sites):
        n_dn_i = fermion.number(hilbert, i, sz=-1)
        n_up_i = fermion.number(hilbert, i, sz=1)
        ha = ha + float(u) * (n_up_i @ n_dn_i)

    if conserving:
        return nk.experimental.operator.ParticleNumberAndSpinConservingFermioperator2nd.from_fermionoperator2nd(
            ha
        )
    return ha


def build_twisted_hubbard_operator(
    hilbert: nk.hilbert.SpinOrbitalFermions,
    lattice: SquareTorusLattice,
    *,
    t: float = 1.0,
    t_prime: float = -0.2,
    u: float = 8.0,
    flux: tuple[float, float] = (0.0, 0.0),
    conserving: bool = True,
) -> nk.operator.AbstractOperator:
    """Build second-quantized t-t' Hubbard Hamiltonian with Peierls boundary flux (phi_x, phi_y)."""
    phi_x, phi_y = float(flux[0]), float(flux[1])
    is_complex = (phi_x != 0.0) or (phi_y != 0.0)
    if not is_complex:
        return build_hubbard_operator(
            hilbert, lattice, t=t, t_prime=t_prime, u=u, conserving=conserving
        )

    ha = fermion.zero(hilbert, dtype=complex)
    edge_groups = [(lattice.nn_edges, float(t))]
    if t_prime != 0.0:
        edge_groups.append((lattice.nnn_edges, float(t_prime)))

    for sz in (-1, 1):
        for edges, hop_amp in edge_groups:
            for i, j in edges:
                # Hop i -> j carries phase exp(i A.(r_j - r_i)); j -> i carries conj(phase).
                phase = bond_peierls_phase(lattice, i, j, flux)
                cdag_j = fermion.create(hilbert, j, sz=sz)
                c_i = fermion.destroy(hilbert, i, sz=sz)
                cdag_i = fermion.create(hilbert, i, sz=sz)
                c_j = fermion.destroy(hilbert, j, sz=sz)
                ha = ha - hop_amp * (phase * (cdag_j @ c_i) + phase.conjugate() * (cdag_i @ c_j))

    for i in range(lattice.n_sites):
        n_dn_i = fermion.number(hilbert, i, sz=-1)
        n_up_i = fermion.number(hilbert, i, sz=1)
        ha = ha + float(u) * (n_up_i @ n_dn_i)

    if conserving:
        return nk.experimental.operator.ParticleNumberAndSpinConservingFermioperator2nd.from_fermionoperator2nd(
            ha
        )
    return ha


def build_sampler_graph(lattice: SquareTorusLattice) -> nk.graph.Graph:
    """Combined NN + NNN spatial torus graph so fermion hopping avoids U=8 trapping."""
    return nk.graph.Graph(edges=list(lattice.nn_edges) + list(lattice.nnn_edges))

