"""Barebones Slater-Jastrow wavefunction with explicit electron-index determinant."""

from __future__ import annotations

from typing import Any

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np

from nqs_hubbard.lattice import SquareTorusLattice


def free_fermion_orbitals(
    lattice: SquareTorusLattice,
    n_elec: int,
    *,
    t: float = 1.0,
    t_prime: float = -0.2,
    dtype: np.dtype = np.float64,
) -> np.ndarray:
    """Lowest n_elec single-particle tight-binding orbitals on the torus."""
    n_sites = lattice.n_sites
    h1 = np.zeros((n_sites, n_sites), dtype=np.float64)
    for i, j in lattice.nn_edges:
        h1[i, j] -= t
        h1[j, i] -= t
    for i, j in lattice.nnn_edges:
        h1[i, j] -= t_prime
        h1[j, i] -= t_prime

    _, vecs = np.linalg.eigh(h1)
    return vecs[:, :n_elec].astype(dtype)


def log_slater_from_indices(
    orbitals: jax.Array,
    occ_indices: jax.Array,
    complex_dtype: jnp.dtype,
) -> jax.Array:
    """Evaluate log(det(orbitals[occ_indices])) on raw occupied-orbital indices.

    Taking the determinant directly on the un-sorted occupied index vector enforces
    exact antisymmetry psi(r_swapped) = -psi(r). Negative signs are stored as an
    explicit i*pi complex phase so real log never encounters negative arguments.
    """
    mat = orbitals[occ_indices]
    sign, logabs = jnp.linalg.slogdet(mat)
    if jnp.issubdtype(mat.dtype, jnp.complexfloating):
        safe_sign = jnp.where(jnp.abs(sign) > 0, sign, jnp.ones_like(sign))
        return logabs.astype(complex_dtype) + jnp.log(safe_sign).astype(complex_dtype)

    # Real determinant: negative sign maps to i*pi phase (zero gradient through sign).
    phase = jax.lax.stop_gradient(jnp.where(sign < 0, jnp.pi, 0.0)).astype(logabs.dtype)
    return (logabs + 1j * phase).astype(complex_dtype)


class SlaterJastrow(nn.Module):
    """Slater determinant (spin-down x spin-up) + Gutzwiller and two-body density Jastrow."""

    lattice: SquareTorusLattice
    n_dn: int
    n_up: int
    t: float = 1.0
    t_prime: float = -0.2
    orbital_noise_scale: float = 1e-2
    param_dtype: Any = jnp.float64
    complex_dtype: Any = jnp.complex128
    init_gutzwiller: float = 0.5

    @nn.compact
    def __call__(self, n: jax.Array) -> jax.Array:
        n_sites = self.lattice.n_sites
        orig_batch_shape = n.shape[:-1]
        n_2d = n.reshape(-1, 2 * n_sites)

        # SpinOrbitalFermions(s=0.5) stores sz=-1 (dn) in [0, N) and sz=+1 (up) in [N, 2N).
        n_dn_occ = n_2d[:, :n_sites]
        n_up_occ = n_2d[:, n_sites:]

        def init_orbitals(n_elec: int):
            base = free_fermion_orbitals(
                self.lattice,
                n_elec,
                t=self.t,
                t_prime=self.t_prime,
                dtype=np.float64,
            )

            def _init(rng: jax.Array, shape: tuple[int, int]) -> jax.Array:
                noise = self.orbital_noise_scale * jax.random.normal(rng, shape, dtype=self.param_dtype)
                return jnp.asarray(base, dtype=self.param_dtype) + noise

            return _init

        phi_dn = self.param("phi_dn", init_orbitals(self.n_dn), (n_sites, self.n_dn))
        phi_up = self.param("phi_up", init_orbitals(self.n_up), (n_sites, self.n_up))
        g_doublon = self.param(
            "g_doublon",
            lambda _rng, shape: jnp.full(shape, self.init_gutzwiller, dtype=self.param_dtype),
            (),
        )
        jastrow = self.param(
            "jastrow",
            nn.initializers.zeros,
            (2 * n_sites, 2 * n_sites),
            self.param_dtype,
        )

        # Canonical sorted orbital indices matching NetKet FermionOperator2nd ordering.
        idx_dn = jax.vmap(lambda row: jnp.nonzero(row, size=self.n_dn)[0])(n_dn_occ)
        idx_up = jax.vmap(lambda row: jnp.nonzero(row, size=self.n_up)[0])(n_up_occ)

        log_det_dn = log_slater_from_indices(phi_dn, idx_dn, self.complex_dtype)
        log_det_up = log_slater_from_indices(phi_up, idx_up, self.complex_dtype)

        n_float = n_2d.astype(self.param_dtype)
        doublon_count = jnp.sum(
            n_dn_occ.astype(self.param_dtype) * n_up_occ.astype(self.param_dtype), axis=-1
        )
        j_sym = 0.5 * (jastrow + jastrow.T)
        two_body = 0.5 * jnp.einsum("bi,ij,bj->b", n_float, j_sym, n_float)
        log_jastrow = (-g_doublon * doublon_count + two_body).astype(self.complex_dtype)

        return (log_det_dn + log_det_up + log_jastrow).reshape(orig_batch_shape)
