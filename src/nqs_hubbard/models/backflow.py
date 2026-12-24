"""Translation-equivariant 2D periodic neural backflow ansatz on a torus."""

from __future__ import annotations

from typing import Any

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np

from nqs_hubbard.lattice import SquareTorusLattice
from nqs_hubbard.models.slater_jastrow import free_fermion_orbitals


def _circular_pad_2d(x: jax.Array, pad: int) -> jax.Array:
    """Wrap-pad spatial axes (H, W) of a (B, H, W, C) tensor for torus periodicity."""
    if pad == 0:
        return x
    return jnp.pad(x, ((0, 0), (pad, pad), (pad, pad), (0, 0)), mode="wrap")


def _relative_displacement_table(lx: int, ly: int) -> np.ndarray:
    """Precompute torus relative displacement index table of shape (N, N)."""
    n_sites = lx * ly
    table = np.empty((n_sites, n_sites), dtype=np.int32)
    for i in range(n_sites):
        xi, yi = divmod(i, ly)
        for j in range(n_sites):
            xj, yj = divmod(j, ly)
            dx = (xi - xj) % lx
            dy = (yi - yj) % ly
            table[i, j] = dx * ly + dy
    return table


def compute_uhf_orbitals(
    lattice: SquareTorusLattice,
    n_dn: int,
    n_up: int,
    *,
    u_eff: float = 3.5,
    t: float = 1.0,
    t_prime: float = -0.2,
    seed_kind: str = "bond_stripe_x",
    steps: int = 120,
    mix: float = 0.4,
    n_keep: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Solve self-consistent UHF mean-field orbitals on the 2D torus."""
    n = lattice.n_sites
    h0 = np.zeros((n, n), dtype=np.float64)
    for i, j in lattice.nn_edges:
        h0[i, j] -= t
        h0[j, i] -= t
    for i, j in lattice.nnn_edges:
        h0[i, j] -= t_prime
        h0[j, i] -= t_prime

    xs, ys = np.divmod(np.arange(n), lattice.ly)
    stag = (-1.0) ** (xs + ys)
    if seed_kind == "bond_stripe_x":
        period = max(2, lattice.lx // 2)
        m_seed = 0.5 * np.cos(np.pi * (xs - (period - 0.5)) / period) * stag
    elif seed_kind == "neel":
        m_seed = 0.5 * stag
    else:
        raise ValueError(f"Unknown UHF seed_kind={seed_kind!r}")

    n_avg = 0.5 * (n_dn + n_up) / n
    n_up_i = n_avg + 0.5 * m_seed
    n_dn_i = n_avg - 0.5 * m_seed
    for _ in range(steps):
        _, v_up = np.linalg.eigh(h0 + np.diag(u_eff * n_dn_i))
        _, v_dn = np.linalg.eigh(h0 + np.diag(u_eff * n_up_i))
        new_up = np.sum(v_up[:, :n_up] ** 2, axis=1)
        new_dn = np.sum(v_dn[:, :n_dn] ** 2, axis=1)
        n_up_i = (1.0 - mix) * n_up_i + mix * new_up
        n_dn_i = (1.0 - mix) * n_dn_i + mix * new_dn

    _, v_up = np.linalg.eigh(h0 + np.diag(u_eff * n_dn_i))
    _, v_dn = np.linalg.eigh(h0 + np.diag(u_eff * n_up_i))
    keep_dn = n_dn if n_keep is None else n_keep
    keep_up = n_up if n_keep is None else n_keep
    return v_dn[:, :keep_dn].astype(np.float64), v_up[:, :keep_up].astype(np.float64)


def _permute_orbital_sites(orbitals: np.ndarray, lattice: SquareTorusLattice, perm_fn) -> np.ndarray:
    """Apply identical lattice permutation to spin-dn and spin-up orbitals so det_dn*det_up keeps +1 sign."""
    out = np.empty_like(orbitals)
    for x in range(lattice.lx):
        for y in range(lattice.ly):
            src = lattice.site_index(x, y)
            nx, ny = perm_fn(x, y)
            out[lattice.site_index(nx, ny)] = orbitals[src]
    return out


def uhf_multidet_orbitals(
    lattice: SquareTorusLattice,
    n_dn: int,
    n_up: int,
    n_det: int,
    *,
    u_eff: float = 3.5,
    t: float = 1.0,
    t_prime: float = -0.2,
    n_keep: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate n_det symmetry-diverse broken-symmetry UHF orbital pairs (n_det, N, n_keep)."""
    dn_x, up_x = compute_uhf_orbitals(
        lattice, n_dn, n_up, u_eff=u_eff, t=t, t_prime=t_prime, seed_kind="bond_stripe_x", n_keep=n_keep
    )
    dn_neel, up_neel = compute_uhf_orbitals(
        lattice, n_dn, n_up, u_eff=u_eff, t=t, t_prime=t_prime, seed_kind="neel", n_keep=n_keep
    )
    if np.linalg.slogdet(dn_x[:, :n_dn].T @ dn_neel[:, :n_dn])[0] < 0:
        dn_neel = dn_neel.copy()
        dn_neel[:, 0] *= -1.0
    if np.linalg.slogdet(up_x[:, :n_up].T @ up_neel[:, :n_up])[0] < 0:
        up_neel = up_neel.copy()
        up_neel[:, 0] *= -1.0

    shift_x = max(1, lattice.lx // 4)
    shift_y = max(1, lattice.ly // 4)
    candidates: list[tuple[np.ndarray, np.ndarray]] = [(dn_x, up_x)]
    if lattice.lx == lattice.ly:
        dn_y = _permute_orbital_sites(dn_x, lattice, lambda x, y: (y, x))
        up_y = _permute_orbital_sites(up_x, lattice, lambda x, y: (y, x))
    else:
        dn_y = _permute_orbital_sites(dn_x, lattice, lambda x, y: ((x + 1) % lattice.lx, y))
        up_y = _permute_orbital_sites(up_x, lattice, lambda x, y: ((x + 1) % lattice.lx, y))
    candidates.append((dn_y, up_y))
    candidates.append(
        (
            _permute_orbital_sites(dn_x, lattice, lambda x, y: ((x + shift_x) % lattice.lx, y)),
            _permute_orbital_sites(up_x, lattice, lambda x, y: ((x + shift_x) % lattice.lx, y)),
        )
    )
    candidates.append((dn_neel, up_neel))
    if n_det > 4:
        # Add y-shifted and sublattice-shifted sectors cleanly when n_det > 4
        candidates.extend(
            [
                (
                    _permute_orbital_sites(dn_y, lattice, lambda x, y: (x, (y + shift_y) % lattice.ly)),
                    _permute_orbital_sites(up_y, lattice, lambda x, y: (x, (y + shift_y) % lattice.ly)),
                ),
                (
                    _permute_orbital_sites(dn_x, lattice, lambda x, y: ((x + 1) % lattice.lx, (y + 1) % lattice.ly)),
                    _permute_orbital_sites(up_x, lattice, lambda x, y: ((x + 1) % lattice.lx, (y + 1) % lattice.ly)),
                ),
                (
                    _permute_orbital_sites(dn_y, lattice, lambda x, y: ((x + 1) % lattice.lx, y)),
                    _permute_orbital_sites(up_y, lattice, lambda x, y: ((x + 1) % lattice.lx, y)),
                ),
                (
                    _permute_orbital_sites(dn_neel, lattice, lambda x, y: ((x + 1) % lattice.lx, y)),
                    _permute_orbital_sites(up_neel, lattice, lambda x, y: ((x + 1) % lattice.lx, y)),
                ),
            ]
        )

    dn_list = [candidates[k % len(candidates)][0] for k in range(n_det)]
    up_list = [candidates[k % len(candidates)][1] for k in range(n_det)]
    return np.stack(dn_list, axis=0), np.stack(up_list, axis=0)


def _slogdet_real_or_complex(
    orbitals: jax.Array, occ_indices: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """Return (sign, logabs) from orbitals[occ_indices] preserving raw index permutation."""
    mat = orbitals[occ_indices]
    return jnp.linalg.slogdet(mat)


def _combine_signed_logdet(
    signs_k: jax.Array,
    logabs_k: jax.Array,
    complex_dtype: Any,
) -> jax.Array:
    """Combine (B, K) signed log-determinants into complex log(sum_k det_k)."""
    if logabs_k.shape[-1] == 1:
        sign = signs_k[..., 0]
        logabs = logabs_k[..., 0]
        if jnp.issubdtype(sign.dtype, jnp.complexfloating):
            safe_sign = jnp.where(jnp.abs(sign) > 0, sign, jnp.ones_like(sign))
            return logabs.astype(complex_dtype) + jnp.log(safe_sign).astype(complex_dtype)
        phase = jax.lax.stop_gradient(jnp.where(sign < 0, jnp.pi, 0.0)).astype(logabs.dtype)
        return (logabs + 1j * phase).astype(complex_dtype)

    # Multi-determinant real signed sum via logsumexp trick (C-inf smooth safe abs)
    raw_max = jnp.max(logabs_k, axis=-1, keepdims=True)
    m_max = jax.lax.stop_gradient(jnp.where(jnp.isfinite(raw_max), raw_max, 0.0))
    signed_sum = jnp.sum(jax.lax.stop_gradient(signs_k) * jnp.exp(logabs_k - m_max), axis=-1)
    eps = 1e-100 if logabs_k.dtype == jnp.float64 else 1e-30
    safe_abs = jnp.sqrt(signed_sum * signed_sum + jnp.asarray(eps, dtype=signed_sum.dtype))
    log_abs_total = m_max[..., 0] + jnp.log(safe_abs)
    phase = jax.lax.stop_gradient(jnp.where(signed_sum < 0, jnp.pi, 0.0)).astype(
        log_abs_total.dtype
    )
    return (log_abs_total + 1j * phase).astype(complex_dtype)


def _combine_determinants(
    signs_dn: jax.Array,
    logabs_dn: jax.Array,
    signs_up: jax.Array,
    logabs_up: jax.Array,
    complex_dtype: Any,
) -> jax.Array:
    """Combine (B, K) spin-sector determinants into complex log(sum_k det_dn_k * det_up_k)."""
    return _combine_signed_logdet(signs_dn * signs_up, logabs_dn + logabs_up, complex_dtype)


class PeriodicResBlock(nn.Module):
    """Circular-padded residual block with global torus context squeeze."""

    channels: int
    param_dtype: Any = jnp.float32
    kernel_size: tuple[int, int] = (3, 3)

    @nn.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        if self.kernel_size[0] != self.kernel_size[1] or self.kernel_size[0] % 2 == 0:
            raise ValueError(f"Expected square odd kernel_size, got {self.kernel_size}")
        pad = self.kernel_size[0] // 2

        h = nn.LayerNorm(dtype=self.param_dtype, param_dtype=self.param_dtype)(x)
        h = nn.silu(h)
        h = _circular_pad_2d(h, pad)
        h = nn.Conv(
            features=self.channels,
            kernel_size=self.kernel_size,
            padding="VALID",
            dtype=self.param_dtype,
            param_dtype=self.param_dtype,
        )(h)

        # Global torus mean context so long-range stripe/d-wave correlations mix cleanly
        global_ctx = nn.Dense(
            self.channels,
            dtype=self.param_dtype,
            param_dtype=self.param_dtype,
        )(jnp.mean(h, axis=(1, 2), keepdims=True))
        h = nn.silu(h + global_ctx)

        h = _circular_pad_2d(h, pad)
        h = nn.Conv(
            features=self.channels,
            kernel_size=self.kernel_size,
            padding="VALID",
            dtype=self.param_dtype,
            param_dtype=self.param_dtype,
        )(h)
        return x + h


class PeriodicConvBackflow(nn.Module):
    """Periodic ResNet neural backflow + multi-Slater determinant + torus Jastrow."""

    lattice: SquareTorusLattice
    n_dn: int
    n_up: int
    t: float = 1.0
    t_prime: float = -0.2
    channels: int = 32
    n_blocks: int = 3
    n_det: int = 1
    orbital_noise_scale: float = 1e-2
    residual_init_std: float = 1e-4
    init_gutzwiller: float = 0.5
    orbital_init: str = "free"
    uhf_u_eff: float = 3.5
    param_dtype: Any = jnp.float32
    complex_dtype: Any = jnp.complex64

    def _encode_grid(self, n_2d: jax.Array) -> jax.Array:
        """Map (B, 2*N) occupations to 4 permutation-invariant channels on (B, Lx, Ly, 4)."""
        n_sites = self.lattice.n_sites
        n_dn = n_2d[:, :n_sites].astype(self.param_dtype).reshape(-1, self.lattice.lx, self.lattice.ly)
        n_up = n_2d[:, n_sites:].astype(self.param_dtype).reshape(-1, self.lattice.lx, self.lattice.ly)

        charge = (n_up + n_dn) - 1.0
        spin = n_up - n_dn
        doublon = n_up * n_dn
        holon = (1.0 - n_up) * (1.0 - n_dn)
        return jnp.stack([charge, spin, doublon, holon], axis=-1)

    @nn.compact
    def compute_backflow_components(
        self, n_2d: jax.Array
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Return (M_dn_bf, M_up_bf, log_jastrow) with shapes (B, K, N, n_s)."""
        n_sites = self.lattice.n_sites
        n_dn_occ = n_2d[:, :n_sites].astype(self.param_dtype)
        n_up_occ = n_2d[:, n_sites:].astype(self.param_dtype)

        if self.orbital_init == "free":
            base_dn = np.broadcast_to(
                free_fermion_orbitals(
                    self.lattice,
                    self.n_dn,
                    t=self.t,
                    t_prime=self.t_prime,
                    dtype=np.float64,
                )[None, :, :],
                (self.n_det, n_sites, self.n_dn),
            )
            base_up = np.broadcast_to(
                free_fermion_orbitals(
                    self.lattice,
                    self.n_up,
                    t=self.t,
                    t_prime=self.t_prime,
                    dtype=np.float64,
                )[None, :, :],
                (self.n_det, n_sites, self.n_up),
            )
        elif self.orbital_init == "uhf_stripe":
            base_dn, base_up = uhf_multidet_orbitals(
                self.lattice,
                self.n_dn,
                self.n_up,
                self.n_det,
                u_eff=self.uhf_u_eff,
                t=self.t,
                t_prime=self.t_prime,
            )
        else:
            raise ValueError(f"Unknown orbital_init={self.orbital_init!r}; expected 'free' or 'uhf_stripe'")

        def init_from_base(base_arr: np.ndarray):
            base_jnp = jnp.asarray(base_arr, dtype=self.param_dtype)

            def _init(rng: jax.Array, shape: tuple[int, int, int]) -> jax.Array:
                noise = self.orbital_noise_scale * jax.random.normal(rng, shape, dtype=self.param_dtype)
                return base_jnp + noise

            return _init

        m0_dn = self.param("m0_dn", init_from_base(base_dn), (self.n_det, n_sites, self.n_dn))
        m0_up = self.param("m0_up", init_from_base(base_up), (self.n_det, n_sites, self.n_up))

        # Translation-invariant two-body Jastrow (2*N params; opp[0] starts as Gutzwiller -g)
        def init_opp(_rng: jax.Array, shape: tuple[int], dtype: Any = self.param_dtype) -> jax.Array:
            arr = jnp.zeros(shape, dtype=dtype)
            return arr.at[0].set(-self.init_gutzwiller)

        j_same_vec = self.param("jastrow_same", nn.initializers.zeros, (n_sites,), self.param_dtype)
        j_opp_vec = self.param("jastrow_opp", init_opp, (n_sites,), self.param_dtype)

        # Periodic spatial ResNet backbone
        grid = self._encode_grid(n_2d)
        h = _circular_pad_2d(grid, 1)
        h = nn.Conv(
            features=self.channels,
            kernel_size=(3, 3),
            padding="VALID",
            dtype=self.param_dtype,
            param_dtype=self.param_dtype,
        )(h)
        for _ in range(self.n_blocks):
            h = PeriodicResBlock(channels=self.channels, param_dtype=self.param_dtype)(h)

        h = nn.LayerNorm(dtype=self.param_dtype, param_dtype=self.param_dtype)(h)
        h_flat = h.reshape(-1, n_sites, self.channels)

        # Near-zero final projection: M_bf(x) = M0 + F_theta(x) starts inside Slater-Jastrow basin
        res_init = nn.initializers.normal(stddev=self.residual_init_std)
        f_dn = nn.Dense(
            self.n_det * self.n_dn,
            kernel_init=res_init,
            bias_init=nn.initializers.zeros,
            dtype=self.param_dtype,
            param_dtype=self.param_dtype,
            name="bf_proj_dn",
        )(h_flat).reshape(-1, n_sites, self.n_det, self.n_dn)
        f_up = nn.Dense(
            self.n_det * self.n_up,
            kernel_init=res_init,
            bias_init=nn.initializers.zeros,
            dtype=self.param_dtype,
            param_dtype=self.param_dtype,
            name="bf_proj_up",
        )(h_flat).reshape(-1, n_sites, self.n_det, self.n_up)

        f_dn = jnp.transpose(f_dn, (0, 2, 1, 3))
        f_up = jnp.transpose(f_up, (0, 2, 1, 3))

        m_dn_bf = m0_dn[None, :, :, :] + f_dn
        m_up_bf = m0_up[None, :, :, :] + f_up

        rel_table = jnp.asarray(_relative_displacement_table(self.lattice.lx, self.lattice.ly))
        j_same = j_same_vec[rel_table]
        j_same = 0.5 * (j_same + j_same.T)
        j_opp = j_opp_vec[rel_table]

        log_j = (
            0.5 * jnp.einsum("bi,ij,bj->b", n_dn_occ, j_same, n_dn_occ)
            + 0.5 * jnp.einsum("bi,ij,bj->b", n_up_occ, j_same, n_up_occ)
            + jnp.einsum("bi,ij,bj->b", n_dn_occ, j_opp, n_up_occ)
        )
        return m_dn_bf, m_up_bf, log_j.astype(self.complex_dtype)

    def eval_with_indices(
        self, n: jax.Array, idx_dn: jax.Array, idx_up: jax.Array
    ) -> jax.Array:
        """Evaluate log(psi) using explicit occupied-orbital index lists (for swap tests)."""
        n_sites = self.lattice.n_sites
        n_2d = n.reshape(-1, 2 * n_sites)
        m_dn_bf, m_up_bf, log_jastrow = self.compute_backflow_components(n_2d)

        idx_dn_2d = idx_dn.reshape(-1, self.n_dn)
        idx_up_2d = idx_up.reshape(-1, self.n_up)

        signs_dn, logabs_dn = jax.vmap(
            lambda m_k, idx: jax.vmap(lambda m: _slogdet_real_or_complex(m, idx))(m_k)
        )(m_dn_bf, idx_dn_2d)
        signs_up, logabs_up = jax.vmap(
            lambda m_k, idx: jax.vmap(lambda m: _slogdet_real_or_complex(m, idx))(m_k)
        )(m_up_bf, idx_up_2d)

        log_det = _combine_determinants(signs_dn, logabs_dn, signs_up, logabs_up, self.complex_dtype)
        return log_det + log_jastrow

    def __call__(self, n: jax.Array) -> jax.Array:
        n_sites = self.lattice.n_sites
        orig_batch_shape = n.shape[:-1]
        n_2d = n.reshape(-1, 2 * n_sites)

        idx_dn = jax.vmap(lambda row: jnp.nonzero(row, size=self.n_dn)[0])(n_2d[:, :n_sites])
        idx_up = jax.vmap(lambda row: jnp.nonzero(row, size=self.n_up)[0])(n_2d[:, n_sites:])

        log_psi = self.eval_with_indices(n_2d, idx_dn, idx_up)
        return log_psi.reshape(orig_batch_shape)
