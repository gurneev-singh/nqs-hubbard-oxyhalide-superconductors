"""Exact translation-covariant Relative-Displacement Transformer + BCS Geminal Backflow ansatz."""

from __future__ import annotations

from typing import Any

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np

from nqs_hubbard.lattice import SquareTorusLattice
from nqs_hubbard.models.backflow import _combine_signed_logdet, _relative_displacement_table
from nqs_hubbard.models.transformer_pairing import FactoredTorusBlock


def bcs_relative_geminal(
    lattice: SquareTorusLattice,
    n_elec: int,
    *,
    t: float = 1.0,
    t_prime: float = -0.2,
    delta0: float = 0.50,
    s0: float = 0.05,
    dtype: np.dtype = np.float64,
) -> np.ndarray:
    """Build exact translation-invariant d+is BCS relative-displacement profile g(dx, dy).

    Returns a normalized flat array of shape (n_sites,) such that the induced (N, N)
    pair matrix G_ij = g(r_i - r_j) has Frobenius norm sqrt(n_elec).
    """
    lx, ly = lattice.lx, lattice.ly
    n_sites = lattice.n_sites
    kxs = 2.0 * np.pi * np.arange(lx) / lx
    kys = 2.0 * np.pi * np.arange(ly) / ly
    kx, ky = np.meshgrid(kxs, kys, indexing="ij")
    eps = -2.0 * t * (np.cos(kx) + np.cos(ky)) - 4.0 * t_prime * np.cos(kx) * np.cos(ky)
    eps_sorted = np.sort(eps.ravel())
    if 0 < n_elec < n_sites:
        mu = 0.5 * (eps_sorted[n_elec - 1] + eps_sorted[n_elec])
    else:
        mu = float(eps_sorted[min(max(n_elec - 1, 0), n_sites - 1)])
    xi = eps - mu
    delta = delta0 * (np.cos(kx) - np.cos(ky)) + s0
    ek = np.sqrt(xi ** 2 + delta ** 2 + 1e-4)
    g_k = np.where(
        np.abs(delta) > 1e-3,
        (ek - xi) / delta,
        np.where(xi < 0.0, 10.0, 0.05),
    )
    g_k = np.clip(g_k, -10.0, 10.0)
    rel_vals = np.zeros((lx, ly), dtype=np.float64)
    for dx in range(lx):
        for dy in range(ly):
            rel_vals[dx, dy] = np.mean(g_k * np.cos(kx * dx + ky * dy))
    vec = rel_vals.ravel()
    norm = max(float(np.linalg.norm(vec)), 1e-12)
    return (vec / norm * np.sqrt(float(n_elec) / float(n_sites))).astype(dtype)


def build_relative_pair_kernels(
    lattice: SquareTorusLattice,
    n_elec: int,
    g_rel_base: np.ndarray,
    *,
    n_channels: int = 8,
) -> np.ndarray:
    """Construct symmetry-complete torus displacement basis templates R_c(dx, dy) of shape (K, C, N)."""
    lx, ly = lattice.lx, lattice.ly
    n_sites = lattice.n_sites
    dx_axis = np.arange(lx)[:, None]
    dy_axis = np.arange(ly)[None, :]
    dx_min = np.minimum(dx_axis, lx - dx_axis)
    dy_min = np.minimum(dy_axis, ly - dy_axis)
    r2 = dx_min ** 2 + dy_min ** 2
    r = np.sqrt(r2)
    stag = (-1.0) ** (dx_axis + dy_axis)

    # Basis kernels spanning onsite, NN s/d-wave, NNN t', AFM polaron, and x/y stripes
    c1 = np.zeros((lx, ly), dtype=np.float64)
    c1[0, 0] = 1.0
    c2 = (r2 == 1).astype(np.float64)
    c3 = ((dx_min == 1) & (dy_min == 0)).astype(np.float64) - ((dx_min == 0) & (dy_min == 1)).astype(np.float64)
    c4 = ((dx_min == 1) & (dy_min == 1)).astype(np.float64)
    c5 = stag * np.exp(-r / 2.0)
    c6 = stag * np.cos(2.0 * np.pi * dx_axis / lx)
    c7 = stag * np.cos(2.0 * np.pi * dy_axis / ly)
    templates = [c1, c2, c3, c4, c5, c6, c7]

    target_norm = np.sqrt(float(n_elec) / float(n_sites)) * 0.5
    n_det = g_rel_base.shape[0]
    out = np.zeros((n_det, n_channels, n_sites), dtype=np.float64)
    for k in range(n_det):
        out[k, 0] = g_rel_base[k]
        for ci in range(1, n_channels):
            mat = templates[(ci - 1) % len(templates)].ravel()
            mat_norm = float(np.linalg.norm(mat))
            if mat_norm < 1e-12:
                mat = np.cos(2.0 * np.pi * (dx_axis + ci * dy_axis) / max(lx, ly)).ravel()
                mat_norm = max(float(np.linalg.norm(mat)), 1e-12)
            out[k, ci] = mat / mat_norm * target_norm
    return out


class PeriodicRelPairTransformer(nn.Module):
    """Exact translation-covariant Transformer + Relative-Displacement BCS Geminal Backflow ansatz."""

    lattice: SquareTorusLattice
    n_dn: int
    n_up: int
    t: float = 1.0
    t_prime: float = -0.2
    d_model: int = 64
    n_layers: int = 3
    n_heads: int = 4
    mlp_ratio: int = 2
    n_det: int = 4
    n_pair_channels: int = 8
    backflow_scale: float = 0.50
    init_gutzwiller: float = 0.80
    g_scale: float = 0.50
    param_dtype: Any = jnp.float32
    complex_dtype: Any = jnp.complex64

    def _encode_tokens(self, n_2d: jax.Array) -> jax.Array:
        """Map (B, 2*N) occupations to (B, N, 4) translation-equivariant site tokens."""
        n_sites = self.lattice.n_sites
        n_dn = n_2d[:, :n_sites].astype(self.param_dtype)
        n_up = n_2d[:, n_sites:].astype(self.param_dtype)
        charge = (n_up + n_dn) - 1.0
        spin = n_up - n_dn
        doublon = n_up * n_dn
        holon = (1.0 - n_up) * (1.0 - n_dn)
        return jnp.stack([charge, spin, doublon, holon], axis=-1)

    @nn.compact
    def compute_pairing_components(
        self, n_2d: jax.Array, *, return_bf_stats: bool = False
    ) -> tuple[jax.Array, ...]:
        """Return exact translation-covariant (G_bf, log_jastrow)."""
        if self.n_dn != self.n_up:
            raise ValueError(
                f"PeriodicRelPairTransformer requires n_dn == n_up, got {self.n_dn} != {self.n_up}"
            )
        n_elec = self.n_up
        n_sites = self.lattice.n_sites
        rel_table_np = _relative_displacement_table(self.lattice.lx, self.lattice.ly)
        rel_table = jnp.asarray(rel_table_np)

        # Mildly diverse d+is BCS sectors with aligned sign and shared scale so determinants add coherently
        specs = [(0.50, 0.05), (0.48, 0.06), (0.52, 0.04), (0.50, 0.07), (0.46, 0.05), (0.54, 0.05), (0.49, 0.08), (0.51, 0.03)]
        g_rel_base = np.stack(
            [
                bcs_relative_geminal(
                    self.lattice,
                    n_elec,
                    t=self.t,
                    t_prime=self.t_prime,
                    delta0=d0,
                    s0=s0,
                    dtype=np.float64,
                )
                for d0, s0 in (specs[k % len(specs)] for k in range(self.n_det))
            ],
            axis=0,
        )
        g_sc = jnp.asarray(self.g_scale, dtype=self.param_dtype)
        g_rel = g_sc * self.param(
            "g_rel",
            lambda _rng, _shape: jnp.asarray(g_rel_base / max(self.g_scale, 1e-6), dtype=self.param_dtype),
            (self.n_det, n_sites),
        )
        g0 = g_rel[:, rel_table]  # (K, N, N)

        # Translation-invariant two-body Jastrow (opp[0] initialized to -init_gutzwiller)
        def init_opp(_rng: jax.Array, shape: tuple[int], dtype: Any = self.param_dtype) -> jax.Array:
            arr = jnp.zeros(shape, dtype=dtype)
            return arr.at[0].set(-self.init_gutzwiller)

        j_same_vec = self.param("jastrow_same", nn.initializers.zeros, (n_sites,), self.param_dtype)
        j_opp_vec = self.param("jastrow_opp", init_opp, (n_sites,), self.param_dtype)

        # 2D-torus Transformer backbone (translation-equivariant)
        tokens = self._encode_tokens(n_2d)
        h = nn.Dense(
            self.d_model, dtype=self.param_dtype, param_dtype=self.param_dtype, name="token_embed"
        )(tokens)
        for layer_idx in range(self.n_layers):
            h = FactoredTorusBlock(
                lx=self.lattice.lx,
                ly=self.lattice.ly,
                d_model=self.d_model,
                n_heads=self.n_heads,
                mlp_ratio=self.mlp_ratio,
                param_dtype=self.param_dtype,
                name=f"block_{layer_idx}",
            )(h)
        h = nn.LayerNorm(
            use_scale=False, use_bias=False, dtype=self.param_dtype, param_dtype=self.param_dtype, name="out_ln"
        )(h)

        # Zero-saddle relative-displacement pair backflow: sum_c (u_ic + v_jc + u_ic v_jc) * R_c(r_i - r_j)
        proj_std = (0.015 / max(float(self.backflow_scale), 1e-6)) / float(np.sqrt(self.d_model))
        proj_init = nn.initializers.normal(stddev=proj_std)
        u_raw = nn.Dense(
            self.n_det * self.n_pair_channels,
            kernel_init=proj_init,
            bias_init=nn.initializers.zeros,
            dtype=self.param_dtype,
            param_dtype=self.param_dtype,
            name="pair_proj_up",
        )(h).reshape(-1, n_sites, self.n_det, self.n_pair_channels)
        v_raw = nn.Dense(
            self.n_det * self.n_pair_channels,
            kernel_init=proj_init,
            bias_init=nn.initializers.zeros,
            dtype=self.param_dtype,
            param_dtype=self.param_dtype,
            name="pair_proj_dn",
        )(h).reshape(-1, n_sites, self.n_det, self.n_pair_channels)

        u = (self.backflow_scale * jnp.tanh(u_raw)).transpose(0, 2, 3, 1)  # (B, K, C, N)
        v = (self.backflow_scale * jnp.tanh(v_raw)).transpose(0, 2, 3, 1)

        r_init = build_relative_pair_kernels(
            self.lattice, n_elec, g_rel_base, n_channels=self.n_pair_channels
        )
        R_rel = self.param(
            "R_rel",
            lambda _rng, _shape: jnp.asarray(r_init, dtype=self.param_dtype),
            (self.n_det, self.n_pair_channels, n_sites),
        )
        R_mat = R_rel[:, :, rel_table]  # (K, C, N, N)

        # Combine linear (einsum over c) + bilinear terms cleanly without lax.scan sharding carry mismatch
        g_delta = jnp.einsum("bkci,kcij->bkij", u, R_mat) + jnp.einsum("bkcj,kcij->bkij", v, R_mat)
        for c_idx in range(self.n_pair_channels):
            g_delta = g_delta + (
                (u[:, :, c_idx, :, None] * v[:, :, c_idx, None, :]) * R_mat[None, :, c_idx, :, :]
            )
        g_raw = g0[None, :, :, :] + g_delta

        # Determinant-wise Frobenius normalization eliminates radial scale null mode
        target_frob = jnp.sqrt(jnp.asarray(float(n_elec), dtype=self.param_dtype))
        g_frob = jnp.sqrt(
            jnp.sum(jnp.square(g_raw), axis=(-2, -1), keepdims=True)
            + jnp.asarray(1e-8, dtype=self.param_dtype)
        )
        g_bf = g_raw * (target_frob / g_frob)

        n_dn_occ = n_2d[:, :n_sites].astype(self.param_dtype)
        n_up_occ = n_2d[:, n_sites:].astype(self.param_dtype)
        j_same = j_same_vec[rel_table]
        j_same = 0.5 * (j_same + j_same.T)
        j_opp = j_opp_vec[rel_table]
        log_j = (
            0.5 * jnp.einsum("bi,ij,bj->b", n_dn_occ, j_same, n_dn_occ)
            + 0.5 * jnp.einsum("bi,ij,bj->b", n_up_occ, j_same, n_up_occ)
            + jnp.einsum("bi,ij,bj->b", n_dn_occ, j_opp, n_up_occ)
        )

        # Multi-body neural Jastrow head
        nj_in_std = 0.015 if n_sites <= 16 else 0.008
        nj_out_std = 0.025 if n_sites <= 16 else 0.06
        nj_h = nn.silu(
            nn.Dense(
                self.d_model // 2,
                kernel_init=nn.initializers.normal(stddev=nj_in_std),
                bias_init=nn.initializers.zeros,
                dtype=self.param_dtype,
                param_dtype=self.param_dtype,
                name="njastrow_in",
            )(h)
        )
        nj_site = nn.Dense(
            1,
            use_bias=False,
            kernel_init=nn.initializers.normal(stddev=nj_out_std),
            dtype=self.param_dtype,
            param_dtype=self.param_dtype,
            name="njastrow_out",
        )(nj_h)[..., 0]
        log_nj = jnp.sum(nj_site, axis=-1)
        log_amp_total = log_j + log_nj

        if return_bf_stats:
            bf_rms = jnp.sqrt(jnp.mean(jnp.square(g_delta)))
            bf_std = jnp.mean(jnp.std(g_delta, axis=0))
            return g_bf, log_amp_total.astype(self.complex_dtype), bf_rms, bf_std
        return g_bf, log_amp_total.astype(self.complex_dtype)

    def compute_backflow_stats(self, n: jax.Array) -> tuple[jax.Array, jax.Array]:
        """Return (rms(g_delta), mean_cfg_std(g_delta)) across sampled configurations."""
        n_sites = self.lattice.n_sites
        n_2d = n.reshape(-1, 2 * n_sites)
        _, _, bf_rms, bf_std = self.compute_pairing_components(n_2d, return_bf_stats=True)
        return bf_rms, bf_std

    def eval_with_indices(
        self, n: jax.Array, idx_dn: jax.Array, idx_up: jax.Array
    ) -> jax.Array:
        """Evaluate log(psi) using explicit occupied index lists (for swap antisymmetry tests)."""
        n_sites = self.lattice.n_sites
        n_2d = n.reshape(-1, 2 * n_sites)
        g_bf, log_jastrow = self.compute_pairing_components(n_2d)

        idx_dn_2d = idx_dn.reshape(-1, self.n_dn)
        idx_up_2d = idx_up.reshape(-1, self.n_up)

        signs_k, logabs_k = jax.vmap(
            lambda g_sample, i_up, i_dn: jax.vmap(
                lambda g_k: jnp.linalg.slogdet(g_k[i_up[:, None], i_dn[None, :]])
            )(g_sample)
        )(g_bf, idx_up_2d, idx_dn_2d)

        log_det = _combine_signed_logdet(signs_k, logabs_k, self.complex_dtype)
        return log_det + log_jastrow

    def __call__(self, n: jax.Array) -> jax.Array:
        n_sites = self.lattice.n_sites
        orig_batch_shape = n.shape[:-1]
        n_2d = n.reshape(-1, 2 * n_sites)

        idx_dn = jax.vmap(lambda row: jnp.nonzero(row, size=self.n_dn)[0])(n_2d[:, :n_sites])
        idx_up = jax.vmap(lambda row: jnp.nonzero(row, size=self.n_up)[0])(n_2d[:, n_sites:])

        log_psi = self.eval_with_indices(n_2d, idx_dn, idx_up)
        return log_psi.reshape(orig_batch_shape)
