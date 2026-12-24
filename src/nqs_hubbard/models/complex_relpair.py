"""Complex-capable extension of PeriodicRelPairTransformer for twisted flux & D_s."""

from __future__ import annotations

from typing import Any

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np

from nqs_hubbard.lattice import SquareTorusLattice
from nqs_hubbard.models.backflow import _relative_displacement_table
from nqs_hubbard.models.relpair_transformer import (
    bcs_relative_geminal,
    build_relative_pair_kernels,
)
from nqs_hubbard.models.transformer_pairing import FactoredTorusBlock


def _combine_complex_logdet(
    signs_k: jax.Array,
    logabs_k: jax.Array,
    complex_dtype: Any,
) -> jax.Array:
    """Combine (B, K) complex-signed log-determinants log(sum_k det_k) smoothly."""
    if logabs_k.shape[-1] == 1:
        sign = signs_k[..., 0].astype(complex_dtype)
        logabs = logabs_k[..., 0]
        eps = jnp.asarray(1e-60 if complex_dtype == jnp.complex128 else 1e-24, dtype=logabs.dtype)
        safe_sign = jnp.where(jnp.abs(sign) > eps, sign, jnp.ones_like(sign))
        return logabs.astype(complex_dtype) + jnp.log(safe_sign)

    raw_max = jnp.max(jnp.where(jnp.isfinite(logabs_k), logabs_k, -1e9), axis=-1, keepdims=True)
    m_max = jax.lax.stop_gradient(raw_max)
    c_sum = jnp.sum(
        signs_k.astype(complex_dtype) * jnp.exp((logabs_k - m_max).astype(complex_dtype)),
        axis=-1,
    )
    eps = jnp.asarray(1e-60 if complex_dtype == jnp.complex128 else 1e-24, dtype=logabs_k.dtype)
    safe_c = jnp.where(jnp.abs(c_sum) > eps, c_sum, jnp.asarray(eps, dtype=complex_dtype))
    return m_max[..., 0].astype(complex_dtype) + jnp.log(safe_c)


class PeriodicComplexRelPairTransformer(nn.Module):
    """Complex-phase extension of PeriodicRelPairTransformer with purely real parameters.

    When complex-phase weights are zero-initialized (or transferred from a Stage 4
    checkpoint), it reproduces PeriodicRelPairTransformer bit-for-bit at flux=(0, 0),
    while allowing time-reversal-breaking phases under twisted boundaries (flux != 0).
    """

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
        if self.n_dn != self.n_up:
            raise ValueError(
                f"PeriodicComplexRelPairTransformer requires n_dn == n_up, got {self.n_dn} != {self.n_up}"
            )
        n_elec = self.n_up
        n_sites = self.lattice.n_sites
        rel_table = jnp.asarray(_relative_displacement_table(self.lattice.lx, self.lattice.ly))

        specs = [
            (0.50, 0.05),
            (0.48, 0.06),
            (0.52, 0.04),
            (0.50, 0.07),
            (0.46, 0.05),
            (0.54, 0.05),
            (0.49, 0.08),
            (0.51, 0.03),
        ]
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
        g_rel_imag = g_sc * self.param(
            "g_rel_imag",
            nn.initializers.zeros,
            (self.n_det, n_sites),
            self.param_dtype,
        )
        g0_re = g_rel[:, rel_table]
        g0_im = g_rel_imag[:, rel_table]

        def init_opp(_rng: jax.Array, shape: tuple[int], dtype: Any = self.param_dtype) -> jax.Array:
            arr = jnp.zeros(shape, dtype=dtype)
            return arr.at[0].set(-self.init_gutzwiller)

        j_same_vec = self.param("jastrow_same", nn.initializers.zeros, (n_sites,), self.param_dtype)
        j_opp_vec = self.param("jastrow_opp", init_opp, (n_sites,), self.param_dtype)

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

        # Imaginary backflow projections start at zero (saddle-free via nonzero R_mat_re).
        u_im_raw = nn.Dense(
            self.n_det * self.n_pair_channels,
            kernel_init=nn.initializers.zeros,
            bias_init=nn.initializers.zeros,
            dtype=self.param_dtype,
            param_dtype=self.param_dtype,
            name="pair_proj_up_imag",
        )(h).reshape(-1, n_sites, self.n_det, self.n_pair_channels)
        v_im_raw = nn.Dense(
            self.n_det * self.n_pair_channels,
            kernel_init=nn.initializers.zeros,
            bias_init=nn.initializers.zeros,
            dtype=self.param_dtype,
            param_dtype=self.param_dtype,
            name="pair_proj_dn_imag",
        )(h).reshape(-1, n_sites, self.n_det, self.n_pair_channels)

        u = (self.backflow_scale * jnp.tanh(u_raw)).transpose(0, 2, 3, 1)
        v = (self.backflow_scale * jnp.tanh(v_raw)).transpose(0, 2, 3, 1)
        u_im = (self.backflow_scale * jnp.tanh(u_im_raw)).transpose(0, 2, 3, 1)
        v_im = (self.backflow_scale * jnp.tanh(v_im_raw)).transpose(0, 2, 3, 1)

        r_init = build_relative_pair_kernels(
            self.lattice, n_elec, g_rel_base, n_channels=self.n_pair_channels
        )
        R_rel = self.param(
            "R_rel",
            lambda _rng, _shape: jnp.asarray(r_init, dtype=self.param_dtype),
            (self.n_det, self.n_pair_channels, n_sites),
        )
        R_mat = R_rel[:, :, rel_table]

        g_delta_re = jnp.einsum("bkci,kcij->bkij", u, R_mat) + jnp.einsum("bkcj,kcij->bkij", v, R_mat)
        g_delta_im = jnp.einsum("bkci,kcij->bkij", u_im, R_mat) - jnp.einsum("bkcj,kcij->bkij", v_im, R_mat)
        for c_idx in range(self.n_pair_channels):
            r_c = R_mat[None, :, c_idx, :, :]
            g_delta_re = g_delta_re + (u[:, :, c_idx, :, None] * v[:, :, c_idx, None, :]) * r_c
            g_delta_im = g_delta_im + (u_im[:, :, c_idx, :, None] * v[:, :, c_idx, None, :] - u[:, :, c_idx, :, None] * v_im[:, :, c_idx, None, :]) * r_c

        g_raw_re = g0_re[None, :, :, :] + g_delta_re
        g_raw_im = g0_im[None, :, :, :] + g_delta_im
        g_raw = g_raw_re.astype(self.complex_dtype) + 1j * g_raw_im.astype(self.complex_dtype)

        target_frob = jnp.sqrt(jnp.asarray(float(n_elec), dtype=self.param_dtype))
        g_frob = jnp.sqrt(
            jnp.sum(jnp.square(g_raw_re) + jnp.square(g_raw_im), axis=(-2, -1), keepdims=True)
            + jnp.asarray(1e-8, dtype=self.param_dtype)
        )
        g_bf = g_raw * (target_frob / g_frob).astype(self.complex_dtype)

        n_dn_occ = n_2d[:, :n_sites].astype(self.param_dtype)
        n_up_occ = n_2d[:, n_sites:].astype(self.param_dtype)
        j_same = 0.5 * (j_same_vec[rel_table] + j_same_vec[rel_table].T)
        j_opp = j_opp_vec[rel_table]
        log_j = (
            0.5 * jnp.einsum("bi,ij,bj->b", n_dn_occ, j_same, n_dn_occ)
            + 0.5 * jnp.einsum("bi,ij,bj->b", n_up_occ, j_same, n_up_occ)
            + jnp.einsum("bi,ij,bj->b", n_dn_occ, j_opp, n_up_occ)
        )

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
        nj_phase_site = nn.Dense(
            1,
            use_bias=False,
            kernel_init=nn.initializers.zeros,
            dtype=self.param_dtype,
            param_dtype=self.param_dtype,
            name="njastrow_phase_out",
        )(nj_h)[..., 0]
        log_nj = jnp.sum(nj_site, axis=-1)
        log_phase = jnp.sum(nj_phase_site, axis=-1)
        log_factor = (log_j + log_nj).astype(self.complex_dtype) + 1j * log_phase.astype(self.complex_dtype)

        if return_bf_stats:
            bf_rms = jnp.sqrt(jnp.mean(jnp.square(g_delta_re) + jnp.square(g_delta_im)))
            bf_std = jnp.mean(jnp.std(g_delta_re, axis=0))
            return g_bf, log_factor, bf_rms, bf_std
        return g_bf, log_factor

    def compute_backflow_stats(self, n: jax.Array) -> tuple[jax.Array, jax.Array]:
        n_2d = n.reshape(-1, 2 * self.lattice.n_sites)
        _, _, bf_rms, bf_std = self.compute_pairing_components(n_2d, return_bf_stats=True)
        return bf_rms, bf_std

    def eval_with_indices(
        self, n: jax.Array, idx_dn: jax.Array, idx_up: jax.Array
    ) -> jax.Array:
        n_sites = self.lattice.n_sites
        n_2d = n.reshape(-1, 2 * n_sites)
        g_bf, log_factor = self.compute_pairing_components(n_2d)

        idx_dn_2d = idx_dn.reshape(-1, self.n_dn)
        idx_up_2d = idx_up.reshape(-1, self.n_up)

        signs_k, logabs_k = jax.vmap(
            lambda g_sample, i_up, i_dn: jax.vmap(
                lambda g_k: jnp.linalg.slogdet(g_k[i_up[:, None], i_dn[None, :]])
            )(g_sample)
        )(g_bf, idx_up_2d, idx_dn_2d)

        log_det = _combine_complex_logdet(signs_k, logabs_k, self.complex_dtype)
        return log_det + log_factor

    def __call__(self, n: jax.Array) -> jax.Array:
        n_sites = self.lattice.n_sites
        orig_batch_shape = n.shape[:-1]
        n_2d = n.reshape(-1, 2 * n_sites)

        idx_dn = jax.vmap(lambda row: jnp.nonzero(row, size=self.n_dn)[0])(n_2d[:, :n_sites])
        idx_up = jax.vmap(lambda row: jnp.nonzero(row, size=self.n_up)[0])(n_2d[:, n_sites:])

        log_psi = self.eval_with_indices(n_2d, idx_dn, idx_up)
        return log_psi.reshape(orig_batch_shape)
