"""2D-torus Factored-Attention Transformer + Geminal (AGP) Pairing Backflow ansatz."""

from __future__ import annotations

from typing import Any

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np

from nqs_hubbard.lattice import SquareTorusLattice
from nqs_hubbard.models.backflow import (
    _combine_signed_logdet,
    _relative_displacement_table,
    uhf_multidet_orbitals,
)
from nqs_hubbard.models.slater_jastrow import free_fermion_orbitals


class FactoredTorusBlock(nn.Module):
    """Pre-LN 2D-torus Relative Multi-Head Self-Attention block with periodic displacement bias."""

    lx: int
    ly: int
    d_model: int
    n_heads: int
    mlp_ratio: int
    param_dtype: Any = jnp.float32

    @nn.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})")
        batch, n_sites, _ = x.shape
        head_dim = self.d_model // self.n_heads
        res_init = nn.initializers.normal(stddev=1.0 / float(np.sqrt(2.0 * self.d_model)))
        rel_table = jnp.asarray(_relative_displacement_table(self.lx, self.ly))

        y = nn.LayerNorm(dtype=self.param_dtype, param_dtype=self.param_dtype)(x)
        q = nn.Dense(
            self.d_model, dtype=self.param_dtype, param_dtype=self.param_dtype, name="q_proj"
        )(y).reshape(batch, n_sites, self.n_heads, head_dim)
        k = nn.Dense(
            self.d_model, dtype=self.param_dtype, param_dtype=self.param_dtype, name="k_proj"
        )(y).reshape(batch, n_sites, self.n_heads, head_dim)
        v = nn.Dense(
            self.d_model, dtype=self.param_dtype, param_dtype=self.param_dtype, name="v_proj"
        )(y).reshape(batch, n_sites, self.n_heads, head_dim)

        # Configuration-dependent 2D torus self-attention + translation-equivariant relative position bias
        rel_logits = self.param(
            "rel_bias",
            nn.initializers.normal(stddev=0.5),
            (self.n_heads, n_sites),
            self.param_dtype,
        )
        scale = jnp.asarray(1.0 / float(np.sqrt(head_dim)), dtype=self.param_dtype)
        attn_logits = (
            jnp.einsum("bihd,bjhd->bhij", q, k) * scale
            + rel_logits[:, rel_table][None, :, :, :]
        )
        attn = jax.nn.softmax(attn_logits, axis=-1)  # (B, H, N, N)
        mixed = jnp.einsum("bhij,bjhd->bihd", attn, v)
        attn_out = nn.Dense(
            self.d_model,
            kernel_init=res_init,
            dtype=self.param_dtype,
            param_dtype=self.param_dtype,
            name="attn_out",
        )(mixed.reshape(batch, n_sites, self.d_model))
        x = x + attn_out

        # Pre-LN MLP
        y2 = nn.LayerNorm(dtype=self.param_dtype, param_dtype=self.param_dtype)(x)
        h = nn.silu(
            nn.Dense(
                self.d_model * self.mlp_ratio,
                dtype=self.param_dtype,
                param_dtype=self.param_dtype,
                name="mlp_in",
            )(y2)
        )
        mlp_out = nn.Dense(
            self.d_model,
            kernel_init=res_init,
            dtype=self.param_dtype,
            param_dtype=self.param_dtype,
            name="mlp_out",
        )(h)
        return x + mlp_out


class PeriodicTransformerPairing(nn.Module):
    """2D-torus Factored-Attention Transformer feeding a multi-det Geminal pairing head det[G(r_up, r_dn; s)]."""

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
    pair_rank: int = 32
    orbital_noise_scale: float = 1e-2
    backflow_scale: float = 0.50
    init_gutzwiller: float = 0.5
    orbital_init: str = "uhf_stripe"
    uhf_u_eff: float = 3.5
    param_dtype: Any = jnp.float32
    complex_dtype: Any = jnp.complex64

    def _encode_tokens(self, n_2d: jax.Array) -> jax.Array:
        """Map (B, 2*N) occupations to (B, N, 4) permutation-equivariant site tokens."""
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
        """Return (G_bf, log_jastrow) with G_bf shape (B, K, N, N)."""
        if self.n_dn != self.n_up:
            raise ValueError(
                f"PeriodicTransformerPairing requires n_dn == n_up, got {self.n_dn} != {self.n_up}"
            )
        n_elec = self.n_up
        n_sites = self.lattice.n_sites
        rank = min(n_sites, max(n_elec, self.pair_rank))
        rel_table_np = _relative_displacement_table(self.lattice.lx, self.lattice.ly)
        rel_table = jnp.asarray(rel_table_np)

        if self.orbital_init == "free":
            free_full = free_fermion_orbitals(
                self.lattice, rank, t=self.t, t_prime=self.t_prime, dtype=np.float64
            )
            base_dn_np = np.broadcast_to(free_full[None, :, :], (self.n_det, n_sites, rank))
            base_up_np = base_dn_np
        elif self.orbital_init == "uhf_stripe":
            base_dn_np, base_up_np = uhf_multidet_orbitals(
                self.lattice,
                self.n_dn,
                self.n_up,
                self.n_det,
                u_eff=self.uhf_u_eff,
                t=self.t,
                t_prime=self.t_prime,
                n_keep=rank,
            )
        else:
            raise ValueError(f"Unknown orbital_init={self.orbital_init!r}; expected 'free' or 'uhf_stripe'")

        m0_dn_base = jnp.asarray(base_dn_np[:, :, :n_elec], dtype=self.param_dtype)
        m0_up_base = jnp.asarray(base_up_np[:, :, :n_elec], dtype=self.param_dtype)
        basis_dn = jnp.asarray(base_dn_np, dtype=self.param_dtype)
        basis_up = jnp.asarray(base_up_np, dtype=self.param_dtype)

        # Dampen g0 Jacobian on large lattices (N > 16) so 16k static pairing weights do not overfit or starve backflow
        g0_scale_val = 1.0 if n_sites <= 16 else 0.15
        g0_scale = jnp.asarray(g0_scale_val, dtype=self.param_dtype)

        def init_g0(rng: jax.Array, _shape: tuple[int, int, int]) -> jax.Array:
            r_up, r_dn = jax.random.split(rng)
            noise_up = self.orbital_noise_scale * jax.random.normal(r_up, m0_up_base.shape, dtype=self.param_dtype)
            noise_dn = self.orbital_noise_scale * jax.random.normal(r_dn, m0_dn_base.shape, dtype=self.param_dtype)
            m_up = m0_up_base + noise_up
            m_dn = m0_dn_base + noise_dn
            # G0 = M0_up @ M0_dn.T reproduces det(M0_up)*det(M0_dn) exactly while allowing full-rank pairing
            return jnp.einsum("kir,kjr->kij", m_up, m_dn) / g0_scale

        g0 = g0_scale * self.param("g0", init_g0, (self.n_det, n_sites, n_sites))

        # Translation-invariant two-body Jastrow (opp[0] starts as Gutzwiller -g)
        def init_opp(_rng: jax.Array, shape: tuple[int], dtype: Any = self.param_dtype) -> jax.Array:
            arr = jnp.zeros(shape, dtype=dtype)
            return arr.at[0].set(-self.init_gutzwiller)

        j_same_vec = self.param("jastrow_same", nn.initializers.zeros, (n_sites,), self.param_dtype)
        j_opp_vec = self.param("jastrow_opp", init_opp, (n_sites,), self.param_dtype)

        # 2D-Torus Factored-Attention Transformer over N site tokens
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

        # Pre-proj unit-variance norm without scale/bias kills radial gauge while letting pair_proj grow into tanh range
        h = nn.LayerNorm(
            use_scale=False, use_bias=False, dtype=self.param_dtype, param_dtype=self.param_dtype, name="out_ln"
        )(h)

        proj_init_std = (0.012 / max(float(self.backflow_scale), 1e-6)) / float(np.sqrt(self.d_model))
        proj_init = nn.initializers.normal(stddev=proj_init_std)
        raw_up = nn.Dense(
            self.n_det * rank,
            kernel_init=proj_init,
            bias_init=nn.initializers.zeros,
            dtype=self.param_dtype,
            param_dtype=self.param_dtype,
            name="pair_proj_up",
        )(h).reshape(-1, n_sites, self.n_det, rank)
        raw_dn = nn.Dense(
            self.n_det * rank,
            kernel_init=proj_init,
            bias_init=nn.initializers.zeros,
            dtype=self.param_dtype,
            param_dtype=self.param_dtype,
            name="pair_proj_dn",
        )(h).reshape(-1, n_sites, self.n_det, rank)

        # Step-0 raw_up std = 0.012 / backflow_scale (0.024 for 0.50) -> Step-0 f std = 0.012, unlocked up to +/-backflow_scale
        f_up = self.backflow_scale * jnp.tanh(raw_up)
        f_dn = self.backflow_scale * jnp.tanh(raw_dn)

        f_up = jnp.transpose(f_up, (0, 2, 1, 3))
        f_dn = jnp.transpose(f_dn, (0, 2, 1, 3))

        g_raw = (
            g0[None, :, :, :]
            + jnp.einsum("bkir,bkjr->bkij", f_up, basis_dn[None, :, :, :] + f_dn)
            + jnp.einsum("kir,bkjr->bkij", basis_up, f_dn)
        )
        # Determinant-wise Frobenius normalization kills the c*G radial scaling null mode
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
        # Multi-body neural Jastrow head on h_norm (translation & swap invariant log-amplitude)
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
            bf_rms = jnp.sqrt(jnp.mean(jnp.square(f_up)))
            bf_std = jnp.mean(jnp.std(f_up, axis=0))
            return g_bf, log_amp_total.astype(self.complex_dtype), bf_rms, bf_std
        return g_bf, log_amp_total.astype(self.complex_dtype)

    def compute_backflow_stats(self, n: jax.Array) -> tuple[jax.Array, jax.Array]:
        """Return (rms(f_up), mean_cfg_std(f_up)) across sampled configurations."""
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
