"""Verify Stage 5a physics primitives: twisted ED/NetKet, D_s, N(q), n(k), ComplexRelPair, and transfer."""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", ".75")

import jax
import jax.numpy as jnp
import netket as nk
import numpy as np
import optax
from flax.core import freeze, unfreeze

from nqs_hubbard.ed import (
    build_hubbard_sparse_matrix,
    build_twisted_hubbard_sparse_matrix,
    solve_twisted_hubbard_ed,
    spin_sector_masks,
)
from nqs_hubbard.hamiltonian import (
    build_hubbard_hilbert,
    build_hubbard_operator,
    build_sampler_graph,
    build_twisted_hubbard_operator,
)
from nqs_hubbard.lattice import build_square_torus
from nqs_hubbard.models import PeriodicComplexRelPairTransformer, PeriodicRelPairTransformer, SlaterJastrow, free_fermion_orbitals
from nqs_hubbard.observables import (
    build_dwave_pair_correlation_operator,
    build_momentum_occupancy_operator,
    build_onebody_greens_operator,
    compute_charge_structure_factor,
    compute_dwave_disconnected_wick,
    compute_spin_structure_factor,
    required_dwave_greens_offsets,
    unique_torus_pair_displacements,
)
from nqs_hubbard.optimizers import build_clip_first_optimizer, tree_l2_norm
from nqs_hubbard.transfer import transfer_relpair_variables


def _states_to_ed_indices(all_states: np.ndarray, n_sites: int, n_up: int, n_dn: int) -> np.ndarray:
    up_masks = spin_sector_masks(n_sites, n_up)
    dn_masks = spin_sector_masks(n_sites, n_dn)
    up_lookup = {int(m): idx for idx, m in enumerate(up_masks)}
    dn_lookup = {int(m): idx for idx, m in enumerate(dn_masks)}
    weights = 1 << np.arange(n_sites, dtype=np.int64)
    dn_bits = all_states[:, :n_sites].astype(np.int64) @ weights
    up_bits = all_states[:, n_sites:].astype(np.int64) @ weights
    n_dn_states = len(dn_masks)
    return np.asarray(
        [up_lookup[int(u_m)] * n_dn_states + dn_lookup[int(d_m)] for u_m, d_m in zip(up_bits, dn_bits)],
        dtype=np.int64,
    )


def verify_exact_cpu() -> None:
    os.environ["NETKET_ENABLE_X64"] = "1"
    jax.config.update("jax_enable_x64", True)

    lattice_2x4 = build_square_torus(2, 4)
    n_up, n_dn = 3, 3
    hilbert = build_hubbard_hilbert(lattice_2x4, n_up, n_dn)
    all_x = np.asarray(hilbert.all_states())
    ed_idx = _states_to_ed_indices(all_x, lattice_2x4.n_sites, n_up, n_dn)

    # 1. Twisted Peierls boundary exactness on 2x4 along y (ly=4 >= 3 avoids lx=2 wrap collapse)
    flux = (0.0, 0.35)
    h_ed_0 = build_twisted_hubbard_sparse_matrix(
        lattice_2x4, n_up, n_dn, t=1.0, t_prime=-0.2, u=8.0, flux=(0.0, 0.0)
    )
    h_ed_0_base = build_hubbard_sparse_matrix(lattice_2x4, n_up, n_dn, t=1.0, t_prime=-0.2, u=8.0)
    assert float(np.max(np.abs((h_ed_0 - h_ed_0_base).data), initial=0.0)) == 0.0

    ed0 = solve_twisted_hubbard_ed(lattice_2x4, n_up, n_dn, flux=(0.0, 0.0), dense_max_dim=0)
    ed_phi = solve_twisted_hubbard_ed(lattice_2x4, n_up, n_dn, flux=flux, dense_max_dim=0)
    assert ed_phi.hermiticity_err < 1e-13, f"Hermiticity error={ed_phi.hermiticity_err}"
    d_s_ed = (lattice_2x4.ly / lattice_2x4.lx) * 2.0 * (ed_phi.e0 - ed0.e0) / (flux[1] ** 2)

    ed_mott_0 = solve_twisted_hubbard_ed(lattice_2x4, 4, 4, flux=(0.0, 0.0), dense_max_dim=0)
    ed_mott_phi = solve_twisted_hubbard_ed(lattice_2x4, 4, 4, flux=flux, dense_max_dim=0)
    d_s_mott_ed = (lattice_2x4.ly / lattice_2x4.lx) * 2.0 * (ed_mott_phi.e0 - ed_mott_0.e0) / (flux[1] ** 2)
    print(
        f"[ED Twist 2x4] doped(3up,3dn) E0(0)={ed0.e0:.9f} -> E0(0.35)={ed_phi.e0:.9f} (Ds_y={d_s_ed:.6f}) | "
        f"mott(4up,4dn) E0(0)={ed_mott_0.e0:.9f} -> E0(0.35)={ed_mott_phi.e0:.9f} (Ds_y={d_s_mott_ed:.6f})",
        flush=True,
    )

    # Check NetKet twisted operator vs ED matrix elements
    ha_nk_phi = build_twisted_hubbard_operator(
        hilbert, lattice_2x4, t=1.0, t_prime=-0.2, u=8.0, flux=flux, conserving=False
    )
    ha_nk_cons = build_twisted_hubbard_operator(
        hilbert, lattice_2x4, t=1.0, t_prime=-0.2, u=8.0, flux=flux, conserving=True
    )
    psi_probe_ed = ed_phi.psi0
    psi_nk_order = psi_probe_ed[ed_idx]

    xp, mels = ha_nk_phi.get_conn_padded(all_x)
    # Vectorized bitmask lookup in NetKet ordering (100x faster than Python nested loops)
    w_bits = (1 << np.arange(lattice_2x4.n_sites, dtype=np.int64))
    dn_bits_all = all_x[:, : lattice_2x4.n_sites].astype(np.int64) @ w_bits
    up_bits_all = all_x[:, lattice_2x4.n_sites :].astype(np.int64) @ w_bits
    state_keys_all = (up_bits_all << lattice_2x4.n_sites) | dn_bits_all
    key_to_row = {int(k): i for i, k in enumerate(state_keys_all.tolist())}

    xp_dn = xp[..., : lattice_2x4.n_sites].astype(np.int64) @ w_bits
    xp_up = xp[..., lattice_2x4.n_sites :].astype(np.int64) @ w_bits
    xp_keys = ((xp_up << lattice_2x4.n_sites) | xp_dn).tolist()
    hpsi_nk = np.zeros_like(psi_nk_order, dtype=np.complex128)
    for row_i, (row_keys_list, row_mels) in enumerate(zip(xp_keys, mels.tolist())):
        acc = 0.0 + 0.0j
        for k_val, w in zip(row_keys_list, row_mels):
            if w != 0.0:
                acc += w * psi_nk_order[key_to_row[k_val]]
        hpsi_nk[row_i] = acc
    h_ed_phi = build_twisted_hubbard_sparse_matrix(lattice_2x4, n_up, n_dn, flux=flux)
    hpsi_ed = (h_ed_phi @ psi_probe_ed)[ed_idx]
    max_tw_err = float(np.max(np.abs(hpsi_nk - hpsi_ed)))
    assert max_tw_err < 1e-12, f"Twisted operator mismatch max|H*psi diff|={max_tw_err}"

    # Verify conserving=True twisted operator matches conserving=False on complex state
    model_c = PeriodicComplexRelPairTransformer(
        lattice=lattice_2x4,
        n_dn=n_dn,
        n_up=n_up,
        d_model=32,
        n_layers=3,
        n_heads=4,
        mlp_ratio=2,
        n_det=4,
        n_pair_channels=8,
        param_dtype=jnp.float64,
        complex_dtype=jnp.complex128,
    )
    model_r = PeriodicRelPairTransformer(
        lattice=lattice_2x4,
        n_dn=n_dn,
        n_up=n_up,
        d_model=32,
        n_layers=3,
        n_heads=4,
        mlp_ratio=2,
        n_det=4,
        n_pair_channels=8,
        param_dtype=jnp.float64,
        complex_dtype=jnp.complex128,
    )
    x_probe = hilbert.random_state(jax.random.PRNGKey(11), (8,))
    vars_r = model_r.init(jax.random.PRNGKey(23), x_probe)
    vars_c0 = model_c.init(jax.random.PRNGKey(23), x_probe)
    vars_c_from_r = transfer_relpair_variables(vars_r, lattice_2x4, lattice_2x4, dst_template_variables=vars_c0)

    lp_r = np.asarray(model_r.apply(vars_r, x_probe))
    lp_c0 = np.asarray(model_c.apply(vars_c_from_r, x_probe))
    diff_zero_phase = float(np.max(np.abs(lp_c0 - lp_r)))
    assert diff_zero_phase < 1e-13, f"Zero-phase ComplexRelPair diff={diff_zero_phase}"

    # Inject small nonzero complex perturbations and test antisymmetry, translation, ED <H>, and autodiff
    rng_np = np.random.default_rng(7)
    vc_unfrozen = unfreeze(vars_c_from_r)
    vc_unfrozen["params"]["g_rel_imag"] = jnp.asarray(
        rng_np.normal(0.0, 0.05, size=np.asarray(vc_unfrozen["params"]["g_rel_imag"]).shape),
        dtype=jnp.float64,
    )
    vc_unfrozen["params"]["pair_proj_up_imag"]["kernel"] = jnp.asarray(
        rng_np.normal(
            0.0, 0.02, size=np.asarray(vc_unfrozen["params"]["pair_proj_up_imag"]["kernel"]).shape
        ),
        dtype=jnp.float64,
    )
    vc_unfrozen["params"]["njastrow_phase_out"]["kernel"] = jnp.asarray(
        rng_np.normal(
            0.0, 0.05, size=np.asarray(vc_unfrozen["params"]["njastrow_phase_out"]["kernel"]).shape
        ),
        dtype=jnp.float64,
    )
    vars_c = vc_unfrozen

    idx_dn = jax.vmap(lambda r: jnp.nonzero(r, size=n_dn)[0])(x_probe[:, :8])
    idx_up = jax.vmap(lambda r: jnp.nonzero(r, size=n_up)[0])(x_probe[:, 8:])
    psi_orig = jnp.exp(model_c.apply(vars_c, x_probe, idx_dn, idx_up, method=model_c.eval_with_indices))
    psi_swap_up = jnp.exp(
        model_c.apply(
            vars_c, x_probe, idx_dn, idx_up.at[:, [0, 2]].set(idx_up[:, [2, 0]]), method=model_c.eval_with_indices
        )
    )
    psi_swap_dn = jnp.exp(
        model_c.apply(
            vars_c, x_probe, idx_dn.at[:, [0, 1]].set(idx_dn[:, [1, 0]]), idx_up, method=model_c.eval_with_indices
        )
    )
    err_up = float(jnp.max(jnp.abs(psi_swap_up + psi_orig) / jnp.abs(psi_orig)))
    err_dn = float(jnp.max(jnp.abs(psi_swap_dn + psi_orig) / jnp.abs(psi_orig)))
    assert err_up < 1e-12 and err_dn < 1e-12, f"Complex swap error: up={err_up}, dn={err_dn}"

    def _perm_parity(order: np.ndarray) -> float:
        inv = 0
        for a in range(len(order)):
            for b in range(a + 1, len(order)):
                if order[a] > order[b]:
                    inv += 1
        return -1.0 if (inv & 1) else 1.0

    x_np = np.asarray(x_probe)
    shift_map = np.asarray(
        [lattice_2x4.site_index((s // 4) + 1, (s % 4) + 1) for s in range(lattice_2x4.n_sites)],
        dtype=np.int64,
    )
    x_roll = np.concatenate(
        [
            np.roll(x_np[:, :8].reshape(-1, 2, 4), (1, 1), axis=(1, 2)).reshape(-1, 8),
            np.roll(x_np[:, 8:].reshape(-1, 2, 4), (1, 1), axis=(1, 2)).reshape(-1, 8),
        ],
        axis=-1,
    )
    idx_dn_np = np.asarray(idx_dn)
    idx_up_np = np.asarray(idx_up)
    idx_dn_roll = shift_map[idx_dn_np]
    idx_up_roll = shift_map[idx_up_np]
    jw_signs = np.asarray(
        [
            _perm_parity(np.argsort(idx_dn_roll[b])) * _perm_parity(np.argsort(idx_up_roll[b]))
            for b in range(len(x_np))
        ],
        dtype=np.float64,
    )
    psi_roll_can = np.exp(np.asarray(model_c.apply(vars_c, jnp.asarray(x_roll))))
    psi_base = np.exp(np.asarray(model_c.apply(vars_c, x_probe)))
    psi_roll_unsorted = np.exp(
        np.asarray(
            model_c.apply(
                vars_c,
                jnp.asarray(x_roll),
                jnp.asarray(idx_dn_roll),
                jnp.asarray(idx_up_roll),
                method=model_c.eval_with_indices,
            )
        )
    )
    trans_unsorted_err = float(np.max(np.abs(psi_roll_unsorted - psi_base) / np.abs(psi_base)))
    trans_canon_err = float(np.max(np.abs(psi_roll_can - jw_signs * psi_base) / np.abs(psi_base)))
    print(
        f"[Complex Trans] unsorted_rel_err={trans_unsorted_err:.3e}, canonical_jw_rel_err={trans_canon_err:.3e}",
        flush=True,
    )
    assert trans_unsorted_err < 1e-12 and trans_canon_err < 1e-12

    # Verify FullSumState <H(flux)> matches ED to machine precision, and conserving=True matches via get_conn_padded
    fs_c = nk.vqs.FullSumState(hilbert, model_c, chunk_size=256, seed=23)
    fs_c.variables = vars_c
    e_nk_c = complex(fs_c.expect(ha_nk_phi).mean)
    raw_psi_c = np.concatenate([np.asarray(fs_c.log_value(all_x[i : i + 256])) for i in range(0, len(all_x), 256)])
    psi_c_nk = np.exp(raw_psi_c)
    psi_c_nk /= np.linalg.norm(psi_c_nk)
    psi_c_ed = np.empty_like(raw_psi_c, dtype=np.complex128)
    psi_c_ed[ed_idx] = psi_c_nk
    e_ed_c = complex(np.vdot(psi_c_ed, h_ed_phi @ psi_c_ed))

    # Check ParticleNumberAndSpinConservingFermioperator2nd preserves complex flux matrix elements cleanly
    xp_c, mels_c = ha_nk_cons.get_conn_padded(all_x)
    xp_c_dn = xp_c[..., : lattice_2x4.n_sites].astype(np.int64) @ w_bits
    xp_c_up = xp_c[..., lattice_2x4.n_sites :].astype(np.int64) @ w_bits
    xp_c_keys = ((xp_c_up << lattice_2x4.n_sites) | xp_c_dn).tolist()
    hpsi_cons = np.zeros_like(psi_c_nk, dtype=np.complex128)
    for row_i, (row_keys_list, row_mels) in enumerate(zip(xp_c_keys, mels_c.tolist())):
        acc = 0.0 + 0.0j
        for k_val, w in zip(row_keys_list, row_mels):
            if w != 0.0:
                acc += w * psi_c_nk[key_to_row[k_val]]
        hpsi_cons[row_i] = acc
    e_nk_cons = complex(np.vdot(psi_c_nk, hpsi_cons))
    assert abs(e_nk_c - e_ed_c) < 1e-11, f"<H(flux)> diff={abs(e_nk_c - e_ed_c)}"
    assert abs(e_nk_cons - e_ed_c) < 1e-11, f"Conserving <H(flux)> diff={abs(e_nk_cons - e_ed_c)}"
    print(
        f"[Twisted <H> Exact] e_nk={e_nk_c.real:.10f}+{e_nk_c.imag:.2e}j | e_cons={e_nk_cons.real:.10f}+{e_nk_cons.imag:.2e}j | e_ed={e_ed_c.real:.10f}",
        flush=True,
    )

    # Verify autodiff through complex slogdet + multi-det sum matches central finite difference!
    def scalar_imag_loss(v):
        vals = model_c.apply(v, x_probe[:2])
        return jnp.sum(jnp.imag(vals) + 0.5 * jnp.real(vals))

    grad_ad = jax.grad(scalar_imag_loss)(vars_c)
    eps_fd = 1e-6
    for leaf_path, base_arr in (
        (("g_rel_imag",), np.asarray(vc_unfrozen["params"]["g_rel_imag"])),
        (("pair_proj_up_imag", "kernel"), np.asarray(vc_unfrozen["params"]["pair_proj_up_imag"]["kernel"])),
        (("njastrow_phase_out", "kernel"), np.asarray(vc_unfrozen["params"]["njastrow_phase_out"]["kernel"])),
    ):
        g_ad_arr = np.asarray(grad_ad["params"][leaf_path[0]] if len(leaf_path) == 1 else grad_ad["params"][leaf_path[0]][leaf_path[1]])
        ad_val = float(g_ad_arr.ravel()[0])
        delta = np.zeros_like(base_arr)
        delta.ravel()[0] = eps_fd
        vp = unfreeze(vars_c)
        vm = unfreeze(vars_c)
        if len(leaf_path) == 1:
            vp["params"][leaf_path[0]] = jnp.asarray(base_arr + delta, dtype=jnp.float64)
            vm["params"][leaf_path[0]] = jnp.asarray(base_arr - delta, dtype=jnp.float64)
        else:
            vp["params"][leaf_path[0]][leaf_path[1]] = jnp.asarray(base_arr + delta, dtype=jnp.float64)
            vm["params"][leaf_path[0]][leaf_path[1]] = jnp.asarray(base_arr - delta, dtype=jnp.float64)
        fd_val = float((scalar_imag_loss(freeze(vp)) - scalar_imag_loss(freeze(vm))) / (2.0 * eps_fd))
        fd_err = abs(ad_val - fd_val)
        assert abs(ad_val) > 1e-4, f"Zero complex gradient on {leaf_path}: {ad_val}"
        assert fd_err < 1e-6, f"Complex AD vs FD mismatch on {leaf_path}: ad={ad_val}, fd={fd_val}"
        print(
            f"[Complex AD Check] {'.'.join(leaf_path)}: ad={ad_val:.8f}, fd={fd_val:.8f}, |diff|={fd_err:.2e}",
            flush=True,
        )

    # 2. Verify n(k) sum rule and N(q) exactness on 2x4 FullSumState
    kx_vals = [2.0 * np.pi * i / lattice_2x4.lx for i in range(lattice_2x4.lx)]
    ky_vals = [2.0 * np.pi * j / lattice_2x4.ly for j in range(lattice_2x4.ly)]
    nk_sum = 0.0
    for kx in kx_vals:
        for ky in ky_vals:
            op_k = build_momentum_occupancy_operator(hilbert, lattice_2x4, kx, ky, conserving=False)
            nk_sum += float(np.real(fs_c.expect(op_k).mean))
    # Verify conserving=True builds cleanly and matches conserving=False at (kx=0, ky=0)
    op_k0_cons = build_momentum_occupancy_operator(hilbert, lattice_2x4, 0.0, 0.0, conserving=True)
    op_k0_raw = build_momentum_occupancy_operator(hilbert, lattice_2x4, 0.0, 0.0, conserving=False)
    xp_k_c, mels_k_c = op_k0_cons.get_conn_padded(all_x[:8])
    xp_k_r, mels_k_r = op_k0_raw.get_conn_padded(all_x[:8])
    loc_c = np.asarray([
        np.sum([w * psi_c_nk[key_to_row[k_v]] for k_v, w in zip(rk, rm) if w != 0.0]) / psi_c_nk[ri]
        for ri, (rk, rm) in enumerate(zip((((xp_k_c[..., 8:].astype(np.int64) @ w_bits) << 8) | (xp_k_c[..., :8].astype(np.int64) @ w_bits)).tolist(), mels_k_c.tolist()))
    ])
    loc_r = np.asarray([
        np.sum([w * psi_c_nk[key_to_row[k_v]] for k_v, w in zip(rk, rm) if w != 0.0]) / psi_c_nk[ri]
        for ri, (rk, rm) in enumerate(zip((((xp_k_r[..., 8:].astype(np.int64) @ w_bits) << 8) | (xp_k_r[..., :8].astype(np.int64) @ w_bits)).tolist(), mels_k_r.tolist()))
    ])
    assert float(np.max(np.abs(loc_c - loc_r))) < 1e-12, f"n(k) conserving mismatch: {np.max(np.abs(loc_c - loc_r))}"
    assert abs(nk_sum - float(n_up + n_dn)) < 1e-11, f"n(k) sum rule mismatch: {nk_sum} vs {n_up + n_dn}"

    # Verify N(q) FFT matches exact FullSumState probabilities
    weights_prob = np.abs(psi_c_ed) ** 2
    all_occ = all_x.astype(np.float64)
    n_tot_all = all_occ[:, :8] + all_occ[:, 8:]
    n_fluct_all = (n_tot_all - np.mean(n_tot_all, axis=1, keepdims=True)).reshape(-1, 2, 4)
    nq_exact = np.sum(weights_prob[ed_idx, None, None] * (np.abs(np.fft.fft2(n_fluct_all)) ** 2) / 8.0, axis=0)
    idx_rep = rng_np.choice(len(all_x), size=20000, p=weights_prob[ed_idx] / np.sum(weights_prob[ed_idx]))
    nq_dict = compute_charge_structure_factor(all_x[idx_rep], 2, 4)
    assert abs(nq_dict["n_pi_pi"] - float(nq_exact[1, 2])) < 0.03

    # 2b. Verify exact Wick subtraction P_dd(r) - P_dd^disc(r) == 0 on a pure Slater determinant.
    # On 2x4, (2up, 2dn) fills the non-degenerate closed shell {k=(0,0), (pi,0)}, keeping G translation-invariant.
    lat_w = build_square_torus(2, 4)
    h_w = build_hubbard_hilbert(lat_w, 2, 2)
    slater_pure = SlaterJastrow(
        lattice=lat_w,
        n_dn=2,
        n_up=2,
        t=1.0,
        t_prime=-0.2,
        orbital_noise_scale=0.0,
        init_gutzwiller=0.0,
        param_dtype=jnp.float64,
        complex_dtype=jnp.complex128,
    )
    vars_sl = slater_pure.init(jax.random.PRNGKey(1), h_w.random_state(jax.random.PRNGKey(2), (2,)))
    fs_sl = nk.vqs.FullSumState(h_w, slater_pure, chunk_size=256, seed=1)
    fs_sl.variables = vars_sl

    test_disps = [(1, 0, 1.0), (1, 1, float(np.sqrt(2.0))), (0, 2, 2.0), (1, 2, float(np.sqrt(5.0)))]
    offsets_needed = required_dwave_greens_offsets(test_disps, 2, 4)
    g_vals: dict[tuple[int, int], float] = {}
    for ox, oy in offsets_needed:
        g_op = build_onebody_greens_operator(h_w, lat_w, ox, oy, conserving=False)
        g_vals[(ox, oy)] = float(np.real(fs_sl.expect(g_op).mean))
    max_wick_err = 0.0
    for dx_w, dy_w, _ in test_disps:
        p_exact = float(np.real(fs_sl.expect(build_dwave_pair_correlation_operator(h_w, lat_w, dx_w, dy_w, conserving=False)).mean))
        p_disc, _ = compute_dwave_disconnected_wick(dx_w, dy_w, 2, 4, g_vals)
        max_wick_err = max(max_wick_err, abs(p_exact - p_disc))
    assert max_wick_err < 1e-12, f"Slater Wick cancellation failed: max_err={max_wick_err}"
    print(f"[Wick Cancellation] Pure Slater max|P_dd - P_dd_disc|={max_wick_err:.3e}", flush=True)

    # 3. Verify cross-lattice transfer (8x8 -> 8x8 exact, 8x8 -> 12x12 & 12x12 -> 16x16 norm preservation)
    lat_8 = build_square_torus(8, 8)
    lat_12 = build_square_torus(12, 12)
    lat_16 = build_square_torus(16, 16)
    h8 = build_hubbard_hilbert(lat_8, 28, 28)
    h12 = build_hubbard_hilbert(lat_12, 63, 63)
    h16 = build_hubbard_hilbert(lat_16, 112, 112)
    m8 = PeriodicRelPairTransformer(lattice=lat_8, n_dn=28, n_up=28, d_model=64, n_layers=3, n_heads=4, n_det=4, n_pair_channels=8)
    m12 = PeriodicRelPairTransformer(lattice=lat_12, n_dn=63, n_up=63, d_model=64, n_layers=3, n_heads=4, n_det=4, n_pair_channels=8)
    m16 = PeriodicRelPairTransformer(lattice=lat_16, n_dn=112, n_up=112, d_model=64, n_layers=3, n_heads=4, n_det=4, n_pair_channels=8)

    x8 = h8.random_state(jax.random.PRNGKey(1), (2,))
    x12 = h12.random_state(jax.random.PRNGKey(2), (2,))
    x16 = h16.random_state(jax.random.PRNGKey(3), (2,))
    v8 = m8.init(jax.random.PRNGKey(5), x8)
    v12_tpl = m12.init(jax.random.PRNGKey(6), x12)
    v16_tpl = m16.init(jax.random.PRNGKey(7), x16)

    v8_rt = transfer_relpair_variables(v8, lat_8, lat_8, dst_template_variables=v8)
    rt_diff = float(jnp.max(jnp.abs(m8.apply(v8_rt, x8) - m8.apply(v8, x8))))
    assert rt_diff == 0.0, f"8x8->8x8 roundtrip diff={rt_diff}"

    v12_tx = transfer_relpair_variables(v8, lat_8, lat_12, dst_template_variables=v12_tpl)
    v16_tx = transfer_relpair_variables(v12_tx, lat_12, lat_16, dst_template_variables=v16_tpl)
    g12, _ = m12.apply(v12_tx, x12, method=m12.compute_pairing_components)
    g16, _ = m16.apply(v16_tx, x16, method=m16.compute_pairing_components)
    assert np.all(np.isfinite(np.asarray(g12))) and np.all(np.isfinite(np.asarray(g16)))
    frob12 = float(jnp.linalg.norm(g12[0, 0]))
    frob16 = float(jnp.linalg.norm(g16[0, 0]))
    assert abs(frob12 - np.sqrt(63.0)) < 1e-4 and abs(frob16 - np.sqrt(112.0)) < 1e-4

    print(
        f"[Exact Checks PASSED] twisted_H_err={max_tw_err:.2e} | <H(flux)>_NK={e_nk_c.real:.10f} | "
        f"swap=({err_up:.2e},{err_dn:.2e}) | sum n(k)={nk_sum:.10f} | "
        f"transfer 8x8->12x12->16x16 frob=({frob12:.4f}/{np.sqrt(63):.4f}, {frob16:.4f}/{np.sqrt(112):.4f})"
    )


def verify_vmc_twist_gpu(*, only_case: str | None = None) -> None:
    os.environ["NETKET_ENABLE_X64"] = "0"
    jax.config.update("jax_enable_x64", False)

    lattice = build_square_torus(2, 4)
    graph = build_sampler_graph(lattice)
    t0_all = time.perf_counter()

    cases = [("doped_3up3dn", 3, 3), ("mott_4up4dn", 4, 4)]
    if only_case is not None:
        cases = [c for c in cases if c[0] == only_case]

    for label, n_up, n_dn in cases:
        hilbert = build_hubbard_hilbert(lattice, n_up, n_dn)
        flux = (0.0, 0.35)
        ed0 = solve_twisted_hubbard_ed(lattice, n_up, n_dn, flux=(0.0, 0.0), dense_max_dim=0)
        ed_phi = solve_twisted_hubbard_ed(lattice, n_up, n_dn, flux=flux, dense_max_dim=0)
        ds_ed = (lattice.ly / lattice.lx) * 2.0 * (ed_phi.e0 - ed0.e0) / (flux[1] ** 2)

        model = PeriodicComplexRelPairTransformer(
            lattice=lattice,
            n_dn=n_dn,
            n_up=n_up,
            d_model=32,
            n_layers=3,
            n_heads=4,
            mlp_ratio=2,
            n_det=4,
            n_pair_channels=8,
            param_dtype=jnp.float32,
            complex_dtype=jnp.complex64,
        )
        energies = {}
        base_vars = None
        for phi_val in (0.0, flux[1]):
            ha = build_twisted_hubbard_operator(
                hilbert, lattice, t=1.0, t_prime=-0.2, u=8.0, flux=(0.0, phi_val), conserving=True
            )
            sampler = nk.sampler.MetropolisFermionHop(
                hilbert=hilbert, graph=graph, spin_symmetric=True, n_chains=16, sweep_size=16
            )
            vs = nk.vqs.MCState(sampler, model, n_samples=1024, n_discard_per_chain=32, chunk_size=256, seed=19)
            if phi_val > 0.0 and base_vars is not None:
                vs.variables = base_vars
                lr_s = 0.015
            else:
                lr_s = 0.025
            opt = build_clip_first_optimizer(
                optax.cosine_decay_schedule(lr_s, 35, 0.1), 10.0
            )
            drv = nk.driver.VMC_SR(
                ha,
                opt,
                diag_shift=1e-3,
                linear_solver=nk.optimizer.solver.cholesky_with_fallback,
                variational_state=vs,
                chunk_size_bwd=128,
                mode="real",
                use_ntk=True,
                on_the_fly=True,
            )
            t_run = time.perf_counter()

            class _StepCb(nk.callbacks.AbstractCallback):
                def on_step_end(self, step: int, log_data: dict, d) -> None:
                    if step == 0 or (step + 1) == 35:
                        st = log_data[d._loss_name]
                        print(
                            f"  [{label} phi={phi_val:.2f}] step {step+1:2d}/35 | "
                            f"E={float(np.real(st.mean)):.5f}+/-{float(st.error_of_mean):.5f} | "
                            f"t={time.perf_counter()-t_run:.1f}s",
                            flush=True,
                        )

            drv.run(n_iter=35, callback=[nk.callbacks.InvalidLossStopping(), _StepCb()], show_progress=False)
            if phi_val == 0.0:
                base_vars = vs.variables
            vs.n_samples = 4096
            stats = vs.expect(ha)
            energies[phi_val] = (float(np.real(stats.mean)), float(stats.error_of_mean))

        e0_v, err0 = energies[0.0]
        ep_v, errp = energies[flux[1]]
        ds_vmc = (lattice.ly / lattice.lx) * 2.0 * (ep_v - e0_v) / (flux[1] ** 2)
        ds_err = (lattice.ly / lattice.lx) * 2.0 * np.hypot(err0, errp) / (flux[1] ** 2)
        print(
            f"[VMC Twist {label}] E(0)={e0_v:.5f}+/-{err0:.5f} (ED={ed0.e0:.5f}) | "
            f"E({flux[1]})={ep_v:.5f}+/-{errp:.5f} (ED={ed_phi.e0:.5f}) | "
            f"Ds_VMC={ds_vmc:.4f}+/-{ds_err:.4f} (ED={ds_ed:.4f})",
            flush=True,
        )
    print(f"VMC twist gate finished in {time.perf_counter() - t0_all:.1f}s", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=["exact", "vmc"], required=True)
    parser.add_argument("--case", default=None)
    args = parser.parse_args()
    if args.suite == "exact":
        verify_exact_cpu()
    else:
        verify_vmc_twist_gpu(only_case=args.case)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
