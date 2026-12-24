"""Verify PeriodicTransformerPairing exact swap antisymmetry, 2x4 FullSumState Gate 1, and 2x4 VMC Gate 2."""

from __future__ import annotations

import argparse
import os
import time

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", ".75")

import jax
import jax.numpy as jnp
import netket as nk
import numpy as np
import optax

from nqs_hubbard.ed import build_hubbard_sparse_matrix, solve_hubbard_ed, spin_sector_masks
from nqs_hubbard.hamiltonian import (
    build_hubbard_hilbert,
    build_hubbard_operator,
    build_sampler_graph,
)
from nqs_hubbard.lattice import build_square_torus
from nqs_hubbard.models import PeriodicTransformerPairing
from nqs_hubbard.optimizers import ClipConsistentSPRINGCallback, build_clip_first_optimizer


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


def verify_2x4_gates(*, n_det: int = 4, gate1_only: bool = False) -> None:
    os.environ["NETKET_ENABLE_X64"] = "1"
    jax.config.update("jax_enable_x64", True)

    lattice = build_square_torus(2, 4)
    n_up, n_dn = 3, 3
    hilbert = build_hubbard_hilbert(lattice, n_up, n_dn)
    ha_fop = build_hubbard_operator(
        hilbert, lattice, t=1.0, t_prime=-0.2, u=8.0, conserving=False
    )

    model = PeriodicTransformerPairing(
        lattice=lattice,
        n_dn=n_dn,
        n_up=n_up,
        t=1.0,
        t_prime=-0.2,
        d_model=32,
        n_layers=3,
        n_heads=4,
        mlp_ratio=2,
        n_det=n_det,
        pair_rank=8,
        orbital_init="free",
        param_dtype=jnp.float64,
        complex_dtype=jnp.complex128,
    )

    # Gate 1a: Exact antisymmetry under BOTH spin-up AND spin-down index swaps + distinct G0 slices
    x_probe = hilbert.random_state(jax.random.PRNGKey(11), (8,))
    vars_init = model.init(jax.random.PRNGKey(23), x_probe)
    if n_det > 1:
        g0 = vars_init["params"]["g0"]
        pair_diffs = [
            float(jnp.linalg.norm(g0[i] - g0[j]))
            for i in range(n_det)
            for j in range(i + 1, n_det)
        ]
        assert min(pair_diffs) > 1e-4, f"G0 determinants collapsed: min diff={min(pair_diffs)}"
        print(f"[Transformer Gate 1a] n_det={n_det} distinct G0 min||diff||={min(pair_diffs):.3e}")

    idx_dn = jax.vmap(lambda r: jnp.nonzero(r, size=n_dn)[0])(x_probe[:, :8])
    idx_up = jax.vmap(lambda r: jnp.nonzero(r, size=n_up)[0])(x_probe[:, 8:])
    psi_orig = jnp.exp(model.apply(vars_init, x_probe, idx_dn, idx_up, method=model.eval_with_indices))
    psi_swap_up = jnp.exp(
        model.apply(
            vars_init, x_probe, idx_dn, idx_up.at[:, [0, 2]].set(idx_up[:, [2, 0]]), method=model.eval_with_indices
        )
    )
    psi_swap_dn = jnp.exp(
        model.apply(
            vars_init, x_probe, idx_dn.at[:, [0, 1]].set(idx_dn[:, [1, 0]]), idx_up, method=model.eval_with_indices
        )
    )
    err_up = float(jnp.max(jnp.abs(psi_swap_up + psi_orig) / jnp.abs(psi_orig)))
    err_dn = float(jnp.max(jnp.abs(psi_swap_dn + psi_orig) / jnp.abs(psi_orig)))
    print(f"[Transformer Gate 1a] swap rel_err: up={err_up:.3e}, dn={err_dn:.3e}")
    assert err_up < 1e-12 and err_dn < 1e-12

    # Gate 1b: FullSumState exact <H> and H|psi> comparison against independent ED matrix (n_up=3, n_dn=3)
    fs = nk.vqs.FullSumState(hilbert, model, chunk_size=256, seed=23)
    fs.variables = vars_init
    all_x = np.asarray(hilbert.all_states())

    def eval_chunked(states: np.ndarray, chunk: int = 256) -> np.ndarray:
        outs = [np.asarray(fs.log_value(states[i : i + chunk])) for i in range(0, len(states), chunk)]
        return np.concatenate(outs, axis=0)

    log_psi_all = eval_chunked(all_x)
    assert not np.any(np.isnan(log_psi_all)), "NaN in log_psi!"
    raw_psi = np.exp(log_psi_all)
    psi_norm = float(np.linalg.norm(raw_psi))
    psi_nk = raw_psi / psi_norm

    xp, mels = ha_fop.get_conn_padded(all_x)
    log_xp = eval_chunked(xp.reshape(-1, xp.shape[-1])).reshape(xp.shape[:2])
    hpsi_nk = np.sum(np.where(mels != 0.0, mels * np.exp(log_xp) / psi_norm, 0.0), axis=-1)

    h_ed = build_hubbard_sparse_matrix(lattice, n_up, n_dn, t=1.0, t_prime=-0.2, u=8.0)
    ed_idx = _states_to_ed_indices(all_x, lattice.n_sites, n_up, n_dn)
    psi_ed = np.empty_like(psi_nk)
    psi_ed[ed_idx] = psi_nk
    hpsi_ed = (h_ed @ psi_ed)[ed_idx]

    e_nk = float(np.real(fs.expect(ha_fop).mean))
    e_ed = float(np.real(np.vdot(psi_ed, h_ed @ psi_ed)))
    max_hpsi_diff = float(np.max(np.abs(hpsi_nk - hpsi_ed)))
    print(
        f"[Transformer Gate 1b] n_params={fs.n_parameters} | <H>_NK={e_nk:.12f}, <H>_ED={e_ed:.12f}, "
        f"|diff|={abs(e_nk - e_ed):.3e}, max|H*psi diff|={max_hpsi_diff:.3e}"
    )
    assert abs(e_nk - e_ed) < 1e-11
    assert max_hpsi_diff < 1e-11

    if gate1_only:
        print(f"TRANSFORMER 2x4 GATE 1 (n_det={n_det}, float64) PASSED")
        return

    # Gate 2: VMC_SR convergence vs ED ground state (-4.940229225)
    ed_res = solve_hubbard_ed(lattice, n_up, n_dn, t=1.0, t_prime=-0.2, u=8.0)
    ha_opt = build_hubbard_operator(hilbert, lattice, t=1.0, t_prime=-0.2, u=8.0, conserving=True)
    sampler = nk.sampler.MetropolisFermionHop(
        hilbert, graph=build_sampler_graph(lattice), spin_symmetric=True, n_chains=16, sweep_size=16
    )
    vs = nk.vqs.MCState(sampler, model, n_samples=1024, n_discard_per_chain=64, chunk_size=256, seed=7)
    lr_sched = optax.cosine_decay_schedule(init_value=0.04, decay_steps=120, alpha=0.1)
    shift_sched = optax.linear_schedule(init_value=2e-2, end_value=1e-3, transition_steps=120)
    max_dp_norm = 5.0
    opt = build_clip_first_optimizer(lr_sched, max_dp_norm)
    drv = nk.driver.VMC_SR(
        ha_opt,
        opt,
        diag_shift=shift_sched,
        momentum=0.8,
        linear_solver=nk.optimizer.solver.cholesky_with_fallback,
        variational_state=vs,
        chunk_size_bwd=256,
        mode="real",
        use_ntk=True,
        on_the_fly=True,
    )
    t0 = time.perf_counter()
    drv.run(
        n_iter=120,
        out=None,
        callback=[ClipConsistentSPRINGCallback(max_dp_norm=max_dp_norm)],
        show_progress=False,
    )
    fs_eval = nk.vqs.FullSumState(hilbert, model, chunk_size=512, seed=7)
    fs_eval.variables = vs.variables
    e_exact = float(np.real(fs_eval.expect(ha_fop).mean))
    vs.n_samples = 4096
    mc_stats = vs.expect(ha_opt)
    print(
        f"[Transformer Gate 2] exact={e_exact:.6f} vs ED={ed_res.e0:.6f} "
        f"(err={(e_exact - ed_res.e0):.4f} t) | "
        f"MC={float(np.real(mc_stats.mean)):.6f} +/- {float(mc_stats.error_of_mean):.6f} | "
        f"elapsed={time.perf_counter()-t0:.1f}s"
    )


def verify_8x8_init_cpu() -> None:
    os.environ["NETKET_ENABLE_X64"] = "0"
    jax.config.update("jax_enable_x64", False)
    lat = build_square_torus(8, 8)
    hi = build_hubbard_hilbert(lat, 28, 28)
    model = PeriodicTransformerPairing(
        lattice=lat,
        n_dn=28,
        n_up=28,
        d_model=64,
        n_layers=3,
        n_heads=4,
        mlp_ratio=2,
        n_det=4,
        pair_rank=32,
        orbital_init="uhf_stripe",
        uhf_u_eff=3.5,
        param_dtype=jnp.float32,
        complex_dtype=jnp.complex64,
    )
    x = hi.random_state(jax.random.PRNGKey(0), (128,))
    v = model.init(jax.random.PRNGKey(42), x[:4])
    n_params = sum(int(p.size) for p in jax.tree_util.tree_leaves(v["params"]))
    g0 = np.asarray(v["params"]["g0"])
    spin_asym = float(np.max(np.abs(g0[0] - g0[0].T)))
    idx_dn = jax.vmap(lambda r: jnp.nonzero(r, size=28)[0])(x[:, :64])
    idx_up = jax.vmap(lambda r: jnp.nonzero(r, size=28)[0])(x[:, 64:])
    g_bf, _ = model.apply(v, x, method=model.compute_pairing_components)
    signs_k, logabs_k = jax.vmap(
        lambda gs, iu, idn: jax.vmap(lambda g: jnp.linalg.slogdet(g[iu[:, None], idn[None, :]]))(gs)
    )(g_bf, idx_up, idx_dn)
    logk = np.asarray(logabs_k)
    w = np.exp(logk - logk.max(axis=-1, keepdims=True))
    w /= w.sum(axis=-1, keepdims=True)
    dom = np.bincount(np.argmax(w, axis=-1), minlength=4)

    psi_o = jnp.exp(model.apply(v, x[:4], idx_dn[:4], idx_up[:4], method=model.eval_with_indices))
    psi_su = jnp.exp(
        model.apply(v, x[:4], idx_dn[:4], idx_up[:4].at[:, [0, 7]].set(idx_up[:4, [7, 0]]), method=model.eval_with_indices)
    )
    psi_sd = jnp.exp(
        model.apply(v, x[:4], idx_dn[:4].at[:, [2, 9]].set(idx_dn[:4, [9, 2]]), idx_up[:4], method=model.eval_with_indices)
    )
    err_u = float(jnp.max(jnp.abs(psi_su + psi_o) / jnp.abs(psi_o)))
    err_d = float(jnp.max(jnp.abs(psi_sd + psi_o) / jnp.abs(psi_o)))
    print(
        f"[Transformer 8x8 Init] n_params={n_params} | max|g0-g0.T|={spin_asym:.4f} | "
        f"det_weights={np.round(w.mean(axis=0), 4).tolist()} (argmax={dom.tolist()}) | "
        f"swap_err: up={err_u:.3e}, dn={err_d:.3e}",
        flush=True,
    )
    assert err_u < 1e-4 and err_d < 1e-4
    assert spin_asym > 0.1 and np.all(w.mean(axis=0) > 0.05)


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify PeriodicTransformerPairing gates")
    parser.add_argument("--n-det", type=int, default=4)
    parser.add_argument("--gate1-only", action="store_true")
    parser.add_argument("--check-8x8-init", action="store_true")
    parser.add_argument("--skip-2x4", action="store_true")
    args = parser.parse_args()

    if not args.skip_2x4:
        verify_2x4_gates(n_det=args.n_det, gate1_only=args.gate1_only)
    if args.check_8x8_init:
        verify_8x8_init_cpu()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
