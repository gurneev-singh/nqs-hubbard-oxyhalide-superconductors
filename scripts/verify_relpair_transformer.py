"""Verify PeriodicRelPairTransformer exact antisymmetry, translation covariance, 2x4 ED Gate 1 & Gate 2."""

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
from nqs_hubbard.models import PeriodicRelPairTransformer
from nqs_hubbard.optimizers import (
    build_clip_first_optimizer,
    pairing_submodule_norms,
    tree_l2_norm,
)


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


def verify_2x4_gates(*, n_det: int = 4, gate1_only: bool = False, gate2_only: bool = False) -> None:
    lattice = build_square_torus(2, 4)
    n_up, n_dn = 3, 3
    hilbert = build_hubbard_hilbert(lattice, n_up, n_dn)

    if not gate2_only:
        os.environ["NETKET_ENABLE_X64"] = "1"
        jax.config.update("jax_enable_x64", True)
        ha_fop = build_hubbard_operator(
            hilbert, lattice, t=1.0, t_prime=-0.2, u=8.0, conserving=False
        )
        model = PeriodicRelPairTransformer(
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
            n_pair_channels=8,
            param_dtype=jnp.float64,
            complex_dtype=jnp.complex128,
        )

        # Gate 1a: Exact antisymmetry, distinct g_rel slices, and exact translation covariance
        x_probe = hilbert.random_state(jax.random.PRNGKey(11), (8,))
        vars_init = model.init(jax.random.PRNGKey(23), x_probe)
        if n_det > 1:
            g_rel = vars_init["params"]["g_rel"]
            pair_diffs = [
                float(jnp.linalg.norm(g_rel[i] - g_rel[j]))
                for i in range(n_det)
                for j in range(i + 1, n_det)
            ]
            assert min(pair_diffs) > 1e-4, f"g_rel determinants collapsed: min diff={min(pair_diffs)}"
            print(f"[RelPair Gate 1a] n_det={n_det} distinct g_rel min||diff||={min(pair_diffs):.3e}")

        x_np = np.asarray(x_probe)
        x_roll = np.concatenate(
            [
                np.roll(x_np[:, :8].reshape(-1, 2, 4), (1, 1), axis=(1, 2)).reshape(-1, 8),
                np.roll(x_np[:, 8:].reshape(-1, 2, 4), (1, 1), axis=(1, 2)).reshape(-1, 8),
            ],
            axis=-1,
        )
        lp0 = np.asarray(model.apply(vars_init, x_probe))
        lp1 = np.asarray(model.apply(vars_init, jnp.asarray(x_roll)))
        trans_amp_err = float(np.max(np.abs(np.real(lp1 - lp0))))
        print(f"[RelPair Gate 1a] translation max|d log|psi||={trans_amp_err:.3e}")
        assert trans_amp_err < 1e-12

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
        print(f"[RelPair Gate 1a] swap rel_err: up={err_up:.3e}, dn={err_dn:.3e}")
        assert err_up < 1e-12 and err_dn < 1e-12

        # Gate 1b: FullSumState exact <H> and H|psi> comparison against ED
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
            f"[RelPair Gate 1b] n_params={fs.n_parameters} | <H>_NK={e_nk:.12f}, <H>_ED={e_ed:.12f}, "
            f"|diff|={abs(e_nk - e_ed):.3e}, max|H*psi diff|={max_hpsi_diff:.3e}"
        )
        assert abs(e_nk - e_ed) < 1e-11
        assert max_hpsi_diff < 1e-11

        if gate1_only:
            print(f"RELPAIR 2x4 GATE 1 (n_det={n_det}, float64) PASSED")
            return

    # Gate 2: VMC_SR convergence vs ED ground state (-4.940229225) in float32
    os.environ["NETKET_ENABLE_X64"] = "0"
    jax.config.update("jax_enable_x64", False)
    model_f32 = PeriodicRelPairTransformer(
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
        n_pair_channels=8,
        param_dtype=jnp.float32,
        complex_dtype=jnp.complex64,
    )
    ed_res = solve_hubbard_ed(lattice, n_up, n_dn, t=1.0, t_prime=-0.2, u=8.0)
    ha_opt = build_hubbard_operator(hilbert, lattice, t=1.0, t_prime=-0.2, u=8.0, conserving=True)
    sampler = nk.sampler.MetropolisFermionHop(
        hilbert, graph=build_sampler_graph(lattice), spin_symmetric=True, n_chains=16, sweep_size=16
    )
    vs = nk.vqs.MCState(sampler, model_f32, n_samples=1024, n_discard_per_chain=64, chunk_size=256, seed=7)
    lr_sched = optax.cosine_decay_schedule(init_value=0.03, decay_steps=100, alpha=0.1)
    shift_sched = optax.linear_schedule(init_value=1e-2, end_value=2e-3, transition_steps=100)
    opt = build_clip_first_optimizer(lr_sched, 10.0)
    drv = nk.driver.VMC_SR(
        ha_opt,
        opt,
        diag_shift=shift_sched,
        momentum=None,
        linear_solver=nk.optimizer.solver.cholesky_with_fallback,
        variational_state=vs,
        chunk_size_bwd=256,
        mode="real",
        use_ntk=True,
        on_the_fly=True,
    )
    t0 = time.perf_counter()

    class LogCb(nk.callbacks.AbstractCallback):
        def on_step_end(self, step: int, log_data: dict, d) -> None:
            if (step + 1) % 25 == 0 or step == 0:
                st = log_data[d._loss_name]
                em = float(np.real(st.mean))
                rel = abs(em - ed_res.e0) / abs(ed_res.e0) * 100.0
                dn = pairing_submodule_norms(d._dp)
                print(
                    f"  step {step+1:3d}/100 | E={em:.5f} +/- {float(st.error_of_mean):.5f} (ED={ed_res.e0:.5f}, err={rel:.2f}%) | "
                    f"||dp||={tree_l2_norm(d._dp):.2f} (g={dn['g_rel' if 'g_rel' in dn else 'g0']:.2f},p={dn['proj']:.2f},t={dn['trans']:.2f})",
                    flush=True,
                )

    drv.run(n_iter=100, out=None, callback=[nk.callbacks.InvalidLossStopping(), LogCb()], show_progress=False)
    vs_eval = nk.vqs.MCState(sampler, model_f32, n_samples=4096, n_discard_per_chain=128, chunk_size=256, seed=19)
    vs_eval.variables = vs.variables
    mc_stats = vs_eval.expect(ha_opt)
    print(
        f"[RelPair 2x4 Gate 2 Final 4096] ED={ed_res.e0:.6f} | "
        f"MC={float(np.real(mc_stats.mean)):.6f} +/- {float(mc_stats.error_of_mean):.6f} | elapsed={time.perf_counter()-t0:.1f}s"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify PeriodicRelPairTransformer gates")
    parser.add_argument("--n-det", type=int, default=4)
    parser.add_argument("--gate1-only", action="store_true")
    parser.add_argument("--gate2-only", action="store_true")
    args = parser.parse_args()
    verify_2x4_gates(n_det=args.n_det, gate1_only=args.gate1_only, gate2_only=args.gate2_only)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
