"""Local 8x8 sanity gate for PeriodicTransformerPairing (UHF stripe n_det=4, MinSR mom=0.0)."""

from __future__ import annotations

import argparse
import os
import time

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", ".85")
os.environ["NETKET_ENABLE_X64"] = "0"

import jax
import jax.numpy as jnp
import netket as nk
import numpy as np
import optax

from nqs_hubbard.hamiltonian import (
    build_hubbard_hilbert,
    build_hubbard_operator,
    build_sampler_graph,
)
from nqs_hubbard.lattice import assert_full_coordination, build_square_torus
from nqs_hubbard.models import PeriodicRelPairTransformer, PeriodicTransformerPairing
from nqs_hubbard.optimizers import (
    ClipConsistentSPRINGCallback,
    build_clip_first_optimizer,
    pairing_submodule_norms,
    tree_l2_norm,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="8x8 PeriodicTransformerPairing local pass gate")
    parser.add_argument("--steps", type=int, default=25)
    parser.add_argument("--n-samples", type=int, default=1024)
    parser.add_argument("--eval-samples", type=int, default=2048)
    parser.add_argument("--chunk-size", type=int, default=128)
    parser.add_argument("--chunk-size-bwd", type=int, default=64)
    parser.add_argument("--lr-start", type=float, default=0.03)
    parser.add_argument("--lr-end", type=float, default=0.01)
    parser.add_argument("--shift-start", type=float, default=1e-2)
    parser.add_argument("--shift-end", type=float, default=3e-3)
    parser.add_argument(
        "--arch",
        default="transformer_pairing",
        choices=["transformer_pairing", "relpair_transformer"],
    )
    parser.add_argument("--n-det", type=int, default=4)
    parser.add_argument("--n-pair-channels", type=int, default=8)
    parser.add_argument("--backflow-scale", type=float, default=0.50)
    parser.add_argument("--momentum", type=float, default=0.0)
    parser.add_argument("--max-dp-norm", type=float, default=10.0)
    args = parser.parse_args()

    assert jax.config.jax_enable_x64 is False
    assert jax.default_backend() == "gpu"

    lattice = build_square_torus(8, 8)
    assert_full_coordination(lattice)
    n_up, n_dn = 28, 28
    hilbert = build_hubbard_hilbert(lattice, n_up, n_dn)
    ha = build_hubbard_operator(hilbert, lattice, t=1.0, t_prime=-0.2, u=8.0, conserving=True)

    if args.arch == "relpair_transformer":
        model = PeriodicRelPairTransformer(
            lattice=lattice,
            n_dn=n_dn,
            n_up=n_up,
            t=1.0,
            t_prime=-0.2,
            d_model=64,
            n_layers=3,
            n_heads=4,
            mlp_ratio=2,
            n_det=args.n_det,
            n_pair_channels=args.n_pair_channels,
            backflow_scale=args.backflow_scale,
            param_dtype=jnp.float32,
            complex_dtype=jnp.complex64,
        )
    else:
        # Explicitly lock 8x8 open-shell defaults: uhf_stripe + n_det=4
        model = PeriodicTransformerPairing(
            lattice=lattice,
            n_dn=n_dn,
            n_up=n_up,
            t=1.0,
            t_prime=-0.2,
            d_model=64,
            n_layers=3,
            n_heads=4,
            mlp_ratio=2,
            n_det=4,
            pair_rank=32,
            backflow_scale=args.backflow_scale,
            orbital_init="uhf_stripe",
            uhf_u_eff=3.5,
            param_dtype=jnp.float32,
            complex_dtype=jnp.complex64,
        )
        assert model.orbital_init == "uhf_stripe" and model.n_det == 4

    sampler = nk.sampler.MetropolisFermionHop(
        hilbert, graph=build_sampler_graph(lattice), spin_symmetric=True, n_chains=16, sweep_size=64
    )
    vs = nk.vqs.MCState(
        sampler,
        model,
        n_samples=args.n_samples,
        n_discard_per_chain=32,
        chunk_size=args.chunk_size,
        seed=7,
    )

    x_p = hilbert.random_state(jax.random.PRNGKey(1), (4,))
    idx_dn = jax.vmap(lambda r: jnp.nonzero(r, size=n_dn)[0])(x_p[:, :64])
    idx_up = jax.vmap(lambda r: jnp.nonzero(r, size=n_up)[0])(x_p[:, 64:])
    psi_o = jnp.exp(model.apply(vs.variables, x_p, idx_dn, idx_up, method=model.eval_with_indices))
    psi_su = jnp.exp(
        model.apply(
            vs.variables,
            x_p,
            idx_dn,
            idx_up.at[:, [0, 7]].set(idx_up[:, [7, 0]]),
            method=model.eval_with_indices,
        )
    )
    psi_sd = jnp.exp(
        model.apply(
            vs.variables,
            x_p,
            idx_dn.at[:, [2, 9]].set(idx_dn[:, [9, 2]]),
            idx_up,
            method=model.eval_with_indices,
        )
    )
    rel_u = jnp.abs(psi_su + psi_o) / jnp.maximum(jnp.abs(psi_o), 1e-30)
    rel_d = jnp.abs(psi_sd + psi_o) / jnp.maximum(jnp.abs(psi_o), 1e-30)
    err_u = float(jnp.max(rel_u))
    err_d = float(jnp.max(rel_d))
    med_u = float(jnp.median(rel_u))
    med_d = float(jnp.median(rel_d))
    if args.arch == "relpair_transformer":
        x_np = np.asarray(x_p)
        x_roll = np.concatenate(
            [
                np.roll(x_np[:, :64].reshape(-1, 8, 8), (1, 2), axis=(1, 2)).reshape(-1, 64),
                np.roll(x_np[:, 64:].reshape(-1, 8, 8), (1, 2), axis=(1, 2)).reshape(-1, 64),
            ],
            axis=-1,
        )
        lp0 = np.asarray(model.apply(vs.variables, x_p))
        lp1 = np.asarray(model.apply(vs.variables, jnp.asarray(x_roll)))
        trans_err = float(np.max(np.abs(np.real(lp1 - lp0))))
        print(
            f"[8x8 RelPair Gate] n_params={vs.n_parameters} | n_det={model.n_det} | channels={model.n_pair_channels} | "
            f"trans_err={trans_err:.2e} | swap_max=({err_u:.2e}, {err_d:.2e}) swap_med=({med_u:.2e}, {med_d:.2e}) | "
            f"chunk=({args.chunk_size},{args.chunk_size_bwd})",
            flush=True,
        )
        assert err_u < 0.1 and err_d < 0.1 and med_u < 1e-3 and med_d < 1e-3 and trans_err < 1e-4
    else:
        g0 = np.asarray(vs.variables["params"]["g0"])
        spin_asym = float(np.max(np.abs(g0[0] - g0[0].T)))
        print(
            f"[8x8 Transformer-Pairing Gate] n_params={vs.n_parameters} | orbital_init={model.orbital_init} | "
            f"n_det={model.n_det} | max|g0-g0.T|={spin_asym:.4f} | swap_max=({err_u:.2e}, {err_d:.2e}) "
            f"swap_med=({med_u:.2e}, {med_d:.2e}) | chunk=({args.chunk_size},{args.chunk_size_bwd})",
            flush=True,
        )
        assert err_u < 0.1 and err_d < 0.1 and med_u < 1e-3 and med_d < 1e-3 and spin_asym > 0.1

    lr_sched = optax.cosine_decay_schedule(
        init_value=args.lr_start, decay_steps=args.steps, alpha=args.lr_end / args.lr_start
    )
    shift_sched = optax.linear_schedule(
        init_value=args.shift_start, end_value=args.shift_end, transition_steps=args.steps
    )
    opt = build_clip_first_optimizer(lr_sched, args.max_dp_norm)
    mom_val = args.momentum if args.momentum > 0.0 else None
    driver = nk.driver.VMC_SR(
        ha,
        opt,
        diag_shift=shift_sched,
        momentum=mom_val,
        linear_solver=nk.optimizer.solver.cholesky_with_fallback,
        variational_state=vs,
        chunk_size_bwd=args.chunk_size_bwd,
        mode="real",
        use_ntk=True,
        on_the_fly=True,
    )

    t0 = time.perf_counter()
    cache = {
        "acc": float("nan"),
        "docc": float("nan"),
        "emin": float("nan"),
        "emax": float("nan"),
        "esig": float("nan"),
        "frms": float("nan"),
        "fstd": float("nan"),
    }

    class GateLogger(nk.callbacks.AbstractCallback):
        def before_parameter_update(self, step: int, log_data: dict, drv) -> None:
            if step == 0 or (step + 1) % 5 == 0 or (step + 1) == args.steps:
                acc_v = drv.state.sampler_state.acceptance
                cache["acc"] = float(acc_v) if acc_v is not None else float("nan")
                s_np = np.asarray(drv.state.samples)
                cache["docc"] = float(
                    np.mean(s_np[..., :64].astype(np.float64) * s_np[..., 64:].astype(np.float64))
                )
                el = np.real(np.asarray(drv.state.local_estimators(ha).data)).ravel() / 64.0
                cache["emin"] = float(np.min(el))
                cache["emax"] = float(np.max(el))
                cache["esig"] = float(np.std(el))
                s_probe = s_np.reshape(-1, s_np.shape[-1])[:128]
                bf_rms, bf_std = model.apply(
                    drv.state.variables, s_probe, method=model.compute_backflow_stats
                )
                cache["frms"] = float(bf_rms)
                cache["fstd"] = float(bf_std)

        def on_step_end(self, step: int, log_data: dict, drv) -> None:
            if step == 0 or (step + 1) % 5 == 0 or (step + 1) == args.steps:
                st = log_data[drv._loss_name]
                dn = pairing_submodule_norms(drv._dp)
                pn = pairing_submodule_norms(drv.state.parameters)
                dp_n = dn["total"]
                old_n = tree_l2_norm(drv._old_updates) if drv._old_updates is not None else 0.0
                lr_now = float(lr_sched(step))
                eff_dp = min(dp_n, args.max_dp_norm) if args.max_dp_norm > 0.0 else dp_n
                step_n = lr_now * eff_dp
                print(
                    f"  step {step+1:2d}/{args.steps} | E/N={float(np.real(st.mean))/64:.6f} +/- "
                    f"{float(st.error_of_mean)/64:.6f} | sig={cache['esig']:.4f} | R_hat={float(st.R_hat):.4f} | "
                    f"acc={cache['acc']:.3f} | D={cache['docc']:.4f} | E_loc=[{cache['emin']:.2f},{cache['emax']:.2f}] | "
                    f"f_rms={cache['frms']:.4f} | f_std={cache['fstd']:.4f} | "
                    f"||dp||={dp_n:.2f} (j={dn['jas']:.2f},nj={dn['njas']:.2f},g={dn['g0']:.2f},p={dn['proj']:.2f},t={dn['trans']:.2f}) | "
                    f"||p||=(j={pn['jas']:.2f},nj={pn['njas']:.2f},g={pn['g0']:.2f},p={pn['proj']:.2f},t={pn['trans']:.2f}) | "
                    f"||_old||={old_n:.2f} | |dth|={step_n:.4f} | t={time.perf_counter()-t0:.1f}s",
                    flush=True,
                )

    cbs = (
        [ClipConsistentSPRINGCallback(max_dp_norm=args.max_dp_norm), GateLogger()]
        if mom_val is not None
        else [GateLogger()]
    )
    driver.run(n_iter=args.steps, out=None, callback=cbs, show_progress=False)

    vs.n_samples = args.eval_samples
    vs.n_discard_per_chain = 64
    final_stats = vs.expect(ha)
    mem_stats = jax.local_devices()[0].memory_stats() or {}
    peak_mib = float(mem_stats.get("peak_bytes_in_use", 0)) / (1024.0 * 1024.0)
    print(
        f"[8x8 Gate Final {args.eval_samples}] E/N={float(np.real(final_stats.mean))/64:.6f} +/- "
        f"{float(final_stats.error_of_mean)/64:.6f} t | R_hat={float(final_stats.R_hat):.4f} | "
        f"peak_vram={peak_mib:.0f} MiB | elapsed={time.perf_counter()-t0:.1f}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
