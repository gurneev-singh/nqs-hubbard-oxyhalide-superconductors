"""Benchmark PeriodicTransformerPairing + ClipConsistentSPRING on 4x4 vs -0.7209 t floor."""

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
    parser = argparse.ArgumentParser(description="4x4 PeriodicTransformerPairing benchmark")
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--n-samples", type=int, default=1024)
    parser.add_argument("--n-layers", type=int, default=3)
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument(
        "--arch",
        default="transformer_pairing",
        choices=["transformer_pairing", "relpair_transformer"],
    )
    parser.add_argument("--n-det", type=int, default=2)
    parser.add_argument("--n-pair-channels", type=int, default=8)
    parser.add_argument("--orbital-init", default="free", choices=["free", "uhf_stripe"])
    parser.add_argument("--lr-start", type=float, default=0.02)
    parser.add_argument("--lr-end", type=float, default=0.002)
    parser.add_argument("--shift-start", type=float, default=5e-3)
    parser.add_argument("--shift-end", type=float, default=1e-3)
    parser.add_argument("--momentum", type=float, default=0.8)
    parser.add_argument("--max-dp-norm", type=float, default=5.0)
    parser.add_argument("--backflow-scale", type=float, default=0.50)
    parser.add_argument("--eval-samples", type=int, default=4096)
    args = parser.parse_args()

    assert jax.config.jax_enable_x64 is False
    assert jax.default_backend() == "gpu"

    lattice = build_square_torus(4, 4)
    assert_full_coordination(lattice)
    n_up, n_dn = 7, 7
    hilbert = build_hubbard_hilbert(lattice, n_up, n_dn)
    ha = build_hubbard_operator(hilbert, lattice, t=1.0, t_prime=-0.2, u=8.0, conserving=True)

    if args.arch == "relpair_transformer":
        model = PeriodicRelPairTransformer(
            lattice=lattice,
            n_dn=n_dn,
            n_up=n_up,
            t=1.0,
            t_prime=-0.2,
            d_model=args.d_model,
            n_layers=args.n_layers,
            n_heads=4,
            mlp_ratio=2,
            n_det=args.n_det,
            n_pair_channels=args.n_pair_channels,
            backflow_scale=args.backflow_scale,
            param_dtype=jnp.float32,
            complex_dtype=jnp.complex64,
        )
    else:
        model = PeriodicTransformerPairing(
            lattice=lattice,
            n_dn=n_dn,
            n_up=n_up,
            t=1.0,
            t_prime=-0.2,
            d_model=args.d_model,
            n_layers=args.n_layers,
            n_heads=4,
            mlp_ratio=2,
            n_det=args.n_det,
            pair_rank=16,
            backflow_scale=args.backflow_scale,
            orbital_init=args.orbital_init,
            uhf_u_eff=3.5,
            param_dtype=jnp.float32,
            complex_dtype=jnp.complex64,
        )
    sampler = nk.sampler.MetropolisFermionHop(
        hilbert, graph=build_sampler_graph(lattice), spin_symmetric=True, n_chains=16, sweep_size=32
    )
    vs = nk.vqs.MCState(
        sampler, model, n_samples=args.n_samples, n_discard_per_chain=64, chunk_size=256, seed=7
    )

    # Verify both up and down swap antisymmetry before running
    x_p = hilbert.random_state(jax.random.PRNGKey(1), (4,))
    idx_dn = jax.vmap(lambda r: jnp.nonzero(r, size=n_dn)[0])(x_p[:, :16])
    idx_up = jax.vmap(lambda r: jnp.nonzero(r, size=n_up)[0])(x_p[:, 16:])
    psi_o = jnp.exp(model.apply(vs.variables, x_p, idx_dn, idx_up, method=model.eval_with_indices))
    psi_su = jnp.exp(model.apply(vs.variables, x_p, idx_dn, idx_up.at[:, [0, 3]].set(idx_up[:, [3, 0]]), method=model.eval_with_indices))
    psi_sd = jnp.exp(model.apply(vs.variables, x_p, idx_dn.at[:, [1, 4]].set(idx_dn[:, [4, 1]]), idx_up, method=model.eval_with_indices))
    err_u = float(jnp.max(jnp.abs(psi_su + psi_o) / jnp.abs(psi_o)))
    err_d = float(jnp.max(jnp.abs(psi_sd + psi_o) / jnp.abs(psi_o)))
    assert err_u < 1e-3 and err_d < 1e-3
    print(
        f"[4x4 Transformer-Pairing] n_params={vs.n_parameters}, n_det={args.n_det}, "
        f"d_model={args.d_model}, layers={args.n_layers}, swap=({err_u:.2e}, {err_d:.2e})",
        flush=True,
    )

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
        chunk_size_bwd=256,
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

    class BenchLogger(nk.callbacks.AbstractCallback):
        def before_parameter_update(self, step: int, log_data: dict, drv) -> None:
            if step == 0 or (step + 1) % 15 == 0 or (step + 1) == args.steps:
                acc_v = drv.state.sampler_state.acceptance
                cache["acc"] = float(acc_v) if acc_v is not None else float("nan")
                s_np = np.asarray(drv.state.samples)
                cache["docc"] = float(np.mean(s_np[..., :16].astype(np.float64) * s_np[..., 16:].astype(np.float64)))
                el = np.real(np.asarray(drv.state.local_estimators(ha).data)).ravel() / 16.0
                cache["emin"] = float(np.min(el))
                cache["emax"] = float(np.max(el))
                cache["esig"] = float(np.std(el))
                s_probe = s_np.reshape(-1, s_np.shape[-1])[:256]
                bf_rms, bf_std = model.apply(drv.state.variables, s_probe, method=model.compute_backflow_stats)
                cache["frms"] = float(bf_rms)
                cache["fstd"] = float(bf_std)

        def on_step_end(self, step: int, log_data: dict, drv) -> None:
            if step == 0 or (step + 1) % 15 == 0 or (step + 1) == args.steps:
                st = log_data[drv._loss_name]
                dn = pairing_submodule_norms(drv._dp)
                pn = pairing_submodule_norms(drv.state.parameters)
                dp_n = dn["total"]
                old_n = tree_l2_norm(drv._old_updates) if drv._old_updates is not None else 0.0
                lr_now = float(lr_sched(step))
                eff_dp = min(dp_n, args.max_dp_norm) if args.max_dp_norm > 0.0 else dp_n
                step_n = lr_now * eff_dp
                print(
                    f"  step {step+1:3d}/{args.steps} | E/N={float(np.real(st.mean))/16:.6f} +/- "
                    f"{float(st.error_of_mean)/16:.6f} | sig={cache['esig']:.4f} | R_hat={float(st.R_hat):.4f} | "
                    f"acc={cache['acc']:.3f} | D={cache['docc']:.4f} | E_loc=[{cache['emin']:.2f},{cache['emax']:.2f}] | "
                    f"f_rms={cache['frms']:.4f} | f_std={cache['fstd']:.4f} | "
                    f"||dp||={dp_n:.2f} (j={dn['jas']:.2f},nj={dn['njas']:.2f},g={dn['g0']:.2f},p={dn['proj']:.2f},t={dn['trans']:.2f}) | "
                    f"||p||=(j={pn['jas']:.2f},nj={pn['njas']:.2f},g={pn['g0']:.2f},p={pn['proj']:.2f},t={pn['trans']:.2f}) | "
                    f"||_old||={old_n:.2f} | |dth|={step_n:.4f} (lr={lr_now:.4f}) | t={time.perf_counter()-t0:.1f}s",
                    flush=True,
                )

    cbs = (
        [ClipConsistentSPRINGCallback(max_dp_norm=args.max_dp_norm), BenchLogger()]
        if mom_val is not None
        else [BenchLogger()]
    )
    driver.run(
        n_iter=args.steps,
        out=None,
        callback=cbs,
        show_progress=False,
    )

    vs.n_samples = args.eval_samples
    vs.n_discard_per_chain = 128
    final_stats = vs.expect(ha)
    e_final = float(np.real(final_stats.mean)) / 16.0
    e_err = float(final_stats.error_of_mean) / 16.0
    print(
        f"[4x4 Transformer-Pairing Final {args.eval_samples}] E/N={e_final:.6f} +/- {e_err:.6f} t "
        f"(old CNN-Slater was -0.720918 t) | R_hat={float(final_stats.R_hat):.4f} | elapsed={time.perf_counter()-t0:.1f}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
