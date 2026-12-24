"""30-step clipped SPRING / NGD diagnostic on 8x8 PeriodicConvBackflow."""

from __future__ import annotations

import argparse
import gc
import os
import time
from typing import Any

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
from nqs_hubbard.lattice import build_square_torus
from nqs_hubbard.models import PeriodicConvBackflow

JASTROW_KEYS = frozenset({"jastrow_same", "jastrow_opp"})
M0_KEYS = frozenset({"m0_dn", "m0_up"})
LOG_STEPS = frozenset({1, 5, 10, 15, 20, 25, 30})

CONFIGS = {
    "A": {
        "label": "A_paper_SPRING",
        "shift": 1e-3,
        "lr": 0.02,
        "clip": 0.05,
        "momentum": 0.8,
    },
    "B": {
        "label": "B_s2e-3_clip0.10_mom0.8",
        "shift": 2e-3,
        "lr": 0.02,
        "clip": 0.10,
        "momentum": 0.8,
    },
    "C": {
        "label": "C_s2e-3_clip0.10_mom0.0",
        "shift": 2e-3,
        "lr": 0.02,
        "clip": 0.10,
        "momentum": 0.0,
    },
}


def _tree_l2_norm(subtree: Any) -> float:
    leaves = jax.tree_util.tree_leaves(subtree)
    if not leaves:
        return 0.0
    sq = sum(float(jnp.sum(jnp.square(jnp.asarray(x, dtype=jnp.float32)))) for x in leaves)
    return float(np.sqrt(sq))


def _submodule_norms(param_tree: dict[str, Any]) -> dict[str, float]:
    """Break L2 norm down into jastrow, m0_orbitals, backflow_cnn, and total."""
    jastrow_sub = {k: v for k, v in param_tree.items() if k in JASTROW_KEYS}
    m0_sub = {k: v for k, v in param_tree.items() if k in M0_KEYS}
    bf_sub = {k: v for k, v in param_tree.items() if k not in JASTROW_KEYS and k not in M0_KEYS}
    return {
        "total": _tree_l2_norm(param_tree),
        "jastrow": _tree_l2_norm(jastrow_sub),
        "m0": _tree_l2_norm(m0_sub),
        "bf_cnn": _tree_l2_norm(bf_sub),
    }


def _sample_double_occupancy(samples: np.ndarray, n_sites: int = 64) -> float:
    dn = samples[..., :n_sites].astype(np.float64)
    up = samples[..., n_sites:].astype(np.float64)
    return float(np.mean(dn * up))


def run_config(
    key: str,
    cfg: dict[str, Any],
    *,
    ha,
    sampler,
    lattice,
    n_steps: int = 30,
    n_samples: int = 1024,
) -> dict[str, Any]:
    """Run a single clipped 8x8 diagnostic config and return summary metrics."""
    model = PeriodicConvBackflow(
        lattice=lattice,
        n_dn=28,
        n_up=28,
        t=1.0,
        t_prime=-0.2,
        channels=32,
        n_blocks=3,
        n_det=4,
        param_dtype=jnp.float32,
        complex_dtype=jnp.complex64,
    )
    vs = nk.vqs.MCState(
        sampler, model, n_samples=n_samples, n_discard_per_chain=32, chunk_size=128, seed=42
    )
    opt = optax.chain(
        optax.sgd(learning_rate=cfg["lr"]),
        optax.clip_by_global_norm(cfg["clip"]),
    )
    driver_mom = cfg["momentum"] if cfg["momentum"] > 0.0 else None
    driver = nk.driver.VMC_SR(
        ha,
        opt,
        diag_shift=cfg["shift"],
        momentum=driver_mom,
        linear_solver=nk.optimizer.solver.cholesky_with_fallback,
        variational_state=vs,
        chunk_size_bwd=128,
        mode="real",
        use_ntk=True,
        on_the_fly=True,
    )

    label = cfg["label"]
    init_pnorms = _submodule_norms(vs.parameters)
    print(
        f"\n=== [{key}] {label} (n_params={vs.n_parameters}, shift={cfg['shift']}, "
        f"lr={cfg['lr']}, clip={cfg['clip']}, mom={cfg['momentum']}) ===",
        flush=True,
    )
    print(
        f"  init ||params||: total={init_pnorms['total']:.3f} | "
        f"jastrow={init_pnorms['jastrow']:.3f} | m0={init_pnorms['m0']:.3f} | bf_cnn={init_pnorms['bf_cnn']:.3f}",
        flush=True,
    )

    t0 = time.perf_counter()
    last_summary: dict[str, Any] = {}
    step_cache: dict[str, Any] = {
        "prev_params": None,
        "step_acc": float("nan"),
        "step_docc": float("nan"),
    }

    class DetailedLogger(nk.callbacks.AbstractCallback):
        def before_parameter_update(self, step: int, log_data: dict, d) -> None:
            step_cache["prev_params"] = d.state.parameters
            step_num = step + 1
            if step_num in LOG_STEPS or step_num == n_steps:
                acc_val = d.state.sampler_state.acceptance
                step_cache["step_acc"] = float(acc_val) if acc_val is not None else float("nan")
                # Read already-cached MCMC samples before parameters setter clears state._samples
                step_cache["step_docc"] = _sample_double_occupancy(np.asarray(d.state.samples), n_sites=64)

        def on_step_end(self, step: int, log_data: dict, d) -> None:
            step_num = step + 1
            if step_num not in LOG_STEPS and step_num != n_steps:
                return

            stats = log_data[d._loss_name]
            e_site = float(np.real(stats.mean)) / 64.0
            e_err = float(stats.error_of_mean) / 64.0
            r_hat = float(stats.R_hat)

            dp_norms = _submodule_norms(d._dp)
            dtheta_tree = jax.tree_util.tree_map(
                lambda a, b: a - b, d.state.parameters, step_cache["prev_params"]
            )
            dtheta_norms = _submodule_norms(dtheta_tree)
            unclipped_step_norm = cfg["lr"] * dp_norms["total"]
            hit_clip = unclipped_step_norm > cfg["clip"]

            elapsed = time.perf_counter() - t0
            print(
                f"[{label}] step {step_num:2d}/{n_steps} | E/N={e_site:.6f} +/- {e_err:.6f} | "
                f"R_hat={r_hat:.4f} | acc={step_cache['step_acc']:.3f} | <n_up n_dn>={step_cache['step_docc']:.4f} | "
                f"clip={'YES' if hit_clip else 'no '} (lr*dp={unclipped_step_norm:.4f}) | t={elapsed:.1f}s\n"
                f"    pre-clip  ||dp||    : total={dp_norms['total']:.3f} | "
                f"jastrow={dp_norms['jastrow']:.3f} | m0={dp_norms['m0']:.3f} | bf_cnn={dp_norms['bf_cnn']:.3f}\n"
                f"    post-clip ||dtheta||: total={dtheta_norms['total']:.4f} | "
                f"jastrow={dtheta_norms['jastrow']:.4f} | m0={dtheta_norms['m0']:.4f} | bf_cnn={dtheta_norms['bf_cnn']:.4f}",
                flush=True,
            )
            last_summary.update(
                {
                    "step": step_num,
                    "e_site": e_site,
                    "e_err": e_err,
                    "r_hat": r_hat,
                    "acc": step_cache["step_acc"],
                    "docc": step_cache["step_docc"],
                    "dp_total": dp_norms["total"],
                    "dtheta_total": dtheta_norms["total"],
                }
            )

    driver.run(n_iter=n_steps, out=None, callback=DetailedLogger(), show_progress=False)
    return last_summary


def main() -> int:
    parser = argparse.ArgumentParser(description="30-step clipped SPRING diagnostic on 8x8")
    parser.add_argument("--configs", nargs="+", default=["A", "B", "C"], choices=list(CONFIGS.keys()))
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--n-samples", type=int, default=1024)
    args = parser.parse_args()

    lattice = build_square_torus(8, 8)
    hilbert = build_hubbard_hilbert(lattice, 28, 28)
    ha = build_hubbard_operator(hilbert, lattice, t=1.0, t_prime=-0.2, u=8.0, conserving=True)
    sampler = nk.sampler.MetropolisFermionHop(
        hilbert, graph=build_sampler_graph(lattice), spin_symmetric=True, n_chains=16, sweep_size=64
    )

    results = {}
    for key in args.configs:
        results[key] = run_config(
            key,
            CONFIGS[key],
            ha=ha,
            sampler=sampler,
            lattice=lattice,
            n_steps=args.steps,
            n_samples=args.n_samples,
        )
        gc.collect()
        jax.clear_caches()

    print("\n=== SUMMARY AT STEP 30 ===", flush=True)
    for key, res in results.items():
        print(
            f"  [{key}] E/N={res['e_site']:.6f} +/- {res['e_err']:.6f} | "
            f"R_hat={res['r_hat']:.4f} | acc={res['acc']:.3f} | <n_up n_dn>={res['docc']:.4f} | "
            f"||dp||={res['dp_total']:.3f} | ||dtheta||={res['dtheta_total']:.4f}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
