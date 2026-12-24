"""Diagnose why 8x8 Stage A stalled around -0.654 t/site."""

from __future__ import annotations

import gc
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
from nqs_hubbard.lattice import build_square_torus
from nqs_hubbard.models import PeriodicConvBackflow, SlaterJastrow


def run_probe(name: str, hilbert, ha, sampler, model, *, lr: float, shift: float, momentum: float | None, clip_norm: float | None, n_steps: int) -> None:
    vs = nk.vqs.MCState(sampler, model, n_samples=1024, n_discard_per_chain=32, chunk_size=128, seed=42)
    opt = optax.sgd(lr) if clip_norm is None else optax.chain(optax.sgd(lr), optax.clip_by_global_norm(clip_norm))
    drv = nk.driver.VMC_SR(
        ha,
        opt,
        diag_shift=shift,
        momentum=momentum,
        linear_solver=nk.optimizer.solver.cholesky_with_fallback,
        variational_state=vs,
        chunk_size_bwd=128,
        mode="real",
        use_ntk=True,
        on_the_fly=True,
    )
    t0 = time.perf_counter()

    class Logger(nk.callbacks.AbstractCallback):
        def on_step_end(self, step: int, log_data: dict, d) -> None:
            if step == 0 or (step + 1) % 5 == 0:
                s = log_data[d._loss_name]
                dp_leaves = jax.tree_util.tree_leaves(d._dp)
                dp_norm = float(jnp.sqrt(sum(jnp.sum(jnp.square(x)) for x in dp_leaves)))
                print(
                    f"[{name}] step {step + 1:2d}/{n_steps} | "
                    f"E/N={float(np.real(s.mean)) / 64:.6f} +/- {float(s.error_of_mean) / 64:.6f} | "
                    f"||dp||={dp_norm:.3f} | R_hat={float(s.R_hat):.4f} | t={time.perf_counter() - t0:.1f}s",
                    flush=True,
                )

    print(f"\n=== {name} (n_params={vs.n_parameters}, lr={lr}, shift={shift}, mom={momentum}, clip={clip_norm}) ===", flush=True)
    drv.run(n_iter=n_steps, out=None, callback=Logger(), show_progress=False)


def main() -> int:
    lattice = build_square_torus(8, 8)
    hilbert = build_hubbard_hilbert(lattice, 28, 28)
    ha = build_hubbard_operator(hilbert, lattice, t=1.0, t_prime=-0.2, u=8.0, conserving=True)
    sampler = nk.sampler.MetropolisFermionHop(
        hilbert, graph=build_sampler_graph(lattice), spin_symmetric=True, n_chains=16, sweep_size=64
    )

    sj = SlaterJastrow(
        lattice=lattice, n_dn=28, n_up=28, t=1.0, t_prime=-0.2, param_dtype=jnp.float32, complex_dtype=jnp.complex64
    )
    run_probe("SJ_unclipped", hilbert, ha, sampler, sj, lr=0.05, shift=1e-3, momentum=None, clip_norm=None, n_steps=30)
    gc.collect()
    jax.clear_caches()

    bf = PeriodicConvBackflow(
        lattice=lattice, n_dn=28, n_up=28, t=1.0, t_prime=-0.2, channels=32, n_blocks=3, n_det=4, param_dtype=jnp.float32, complex_dtype=jnp.complex64
    )
    run_probe("BF_unclipped_s1e-3", hilbert, ha, sampler, bf, lr=0.04, shift=1e-3, momentum=None, clip_norm=None, n_steps=25)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
