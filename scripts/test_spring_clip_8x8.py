"""Verify ClipConsistentSPRINGCallback stops ||dp|| windup vs raw clipped SPRING & MinSR (mom=0.0)."""

from __future__ import annotations

import gc
import os
import shutil
import time

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", ".85")
os.environ["NETKET_ENABLE_X64"] = "0"

import jax
import jax.numpy as jnp
import netket as nk
import numpy as np
import optax

from nqs_hubbard.checkpointing import default_run_dir, load_checkpoint, load_spring_updates, save_checkpoint
from nqs_hubbard.hamiltonian import (
    build_hubbard_hilbert,
    build_hubbard_operator,
    build_sampler_graph,
)
from nqs_hubbard.lattice import build_square_torus
from nqs_hubbard.models import PeriodicConvBackflow
from nqs_hubbard.optimizers import (
    ClipConsistentSPRINGCallback,
    build_clip_first_optimizer,
    tree_l2_norm,
)


def _run_arm(
    name: str,
    *,
    model,
    ha,
    sampler,
    ckpt_dir,
    lr: float,
    shift: float,
    clip: float,
    momentum: float | None,
    clip_consistent: bool,
    n_steps: int = 20,
) -> dict[str, float]:
    vs = nk.vqs.MCState(sampler, model, n_samples=1024, n_discard_per_chain=32, chunk_size=128, seed=42)
    max_dp_norm = clip / lr
    opt = build_clip_first_optimizer(lr, max_dp_norm)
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
    variables, _, sampler_state, _ = load_checkpoint(
        ckpt_dir,
        variables_template=vs.variables,
        opt_state_template=None,
        sampler_state_template=vs.sampler_state,
    )
    vs.variables = variables
    vs.sampler_state = sampler_state
    if momentum is not None:
        spring_tpl = drv._old_updates if drv._old_updates is not None else drv.state.parameters
        restored = load_spring_updates(ckpt_dir, spring_tpl)
        if restored is not None:
            drv._old_updates = restored

    old_init_norm = tree_l2_norm(drv._old_updates) if drv._old_updates is not None else 0.0
    print(f"\n=== [{name}] mom={momentum}, clip_consistent={clip_consistent}, init ||_old_updates||={old_init_norm:.2f} ===", flush=True)

    dp_history: list[float] = []
    t0 = time.perf_counter()

    class ArmLogger(nk.callbacks.AbstractCallback):
        def on_step_end(self, step: int, log_data: dict, d) -> None:
            dp_n = tree_l2_norm(d._dp)
            dp_history.append(dp_n)
            if step == 0 or (step + 1) % 5 == 0:
                st = log_data[d._loss_name]
                old_n = tree_l2_norm(d._old_updates) if d._old_updates is not None else 0.0
                print(
                    f"  [{name}] +{step+1:2d}/{n_steps} | E/N={float(np.real(st.mean))/64:.6f} +/- "
                    f"{float(st.error_of_mean)/64:.6f} | ||dp||={dp_n:.2f} | ||_old||={old_n:.2f} | "
                    f"R_hat={float(st.R_hat):.4f} | t={time.perf_counter()-t0:.1f}s",
                    flush=True,
                )

    cbs = [ClipConsistentSPRINGCallback(max_dp_norm=max_dp_norm), ArmLogger()] if clip_consistent else [ArmLogger()]
    drv.run(n_iter=n_steps, out=None, callback=cbs, show_progress=False)
    return {"max_dp": max(dp_history), "end_dp": dp_history[-1]}


def main() -> int:
    lat = build_square_torus(8, 8)
    hi = build_hubbard_hilbert(lat, 28, 28)
    ha = build_hubbard_operator(hi, lat, t=1.0, t_prime=-0.2, u=8.0, conserving=True)
    sampler = nk.sampler.MetropolisFermionHop(
        hi, graph=build_sampler_graph(lat), spin_symmetric=True, n_chains=16, sweep_size=64
    )
    model = PeriodicConvBackflow(
        lattice=lat, n_dn=28, n_up=28, t=1.0, t_prime=-0.2, channels=32, n_blocks=3, n_det=4,
        orbital_init="uhf_stripe", uhf_u_eff=3.5, param_dtype=jnp.float32, complex_dtype=jnp.complex64,
    )

    run_dir = default_run_dir("tmp_spring_windup")
    ckpt_dir = run_dir / "checkpoints" / "windup25"
    reuse_existing = (ckpt_dir / "meta.json").exists()
    if not reuse_existing:
        if run_dir.exists():
            shutil.rmtree(run_dir)
        # 1) Create wound-up 8x8 checkpoint (lr=0.04, clip=0.10, mom=0.8 triggers heavy clipping -> windup)
        vs = nk.vqs.MCState(sampler, model, n_samples=1024, n_discard_per_chain=32, chunk_size=128, seed=42)
        opt = optax.chain(optax.sgd(0.04), optax.clip_by_global_norm(0.10))
        drv = nk.driver.VMC_SR(
            ha, opt, diag_shift=2e-3, momentum=0.8,
            linear_solver=nk.optimizer.solver.cholesky_with_fallback, variational_state=vs,
            chunk_size_bwd=128, mode="real", use_ntk=True, on_the_fly=True,
        )

        class WarmLogger(nk.callbacks.AbstractCallback):
            def on_step_end(self, step: int, log_data: dict, d) -> None:
                if step in (0, 9, 24):
                    st = log_data[d._loss_name]
                    print(
                        f"  [Windup-Gen] step {step+1:2d}/25 | E/N={float(np.real(st.mean))/64:.6f} | "
                        f"||dp||={tree_l2_norm(d._dp):.2f} | ||_old||={tree_l2_norm(d._old_updates):.2f}",
                        flush=True,
                    )

        print("=== Generating wound-up 8x8 checkpoint (25 steps, lr=0.04, clip=0.10, mom=0.8) ===", flush=True)
        drv.run(n_iter=25, out=None, callback=WarmLogger(), show_progress=False)
        ckpt_dir = save_checkpoint(
            run_dir, step=25, stage="main", variables=vs.variables, opt_state=drv._optimizer_state,
            sampler_state=vs.sampler_state, spring_updates=drv._old_updates, metrics={"step": 25}, tag="windup25",
        )
        del drv, vs, opt
        gc.collect()
        jax.clear_caches()
    else:
        print(f"=== Reusing existing wound-up 8x8 checkpoint at {ckpt_dir} ===", flush=True)

    # 2) Compare ClipConsistentSPRING vs Pure MinSR (mom=0.0) (plus Std_SPRING_raw if fresh)
    s_raw = None
    if not reuse_existing:
        s_raw = _run_arm("Std_SPRING_raw", model=model, ha=ha, sampler=sampler, ckpt_dir=ckpt_dir, lr=0.02, shift=2e-3, clip=0.10, momentum=0.8, clip_consistent=False, n_steps=20)
        gc.collect(); jax.clear_caches()
    s_fix = _run_arm("ClipConsistent_SPRING", model=model, ha=ha, sampler=sampler, ckpt_dir=ckpt_dir, lr=0.02, shift=2e-3, clip=0.10, momentum=0.8, clip_consistent=True, n_steps=20)
    gc.collect(); jax.clear_caches()
    s_min = _run_arm("MinSR_mom0.0", model=model, ha=ha, sampler=sampler, ckpt_dir=ckpt_dir, lr=0.02, shift=2e-3, clip=0.10, momentum=None, clip_consistent=False, n_steps=20)

    shutil.rmtree(run_dir)
    print("\n=== STEP 1 OPTIMIZER BENCHMARK SUMMARY ===", flush=True)
    if s_raw is not None:
        print(f"  Std_SPRING_raw        : max||dp||={s_raw['max_dp']:.2f}, end||dp||={s_raw['end_dp']:.2f}", flush=True)
    print(f"  ClipConsistent_SPRING : max||dp||={s_fix['max_dp']:.2f}, end||dp||={s_fix['end_dp']:.2f}", flush=True)
    print(f"  MinSR_mom0.0          : max||dp||={s_min['max_dp']:.2f}, end||dp||={s_min['end_dp']:.2f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
