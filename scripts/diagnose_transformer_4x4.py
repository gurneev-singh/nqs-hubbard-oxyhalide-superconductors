"""Diagnose PeriodicTransformerPairing submodule ||dp|| and E_loc outliers on 4x4."""

from __future__ import annotations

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
from nqs_hubbard.models import PeriodicTransformerPairing
from nqs_hubbard.optimizers import (
    ClipConsistentSPRINGCallback,
    build_clip_first_optimizer,
    tree_l2_norm,
)


def _sub_norms(tree: dict[str, Any]) -> dict[str, float]:
    jas = {k: v for k, v in tree.items() if k.startswith("jastrow")}
    g0 = {k: v for k, v in tree.items() if k == "g0"}
    proj = {k: v for k, v in tree.items() if k.startswith("pair_proj") or k.startswith("ln_")}
    trans = {k: v for k, v in tree.items() if k not in jas and k not in g0 and k not in proj}
    return {
        "total": tree_l2_norm(tree),
        "jas": tree_l2_norm(jas),
        "g0": tree_l2_norm(g0),
        "proj": tree_l2_norm(proj),
        "trans": tree_l2_norm(trans),
    }


def run_arm(
    name: str,
    *,
    lat,
    ha,
    sampler,
    orbital_init: str,
    n_det: int,
    momentum: float | None,
    n_steps: int = 60,
) -> None:
    model = PeriodicTransformerPairing(
        lattice=lat,
        n_dn=7,
        n_up=7,
        d_model=64,
        n_layers=3,
        n_heads=4,
        mlp_ratio=2,
        n_det=n_det,
        pair_rank=16,
        orbital_init=orbital_init,
        uhf_u_eff=3.5,
        param_dtype=jnp.float32,
        complex_dtype=jnp.complex64,
    )
    vs = nk.vqs.MCState(sampler, model, n_samples=1024, n_discard_per_chain=64, chunk_size=256, seed=7)
    lr_sched = optax.cosine_decay_schedule(init_value=0.02, decay_steps=n_steps, alpha=0.1)
    shift_sched = optax.linear_schedule(init_value=5e-3, end_value=1e-3, transition_steps=n_steps)
    max_dp_norm = 5.0
    opt = build_clip_first_optimizer(lr_sched, max_dp_norm)
    drv = nk.driver.VMC_SR(
        ha,
        opt,
        diag_shift=shift_sched,
        momentum=momentum,
        linear_solver=nk.optimizer.solver.cholesky_with_fallback,
        variational_state=vs,
        chunk_size_bwd=256,
        mode="real",
        use_ntk=True,
        on_the_fly=True,
    )

    pnorms0 = _sub_norms(vs.parameters)
    print(
        f"\n=== [{name}] (init={orbital_init}, n_det={n_det}, mom={momentum}, n_params={vs.n_parameters}) ===\n"
        f"init ||params||: total={pnorms0['total']:.3f} | jas={pnorms0['jas']:.3f} | g0={pnorms0['g0']:.3f} | proj={pnorms0['proj']:.4f} | trans={pnorms0['trans']:.3f}",
        flush=True,
    )

    t0 = time.perf_counter()
    eloc_cache = {"min": 0.0, "p01": 0.0, "p50": 0.0, "p99": 0.0, "max": 0.0}

    class AuditCb(nk.callbacks.AbstractCallback):
        def before_parameter_update(self, step: int, log_data: dict, d) -> None:
            if step in (0, 29, n_steps - 1):
                el = np.real(np.asarray(d.state.local_estimators(ha).data)).ravel() / 16.0
                eloc_cache["min"] = float(np.min(el))
                eloc_cache["p01"] = float(np.percentile(el, 1))
                eloc_cache["p50"] = float(np.percentile(el, 50))
                eloc_cache["p99"] = float(np.percentile(el, 99))
                eloc_cache["max"] = float(np.max(el))

        def on_step_end(self, step: int, log_data: dict, d) -> None:
            if step in (0, 14, 29, 44, n_steps - 1):
                st = log_data[d._loss_name]
                pn = _sub_norms(d.state.parameters)
                dn = _sub_norms(d._dp)
                el_str = (
                    f" | E_loc=[{eloc_cache['min']:.2f}, {eloc_cache['p01']:.2f}, "
                    f"{eloc_cache['p50']:.2f}, {eloc_cache['p99']:.2f}, {eloc_cache['max']:.2f}]"
                    if step in (0, 29, n_steps - 1)
                    else ""
                )
                print(
                    f"[{name}] step {step+1:2d}/{n_steps} | E/N={float(np.real(st.mean))/16:.6f} +/- {float(st.error_of_mean)/16:.6f} | "
                    f"R_hat={float(st.R_hat):.4f} | t={time.perf_counter()-t0:.1f}s{el_str}\n"
                    f"  ||dp||    : total={dn['total']:.2f} | jas={dn['jas']:.2f} | g0={dn['g0']:.2f} | proj={dn['proj']:.4f} | trans={dn['trans']:.4f}\n"
                    f"  ||params||: total={pn['total']:.2f} | jas={pn['jas']:.2f} | g0={pn['g0']:.2f} | proj={pn['proj']:.4f} | trans={pn['trans']:.4f}",
                    flush=True,
                )

    cbs = (
        [ClipConsistentSPRINGCallback(max_dp_norm=max_dp_norm), AuditCb()]
        if momentum is not None
        else [AuditCb()]
    )
    drv.run(n_iter=n_steps, out=None, callback=cbs, show_progress=False)
    vs.n_samples = 4096
    fs = vs.expect(ha)
    print(f"[{name}] FINAL 4096: E/N={float(np.real(fs.mean))/16:.6f} +/- {float(fs.error_of_mean)/16:.6f} | R_hat={float(fs.R_hat):.4f}", flush=True)


def main() -> int:
    import gc
    lat = build_square_torus(4, 4)
    hi = build_hubbard_hilbert(lat, 7, 7)
    ha = build_hubbard_operator(hi, lat, t=1.0, t_prime=-0.2, u=8.0, conserving=True)
    sampler = nk.sampler.MetropolisFermionHop(
        hi, graph=build_sampler_graph(lat), spin_symmetric=True, n_chains=16, sweep_size=32
    )
    run_arm("Free_det2_mom0.8", lat=lat, ha=ha, sampler=sampler, orbital_init="free", n_det=2, momentum=0.8, n_steps=60)
    gc.collect()
    jax.clear_caches()
    run_arm("UHF_det4_mom0.8", lat=lat, ha=ha, sampler=sampler, orbital_init="uhf_stripe", n_det=4, momentum=0.8, n_steps=60)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
