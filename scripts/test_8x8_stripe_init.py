"""Test paramagnetic vs UHF period-4 stripe initialization on 8x8 SJ and PeriodicConvBackflow."""

from __future__ import annotations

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
from nqs_hubbard.lattice import SquareTorusLattice, build_square_torus
from nqs_hubbard.models import PeriodicConvBackflow, SlaterJastrow

LOG_STEPS = frozenset({1, 5, 10, 15, 20, 25, 30, 35})


def compute_uhf_stripe_orbitals(
    lattice: SquareTorusLattice,
    n_dn: int,
    n_up: int,
    *,
    u_eff: float = 3.5,
    t: float = 1.0,
    t_prime: float = -0.2,
    seed_kind: str = "bond_stripe_x",
    steps: int = 120,
    mix: float = 0.4,
) -> tuple[np.ndarray, np.ndarray]:
    """Self-consistent UHF mean-field orbitals breaking translational/spin symmetry on 8x8."""
    n = lattice.n_sites
    h0 = np.zeros((n, n), dtype=np.float64)
    for i, j in lattice.nn_edges:
        h0[i, j] -= t
        h0[j, i] -= t
    for i, j in lattice.nnn_edges:
        h0[i, j] -= t_prime
        h0[j, i] -= t_prime

    xs, ys = np.divmod(np.arange(n), lattice.ly)
    stag = (-1.0) ** (xs + ys)
    if seed_kind == "bond_stripe_x":
        m_seed = 0.5 * np.cos(np.pi * (xs - 3.5) / 4.0) * stag
    elif seed_kind == "site_stripe_x":
        m_seed = 0.5 * np.sin(2.0 * np.pi * (xs - 1.0) / 8.0) * stag
    elif seed_kind == "bond_stripe_y":
        m_seed = 0.5 * np.cos(np.pi * (ys - 3.5) / 4.0) * stag
    elif seed_kind == "neel":
        m_seed = 0.5 * stag
    else:
        raise ValueError(f"Unknown seed_kind={seed_kind}")

    n_avg = 0.5 * (n_dn + n_up) / n
    n_up_i = n_avg + 0.5 * m_seed
    n_dn_i = n_avg - 0.5 * m_seed
    for _ in range(steps):
        _, v_up = np.linalg.eigh(h0 + np.diag(u_eff * n_dn_i))
        _, v_dn = np.linalg.eigh(h0 + np.diag(u_eff * n_up_i))
        new_up = np.sum(v_up[:, :n_up] ** 2, axis=1)
        new_dn = np.sum(v_dn[:, :n_dn] ** 2, axis=1)
        n_up_i = (1.0 - mix) * n_up_i + mix * new_up
        n_dn_i = (1.0 - mix) * n_dn_i + mix * new_dn

    w_up, v_up = np.linalg.eigh(h0 + np.diag(u_eff * n_dn_i))
    w_dn, v_dn = np.linalg.eigh(h0 + np.diag(u_eff * n_up_i))
    print(
        f"  UHF ({seed_kind}, U_eff={u_eff}): gap_up={w_up[n_up]-w_up[n_up-1]:.4f}, "
        f"gap_dn={w_dn[n_dn]-w_dn[n_dn-1]:.4f}, max|m|={np.max(np.abs(n_up_i - n_dn_i)):.3f}",
        flush=True,
    )
    return v_dn[:, :n_dn].astype(np.float32), v_up[:, :n_up].astype(np.float32)


def _align_det_sign(ref: np.ndarray, mat: np.ndarray) -> np.ndarray:
    sign, _ = np.linalg.slogdet(ref.T @ mat)
    if sign < 0:
        out = mat.copy()
        out[:, 0] *= -1.0
        return out
    return mat


def _tree_l2(tree: Any) -> float:
    return float(np.sqrt(sum(float(jnp.sum(jnp.square(x))) for x in jax.tree_util.tree_leaves(tree))))


def run_probe(
    name: str,
    model: Any,
    ha: Any,
    sampler: Any,
    *,
    init_override: dict[str, jax.Array] | None = None,
    n_steps: int = 30,
    lr: float = 0.02,
    shift: float = 2e-3,
    clip: float = 0.10,
    momentum: float | None = 0.8,
) -> None:
    vs = nk.vqs.MCState(sampler, model, n_samples=1024, n_discard_per_chain=32, chunk_size=128, seed=42)
    if init_override:
        p = vs.parameters
        if type(p).__name__ == "FrozenDict":
            vs.parameters = p.copy(init_override)
        else:
            updated = dict(p)
            updated.update(init_override)
            vs.parameters = updated

    opt = optax.chain(optax.sgd(lr), optax.clip_by_global_norm(clip))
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
    print(f"\n=== {name} (n_params={vs.n_parameters}, shift={shift}, lr={lr}, clip={clip}, mom={momentum}) ===", flush=True)
    t0 = time.perf_counter()
    cache: dict[str, Any] = {"acc": float("nan"), "docc": float("nan")}

    class Logger(nk.callbacks.AbstractCallback):
        def before_parameter_update(self, step: int, log_data: dict, d) -> None:
            step_num = step + 1
            if step_num in LOG_STEPS or step_num == n_steps:
                acc_val = d.state.sampler_state.acceptance
                cache["acc"] = float(acc_val) if acc_val is not None else float("nan")
                s_np = np.asarray(d.state.samples)
                cache["docc"] = float(np.mean(s_np[..., :64].astype(np.float64) * s_np[..., 64:].astype(np.float64)))

        def on_step_end(self, step: int, log_data: dict, d) -> None:
            step_num = step + 1
            if step_num in LOG_STEPS or step_num == n_steps:
                st = log_data[d._loss_name]
                dp_n = _tree_l2(d._dp)
                print(
                    f"[{name}] step {step_num:2d}/{n_steps} | E/N={float(np.real(st.mean))/64:.6f} +/- "
                    f"{float(st.error_of_mean)/64:.6f} | R_hat={float(st.R_hat):.4f} | "
                    f"acc={cache['acc']:.3f} | <n_up n_dn>={cache['docc']:.4f} | "
                    f"||dp||={dp_n:.3f} | t={time.perf_counter() - t0:.1f}s",
                    flush=True,
                )

    drv.run(n_iter=n_steps, out=None, callback=Logger(), show_progress=False)


def main() -> int:
    lattice = build_square_torus(8, 8)
    hilbert = build_hubbard_hilbert(lattice, 28, 28)
    ha = build_hubbard_operator(hilbert, lattice, t=1.0, t_prime=-0.2, u=8.0, conserving=True)
    sampler = nk.sampler.MetropolisFermionHop(
        hilbert, graph=build_sampler_graph(lattice), spin_symmetric=True, n_chains=16, sweep_size=64
    )

    # 1) Paramagnetic SlaterJastrow
    sj_p = SlaterJastrow(
        lattice=lattice, n_dn=28, n_up=28, t=1.0, t_prime=-0.2, param_dtype=jnp.float32, complex_dtype=jnp.complex64
    )
    run_probe("SJ_paramag", sj_p, ha, sampler, n_steps=30)
    gc.collect()
    jax.clear_caches()

    # 2) Stripe UHF SlaterJastrow
    rng = np.random.default_rng(42)
    phi_dn, phi_up = compute_uhf_stripe_orbitals(lattice, 28, 28, u_eff=3.5, seed_kind="bond_stripe_x")
    sj_s = SlaterJastrow(
        lattice=lattice, n_dn=28, n_up=28, t=1.0, t_prime=-0.2, param_dtype=jnp.float32, complex_dtype=jnp.complex64
    )
    run_probe(
        "SJ_stripe_U3.5",
        sj_s,
        ha,
        sampler,
        init_override={
            "phi_dn": jnp.asarray(phi_dn + 1e-2 * rng.standard_normal(phi_dn.shape), dtype=jnp.float32),
            "phi_up": jnp.asarray(phi_up + 1e-2 * rng.standard_normal(phi_up.shape), dtype=jnp.float32),
        },
        n_steps=30,
    )
    gc.collect()
    jax.clear_caches()

    # 3) Stripe UHF PeriodicConvBackflow (n_det=4 diverse U_eff / stripe sectors, sign-aligned)
    dn_list, up_list = [], []
    ref_dn, ref_up = None, None
    for u_eff, sk in [(3.0, "bond_stripe_x"), (3.5, "bond_stripe_x"), (4.0, "site_stripe_x"), (3.5, "neel")]:
        dn_k, up_k = compute_uhf_stripe_orbitals(lattice, 28, 28, u_eff=u_eff, seed_kind=sk)
        if ref_dn is None:
            ref_dn, ref_up = dn_k, up_k
        else:
            dn_k = _align_det_sign(ref_dn, dn_k)
            up_k = _align_det_sign(ref_up, up_k)
        dn_list.append(dn_k + 1e-2 * rng.standard_normal(dn_k.shape))
        up_list.append(up_k + 1e-2 * rng.standard_normal(up_k.shape))

    bf = PeriodicConvBackflow(
        lattice=lattice, n_dn=28, n_up=28, t=1.0, t_prime=-0.2, channels=32, n_blocks=3, n_det=4, param_dtype=jnp.float32, complex_dtype=jnp.complex64
    )
    run_probe(
        "BF_stripe_det4",
        bf,
        ha,
        sampler,
        init_override={
            "m0_dn": jnp.asarray(np.stack(dn_list, axis=0), dtype=jnp.float32),
            "m0_up": jnp.asarray(np.stack(up_list, axis=0), dtype=jnp.float32),
        },
        n_steps=35,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
