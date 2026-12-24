"""30-step GPU comparison of multi-sector UHF M0 init on 8x8 PeriodicConvBackflow (mom=0.8 vs mom=0.5)."""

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
from nqs_hubbard.lattice import SquareTorusLattice, build_square_torus
from nqs_hubbard.models import PeriodicConvBackflow

JASTROW_KEYS = frozenset({"jastrow_same", "jastrow_opp"})
M0_KEYS = frozenset({"m0_dn", "m0_up"})
LOG_STEPS = frozenset({1, 5, 10, 15, 20, 25, 30})


def compute_uhf_orbitals(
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
    """Self-consistent UHF mean-field orbitals breaking spin/translational symmetry."""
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


def _permute_sites(orbitals: np.ndarray, lattice: SquareTorusLattice, perm_fn) -> np.ndarray:
    """Permute site rows identically for dn and up so det_dn * det_up keeps +1 gauge."""
    lx, ly = lattice.lx, lattice.ly
    out = np.empty_like(orbitals)
    for x in range(lx):
        for y in range(ly):
            src = lattice.site_index(x, y)
            nx, ny = perm_fn(x, y)
            dst = lattice.site_index(nx, ny)
            out[dst] = orbitals[src]
    return out


def build_multidet_uhf_init(
    lattice: SquareTorusLattice,
    n_dn: int,
    n_up: int,
    *,
    u_eff: float = 3.5,
    noise_scale: float = 1e-2,
    seed: int = 42,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Build 4 diverse symmetry-sector determinants: x-stripe, y-stripe, shifted x-stripe, Neel AF."""
    dn_x, up_x = compute_uhf_orbitals(lattice, n_dn, n_up, u_eff=u_eff, seed_kind="bond_stripe_x")
    # 90-deg reflection (x, y) -> (y, x) and half-period translation (x+2, y)
    dn_y = _permute_sites(dn_x, lattice, lambda x, y: (y, x))
    up_y = _permute_sites(up_x, lattice, lambda x, y: (y, x))
    dn_shift = _permute_sites(dn_x, lattice, lambda x, y: ((x + 2) % lattice.lx, y))
    up_shift = _permute_sites(up_x, lattice, lambda x, y: ((x + 2) % lattice.lx, y))

    dn_neel, up_neel = compute_uhf_orbitals(lattice, n_dn, n_up, u_eff=u_eff, seed_kind="neel")
    if np.linalg.slogdet(dn_x.T @ dn_neel)[0] < 0:
        dn_neel = dn_neel.copy()
        dn_neel[:, 0] *= -1.0
    if np.linalg.slogdet(up_x.T @ up_neel)[0] < 0:
        up_neel = up_neel.copy()
        up_neel[:, 0] *= -1.0

    rng = np.random.default_rng(seed)
    m0_dn = np.stack([dn_x, dn_y, dn_shift, dn_neel], axis=0)
    m0_up = np.stack([up_x, up_y, up_shift, up_neel], axis=0)
    m0_dn = m0_dn + noise_scale * rng.standard_normal(m0_dn.shape).astype(np.float32)
    m0_up = m0_up + noise_scale * rng.standard_normal(m0_up.shape).astype(np.float32)
    return jnp.asarray(m0_dn, dtype=jnp.float32), jnp.asarray(m0_up, dtype=jnp.float32)


def _tree_l2_norm(subtree: Any) -> float:
    leaves = jax.tree_util.tree_leaves(subtree)
    if not leaves:
        return 0.0
    sq = sum(float(jnp.sum(jnp.square(jnp.asarray(x, dtype=jnp.float32)))) for x in leaves)
    return float(np.sqrt(sq))


def _submodule_norms(param_tree: dict[str, Any]) -> dict[str, float]:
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


def run_uhf_probe(
    name: str,
    *,
    momentum: float,
    lr: float = 0.015,
    shift: float = 2e-3,
    clip: float = 0.10,
    n_steps: int = 30,
    n_samples: int = 1024,
    u_eff: float = 3.5,
    ha,
    sampler,
    lattice: SquareTorusLattice,
) -> dict[str, Any]:
    m0_dn, m0_up = build_multidet_uhf_init(lattice, 28, 28, u_eff=u_eff, seed=42)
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
    params = vs.parameters
    override = {"m0_dn": m0_dn, "m0_up": m0_up}
    if type(params).__name__ == "FrozenDict":
        vs.parameters = params.copy(override)
    else:
        updated = dict(params)
        updated.update(override)
        vs.parameters = updated

    opt = optax.chain(optax.sgd(learning_rate=lr), optax.clip_by_global_norm(clip))
    driver = nk.driver.VMC_SR(
        ha,
        opt,
        diag_shift=shift,
        momentum=momentum if momentum > 0.0 else None,
        linear_solver=nk.optimizer.solver.cholesky_with_fallback,
        variational_state=vs,
        chunk_size_bwd=128,
        mode="real",
        use_ntk=True,
        on_the_fly=True,
    )

    print(
        f"\n=== {name} (U_eff={u_eff}, shift={shift}, lr={lr}, clip={clip}, mom={momentum}, n_samples={n_samples}) ===",
        flush=True,
    )
    t0 = time.perf_counter()
    step_cache: dict[str, Any] = {"prev_params": None, "acc": float("nan"), "docc": float("nan")}
    summary: dict[str, Any] = {}

    class DetailedLogger(nk.callbacks.AbstractCallback):
        def before_parameter_update(self, step: int, log_data: dict, d) -> None:
            step_cache["prev_params"] = d.state.parameters
            step_num = step + 1
            if step_num in LOG_STEPS or step_num == n_steps:
                acc_val = d.state.sampler_state.acceptance
                step_cache["acc"] = float(acc_val) if acc_val is not None else float("nan")
                step_cache["docc"] = _sample_double_occupancy(np.asarray(d.state.samples), n_sites=64)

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
            unclipped = lr * dp_norms["total"]
            hit_clip = unclipped > clip

            print(
                f"[{name}] step {step_num:2d}/{n_steps} | E/N={e_site:.6f} +/- {e_err:.6f} | "
                f"R_hat={r_hat:.4f} | acc={step_cache['acc']:.3f} | <n_up n_dn>={step_cache['docc']:.4f} | "
                f"clip={'YES' if hit_clip else 'no '} (lr*dp={unclipped:.4f}) | t={time.perf_counter()-t0:.1f}s\n"
                f"    pre-clip  ||dp||    : total={dp_norms['total']:.3f} | "
                f"jastrow={dp_norms['jastrow']:.3f} | m0={dp_norms['m0']:.3f} | bf_cnn={dp_norms['bf_cnn']:.3f}\n"
                f"    post-clip ||dtheta||: total={dtheta_norms['total']:.4f} | "
                f"jastrow={dtheta_norms['jastrow']:.4f} | m0={dtheta_norms['m0']:.4f} | bf_cnn={dtheta_norms['bf_cnn']:.4f}",
                flush=True,
            )
            summary.update(
                {
                    "e_site": e_site,
                    "e_err": e_err,
                    "r_hat": r_hat,
                    "acc": step_cache["acc"],
                    "docc": step_cache["docc"],
                    "dp_total": dp_norms["total"],
                    "dp_m0": dp_norms["m0"],
                    "dp_bf": dp_norms["bf_cnn"],
                }
            )

    driver.run(n_iter=n_steps, out=None, callback=DetailedLogger(), show_progress=False)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="8x8 multi-sector UHF backflow comparison")
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--n-samples", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=0.015)
    parser.add_argument("--shift", type=float, default=2e-3)
    parser.add_argument("--clip", type=float, default=0.10)
    parser.add_argument("--u-eff", type=float, default=3.5)
    parser.add_argument("--moms", nargs="+", type=float, default=[0.8, 0.5])
    args = parser.parse_args()

    lattice = build_square_torus(8, 8)
    hilbert = build_hubbard_hilbert(lattice, 28, 28)
    ha = build_hubbard_operator(hilbert, lattice, t=1.0, t_prime=-0.2, u=8.0, conserving=True)
    sampler = nk.sampler.MetropolisFermionHop(
        hilbert, graph=build_sampler_graph(lattice), spin_symmetric=True, n_chains=16, sweep_size=64
    )

    summaries = []
    for mom in args.moms:
        name = f"UHF_BF_mom{mom:.1f}"
        res = run_uhf_probe(
            name,
            momentum=mom,
            lr=args.lr,
            shift=args.shift,
            clip=args.clip,
            n_steps=args.steps,
            n_samples=args.n_samples,
            u_eff=args.u_eff,
            ha=ha,
            sampler=sampler,
            lattice=lattice,
        )
        summaries.append((name, res))
        gc.collect()
        jax.clear_caches()

    print("\n=== UHF BF SUMMARY AT FINAL STEP ===", flush=True)
    for name, res in summaries:
        print(
            f"  {name}: E/N={res['e_site']:.6f} +/- {res['e_err']:.6f} | R_hat={res['r_hat']:.4f} | "
            f"acc={res['acc']:.3f} | <n_up n_dn>={res['docc']:.4f} | ||dp||={res['dp_total']:.3f} "
            f"(m0={res['dp_m0']:.3f}, bf_cnn={res['dp_bf']:.3f})",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
