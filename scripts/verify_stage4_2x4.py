"""Stage 4 pre-flight on 2x4 (float64/complex128): verify PeriodicConvBackflow."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import time

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", ".75")

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import netket as nk
import numpy as np
import optax

from nqs_hubbard.checkpointing import default_run_dir, load_checkpoint, save_checkpoint
from nqs_hubbard.ed import build_hubbard_sparse_matrix, spin_sector_masks
from nqs_hubbard.hamiltonian import (
    build_hubbard_hilbert,
    build_hubbard_operator,
    build_sampler_graph,
)
from nqs_hubbard.lattice import build_square_torus
from nqs_hubbard.models import PeriodicConvBackflow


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


def verify_backflow_gate1(
    lattice,
    hilbert,
    ha_raw,
    model: PeriodicConvBackflow,
    n_up: int,
    n_dn: int,
    e0_ref: float,
) -> nk.vqs.FullSumState:
    """Verify ~1e-16 fermion swap antisymmetry and exact FullSumState match on 2x4."""
    assert jax.config.jax_enable_x64 is True
    vs_full = nk.vqs.FullSumState(hilbert, model, chunk_size=256, seed=7)

    # Confirm distinct initialization across all k = 0..n_det-1 base orbitals when n_det > 1
    if model.n_det > 1:
        m0_up = np.asarray(vs_full.variables["params"]["m0_up"])
        m0_dn = np.asarray(vs_full.variables["params"]["m0_dn"])
        min_pair_diff_up = min(
            float(np.linalg.norm(m0_up[i] - m0_up[j]))
            for i in range(model.n_det)
            for j in range(i + 1, model.n_det)
        )
        min_pair_diff_dn = min(
            float(np.linalg.norm(m0_dn[i] - m0_dn[j]))
            for i in range(model.n_det)
            for j in range(i + 1, model.n_det)
        )
        print(
            f"[Backflow Gate 1a] n_det={model.n_det} distinct orbital check: "
            f"min||M0_up[i]-M0_up[j]||={min_pair_diff_up:.3e}, "
            f"min||M0_dn[i]-M0_dn[j]||={min_pair_diff_dn:.3e}",
            flush=True,
        )
        if min_pair_diff_up < 1e-4 or min_pair_diff_dn < 1e-4:
            raise AssertionError("Determinant initial orbitals are not sufficiently distinct!")

    # Pick real valid configurations from hilbert and test swapping two spin-up indices
    all_x = np.asarray(hilbert.all_states())
    sample_x = jnp.asarray(all_x[:4])
    idx_dn = jax.vmap(lambda row: jnp.nonzero(row, size=n_dn)[0])(sample_x[:, : lattice.n_sites])
    idx_up = jax.vmap(lambda row: jnp.nonzero(row, size=n_up)[0])(sample_x[:, lattice.n_sites :])
    idx_up_swapped = idx_up.at[:, [0, 2]].set(idx_up[:, [2, 0]])

    log_orig = model.apply(vs_full.variables, sample_x, idx_dn, idx_up, method=model.eval_with_indices)
    log_swap = model.apply(
        vs_full.variables, sample_x, idx_dn, idx_up_swapped, method=model.eval_with_indices
    )
    psi_orig = jnp.exp(log_orig)
    psi_swap = jnp.exp(log_swap)
    swap_rel_err = float(jnp.max(jnp.abs(psi_swap + psi_orig) / jnp.abs(psi_orig)))
    print(f"[Backflow Gate 1a] Spin-up index swap |psi_swap + psi| / |psi| = {swap_rel_err:.3e}", flush=True)
    if swap_rel_err > 1e-13:
        raise AssertionError(f"Backflow antisymmetry leak! err={swap_rel_err:.3e}")

    # FullSumState over all 3,920 states (chunked so float64 cuDNN stays tiny)
    def eval_chunked(states: np.ndarray, chunk: int = 256) -> np.ndarray:
        outs = [np.asarray(vs_full.log_value(states[i : i + chunk])) for i in range(0, len(states), chunk)]
        return np.concatenate(outs, axis=0)

    log_psi_all = eval_chunked(all_x)
    assert not np.any(np.isnan(log_psi_all)), "NaN found in backflow log_psi!"
    raw_psi = np.exp(log_psi_all)
    psi_norm = float(np.linalg.norm(raw_psi))
    psi_nk = raw_psi / psi_norm

    xp, mels = ha_raw.get_conn_padded(all_x)
    log_xp = eval_chunked(xp.reshape(-1, xp.shape[-1])).reshape(xp.shape[:2])
    hpsi_nk = np.sum(np.where(mels != 0.0, mels * np.exp(log_xp) / psi_norm, 0.0), axis=-1)

    h_ed = build_hubbard_sparse_matrix(lattice, n_up, n_dn, t=1.0, t_prime=-0.2, u=8.0)
    ed_idx = _states_to_ed_indices(all_x, lattice.n_sites, n_up, n_dn)
    psi_ed = np.empty_like(psi_nk)
    psi_ed[ed_idx] = psi_nk
    hpsi_ed = (h_ed @ psi_ed)[ed_idx]

    max_hpsi_diff = float(np.max(np.abs(hpsi_nk - hpsi_ed)))
    e_full_nk = float(np.real(vs_full.expect(ha_raw).mean))
    e_full_ed = float(np.real(np.vdot(psi_ed, h_ed @ psi_ed)))
    expect_diff = abs(e_full_nk - e_full_ed)

    print(
        f"[Backflow Gate 1b] n_params={vs_full.n_parameters} | <H>_NK={e_full_nk:.12f}, "
        f"<H>_ED={e_full_ed:.12f}, |diff|={expect_diff:.3e}, max|H*psi diff|={max_hpsi_diff:.3e}",
        flush=True,
    )
    if max_hpsi_diff > 1e-12 or expect_diff > 1e-12 or e_full_nk < e0_ref - 1e-12:
        raise AssertionError("Backflow Gate 1b FullSumState vs ED check failed!")
    return vs_full


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 4 2x4 float64 PeriodicConvBackflow check")
    parser.add_argument("--n-det", type=int, default=1, help="Number of backflow determinants")
    parser.add_argument("--gate1-only", action="store_true", help="Only run Gate 1 swap + FullSum check")
    args = parser.parse_args()

    ref_path = Path(__file__).resolve().parents[1] / "data" / "ed_2x4_u8_tp-0.2.npz"
    e0_ref = float(np.load(ref_path)["e0"])

    lx, ly, n_up, n_dn = 2, 4, 4, 3
    lattice = build_square_torus(lx, ly)
    hilbert = build_hubbard_hilbert(lattice, n_up, n_dn)
    ha_raw = build_hubbard_operator(hilbert, lattice, t=1.0, t_prime=-0.2, u=8.0, conserving=False)
    ha_conserving = build_hubbard_operator(hilbert, lattice, t=1.0, t_prime=-0.2, u=8.0, conserving=True)

    model = PeriodicConvBackflow(
        lattice=lattice,
        n_dn=n_dn,
        n_up=n_up,
        t=1.0,
        t_prime=-0.2,
        channels=24,
        n_blocks=2,
        n_det=args.n_det,
        param_dtype=jnp.float64,
        complex_dtype=jnp.complex128,
    )

    verify_backflow_gate1(lattice, hilbert, ha_raw, model, n_up, n_dn, e0_ref)
    if args.gate1_only:
        print(f"STAGE 4 2x4 GATE 1 (n_det={args.n_det}, float64) PASSED", flush=True)
        return 0

    sampler = nk.sampler.MetropolisFermionHop(
        hilbert,
        graph=build_sampler_graph(lattice),
        spin_symmetric=True,
        n_chains=16,
        sweep_size=16,
    )
    vs = nk.vqs.MCState(
        sampler,
        model,
        n_samples=1024,
        n_discard_per_chain=64,
        chunk_size=256,
        seed=23,
    )
    optimizer = optax.sgd(learning_rate=0.04)
    driver = nk.driver.VMC_SR(
        ha_conserving,
        optimizer,
        diag_shift=1e-2,
        momentum=0.8,
        variational_state=vs,
        chunk_size_bwd=256,
        mode="real",
        use_ntk=True,
    )

    run_dir = default_run_dir("stage4_verify_2x4")
    t0 = time.perf_counter()

    def on_step(step: int, log_data: dict, drv) -> bool:
        stats = log_data[drv._loss_name]
        e_mean = float(np.real(stats.mean))
        e_err = float(stats.error_of_mean)
        r_hat = float(stats.R_hat)
        if e_mean + 3.0 * e_err < e0_ref - 1e-10:
            raise AssertionError(
                f"Variational bound violated at step {step + 1}: {e_mean:.8f} +/- {e_err:.8f} < {e0_ref:.8f}"
            )
        if step == 0 or (step + 1) % 25 == 0:
            elapsed = time.perf_counter() - t0
            print(
                f"[Backflow 2x4] step {step + 1:3d}/150 | E={e_mean:.6f} +/- {e_err:.6f} "
                f"(gap to E0={e_mean - e0_ref:+.6f}) | R_hat={r_hat:.4f} | t={elapsed:.1f}s",
                flush=True,
            )
        if (step + 1) % 50 == 0:
            save_checkpoint(
                run_dir,
                step=step + 1,
                stage="verify_2x4",
                variables=drv.state.variables,
                opt_state=drv._optimizer_state,
                sampler_state=drv.state.sampler_state,
                metrics={"e_mean": e_mean, "e_err": e_err, "r_hat": r_hat},
            )
        return True

    driver.run(n_iter=150, out=None, callback=on_step, show_progress=False)

    # Verify atomic checkpoint round-trip from ~/nqs_runs/stage4_verify_2x4
    ckpt_dir = run_dir / "checkpoints" / "latest"
    restored_vars, _, _, meta = load_checkpoint(
        ckpt_dir,
        variables_template=vs.variables,
        opt_state_template=driver._optimizer_state,
        sampler_state_template=vs.sampler_state,
    )
    assert meta["step"] == 150

    vs_full_trained = nk.vqs.FullSumState(hilbert, model, variables=restored_vars, chunk_size=256)
    e_exact_bf = float(np.real(vs_full_trained.expect(ha_raw).mean))

    vs.n_samples = 4096
    final_stats = vs.expect(ha_conserving)
    e_mc = float(np.real(final_stats.mean))
    err_mc = float(final_stats.error_of_mean)
    r_hat_final = float(final_stats.R_hat)

    sj_ref = -4.730927
    print(
        f"[Backflow 2x4 Final] Exact at trained params = {e_exact_bf:.6f} t | "
        f"MC (4096) = {e_mc:.6f} +/- {err_mc:.6f} t | R_hat={r_hat_final:.4f}\n"
        f"  Slater-Jastrow baseline: {sj_ref:.6f} t (gap {sj_ref - e0_ref:+.6f} t)\n"
        f"  PeriodicConvBackflow:    {e_exact_bf:.6f} t (gap {e_exact_bf - e0_ref:+.6f} t) | "
        f"Exact E0 = {e0_ref:.6f} t\n"
        f"  Checkpoint verified at {ckpt_dir}",
        flush=True,
    )
    if e_exact_bf < e0_ref - 1e-12:
        raise AssertionError("Backflow violated variational bound!")
    print("STAGE 4 2x4 BACKFLOW VERIFICATION PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
