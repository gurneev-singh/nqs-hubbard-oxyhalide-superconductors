"""Stage 3 Gates 1 & 2 (2x4 in float64/complex128): zero sign leaks and variational bound."""

from __future__ import annotations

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

from nqs_hubbard.ed import build_hubbard_sparse_matrix, spin_sector_masks
from nqs_hubbard.hamiltonian import (
    build_hubbard_hilbert,
    build_hubbard_operator,
    build_sampler_graph,
)
from nqs_hubbard.lattice import build_square_torus
from nqs_hubbard.models import SlaterJastrow, log_slater_from_indices


def _states_to_ed_indices(all_states: np.ndarray, n_sites: int, n_up: int, n_dn: int) -> np.ndarray:
    """Map NetKet SpinOrbitalFermions configurations (dn then up) to ed.py basis indices."""
    up_masks = spin_sector_masks(n_sites, n_up)
    dn_masks = spin_sector_masks(n_sites, n_dn)
    up_lookup = {int(m): idx for idx, m in enumerate(up_masks)}
    dn_lookup = {int(m): idx for idx, m in enumerate(dn_masks)}

    weights = (1 << np.arange(n_sites, dtype=np.int64))
    dn_bits = all_states[:, :n_sites].astype(np.int64) @ weights
    up_bits = all_states[:, n_sites:].astype(np.int64) @ weights
    n_dn_states = len(dn_masks)
    return np.asarray(
        [up_lookup[int(u_m)] * n_dn_states + dn_lookup[int(d_m)] for u_m, d_m in zip(up_bits, dn_bits)],
        dtype=np.int64,
    )


def gate_1_sign_and_fullsum(
    lattice,
    hilbert,
    ha_raw,
    ha_conserving,
    model: SlaterJastrow,
    n_up: int,
    n_dn: int,
    e0_ref: float,
) -> nk.vqs.FullSumState:
    """Gate 1: test electron-index antisymmetry and FullSumState E_loc vs ed_2x4.py."""
    assert jax.config.jax_enable_x64 is True

    vs_full = nk.vqs.FullSumState(hilbert, model, chunk_size=256, seed=7)
    phi_up = vs_full.parameters["phi_up"]

    # Gate 1a: swap two occupied spin-up electron indices directly in first quantization.
    r_up = jnp.array([[0, 2, 5, 7], [1, 3, 4, 6]], dtype=jnp.int32)
    r_up_swapped = jnp.array([[2, 0, 5, 7], [1, 6, 4, 3]], dtype=jnp.int32)

    log_orig = log_slater_from_indices(phi_up, r_up, jnp.complex128)
    log_swap = log_slater_from_indices(phi_up, r_up_swapped, jnp.complex128)

    assert not bool(jnp.any(jnp.isnan(log_orig))) and not bool(jnp.any(jnp.isnan(log_swap)))
    psi_orig = jnp.exp(log_orig)
    psi_swap = jnp.exp(log_swap)
    swap_rel_err = float(jnp.max(jnp.abs(psi_swap + psi_orig) / jnp.abs(psi_orig)))
    # Ensure at least one configuration has a negative determinant sign (phase == pi)
    has_neg_phase = bool(jnp.any(jnp.abs(jnp.imag(log_orig) - jnp.pi) < 1e-10) or jnp.any(jnp.abs(jnp.imag(log_swap) - jnp.pi) < 1e-10))
    print(f"[Gate 1a] Electron-index swap |psi_swap + psi| / |psi| = {swap_rel_err:.3e} | neg phase i*pi seen={has_neg_phase}")
    if swap_rel_err > 1e-13 or not has_neg_phase:
        raise AssertionError("Gate 1a antisymmetry or complex phase check failed!")

    # Gate 1b: FullSumState over all 3,920 states vs independent SciPy ED Hamiltonian.
    all_x = np.asarray(hilbert.all_states())
    log_psi_all = np.asarray(vs_full.log_value(all_x))
    assert not np.any(np.isnan(log_psi_all)), "NaN found in log_psi!"
    raw_psi = np.exp(log_psi_all)
    psi_norm = float(np.linalg.norm(raw_psi))
    psi_nk = raw_psi / psi_norm

    # Compute local energy E_loc(x) from NetKet connected configurations (both raw and conserving operators)
    xp, mels = ha_raw.get_conn_padded(all_x)
    log_xp = np.asarray(vs_full.log_value(xp.reshape(-1, xp.shape[-1]))).reshape(xp.shape[:2])
    ratio = np.where(mels != 0.0, np.exp(log_xp - log_psi_all[:, None]), 0.0)
    e_loc_nk = np.sum(mels * ratio, axis=-1)

    xp_c, mels_c = ha_conserving.get_conn_padded(all_x)
    log_xp_c = np.asarray(vs_full.log_value(xp_c.reshape(-1, xp_c.shape[-1]))).reshape(xp_c.shape[:2])
    ratio_c = np.where(mels_c != 0.0, np.exp(log_xp_c - log_psi_all[:, None]), 0.0)
    e_loc_conserving = np.sum(mels_c * ratio_c, axis=-1)

    # Independent ED Hamiltonian in ed.py basis ordering
    h_ed = build_hubbard_sparse_matrix(lattice, n_up, n_dn, t=1.0, t_prime=-0.2, u=8.0)
    ed_idx = _states_to_ed_indices(all_x, lattice.n_sites, n_up, n_dn)
    psi_ed = np.empty_like(psi_nk)
    psi_ed[ed_idx] = psi_nk

    e_loc_ed_in_ed_order = (h_ed @ psi_ed) / psi_ed
    e_loc_ed = e_loc_ed_in_ed_order[ed_idx]

    # Compare normalized H*psi (undivided by psi) and E_loc across non-nodal states
    hpsi_nk = np.sum(np.where(mels != 0.0, mels * np.exp(log_xp) / psi_norm, 0.0), axis=-1)
    hpsi_ed = (h_ed @ psi_ed)[ed_idx]
    max_hpsi_diff = float(np.max(np.abs(hpsi_nk - hpsi_ed)))

    mask = np.abs(psi_nk) > 1e-8
    max_eloc_diff = float(np.max(np.abs(e_loc_nk[mask] - e_loc_ed[mask])))
    max_eloc_conserving_diff = float(np.max(np.abs(e_loc_conserving[mask] - e_loc_ed[mask])))
    e_full_nk = float(np.real(vs_full.expect(ha_raw).mean))
    e_full_ed = float(np.real(np.vdot(psi_ed, h_ed @ psi_ed)))
    expect_diff = abs(e_full_nk - e_full_ed)

    print(
        f"[Gate 1b] FullSumState (3920 states): <H>_NK={e_full_nk:.12f}, "
        f"<H>_ED={e_full_ed:.12f}, |diff|={expect_diff:.3e}, "
        f"max|H*psi diff|={max_hpsi_diff:.3e}, max|E_loc diff|={max_eloc_diff:.3e}, "
        f"max|E_loc conserving diff|={max_eloc_conserving_diff:.3e}"
    )
    if (
        max_hpsi_diff > 1e-12
        or max_eloc_diff > 1e-9
        or max_eloc_conserving_diff > 1e-9
        or expect_diff > 1e-12
        or e_full_nk < e0_ref - 1e-12
    ):
        raise AssertionError("Gate 1b FullSumState vs ED verification failed!")

    print("[Gate 1] PASSED: zero sign leaks and machine-precision match to ed_2x4.py")
    return vs_full


def gate_2_vmc_2x4(
    hilbert,
    lattice,
    ha_raw,
    ha_conserving,
    model: SlaterJastrow,
    e0_ref: float,
) -> None:
    """Gate 2: VMC on 2x4 converges cleanly above E0 without dipping below it."""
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
        seed=11,
    )
    optimizer = optax.sgd(learning_rate=0.05)
    driver = nk.driver.VMC_SR(
        ha_conserving,
        optimizer,
        diag_shift=1e-2,
        variational_state=vs,
        chunk_size_bwd=256,
        mode="real",
    )

    t0 = time.perf_counter()

    def on_step(step: int, log_data: dict, drv) -> bool:
        stats = log_data[drv._loss_name]
        e_mean = float(np.real(stats.mean))
        e_err = float(stats.error_of_mean)
        r_hat = float(stats.R_hat)

        if e_mean + 3.0 * e_err < e0_ref - 1e-10:
            raise AssertionError(
                f"Variational violation at step {step}: E={e_mean:.8f} +/- {e_err:.8f} < E0={e0_ref:.8f}"
            )
        if (step + 1) % 30 == 0 or step == 0:
            print(
                f"[Gate 2] step {step + 1:3d} | E={e_mean:.6f} +/- {e_err:.6f} "
                f"(above E0 by {e_mean - e0_ref:+.6f}) | R_hat={r_hat:.4f}"
            )
        return True

    driver.run(n_iter=150, out=None, callback=on_step, show_progress=False)

    # Final higher-precision evaluation + exact FullSum cross-check at trained parameters
    vs.n_samples = 4096
    final_stats = vs.expect(ha_conserving)
    e_final = float(np.real(final_stats.mean))
    err_final = float(final_stats.error_of_mean)
    r_hat_final = float(final_stats.R_hat)

    vs_full_trained = nk.vqs.FullSumState(hilbert, model, variables=vs.variables, chunk_size=256)
    e_exact_trained = float(np.real(vs_full_trained.expect(ha_raw).mean))

    dt = time.perf_counter() - t0
    print(
        f"[Gate 2] Final 2x4 VMC (4096 samples, {dt:.1f}s): "
        f"E={e_final:.6f} +/- {err_final:.6f} | Exact at trained params={e_exact_trained:.6f} | "
        f"E0_ED={e0_ref:.6f} | R_hat={r_hat_final:.4f}"
    )

    if e_exact_trained < e0_ref - 1e-12 or e_final + 3.0 * err_final < e0_ref:
        raise AssertionError("Final energy violated variational lower bound E0!")
    if r_hat_final > 1.05:
        raise AssertionError(f"MCMC convergence warning: R_hat={r_hat_final:.4f} > 1.05")
    if abs(e_final - e_exact_trained) > max(4.0 * err_final, 0.02):
        raise AssertionError("MCState final estimate deviates significantly from FullSumState!")

    print("[Gate 2] PASSED: 2x4 VMC converges cleanly above E0 with zero sign leaks")


def main() -> int:
    ref_path = Path(__file__).resolve().parents[1] / "data" / "ed_2x4_u8_tp-0.2.npz"
    ref = np.load(ref_path)
    e0_ref = float(ref["e0"])

    lx, ly, n_up, n_dn = 2, 4, 4, 3
    lattice = build_square_torus(lx, ly)
    assert len(lattice.nn_edges) == 12 and len(lattice.nnn_edges) == 8
    hilbert = build_hubbard_hilbert(lattice, n_up, n_dn)
    ha_raw = build_hubbard_operator(hilbert, lattice, t=1.0, t_prime=-0.2, u=8.0, conserving=False)
    ha_conserving = build_hubbard_operator(hilbert, lattice, t=1.0, t_prime=-0.2, u=8.0, conserving=True)

    model = SlaterJastrow(
        lattice=lattice,
        n_dn=n_dn,
        n_up=n_up,
        t=1.0,
        t_prime=-0.2,
        param_dtype=jnp.float64,
        complex_dtype=jnp.complex128,
    )

    gate_1_sign_and_fullsum(lattice, hilbert, ha_raw, ha_conserving, model, n_up, n_dn, e0_ref)
    gate_2_vmc_2x4(hilbert, lattice, ha_raw, ha_conserving, model, e0_ref)
    print("STAGE 3 GATES 1 & 2 (2x4 FP64) PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
