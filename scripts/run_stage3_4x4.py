"""Stage 3 Gate 3 (4x4, 14 electrons, float32/complex64): < 2 GB VRAM and < 1 hour."""

from __future__ import annotations

import os
import subprocess
import time

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", ".75")
# Disable NetKet's default x64 mode BEFORE importing netket so GTX 1650 runs at full FP32 speed.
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
from nqs_hubbard.models import SlaterJastrow


def query_nvidia_smi_used_mib() -> float:
    """Query current GPU VRAM allocation in MiB via nvidia-smi."""
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        text=True,
    )
    return float(out.strip().splitlines()[0])


def main() -> int:
    # Hard safety check: never run 4x4 at 1/32 FP64 throughput on GTX 1650
    assert jax.config.jax_enable_x64 is False, "jax_enable_x64 must be False for 4x4 FP32 run!"
    assert jnp.zeros(1).dtype == jnp.float32, f"Expected float32 default dtype, got {jnp.zeros(1).dtype}"
    assert jax.default_backend() == "gpu", f"Expected GPU backend, got {jax.default_backend()}"

    lx, ly = 4, 4
    n_up, n_dn = 7, 7  # 14 electrons (n = 0.875)
    lattice = build_square_torus(lx, ly)
    assert_full_coordination(lattice)
    assert len(lattice.nn_edges) == 32, f"Expected 32 NN edges, got {len(lattice.nn_edges)}"
    assert len(lattice.nnn_edges) == 32, f"Expected 32 NNN edges, got {len(lattice.nnn_edges)}"
    print(
        f"4x4 coordination verified: {lattice.n_sites} sites, "
        f"NN={len(lattice.nn_edges)}, NNN={len(lattice.nnn_edges)}"
    )

    hilbert = build_hubbard_hilbert(lattice, n_up, n_dn)
    ha_nk = build_hubbard_operator(hilbert, lattice, t=1.0, t_prime=-0.2, u=8.0)

    model = SlaterJastrow(
        lattice=lattice,
        n_dn=n_dn,
        n_up=n_up,
        t=1.0,
        t_prime=-0.2,
        param_dtype=jnp.float32,
        complex_dtype=jnp.complex64,
    )

    sampler = nk.sampler.MetropolisFermionHop(
        hilbert,
        graph=build_sampler_graph(lattice),
        spin_symmetric=True,
        n_chains=16,
        sweep_size=32,
    )
    vs = nk.vqs.MCState(
        sampler,
        model,
        n_samples=1024,
        n_discard_per_chain=64,
        chunk_size=256,
        seed=42,
    )
    optimizer = optax.sgd(learning_rate=0.05)
    driver = nk.driver.VMC_SR(
        ha_nk,
        optimizer,
        diag_shift=1e-2,
        variational_state=vs,
        chunk_size_bwd=256,
        mode="real",
    )

    peak_nvidia_mib = query_nvidia_smi_used_mib()
    t0 = time.perf_counter()
    n_steps = 200

    def on_step(step: int, log_data: dict, drv) -> bool:
        nonlocal peak_nvidia_mib
        stats = log_data[drv._loss_name]
        e_mean = float(np.real(stats.mean))
        e_err = float(stats.error_of_mean)
        r_hat = float(stats.R_hat)

        if np.isnan(e_mean) or np.isnan(e_err):
            raise AssertionError(f"NaN detected at step {step + 1}!")

        if step == 0 or (step + 1) % 20 == 0:
            vram_mib = query_nvidia_smi_used_mib()
            peak_nvidia_mib = max(peak_nvidia_mib, vram_mib)
            elapsed = time.perf_counter() - t0
            print(
                f"[4x4] step {step + 1:3d}/{n_steps} | E/N={e_mean / lattice.n_sites:.6f} +/- "
                f"{e_err / lattice.n_sites:.6f} t | E={e_mean:.4f} | R_hat={r_hat:.4f} | "
                f"VRAM={vram_mib:.0f} MiB | t={elapsed:.1f}s",
                flush=True,
            )
        return True

    driver.run(n_iter=n_steps, out=None, callback=on_step, show_progress=False)

    # Final evaluation pass
    vs.n_samples = 4096
    final_stats = vs.expect(ha_nk)
    peak_nvidia_mib = max(peak_nvidia_mib, query_nvidia_smi_used_mib())
    total_time = time.perf_counter() - t0

    jax_stats = jax.devices()[0].memory_stats() or {}
    jax_peak_mib = jax_stats.get("peak_bytes_in_use", 0) / (1024**2)

    e_final = float(np.real(final_stats.mean))
    err_final = float(final_stats.error_of_mean)
    r_hat_final = float(final_stats.R_hat)

    print(
        f"[Gate 3] Final 4x4 (4096 samples, {total_time:.1f}s): "
        f"E/N={e_final / lattice.n_sites:.6f} +/- {err_final / lattice.n_sites:.6f} t | "
        f"R_hat={r_hat_final:.4f} | peak nvidia-smi={peak_nvidia_mib:.0f} MiB | "
        f"JAX peak={jax_peak_mib:.0f} MiB"
    )

    if peak_nvidia_mib >= 2048.0:
        raise AssertionError(f"VRAM exceeded 2 GB limit: {peak_nvidia_mib:.0f} MiB")
    if total_time >= 3600.0:
        raise AssertionError(f"Runtime exceeded 1 hour limit: {total_time:.1f}s")
    if r_hat_final > 1.05:
        raise AssertionError(f"MCMC convergence warning: R_hat={r_hat_final:.4f} > 1.05")

    print("STAGE 3 GATE 3 (4x4 FP32/COMPLEX64, <2GB VRAM, <1H) PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
