"""Benchmark Stage 4 PeriodicConvBackflow on 4x4 (FP32) and 8x8 dry-run VRAM/timing."""

from __future__ import annotations

import os
import subprocess
import time

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", ".75")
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
from nqs_hubbard.models import PeriodicConvBackflow


def query_nvidia_smi_used_mib() -> float:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        text=True,
    )
    return float(out.strip().splitlines()[0])


def run_4x4_backflow_benchmark(n_steps: int = 120) -> None:
    lattice = build_square_torus(4, 4)
    assert_full_coordination(lattice)
    n_up, n_dn = 7, 7
    hilbert = build_hubbard_hilbert(lattice, n_up, n_dn)
    ha = build_hubbard_operator(hilbert, lattice, t=1.0, t_prime=-0.2, u=8.0, conserving=True)

    model = PeriodicConvBackflow(
        lattice=lattice,
        n_dn=n_dn,
        n_up=n_up,
        t=1.0,
        t_prime=-0.2,
        channels=32,
        n_blocks=3,
        n_det=2,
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
        sampler, model, n_samples=1024, n_discard_per_chain=64, chunk_size=256, seed=7
    )

    # Quick swap antisymmetry check for n_det=2 before benchmarking
    x_probe = hilbert.random_state(jax.random.PRNGKey(1), (4,))
    idx_dn = jax.vmap(lambda row: jnp.nonzero(row, size=n_dn)[0])(x_probe[:, :16])
    idx_up = jax.vmap(lambda row: jnp.nonzero(row, size=n_up)[0])(x_probe[:, 16:])
    idx_up_swap = idx_up.at[:, [0, 3]].set(idx_up[:, [3, 0]])
    psi_o = jnp.exp(model.apply(vs.variables, x_probe, idx_dn, idx_up, method=model.eval_with_indices))
    psi_s = jnp.exp(model.apply(vs.variables, x_probe, idx_dn, idx_up_swap, method=model.eval_with_indices))
    swap_err = float(jnp.max(jnp.abs(psi_s + psi_o) / jnp.abs(psi_o)))
    print(f"[4x4 Backflow] n_det=2 swap antisymmetry rel_err = {swap_err:.3e}", flush=True)
    assert swap_err < 1e-5, f"Swap antisymmetry check failed: {swap_err}"
    lr_sched = optax.cosine_decay_schedule(init_value=0.04, decay_steps=n_steps, alpha=0.1)
    shift_sched = optax.linear_schedule(init_value=2e-2, end_value=1e-3, transition_steps=n_steps)
    driver = nk.driver.VMC_SR(
        ha,
        optax.sgd(lr_sched),
        diag_shift=shift_sched,
        momentum=0.8,
        variational_state=vs,
        chunk_size_bwd=256,
        mode="real",
        use_ntk=True,
    )

    print(f"[4x4 Backflow] n_params={vs.n_parameters}, n_det=2, channels=32, n_blocks=3", flush=True)
    t0 = time.perf_counter()

    def on_step(step: int, log_data: dict, drv) -> bool:
        if step == 0 or (step + 1) % 30 == 0:
            stats = log_data[drv._loss_name]
            vram = query_nvidia_smi_used_mib()
            print(
                f"  step {step + 1:3d}/{n_steps} | E/N={float(np.real(stats.mean)) / 16:.6f} +/- "
                f"{float(stats.error_of_mean) / 16:.6f} t | R_hat={float(stats.R_hat):.4f} | "
                f"VRAM={vram:.0f} MiB | t={time.perf_counter() - t0:.1f}s",
                flush=True,
            )
        return True

    driver.run(n_iter=n_steps, out=None, callback=on_step, show_progress=False)

    vs.n_samples = 4096
    final_stats = vs.expect(ha)
    print(
        f"[4x4 Backflow Final] E/N={float(np.real(final_stats.mean)) / 16:.6f} +/- "
        f"{float(final_stats.error_of_mean) / 16:.6f} t (Slater-Jastrow was -0.688412 t) | "
        f"R_hat={float(final_stats.R_hat):.4f} | elapsed={time.perf_counter() - t0:.1f}s",
        flush=True,
    )


def run_8x8_dry_run(chunk_size: int = 128) -> None:
    lattice = build_square_torus(8, 8)
    assert_full_coordination(lattice)
    assert len(lattice.nn_edges) == 128 and len(lattice.nnn_edges) == 128
    n_up, n_dn = 28, 28
    hilbert = build_hubbard_hilbert(lattice, n_up, n_dn)
    t_op = time.perf_counter()
    ha = build_hubbard_operator(hilbert, lattice, t=1.0, t_prime=-0.2, u=8.0, conserving=True)
    print(f"[8x8 Dry-Run] Hamiltonian built in {time.perf_counter() - t_op:.1f}s", flush=True)

    sample_probe = hilbert.random_state(jax.random.PRNGKey(0), (2,))
    _, mels_probe = ha.get_conn_padded(sample_probe)
    print(f"[8x8 Dry-Run] max_conn per state = {mels_probe.shape[1]}", flush=True)

    model = PeriodicConvBackflow(
        lattice=lattice,
        n_dn=n_dn,
        n_up=n_up,
        t=1.0,
        t_prime=-0.2,
        channels=32,
        n_blocks=3,
        n_det=2,
        param_dtype=jnp.float32,
        complex_dtype=jnp.complex64,
    )
    sampler = nk.sampler.MetropolisFermionHop(
        hilbert,
        graph=build_sampler_graph(lattice),
        spin_symmetric=True,
        n_chains=16,
        sweep_size=64,
    )

    for n_samples in (1024, 4096):
        vs = nk.vqs.MCState(
            sampler,
            model,
            n_samples=n_samples,
            n_discard_per_chain=32,
            chunk_size=chunk_size,
            seed=99,
        )
        driver = nk.driver.VMC_SR(
            ha,
            optax.sgd(0.03),
            diag_shift=1e-2,
            momentum=0.8,
            variational_state=vs,
            chunk_size_bwd=chunk_size,
            mode="real",
            use_ntk=True,
        )
        step_times: list[float] = []
        print(
            f"[8x8 Dry-Run] n_samples={n_samples}, chunk_size={chunk_size}, n_params={vs.n_parameters}",
            flush=True,
        )
        for i in range(4):
            ts = time.perf_counter()
            driver.run(n_iter=1, out=None, show_progress=False)
            dt = time.perf_counter() - ts
            step_times.append(dt)
            vram = query_nvidia_smi_used_mib()
            jax_peak = (jax.devices()[0].memory_stats() or {}).get("peak_bytes_in_use", 0) / (1024**2)
            print(
                f"  dry step {i + 1}/4: {dt:.2f}s | nvidia-smi={vram:.0f} MiB | JAX peak={jax_peak:.0f} MiB",
                flush=True,
            )
        steady_s = float(np.median(step_times[1:]))
        print(f"  steady step time (after JIT): {steady_s:.2f} s/step", flush=True)


def main() -> int:
    assert jax.config.jax_enable_x64 is False
    assert jax.default_backend() == "gpu"
    run_4x4_backflow_benchmark(n_steps=120)
    run_8x8_dry_run(chunk_size=128)
    print("STAGE 4 BENCHMARK & 8x8 DRY-RUN PASSED", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
