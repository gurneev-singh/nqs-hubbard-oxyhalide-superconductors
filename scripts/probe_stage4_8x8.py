"""Stage 4 8x8 5-step probe: hard assertions, on_the_fly=False vs True, and ~/nqs_runs summary."""

from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import time
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", ".75")
os.environ["NETKET_ENABLE_X64"] = "0"

import jax
import jax.numpy as jnp
import netket as nk
import numpy as np
import optax

from nqs_hubbard.checkpointing import default_run_dir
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


def probe_mode(
    *,
    hilbert,
    ha,
    sampler,
    model: PeriodicConvBackflow,
    n_samples: int,
    chunk_size: int,
    on_the_fly: bool,
    n_steps: int = 5,
) -> dict:
    """Run n_steps on 8x8, separating Step 1 JIT compile from Steps 2..n_steps steady state."""
    assert n_steps >= 2
    vs = nk.vqs.MCState(
        sampler,
        model,
        n_samples=n_samples,
        n_discard_per_chain=32,
        chunk_size=chunk_size,
        seed=99,
    )
    auto_chunk = nk.callbacks.AutoChunkSize(
        chunk_size=chunk_size,
        chunk_size_bwd=chunk_size,
        minimum_chunk_size=16,
    )
    driver = nk.driver.VMC_SR(
        ha,
        optax.sgd(0.03),
        diag_shift=1e-2,
        momentum=0.8,
        linear_solver=nk.optimizer.solver.cholesky_with_fallback,
        variational_state=vs,
        chunk_size_bwd=chunk_size,
        mode="real",
        use_ntk=True,
        on_the_fly=on_the_fly,
    )

    step_times: list[float] = []
    peak_nvidia_mib = query_nvidia_smi_used_mib()
    last_energy = None

    print(
        f"\n[8x8 Probe] on_the_fly={on_the_fly} | n_samples={n_samples} | "
        f"init chunk_size={chunk_size} | n_params={vs.n_parameters}",
        flush=True,
    )
    for step in range(n_steps):
        ts = time.perf_counter()
        cb_list = [auto_chunk] if step == 0 else None
        driver.run(n_iter=1, out=None, callback=cb_list, show_progress=False)
        dt = time.perf_counter() - ts
        step_times.append(dt)
        vram_mib = query_nvidia_smi_used_mib()
        peak_nvidia_mib = max(peak_nvidia_mib, vram_mib)
        jax_peak_mib = (jax.devices()[0].memory_stats() or {}).get("peak_bytes_in_use", 0) / (1024**2)
        stats = driver._loss_stats
        e_per_site = float(np.real(stats.mean)) / 64.0
        last_energy = e_per_site
        label = "JIT step 1" if step == 0 else f"steady {step + 1}/{n_steps}"
        print(
            f"  [{label}] {dt:.2f}s | E/N={e_per_site:.5f} | "
            f"chunk={vs.chunk_size}/{driver.chunk_size_bwd} | "
            f"nvidia-smi={vram_mib:.0f} MiB | JAX peak={jax_peak_mib:.0f} MiB",
            flush=True,
        )

    steady_times = step_times[1:]
    return {
        "on_the_fly": on_the_fly,
        "n_samples": n_samples,
        "init_chunk_size": chunk_size,
        "tuned_chunk_size": int(vs.chunk_size) if vs.chunk_size is not None else None,
        "tuned_chunk_size_bwd": int(driver.chunk_size_bwd) if driver.chunk_size_bwd is not None else None,
        "n_params": int(vs.n_parameters),
        "jit_step1_sec": float(step_times[0]),
        "steady_step_times_sec": [float(t) for t in steady_times],
        "steady_median_sec": float(np.median(steady_times)),
        "steady_mean_sec": float(np.mean(steady_times)),
        "peak_nvidia_smi_mib": float(peak_nvidia_mib),
        "jax_peak_mib": float((jax.devices()[0].memory_stats() or {}).get("peak_bytes_in_use", 0) / (1024**2)),
        "last_e_per_site": last_energy,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="5-step 8x8 VRAM and on_the_fly timing probe")
    parser.add_argument(
        "--sample-counts",
        type=int,
        nargs="+",
        default=[1024, 4096],
        help="Sample counts to benchmark (e.g. 1024 4096)",
    )
    parser.add_argument("--chunk-size", type=int, default=128)
    parser.add_argument("--channels", type=int, default=32)
    parser.add_argument("--n-blocks", type=int, default=3)
    parser.add_argument("--n-det", type=int, default=2)
    parser.add_argument("--n-steps", type=int, default=5)
    parser.add_argument(
        "--on-the-fly-only",
        action="store_true",
        help="Run only on_the_fly=True (avoids BFC fragmentation from dense Jacobian)",
    )
    args = parser.parse_args()

    # Hard FP32 & 8x8 physics assertions before running
    assert os.environ.get("NETKET_ENABLE_X64") == "0", "NETKET_ENABLE_X64 must be '0'"
    assert jax.config.jax_enable_x64 is False, "jax_enable_x64 must be False"
    assert jnp.zeros(1).dtype == jnp.float32, f"Expected float32, got {jnp.zeros(1).dtype}"
    assert jax.default_backend() == "gpu", f"Expected GPU backend, got {jax.default_backend()}"

    lx, ly = 8, 8
    n_up, n_dn = 28, 28
    lattice = build_square_torus(lx, ly)
    assert_full_coordination(lattice)
    assert len(lattice.nn_edges) == 128, f"Expected 128 NN edges, got {len(lattice.nn_edges)}"
    assert len(lattice.nnn_edges) == 128, f"Expected 128 NNN edges, got {len(lattice.nnn_edges)}"

    hilbert = build_hubbard_hilbert(lattice, n_up, n_dn)
    t_op = time.perf_counter()
    ha = build_hubbard_operator(hilbert, lattice, t=1.0, t_prime=-0.2, u=8.0, conserving=True)
    op_build_sec = time.perf_counter() - t_op

    probe_x = hilbert.random_state(jax.random.PRNGKey(0), (2,))
    _, probe_mels = ha.get_conn_padded(probe_x)
    max_conn_size = int(probe_mels.shape[1])
    assert max_conn_size == 449, f"Expected max_conn_size == 449, got {max_conn_size}"
    print(
        f"[8x8 Assertions OK] NETKET_ENABLE_X64=0, FP32, {n_up}up/{n_dn}dn, "
        f"NN=128, NNN=128, max_conn_size={max_conn_size} (built in {op_build_sec:.1f}s)",
        flush=True,
    )

    model = PeriodicConvBackflow(
        lattice=lattice,
        n_dn=n_dn,
        n_up=n_up,
        t=1.0,
        t_prime=-0.2,
        channels=args.channels,
        n_blocks=args.n_blocks,
        n_det=args.n_det,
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

    modes = (True,) if args.on_the_fly_only else (True, False)
    results = []
    for n_samples in args.sample_counts:
        for on_the_fly in modes:
            try:
                res = probe_mode(
                    hilbert=hilbert,
                    ha=ha,
                    sampler=sampler,
                    model=model,
                    n_samples=n_samples,
                    chunk_size=args.chunk_size,
                    on_the_fly=on_the_fly,
                    n_steps=args.n_steps,
                )
                results.append(res)
            except Exception as exc:
                print(
                    f"[8x8 Probe] n_samples={n_samples}, on_the_fly={on_the_fly} failed: {exc}",
                    flush=True,
                )
                results.append(
                    {"n_samples": n_samples, "on_the_fly": on_the_fly, "error": str(exc)}
                )
            finally:
                gc.collect()
                jax.clear_caches()

    run_dir = default_run_dir("stage4_8x8_probe")
    ns_tag = "_".join(str(x) for x in args.sample_counts)
    mode_tag = "_otf" if args.on_the_fly_only else ""
    summary_path = run_dir / f"probe_ns{ns_tag}_ch{args.channels}_det{args.n_det}{mode_tag}.json"
    summary = {
        "lattice": "8x8",
        "n_up": n_up,
        "n_dn": n_dn,
        "u": 8.0,
        "t": 1.0,
        "t_prime": -0.2,
        "max_conn_size": max_conn_size,
        "op_build_sec": op_build_sec,
        "stage2_3_4_baselines": {
            "2x4_ed_e0": -4.940229225006,
            "2x4_slater_jastrow_exact": -4.730927,
            "2x4_backflow_ndet1_exact": -4.903080,
            "4x4_slater_jastrow_e_per_site": -0.688412,
            "4x4_backflow_ndet2_e_per_site": -0.720918,
            "4x4_backflow_ndet2_err": 0.001476,
        },
        "results": results,
    }
    tmp_path = summary_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    os.replace(tmp_path, summary_path)
    print(f"\nSaved 8x8 probe summary to {summary_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
