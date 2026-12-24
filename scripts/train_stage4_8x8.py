"""Stage 4 resumable 8x8 NQS trainer (compatible with local WSL2 GTX 1650 and Kaggle T4x2)."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", ".85")
os.environ["NETKET_ENABLE_X64"] = "0"

import jax
import jax.numpy as jnp
import netket as nk
import netket.operator.fermion as fermion
import numpy as np
import optax

from nqs_hubbard.checkpointing import (
    append_metrics_jsonl,
    default_run_dir,
    load_checkpoint,
    load_spring_updates,
    save_checkpoint,
)
from nqs_hubbard.hamiltonian import (
    build_hubbard_hilbert,
    build_hubbard_operator,
    build_sampler_graph,
)
from nqs_hubbard.lattice import assert_full_coordination, build_square_torus
from nqs_hubbard.models import (
    PeriodicConvBackflow,
    PeriodicRelPairTransformer,
    PeriodicTransformerPairing,
)
from nqs_hubbard.observables import (
    build_dwave_pair_correlation_operator,
    compute_spin_structure_factor,
)
from nqs_hubbard.optimizers import (
    ClipConsistentSPRINGCallback,
    build_clip_first_optimizer,
    pairing_submodule_norms,
    tree_l2_norm,
)

STAGE_DEFAULTS = {
    "warmup": {
        "n_samples": 1024,
        "steps": 400,
        "lr_start": 0.02,
        "lr_end": 0.003,
        "shift_start": 1e-2,
        "shift_end": 1e-3,
        "max_dp_norm": 15.0,
        "momentum": 0.0,
        "n_discard": 32,
    },
    "main": {
        "n_samples": 4096,
        "steps": 400,
        "lr_start": 0.02,
        "lr_end": 0.002,
        "shift_start": 1e-2,
        "shift_end": 1e-3,
        "max_dp_norm": 15.0,
        "momentum": 0.0,
        "n_discard": 48,
    },
    "polish": {
        "n_samples": 4096,
        "steps": 300,
        "lr_start": 0.002,
        "lr_end": 0.0004,
        "shift_start": 1e-3,
        "shift_end": 3e-4,
        "max_dp_norm": 15.0,
        "momentum": 0.0,
        "n_discard": 48,
    },
}


def query_nvidia_smi_used_mib() -> list[float]:
    """Return used VRAM in MiB per visible GPU (empty list if nvidia-smi unavailable)."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
        )
        return [float(line.strip()) for line in out.strip().splitlines() if line.strip()]
    except Exception:
        return []


def build_double_occ_operator(hilbert, lattice) -> nk.operator.AbstractOperator:
    """Average double occupancy operator (1/N) * sum_i n_{i,up} n_{i,dn}."""
    op = fermion.zero(hilbert, dtype=float)
    for i in range(lattice.n_sites):
        n_dn_i = fermion.number(hilbert, i, sz=-1)
        n_up_i = fermion.number(hilbert, i, sz=1)
        op = op + (n_up_i @ n_dn_i)
    return op * (1.0 / lattice.n_sites)


def build_eval_state_and_run(args, run_dir: Path, lattice, hilbert, ha, model, sampler) -> int:
    """Run a frozen high-precision evaluation pass (default 100,000 samples)."""
    ckpt_dir = run_dir / "checkpoints" / args.checkpoint_tag
    if not ckpt_dir.exists():
        raise FileNotFoundError(f"Checkpoint not found at {ckpt_dir}")

    vs = nk.vqs.MCState(
        sampler,
        model,
        n_samples=args.eval_samples,
        n_discard_per_chain=128,
        chunk_size=args.chunk_size,
        seed=args.seed,
    )
    # Restore parameters + thermalized sampler walkers without touching optimizer state
    variables, _, sampler_state, meta = load_checkpoint(
        ckpt_dir,
        variables_template=vs.variables,
        opt_state_template=None,
        sampler_state_template=vs.sampler_state,
    )
    vs.variables = variables
    vs.sampler_state = sampler_state

    print(
        f"[Eval 8x8] Loaded {ckpt_dir} (stage={meta.get('stage')}, step={meta.get('step')}) | "
        f"Evaluating {args.eval_samples} frozen samples across {jax.device_count()} GPU(s)...",
        flush=True,
    )
    t0 = time.perf_counter()
    vs.sample()
    e_stats = vs.expect(ha)
    d_op = build_double_occ_operator(hilbert, lattice)
    d_stats = vs.expect(d_op)
    dt = time.perf_counter() - t0

    e_total = float(np.real(e_stats.mean))
    e_err_total = float(e_stats.error_of_mean)
    e_per_site = e_total / lattice.n_sites
    e_err_site = e_err_total / lattice.n_sites
    d_occ = float(np.real(d_stats.mean))
    d_err = float(d_stats.error_of_mean)

    # Diagonal spin structure factor S^z(q) from frozen MCMC samples (fast FFT)
    spin_sf = compute_spin_structure_factor(np.asarray(vs.samples), lattice.lx, lattice.ly)

    # Long-range d-wave singlet pair-pair correlations at representative displacements
    dwave_corrs: dict[str, dict[str, float]] = {}
    if lattice.lx >= 4 and lattice.ly >= 4:
        disps = [(2, 0), (3, 0), (lattice.lx // 2, lattice.ly // 2)]
        for dx, dy in disps:
            p_op = build_dwave_pair_correlation_operator(hilbert, lattice, dx, dy, conserving=True)
            p_stats = vs.expect(p_op)
            dwave_corrs[f"({dx},{dy})"] = {
                "mean": float(np.real(p_stats.mean)),
                "err": float(p_stats.error_of_mean),
            }

    result = {
        "lattice": f"{lattice.lx}x{lattice.ly}",
        "checkpoint_tag": args.checkpoint_tag,
        "source_stage": meta.get("stage"),
        "source_step": meta.get("step"),
        "n_samples": args.eval_samples,
        "n_params": int(vs.n_parameters),
        "e_total": e_total,
        "e_total_err": e_err_total,
        "e_per_site": e_per_site,
        "e_per_site_err": e_err_site,
        "r_hat": float(e_stats.R_hat),
        "tau_corr": float(e_stats.tau_corr),
        "double_occ_per_site": d_occ,
        "double_occ_err": d_err,
        "spin_structure_factor": {
            "sz_pi_pi": spin_sf["sz_pi_pi"],
            "sz_pi_pi_err": spin_sf["sz_pi_pi_err"],
            "peak_q_index": spin_sf["peak_q_index"],
            "sz_peak": spin_sf["sz_peak"],
            "sz_peak_err": spin_sf["sz_peak_err"],
        },
        "dwave_pair_corr": dwave_corrs,
        "eval_sec": dt,
        "vram_mib": query_nvidia_smi_used_mib(),
    }
    out_path = run_dir / f"eval_{args.eval_samples}.json"
    tmp_path = out_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    os.replace(tmp_path, out_path)

    print(
        f"[Eval {lattice.lx}x{lattice.ly} Done in {dt:.1f}s] E/N = {e_per_site:.6f} +/- {e_err_site:.6f} t | "
        f"R_hat = {result['r_hat']:.4f} | tau_corr = {result['tau_corr']:.2f} | "
        f"D = {d_occ:.5f} +/- {d_err:.5f} | Sz(pi,pi) = {spin_sf['sz_pi_pi']:.4f}",
        flush=True,
    )
    print(f"Saved evaluation summary to {out_path}", flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 4 resumable 8x8 NQS trainer")
    parser.add_argument("--stage", required=True, choices=["warmup", "main", "polish", "eval"])
    parser.add_argument("--lx", type=int, default=8)
    parser.add_argument("--ly", type=int, default=8)
    parser.add_argument("--n-up", type=int, default=28)
    parser.add_argument("--n-dn", type=int, default=28)
    parser.add_argument("--run-name", default="hubbard_8x8_u8_tp-0.2_relpair4k")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--resume", action="store_true", help="Load checkpoint before running stage")
    parser.add_argument("--checkpoint-tag", default="latest")
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--stop-after", type=int, default=None, help="Stop after N steps in this run")
    parser.add_argument("--n-samples", type=int, default=None)
    parser.add_argument(
        "--arch",
        default="relpair_transformer",
        choices=["relpair_transformer", "transformer_pairing", "conv_backflow"],
    )
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--n-layers", type=int, default=3)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--mlp-ratio", type=int, default=2)
    parser.add_argument("--pair-rank", type=int, default=32)
    parser.add_argument("--n-pair-channels", type=int, default=8)
    parser.add_argument("--backflow-scale", type=float, default=0.50)
    parser.add_argument("--channels", type=int, default=32)
    parser.add_argument("--n-blocks", type=int, default=3)
    parser.add_argument("--n-det", type=int, default=4)
    parser.add_argument("--n-chains", type=int, default=16)
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument("--chunk-size-bwd", type=int, default=None)
    parser.add_argument("--max-dp-norm", type=float, default=None)
    parser.add_argument("--max-step-norm", type=float, default=None, help="Deprecated alias for --max-dp-norm")
    parser.add_argument("--momentum", type=float, default=None)
    parser.add_argument("--lr-start", type=float, default=None)
    parser.add_argument("--lr-end", type=float, default=None)
    parser.add_argument("--shift-start", type=float, default=None)
    parser.add_argument("--shift-end", type=float, default=None)
    parser.add_argument(
        "--orbital-init",
        default="uhf_stripe",
        choices=["free", "uhf_stripe"],
        help="Base orbital initializer ('uhf_stripe' breaks 8x8 open-shell degeneracy)",
    )
    parser.add_argument("--uhf-u-eff", type=float, default=3.5)
    parser.add_argument("--checkpoint-every", type=int, default=25)
    parser.add_argument("--milestone-every", type=int, default=100)
    parser.add_argument("--eval-samples", type=int, default=8192)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # Hard FP32 & physics assertions before training or evaluating
    assert os.environ.get("NETKET_ENABLE_X64") == "0", "NETKET_ENABLE_X64 must be '0'"
    assert jax.config.jax_enable_x64 is False, "jax_enable_x64 must be False"
    assert jnp.zeros(1).dtype == jnp.float32, f"Expected float32, got {jnp.zeros(1).dtype}"
    assert jax.default_backend() == "gpu", f"Expected GPU backend, got {jax.default_backend()}"

    lx, ly = args.lx, args.ly
    n_up, n_dn = args.n_up, args.n_dn
    lattice = build_square_torus(lx, ly)
    if lx >= 3 and ly >= 3:
        assert_full_coordination(lattice)
    if lx == 8 and ly == 8:
        assert len(lattice.nn_edges) == 128
        assert len(lattice.nnn_edges) == 128
        assert n_up == 28 and n_dn == 28

    hilbert = build_hubbard_hilbert(lattice, n_up, n_dn)
    ha = build_hubbard_operator(hilbert, lattice, t=1.0, t_prime=-0.2, u=8.0, conserving=True)
    _, mels_probe = ha.get_conn_padded(hilbert.random_state(jax.random.PRNGKey(0), (2,)))
    expected_max_conn = (n_up + n_dn) * 8 + 1
    if lx >= 3 and ly >= 3:
        assert int(mels_probe.shape[1]) == expected_max_conn, (
            f"Expected max_conn_size={expected_max_conn}, got {mels_probe.shape[1]}"
        )

    chunk_size_bwd = (
        args.chunk_size_bwd if args.chunk_size_bwd is not None else max(16, args.chunk_size // 2)
    )
    run_dir = default_run_dir(args.run_name, base_dir=args.output_dir)
    if args.arch == "relpair_transformer":
        model = PeriodicRelPairTransformer(
            lattice=lattice,
            n_dn=n_dn,
            n_up=n_up,
            t=1.0,
            t_prime=-0.2,
            d_model=args.d_model,
            n_layers=args.n_layers,
            n_heads=args.n_heads,
            mlp_ratio=args.mlp_ratio,
            n_det=args.n_det,
            n_pair_channels=args.n_pair_channels,
            backflow_scale=args.backflow_scale,
            param_dtype=jnp.float32,
            complex_dtype=jnp.complex64,
        )
        arch_desc = (
            f"arch={args.arch}, d_model={args.d_model}, n_layers={args.n_layers}, "
            f"n_det={args.n_det}, n_pair_channels={args.n_pair_channels}, backflow_scale={args.backflow_scale}"
        )
        init_desc = "relpair_d_bcs"
    elif args.arch == "transformer_pairing":
        if lx == 8 and ly == 8:
            assert args.orbital_init == "uhf_stripe", "8x8 open-shell lattice requires orbital_init='uhf_stripe'"
            assert args.n_det == 4, "8x8 open-shell lattice requires n_det=4"
        model = PeriodicTransformerPairing(
            lattice=lattice,
            n_dn=n_dn,
            n_up=n_up,
            t=1.0,
            t_prime=-0.2,
            d_model=args.d_model,
            n_layers=args.n_layers,
            n_heads=args.n_heads,
            mlp_ratio=args.mlp_ratio,
            n_det=args.n_det,
            pair_rank=args.pair_rank,
            backflow_scale=args.backflow_scale,
            orbital_init=args.orbital_init,
            uhf_u_eff=args.uhf_u_eff,
            param_dtype=jnp.float32,
            complex_dtype=jnp.complex64,
        )
        arch_desc = (
            f"arch={args.arch}, d_model={args.d_model}, n_layers={args.n_layers}, "
            f"n_det={args.n_det}, pair_rank={args.pair_rank}, backflow_scale={args.backflow_scale}"
        )
        init_desc = f"{args.orbital_init} (u_eff={args.uhf_u_eff})"
    else:
        model = PeriodicConvBackflow(
            lattice=lattice,
            n_dn=n_dn,
            n_up=n_up,
            t=1.0,
            t_prime=-0.2,
            channels=args.channels,
            n_blocks=args.n_blocks,
            n_det=args.n_det,
            orbital_init=args.orbital_init,
            uhf_u_eff=args.uhf_u_eff,
            param_dtype=jnp.float32,
            complex_dtype=jnp.complex64,
        )
        arch_desc = f"arch={args.arch}, channels={args.channels}, n_blocks={args.n_blocks}, n_det={args.n_det}"
        init_desc = f"{args.orbital_init} (u_eff={args.uhf_u_eff})"

    print(
        f"[8x8 Init] devices={jax.devices()} | run_dir={run_dir} | {arch_desc} | "
        f"chunk=({args.chunk_size},{chunk_size_bwd}) | init={init_desc}",
        flush=True,
    )
    sampler = nk.sampler.MetropolisFermionHop(
        hilbert,
        graph=build_sampler_graph(lattice),
        spin_symmetric=True,
        n_chains=args.n_chains,
        sweep_size=lattice.n_sites,
    )

    if args.stage == "eval":
        return build_eval_state_and_run(args, run_dir, lattice, hilbert, ha, model, sampler)

    cfg = STAGE_DEFAULTS[args.stage]
    n_samples = args.n_samples or cfg["n_samples"]
    total_steps = args.steps or cfg["steps"]
    max_dp_norm = (
        args.max_dp_norm
        if args.max_dp_norm is not None
        else (args.max_step_norm if args.max_step_norm is not None else cfg["max_dp_norm"])
    )
    mom_raw = cfg["momentum"] if args.momentum is None else args.momentum
    momentum = float(mom_raw) if (mom_raw is not None and float(mom_raw) > 0.0) else None
    lr_start = args.lr_start if args.lr_start is not None else cfg["lr_start"]
    lr_end = args.lr_end if args.lr_end is not None else cfg["lr_end"]
    shift_start = args.shift_start if args.shift_start is not None else cfg["shift_start"]
    shift_end = args.shift_end if args.shift_end is not None else cfg["shift_end"]

    if n_samples % args.n_chains != 0:
        raise ValueError(f"n_samples ({n_samples}) must be divisible by n_chains ({args.n_chains})")

    vs = nk.vqs.MCState(
        sampler,
        model,
        n_samples=n_samples,
        n_discard_per_chain=cfg["n_discard"],
        chunk_size=args.chunk_size,
        seed=args.seed,
    )

    lr_sched = optax.cosine_decay_schedule(
        init_value=lr_start,
        decay_steps=total_steps,
        alpha=lr_end / lr_start,
    )
    shift_sched = optax.linear_schedule(
        init_value=shift_start,
        end_value=shift_end,
        transition_steps=total_steps,
    )
    # Clip ||dp|| before applying cosine learning-rate decay
    optimizer = build_clip_first_optimizer(lr_sched, max_dp_norm)
    driver = nk.driver.VMC_SR(
        ha,
        optimizer,
        diag_shift=shift_sched,
        momentum=momentum,
        linear_solver=nk.optimizer.solver.cholesky_with_fallback,
        variational_state=vs,
        chunk_size_bwd=chunk_size_bwd,
        mode="real",
        use_ntk=True,
        on_the_fly=True,
    )

    start_step = 0
    best_e_per_site = float("inf")
    if args.resume:
        ckpt_dir = run_dir / "checkpoints" / args.checkpoint_tag
        if not ckpt_dir.exists():
            raise FileNotFoundError(f"Cannot resume: checkpoint not found at {ckpt_dir}")
        same_stage = False
        meta_preview = json.loads((ckpt_dir / "meta.json").read_text(encoding="utf-8"))
        same_stage = meta_preview.get("stage") == args.stage
        best_e_per_site = float(meta_preview.get("best_e_per_site", float("inf")))

        variables, opt_state, sampler_state, meta = load_checkpoint(
            ckpt_dir,
            variables_template=vs.variables,
            opt_state_template=driver._optimizer_state if same_stage else None,
            sampler_state_template=vs.sampler_state,
        )
        vs.variables = variables
        vs.sampler_state = sampler_state
        if same_stage:
            driver._optimizer_state = opt_state
            start_step = int(meta["step"])
            driver._step_count = start_step
            if momentum is not None:
                spring_template = (
                    driver._old_updates if driver._old_updates is not None else driver.state.parameters
                )
                restored_spring = load_spring_updates(ckpt_dir, spring_template)
                if restored_spring is not None:
                    driver._old_updates = restored_spring
            opt_counts = [
                int(jax.device_get(leaf.count))
                for leaf in jax.tree_util.tree_leaves(
                    driver._optimizer_state,
                    is_leaf=lambda x: hasattr(x, "count") and not callable(x.count),
                )
                if hasattr(leaf, "count") and not callable(leaf.count)
            ]
            opt_count = opt_counts[0] if opt_counts else start_step
            spring_leaves = jax.tree_util.tree_leaves(driver._old_updates) if driver._old_updates is not None else []
            spring_size = sum(int(x.size) for x in spring_leaves if hasattr(x, "size"))
            spring_norm = float(jnp.sqrt(sum(jnp.sum(jnp.square(x)) for x in spring_leaves))) if spring_leaves else 0.0
            walkers_shape = tuple(np.asarray(jax.device_get(vs.sampler_state.σ)).shape)
            print(
                f"[Resume Check] step_count={driver.step_count} | opt_count={opt_count} | "
                f"lr={float(lr_sched(driver.step_count)):.4g} | shift={float(shift_sched(driver.step_count)):.4g} | "
                f"walkers_shape={walkers_shape} | _old_updates_size={spring_size} | ||_old_updates||={spring_norm:.4e}",
                flush=True,
            )
        print(
            f"[Resume] Loaded {ckpt_dir} (prev stage={meta.get('stage')}, step={meta.get('step')}) "
            f"-> continuing {args.stage} from step {start_step}/{total_steps}",
            flush=True,
        )

    remaining_steps = total_steps - start_step
    if args.stop_after is not None:
        remaining_steps = min(remaining_steps, args.stop_after)
    if remaining_steps <= 0:
        print(f"[Stage {args.stage}] Already completed ({start_step}/{total_steps}).", flush=True)
        return 0
    stop_target = start_step + remaining_steps

    auto_chunk = nk.callbacks.AutoChunkSize(
        chunk_size=args.chunk_size,
        chunk_size_bwd=chunk_size_bwd,
        minimum_chunk_size=16,
    )
    stop_nan = nk.callbacks.InvalidLossStopping()

    t_start = time.perf_counter()
    step_cache: dict[str, float] = {
        "acc": float("nan"),
        "docc": float("nan"),
        "esig": float("nan"),
        "frms": float("nan"),
        "fstd": float("nan"),
    }

    class Stage4Callback(nk.callbacks.AbstractCallback):
        """Log metrics and write synchronized checkpoints strictly in on_step_end."""

        def before_parameter_update(self, step: int, log_data: dict, drv) -> None:
            cur_step = step + 1
            should_log = cur_step == start_step + 1 or cur_step % 10 == 0 or cur_step == stop_target
            if should_log:
                acc_val = drv.state.sampler_state.acceptance
                step_cache["acc"] = float(acc_val) if acc_val is not None else float("nan")
                s_np = np.asarray(drv.state.samples)
                ns = lattice.n_sites
                step_cache["docc"] = float(
                    np.mean(s_np[..., :ns].astype(np.float64) * s_np[..., ns:].astype(np.float64))
                )
                el = np.real(np.asarray(drv.state.local_estimators(ha).data)).ravel() / ns
                step_cache["esig"] = float(np.std(el))
                if args.arch in ("transformer_pairing", "relpair_transformer"):
                    s_probe = s_np.reshape(-1, s_np.shape[-1])[:128]
                    bf_rms, bf_std = model.apply(
                        drv.state.variables, s_probe, method=model.compute_backflow_stats
                    )
                    step_cache["frms"] = float(bf_rms)
                    step_cache["fstd"] = float(bf_std)

        def on_step_end(self, step: int, log_data: dict, drv) -> None:
            nonlocal best_e_per_site
            cur_step = step + 1
            stats = log_data[drv._loss_name]
            e_mean = float(np.real(stats.mean))
            e_err = float(stats.error_of_mean)
            e_site = e_mean / lattice.n_sites
            e_site_err = e_err / lattice.n_sites
            r_hat = float(stats.R_hat)
            elapsed = time.perf_counter() - t_start
            should_log = cur_step == start_step + 1 or cur_step % 10 == 0 or cur_step == stop_target
            vram = query_nvidia_smi_used_mib() if should_log else []
            dp_norm = tree_l2_norm(drv._dp)

            is_new_best = np.isfinite(e_site) and r_hat < 1.05 and e_site < best_e_per_site
            if is_new_best:
                best_e_per_site = e_site

            record = {
                "stage": args.stage,
                "step": cur_step,
                "n_samples": n_samples,
                "e_per_site": e_site,
                "e_per_site_err": e_site_err,
                "e_total": e_mean,
                "r_hat": r_hat,
                "tau_corr": float(stats.tau_corr),
                "dp_norm": dp_norm,
                "best_e_per_site": best_e_per_site,
                "elapsed_sec": elapsed,
                "vram_mib": vram,
            }
            if should_log:
                record["acc"] = step_cache["acc"]
                record["double_occ"] = step_cache["docc"]
                record["sig"] = step_cache["esig"]
                if args.arch in ("transformer_pairing", "relpair_transformer"):
                    record["f_rms"] = step_cache["frms"]
                    record["f_std"] = step_cache["fstd"]
            append_metrics_jsonl(run_dir, record)

            if should_log:
                vram_str = "/".join(f"{v:.0f}" for v in vram) if vram else "n/a"
                lr_now = float(lr_sched(cur_step - 1))
                shift_now = float(shift_sched(cur_step - 1))
                eff_dp = min(dp_norm, max_dp_norm) if max_dp_norm > 0.0 else dp_norm
                extra = ""
                if args.arch in ("transformer_pairing", "relpair_transformer"):
                    dn = pairing_submodule_norms(drv._dp)
                    extra = (
                        f" | sig={step_cache['esig']:.4f} | f_rms={step_cache['frms']:.4f} "
                        f"| (j={dn['jas']:.2f},nj={dn['njas']:.2f},g={dn['g0']:.2f},p={dn['proj']:.2f},t={dn['trans']:.2f})"
                    )
                print(
                    f"[{args.stage}] step {cur_step:4d}/{total_steps} | "
                    f"E/N={e_site:.6f} +/- {e_site_err:.6f} t (best={best_e_per_site:.6f}) | "
                    f"R_hat={r_hat:.4f} | acc={step_cache['acc']:.3f} | D={step_cache['docc']:.4f} | "
                    f"||dp||={dp_norm:.2f} | |dth|={lr_now * eff_dp:.4f} | lr={lr_now:.4g} shift={shift_now:.4g}"
                    f"{extra} | VRAM={vram_str} MiB | t={elapsed:.1f}s",
                    flush=True,
                )

            should_ckpt = (
                (args.checkpoint_every > 0 and cur_step % args.checkpoint_every == 0)
                or (args.milestone_every > 0 and cur_step % args.milestone_every == 0)
                or cur_step == stop_target
                or cur_step == total_steps
            )
            if should_ckpt:
                energy_finite = bool(np.isfinite(e_site) and np.isfinite(e_site_err))
                weights_finite = all(
                    bool(jnp.all(jnp.isfinite(leaf)))
                    for leaf in jax.tree_util.tree_leaves(drv.state.variables)
                )
                if not (energy_finite and weights_finite):
                    print(
                        f"[WARNING] Skipping checkpoint at step {cur_step}: "
                        f"energy_finite={energy_finite}, weights_finite={weights_finite}",
                        flush=True,
                    )
                    return

                ckpt_metrics = {
                    "arch": args.arch,
                    "e_per_site": e_site,
                    "e_per_site_err": e_site_err,
                    "best_e_per_site": best_e_per_site,
                    "r_hat": r_hat,
                    "n_samples": n_samples,
                    "n_det": args.n_det,
                    "orbital_init": args.orbital_init,
                    "pair_rank": args.pair_rank,
                    "n_pair_channels": args.n_pair_channels,
                    "backflow_scale": args.backflow_scale,
                    "channels": args.channels,
                    "n_blocks": args.n_blocks,
                }
                if cur_step % args.checkpoint_every == 0 or cur_step == stop_target:
                    save_checkpoint(
                        run_dir,
                        step=cur_step,
                        stage=args.stage,
                        variables=drv.state.variables,
                        opt_state=drv._optimizer_state,
                        sampler_state=drv.state.sampler_state,
                        spring_updates=drv._old_updates,
                        metrics=ckpt_metrics,
                        tag="latest",
                    )
                if args.milestone_every > 0 and cur_step % args.milestone_every == 0:
                    save_checkpoint(
                        run_dir,
                        step=cur_step,
                        stage=args.stage,
                        variables=drv.state.variables,
                        opt_state=drv._optimizer_state,
                        sampler_state=drv.state.sampler_state,
                        spring_updates=drv._old_updates,
                        metrics=ckpt_metrics,
                        tag=f"milestone_{args.stage}_step{cur_step}",
                    )
                if cur_step == total_steps:
                    save_checkpoint(
                        run_dir,
                        step=cur_step,
                        stage=args.stage,
                        variables=drv.state.variables,
                        opt_state=drv._optimizer_state,
                        sampler_state=drv.state.sampler_state,
                        spring_updates=drv._old_updates,
                        metrics=ckpt_metrics,
                        tag=f"stage_{args.stage}",
                    )

    callbacks = (
        [auto_chunk, stop_nan, ClipConsistentSPRINGCallback(max_dp_norm=max_dp_norm), Stage4Callback()]
        if momentum is not None
        else [auto_chunk, stop_nan, Stage4Callback()]
    )
    driver.run(
        n_iter=remaining_steps,
        out=None,
        callback=callbacks,
        show_progress=False,
    )
    print(
        f"[Stage {args.stage}] Finished up to step {stop_target}/{total_steps} "
        f"(driver.step_count={driver.step_count}).",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
