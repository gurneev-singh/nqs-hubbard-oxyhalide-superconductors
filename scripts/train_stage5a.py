"""Stage 5a resumable NQS calibration & cross-lattice fine-tuning script (8x8 -> 12x12 -> 16x16)."""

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
    build_sampler_graph,
    build_twisted_hubbard_operator,
)
from nqs_hubbard.lattice import SquareTorusLattice, assert_full_coordination, build_square_torus
from nqs_hubbard.models import PeriodicComplexRelPairTransformer, PeriodicRelPairTransformer
from nqs_hubbard.observables import (
    build_dwave_pair_correlation_operator,
    build_momentum_occupancy_operator,
    build_onebody_greens_operator,
    canonical_torus_offset,
    compute_charge_structure_factor,
    compute_dwave_disconnected_wick,
    compute_spin_structure_factor,
    required_dwave_greens_offsets,
    unique_torus_pair_displacements,
)
from nqs_hubbard.optimizers import (
    ClipConsistentSPRINGCallback,
    build_clip_first_optimizer,
    pairing_submodule_norms,
    tree_l2_norm,
)
from nqs_hubbard.transfer import load_stage4_variables_from_path, transfer_relpair_variables

STAGE_DEFAULTS = {
    "calibrate": {
        "n_samples": 4096,
        "steps": 250,
        "lr_start": 0.02,
        "lr_end": 0.002,
        "shift_start": 1e-2,
        "shift_end": 1e-3,
        "max_dp_norm": 15.0,
        "momentum": 0.0,
        "n_discard": 48,
    },
    "transfer": {
        "n_samples": 2048,
        "steps": 150,
        "lr_start": 0.005,
        "lr_end": 0.0005,
        "shift_start": 3e-3,
        "shift_end": 5e-4,
        "max_dp_norm": 12.0,
        "momentum": 0.0,
        "n_discard": 48,
    },
    "polish": {
        "n_samples": 4096,
        "steps": 200,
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


def build_double_occ_operator(hilbert, lattice: SquareTorusLattice) -> nk.operator.AbstractOperator:
    """Average double occupancy operator (1/N) * sum_i n_{i,up} n_{i,dn}."""
    op = fermion.zero(hilbert, dtype=float)
    for i in range(lattice.n_sites):
        op = op + (fermion.number(hilbert, i, sz=1) @ fermion.number(hilbert, i, sz=-1))
    return op * (1.0 / lattice.n_sites)


def select_eval_pair_displacements(
    lx: int, ly: int, *, max_points: int = 8
) -> list[tuple[int, int, float]]:
    """Select representative torus displacements spanning short to antipodal (L/2, L/2)."""
    all_disps = unique_torus_pair_displacements(lx, ly, min_r=2.0)
    if len(all_disps) <= max_points:
        return all_disps
    idx = np.unique(np.linspace(0, len(all_disps) - 1, max_points, dtype=int))
    return [all_disps[int(i)] for i in idx]


def build_stage5a_model(args, lattice: SquareTorusLattice):
    """Instantiate PeriodicRelPairTransformer or PeriodicComplexRelPairTransformer."""
    use_complex = args.arch == "complex_relpair" or args.flux_x != 0.0 or args.flux_y != 0.0
    cls = PeriodicComplexRelPairTransformer if use_complex else PeriodicRelPairTransformer
    model = cls(
        lattice=lattice,
        n_dn=args.n_dn,
        n_up=args.n_up,
        t=args.t,
        t_prime=args.t_prime,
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
    resolved_arch = "complex_relpair" if use_complex else "relpair_transformer"
    return model, resolved_arch


def run_stage5a_eval(args, run_dir: Path, lattice: SquareTorusLattice, hilbert, ha, model, sampler) -> int:
    """Evaluate frozen energy, D, S^z(q), N(q), radial P_dd(r), and optional n(k)."""
    ckpt_dir = run_dir / "checkpoints" / args.checkpoint_tag
    if not ckpt_dir.exists():
        raise FileNotFoundError(f"Checkpoint not found at {ckpt_dir}")

    vs = nk.vqs.MCState(
        sampler,
        model,
        n_samples=args.eval_samples,
        n_discard_per_chain=args.eval_discard,
        chunk_size=args.chunk_size,
        seed=args.seed,
    )
    variables, _, sampler_state, meta = load_checkpoint(
        ckpt_dir,
        variables_template=vs.variables,
        opt_state_template=None,
        sampler_state_template=vs.sampler_state,
    )
    vs.variables = variables
    vs.sampler_state = sampler_state

    print(
        f"[Stage5a Eval {lattice.lx}x{lattice.ly}] Loaded {ckpt_dir} (stage={meta.get('stage')}, step={meta.get('step')}) | "
        f"U={args.u}, t'={args.t_prime}, n=({args.n_up},{args.n_dn}), flux=({args.flux_x},{args.flux_y}) | "
        f"samples={args.eval_samples} across {jax.device_count()} GPU(s)...",
        flush=True,
    )
    t0 = time.perf_counter()
    vs.sample()
    e_stats = vs.expect(ha)
    d_stats = vs.expect(build_double_occ_operator(hilbert, lattice))

    samples_np = np.asarray(vs.samples)
    spin_sf = compute_spin_structure_factor(samples_np, lattice.lx, lattice.ly)
    charge_sf = compute_charge_structure_factor(samples_np, lattice.lx, lattice.ly)

    dwave_corrs: dict[str, dict[str, float]] = {}
    long_range_vals: list[float] = []
    long_range_vars: list[float] = []
    selected_disps = select_eval_pair_displacements(lattice.lx, lattice.ly, max_points=args.eval_max_disps)
    for dx, dy, dist in selected_disps:
        p_op = build_dwave_pair_correlation_operator(hilbert, lattice, dx, dy, conserving=True)
        p_stats = vs.expect(p_op)
        mean_val = float(np.real(p_stats.mean))
        err_val = float(p_stats.error_of_mean)
        dwave_corrs[f"({dx},{dy})"] = {"dist": dist, "mean": mean_val, "err": err_val}
        if dist >= 2.8:
            long_range_vals.append(mean_val)
            long_range_vars.append(err_val ** 2)

    p_dd_lr_mean = float(np.mean(long_range_vals)) if long_range_vals else float("nan")
    p_dd_lr_err = (
        float(np.sqrt(np.sum(long_range_vars)) / len(long_range_vals))
        if long_range_vals
        else float("nan")
    )

    greens_map: dict[str, dict[str, float]] = {}
    dwave_vertex: dict[str, dict[str, float]] = {}
    p_vtx_lr_vals: list[float] = []
    p_vtx_lr_vars: list[float] = []
    if args.eval_vertex:
        needed_offsets = required_dwave_greens_offsets(selected_disps, lattice.lx, lattice.ly)
        g_means: dict[tuple[int, int], float] = {}
        g_errs: dict[tuple[int, int], float] = {}
        for ox, oy in needed_offsets:
            if ox == 0 and oy == 0:
                g0_val = float((args.n_up + args.n_dn) / (2.0 * lattice.n_sites))
                g_means[(0, 0)] = g0_val
                g_errs[(0, 0)] = 0.0
                greens_map["(0,0)"] = {"mean": g0_val, "err": 0.0}
            else:
                g_op = build_onebody_greens_operator(hilbert, lattice, ox, oy, conserving=True)
                g_st = vs.expect(g_op)
                gm = float(np.real(g_st.mean))
                ge = float(g_st.error_of_mean)
                g_means[(ox, oy)] = gm
                g_errs[(ox, oy)] = ge
                greens_map[f"({ox},{oy})"] = {"mean": gm, "err": ge}
        for dx, dy, dist in selected_disps:
            key_str = f"({dx},{dy})"
            p_tot = dwave_corrs[key_str]["mean"]
            p_tot_err = dwave_corrs[key_str]["err"]
            p_disc, p_disc_err = compute_dwave_disconnected_wick(
                dx, dy, lattice.lx, lattice.ly, g_means, g_errs
            )
            v_val = p_tot - p_disc
            v_err = float(np.hypot(p_tot_err, p_disc_err))
            dwave_vertex[key_str] = {
                "dist": dist,
                "vertex": v_val,
                "vertex_err": v_err,
                "disconnected": p_disc,
                "disconnected_err": p_disc_err,
            }
            if dist >= 2.8:
                p_vtx_lr_vals.append(v_val)
                p_vtx_lr_vars.append(v_err ** 2)

    p_vtx_lr_mean = float(np.mean(p_vtx_lr_vals)) if p_vtx_lr_vals else float("nan")
    p_vtx_lr_err = (
        float(np.sqrt(np.sum(p_vtx_lr_vars)) / len(p_vtx_lr_vals))
        if p_vtx_lr_vals
        else float("nan")
    )

    momentum_occ: dict[str, dict[str, float]] = {}
    if args.eval_nk:
        k_points = {
            "(0,0)": (0.0, 0.0),
            "(pi/2,pi/2)": (0.5 * np.pi, 0.5 * np.pi),
            "(pi,0)": (np.pi, 0.0),
            "(pi,pi)": (np.pi, np.pi),
        }
        for k_label, (kx, ky) in k_points.items():
            op_k = build_momentum_occupancy_operator(hilbert, lattice, kx, ky, conserving=True)
            k_stats = vs.expect(op_k)
            momentum_occ[k_label] = {
                "mean": float(np.real(k_stats.mean)),
                "err": float(k_stats.error_of_mean),
            }

    dt = time.perf_counter() - t0
    e_total = float(np.real(e_stats.mean))
    e_total_err = float(e_stats.error_of_mean)
    e_per_site = e_total / lattice.n_sites
    e_per_site_err = e_total_err / lattice.n_sites
    d_occ = float(np.real(d_stats.mean))
    d_err = float(d_stats.error_of_mean)

    result = {
        "lattice": f"{lattice.lx}x{lattice.ly}",
        "n_up": args.n_up,
        "n_dn": args.n_dn,
        "filling": float((args.n_up + args.n_dn) / lattice.n_sites),
        "u": args.u,
        "t": args.t,
        "t_prime": args.t_prime,
        "flux": [args.flux_x, args.flux_y],
        "checkpoint_tag": args.checkpoint_tag,
        "source_stage": meta.get("stage"),
        "source_step": meta.get("step"),
        "n_samples": args.eval_samples,
        "n_params": int(vs.n_parameters),
        "e_total": e_total,
        "e_total_err": e_total_err,
        "e_per_site": e_per_site,
        "e_per_site_err": e_per_site_err,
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
        "charge_structure_factor": {
            "n_pi_pi": charge_sf["n_pi_pi"],
            "n_pi_pi_err": charge_sf["n_pi_pi_err"],
            "n_qmin": charge_sf["n_qmin"],
            "n_qmin_err": charge_sf["n_qmin_err"],
            "peak_q_index": charge_sf["peak_q_index"],
            "n_peak": charge_sf["n_peak"],
            "n_peak_err": charge_sf["n_peak_err"],
        },
        "dwave_pair_corr": dwave_corrs,
        "dwave_long_range_mean": {"mean": p_dd_lr_mean, "err": p_dd_lr_err},
        "dwave_vertex_corr": dwave_vertex,
        "dwave_vertex_long_range_mean": {"mean": p_vtx_lr_mean, "err": p_vtx_lr_err},
        "onebody_greens": greens_map,
        "momentum_occupancy": momentum_occ,
        "eval_sec": dt,
        "vram_mib": query_nvidia_smi_used_mib(),
    }

    out_path = run_dir / f"eval_stage5a_{args.eval_samples}.json"
    tmp_path = out_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    os.replace(tmp_path, out_path)

    vtx_str = f" | P_dd_vtx(r>=2.8)={p_vtx_lr_mean:.5f}+/-{p_vtx_lr_err:.5f}" if args.eval_vertex else ""
    print(
        f"[Stage5a Eval Done in {dt:.1f}s] E/N={e_per_site:.6f}+/-{e_per_site_err:.6f} | "
        f"D={d_occ:.5f} | Sz(pi,pi)={spin_sf['sz_pi_pi']:.4f} (peak={spin_sf['sz_peak']:.4f}) | "
        f"N(qmin)={charge_sf['n_qmin']:.4f} | P_dd(r>=2.8)={p_dd_lr_mean:.5f}+/-{p_dd_lr_err:.5f}{vtx_str}",
        flush=True,
    )
    print(f"Saved Stage 5a evaluation summary to {out_path}", flush=True)
    return 0


def build_slater_relative_geminal(
    lattice: SquareTorusLattice,
    n_elec: int,
    n_det: int,
    *,
    t: float = 1.0,
    t_prime: float = -0.2,
) -> np.ndarray:
    """Build unpaired Fermi-sea relative-displacement Slater profiles of shape (n_det, n_sites)."""
    lx, ly = lattice.lx, lattice.ly
    n_sites = lattice.n_sites
    kxs = 2.0 * np.pi * np.arange(lx) / lx
    kys = 2.0 * np.pi * np.arange(ly) / ly
    kx, ky = np.meshgrid(kxs, kys, indexing="ij")
    eps = -2.0 * t * (np.cos(kx) + np.cos(ky)) - 4.0 * t_prime * np.cos(kx) * np.cos(ky)
    eps_sorted = np.sort(eps.ravel())
    mu = float(eps_sorted[min(max(n_elec - 1, 0), n_sites - 1)])

    dx_grid = np.arange(lx)[:, None, None, None]
    dy_grid = np.arange(ly)[None, :, None, None]
    cos_kr = np.cos(kx[None, None, :, :] * dx_grid + ky[None, None, :, :] * dy_grid)

    out = np.zeros((n_det, n_sites), dtype=np.float64)
    target_norm = np.sqrt(float(n_elec) / float(n_sites))
    for k in range(n_det):
        # Alternate symmetric cos(kx)/cos(ky) tie-breakers across determinants on open shells.
        tie = -1e-6 * (np.cos(kx) if (k % 2 == 0) else np.cos(ky))
        order = np.argsort((eps + tie).ravel(), kind="mergesort")
        occ = np.zeros(n_sites, dtype=np.float64)
        occ[order[:n_elec]] = 1.0
        if k >= 2:
            # Tiny even-parity Fermi-window perturbation keeps determinants linearly independent.
            smear_dir = (np.cos(kx) ** 2 if (k % 2 == 0) else np.cos(ky) ** 2).ravel()
            occ = occ + (0.005 * (k // 2)) * np.exp(-((eps.ravel() - mu) / 0.75) ** 2) * smear_dir
        occ_2d = occ.reshape(lx, ly)
        vec = np.mean(occ_2d[None, None, :, :] * cos_kr, axis=(-2, -1)).ravel()
        norm = max(float(np.linalg.norm(vec)), 1e-12)
        out[k] = vec / norm * target_norm
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 5a Hubbard calibration & scaling trainer")
    parser.add_argument("--stage", required=True, choices=["calibrate", "transfer", "polish", "eval"])
    parser.add_argument("--lx", type=int, default=8)
    parser.add_argument("--ly", type=int, default=8)
    parser.add_argument("--n-up", type=int, default=28)
    parser.add_argument("--n-dn", type=int, default=28)
    parser.add_argument("--t", type=float, default=1.0)
    parser.add_argument("--t-prime", type=float, default=-0.2)
    parser.add_argument("--u", type=float, default=8.0)
    parser.add_argument("--flux-x", type=float, default=0.0)
    parser.add_argument("--flux-y", type=float, default=0.0)
    parser.add_argument("--arch", default="relpair_transformer", choices=["relpair_transformer", "complex_relpair"])
    parser.add_argument(
        "--init-geminal",
        default="bcs",
        choices=["bcs", "slater"],
        help="Initial relative geminal when not resuming or transfer-initializing: bcs (d+is) or slater (Fermi sea)",
    )
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--checkpoint-tag", default="latest")
    parser.add_argument("--init-from-ckpt", default=None, help="Run dir, ckpt dir, or zip archive for transfer init")
    parser.add_argument("--init-ckpt-tag", default="latest")
    parser.add_argument("--init-lx", type=int, default=8)
    parser.add_argument("--init-ly", type=int, default=8)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--stop-after", type=int, default=None)
    parser.add_argument("--n-samples", type=int, default=None)
    parser.add_argument("--n-discard", type=int, default=None)
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--n-layers", type=int, default=3)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--mlp-ratio", type=int, default=2)
    parser.add_argument("--n-det", type=int, default=4)
    parser.add_argument("--n-pair-channels", type=int, default=8)
    parser.add_argument("--backflow-scale", type=float, default=0.50)
    parser.add_argument("--n-chains", type=int, default=16)
    parser.add_argument("--sweep-size", type=int, default=None)
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument("--chunk-size-bwd", type=int, default=None)
    parser.add_argument("--max-dp-norm", type=float, default=None)
    parser.add_argument("--momentum", type=float, default=None)
    parser.add_argument("--lr-start", type=float, default=None)
    parser.add_argument("--lr-end", type=float, default=None)
    parser.add_argument("--shift-start", type=float, default=None)
    parser.add_argument("--shift-end", type=float, default=None)
    parser.add_argument("--checkpoint-every", type=int, default=25)
    parser.add_argument("--milestone-every", type=int, default=100)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--eval-samples", type=int, default=8192)
    parser.add_argument("--eval-discard", type=int, default=128)
    parser.add_argument("--eval-max-disps", type=int, default=8)
    parser.add_argument("--eval-nk", action="store_true")
    parser.add_argument("--eval-vertex", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    assert os.environ.get("NETKET_ENABLE_X64") == "0", "NETKET_ENABLE_X64 must be '0'"
    assert jax.config.jax_enable_x64 is False, "jax_enable_x64 must be False"
    assert jnp.zeros(1).dtype == jnp.float32
    assert jax.default_backend() == "gpu", f"Expected GPU backend, got {jax.default_backend()}"

    lattice = build_square_torus(args.lx, args.ly)
    if args.lx >= 3 and args.ly >= 3:
        assert_full_coordination(lattice)
    hilbert = build_hubbard_hilbert(lattice, args.n_up, args.n_dn)
    ha = build_twisted_hubbard_operator(
        hilbert,
        lattice,
        t=args.t,
        t_prime=args.t_prime,
        u=args.u,
        flux=(args.flux_x, args.flux_y),
        conserving=True,
    )
    graph = build_sampler_graph(lattice)
    sweep_size = args.sweep_size if args.sweep_size is not None else lattice.n_sites
    sampler = nk.sampler.MetropolisFermionHop(
        hilbert,
        graph=graph,
        spin_symmetric=True,
        n_chains=args.n_chains,
        sweep_size=sweep_size,
    )
    model, resolved_arch = build_stage5a_model(args, lattice)
    run_dir = default_run_dir(args.run_name, base_dir=args.output_dir)

    if args.stage == "eval":
        return run_stage5a_eval(args, run_dir, lattice, hilbert, ha, model, sampler)

    cfg = STAGE_DEFAULTS[args.stage]
    n_samples = args.n_samples if args.n_samples is not None else cfg["n_samples"]
    total_steps = args.steps if args.steps is not None else cfg["steps"]
    n_discard = args.n_discard if args.n_discard is not None else cfg["n_discard"]
    max_dp_norm = args.max_dp_norm if args.max_dp_norm is not None else cfg["max_dp_norm"]
    mom_raw = cfg["momentum"] if args.momentum is None else args.momentum
    momentum = float(mom_raw) if (mom_raw is not None and float(mom_raw) > 0.0) else None
    lr_start = args.lr_start if args.lr_start is not None else cfg["lr_start"]
    lr_end = args.lr_end if args.lr_end is not None else cfg["lr_end"]
    shift_start = args.shift_start if args.shift_start is not None else cfg["shift_start"]
    shift_end = args.shift_end if args.shift_end is not None else cfg["shift_end"]
    chunk_size_bwd = (
        args.chunk_size_bwd if args.chunk_size_bwd is not None else max(16, args.chunk_size // 2)
    )

    if n_samples % args.n_chains != 0:
        raise ValueError(f"n_samples ({n_samples}) must be divisible by n_chains ({args.n_chains})")

    vs = nk.vqs.MCState(
        sampler,
        model,
        n_samples=n_samples,
        n_discard_per_chain=n_discard,
        chunk_size=args.chunk_size,
        seed=args.seed,
    )

    if args.init_from_ckpt and not args.resume:
        src_lattice = build_square_torus(args.init_lx, args.init_ly)
        src_vars, src_meta = load_stage4_variables_from_path(
            args.init_from_ckpt, checkpoint_tag=args.init_ckpt_tag
        )
        vs.variables = transfer_relpair_variables(
            src_vars, src_lattice, lattice, dst_template_variables=vs.variables
        )
        print(
            f"[Transfer Init] {args.init_lx}x{args.init_ly} -> {args.lx}x{args.ly} | "
            f"source={args.init_from_ckpt} ({args.init_ckpt_tag}, step={src_meta.get('step')})",
            flush=True,
        )
    elif args.init_geminal == "slater" and not args.resume:
        g_slater = build_slater_relative_geminal(
            lattice, args.n_up, args.n_det, t=args.t, t_prime=args.t_prime
        )
        params = dict(vs.parameters)
        params["g_rel"] = jnp.asarray(g_slater / max(float(model.g_scale), 1e-6), dtype=jnp.float32)
        if "R_rel" in params:
            params["R_rel"] = params["R_rel"].at[:, 0, :].set(
                jnp.asarray(g_slater, dtype=jnp.float32)
            )
        if args.u <= 4.0 and "jastrow_opp" in params:
            params["jastrow_opp"] = params["jastrow_opp"].at[0].set(
                jnp.asarray(-0.35, dtype=jnp.float32)
            )
        vs.parameters = params
        print(
            f"[Slater Init] geminal=slater | U={args.u:.2f} | "
            f"g_rel={tuple(params['g_rel'].shape)} | jastrow_opp[0]={float(params['jastrow_opp'][0]):.3f}",
            flush=True,
        )

    lr_sched = optax.cosine_decay_schedule(
        init_value=lr_start, decay_steps=total_steps, alpha=lr_end / lr_start
    )
    shift_sched = optax.linear_schedule(
        init_value=shift_start, end_value=shift_end, transition_steps=total_steps
    )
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
        print(
            f"[Resume] Loaded {ckpt_dir} (stage={meta.get('stage')}, step={meta.get('step')}) -> "
            f"{args.stage} from {start_step}/{total_steps}",
            flush=True,
        )

    print(
        f"[Stage5a {args.stage}] {args.lx}x{args.ly} n=({args.n_up},{args.n_dn}) U={args.u} t'={args.t_prime} "
        f"flux=({args.flux_x},{args.flux_y}) | arch={resolved_arch} n_params={vs.n_parameters} | "
        f"samples={n_samples} chunk=({args.chunk_size},{chunk_size_bwd}) devices={jax.device_count()} | run_dir={run_dir}",
        flush=True,
    )

    remaining_steps = total_steps - start_step
    if args.stop_after is not None:
        remaining_steps = min(remaining_steps, args.stop_after)
    if remaining_steps <= 0:
        print(f"[Stage5a {args.stage}] Already completed ({start_step}/{total_steps}).", flush=True)
        return 0
    stop_target = start_step + remaining_steps

    auto_chunk = nk.callbacks.AutoChunkSize(
        chunk_size=args.chunk_size, chunk_size_bwd=chunk_size_bwd, minimum_chunk_size=16
    )
    stop_nan = nk.callbacks.InvalidLossStopping()
    t_start = time.perf_counter()
    step_cache = {"acc": float("nan"), "docc": float("nan"), "esig": float("nan"), "frms": float("nan")}

    class Stage5aCallback(nk.callbacks.AbstractCallback):
        def before_parameter_update(self, step: int, log_data: dict, drv) -> None:
            cur_step = step + 1
            should_log = cur_step == start_step + 1 or (args.log_every > 0 and cur_step % args.log_every == 0) or cur_step == stop_target
            if not should_log:
                return
            acc_val = drv.state.sampler_state.acceptance
            step_cache["acc"] = float(acc_val) if acc_val is not None else float("nan")
            s_np = np.asarray(drv.state.samples)
            ns = lattice.n_sites
            step_cache["docc"] = float(np.mean(s_np[..., :ns].astype(np.float64) * s_np[..., ns:].astype(np.float64)))
            el = np.real(np.asarray(drv.state.local_estimators(ha).data)).ravel() / ns
            step_cache["esig"] = float(np.std(el))
            s_probe = s_np.reshape(-1, s_np.shape[-1])[: min(64, s_np.size // s_np.shape[-1])]
            bf_rms, _ = model.apply(drv.state.variables, s_probe, method=model.compute_backflow_stats)
            step_cache["frms"] = float(bf_rms)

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
            should_log = cur_step == start_step + 1 or (args.log_every > 0 and cur_step % args.log_every == 0) or cur_step == stop_target
            vram = query_nvidia_smi_used_mib() if should_log else []
            dp_norm = tree_l2_norm(drv._dp)

            if np.isfinite(e_site) and r_hat < 1.05 and e_site < best_e_per_site:
                best_e_per_site = e_site

            record = {
                "stage": args.stage,
                "step": cur_step,
                "n_samples": n_samples,
                "e_per_site": e_site,
                "e_per_site_err": e_site_err,
                "r_hat": r_hat,
                "dp_norm": dp_norm,
                "best_e_per_site": best_e_per_site,
                "elapsed_sec": elapsed,
                "vram_mib": vram,
            }
            if should_log:
                record["acc"] = step_cache["acc"]
                record["double_occ"] = step_cache["docc"]
                record["sig"] = step_cache["esig"]
                record["f_rms"] = step_cache["frms"]
            append_metrics_jsonl(run_dir, record)

            if should_log:
                vram_str = "/".join(f"{v:.0f}" for v in vram) if vram else "n/a"
                lr_now = float(lr_sched(cur_step - 1))
                shift_now = float(shift_sched(cur_step - 1))
                eff_dp = min(dp_norm, max_dp_norm) if max_dp_norm > 0.0 else dp_norm
                dn = pairing_submodule_norms(drv._dp)
                print(
                    f"[{args.stage}] step {cur_step:4d}/{total_steps} | "
                    f"E/N={e_site:.6f} +/- {e_site_err:.6f} t (best={best_e_per_site:.6f}) | "
                    f"R_hat={r_hat:.4f} | acc={step_cache['acc']:.3f} | D={step_cache['docc']:.4f} | "
                    f"||dp||={dp_norm:.2f} | |dth|={lr_now * eff_dp:.4f} | sig={step_cache['esig']:.4f} | "
                    f"f_rms={step_cache['frms']:.4f} | (j={dn['jas']:.2f},nj={dn['njas']:.2f},g={dn['g0']:.2f},p={dn['proj']:.2f},t={dn['trans']:.2f}) | "
                    f"lr={lr_now:.4g} shift={shift_now:.4g} | VRAM={vram_str} MiB | t={elapsed:.1f}s",
                    flush=True,
                )

            should_ckpt = (
                (args.checkpoint_every > 0 and cur_step % args.checkpoint_every == 0)
                or (args.milestone_every > 0 and cur_step % args.milestone_every == 0)
                or cur_step == stop_target
                or cur_step == total_steps
            )
            if not should_ckpt:
                return
            energy_finite = bool(np.isfinite(e_site) and np.isfinite(e_site_err))
            weights_finite = all(
                bool(jnp.all(jnp.isfinite(leaf)))
                for leaf in jax.tree_util.tree_leaves(drv.state.variables)
            )
            if not (energy_finite and weights_finite):
                print(f"[WARNING] Skipping checkpoint at step {cur_step}: non-finite values.", flush=True)
                return

            ckpt_metrics = {
                "arch": resolved_arch,
                "lx": args.lx,
                "ly": args.ly,
                "n_up": args.n_up,
                "n_dn": args.n_dn,
                "u": args.u,
                "t": args.t,
                "t_prime": args.t_prime,
                "flux": [args.flux_x, args.flux_y],
                "e_per_site": e_site,
                "e_per_site_err": e_site_err,
                "best_e_per_site": best_e_per_site,
                "r_hat": r_hat,
                "n_samples": n_samples,
                "d_model": args.d_model,
                "n_layers": args.n_layers,
                "n_heads": args.n_heads,
                "mlp_ratio": args.mlp_ratio,
                "n_det": args.n_det,
                "n_pair_channels": args.n_pair_channels,
                "backflow_scale": args.backflow_scale,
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
        [auto_chunk, stop_nan, ClipConsistentSPRINGCallback(max_dp_norm=max_dp_norm), Stage5aCallback()]
        if momentum is not None
        else [auto_chunk, stop_nan, Stage5aCallback()]
    )
    driver.run(n_iter=remaining_steps, out=None, callback=callbacks, show_progress=False)
    print(f"[Stage5a {args.stage}] Finished up to step {stop_target}/{total_steps}.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
