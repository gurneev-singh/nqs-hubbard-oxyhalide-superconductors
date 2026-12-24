"""Cross-lattice relative-kernel & Stage 4/5 checkpoint transfer helpers."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Any

import jax.numpy as jnp
import numpy as np
from flax import serialization
from flax.core import FrozenDict, freeze, unfreeze

from nqs_hubbard.lattice import SquareTorusLattice

RELATIVE_VECTOR_ZERO_PAD_KEYS = {"g_rel", "g_rel_imag", "jastrow_same", "jastrow_opp", "R_rel"}


def _min_signed_offsets(length: int) -> np.ndarray:
    """Map raw torus index 0..L-1 to minimum signed coordinate in [-L//2, L//2]."""
    raw = np.arange(length, dtype=np.int64)
    return np.where(2 * raw <= length, raw, raw - length)


def transfer_torus_relative_array(
    arr: np.ndarray,
    src_lx: int,
    src_ly: int,
    dst_lx: int,
    dst_ly: int,
    *,
    boundary_fill: str = "zero",
) -> np.ndarray:
    """Map a relative-displacement parameter array (..., src_N) onto (..., dst_N).

    Supports symmetric Nyquist splitting on even source tori when scaling up, and
    either zero-padding ('zero') or Nyquist edge-ring average fill ('ring_mean')
    for unseen long-range displacements.
    """
    src_np = np.asarray(arr)
    src_n = src_lx * src_ly
    if src_np.shape[-1] != src_n:
        raise ValueError(f"Expected last dim {src_n} for {src_lx}x{src_ly}, got {src_np.shape}")
    if src_lx == dst_lx and src_ly == dst_ly:
        return src_np.copy()

    prefix_shape = src_np.shape[:-1]
    src_grid = src_np.reshape(*prefix_shape, src_lx, src_ly)
    dst_grid = np.zeros((*prefix_shape, dst_lx, dst_ly), dtype=src_np.dtype)

    sx_vals = _min_signed_offsets(dst_lx)
    sy_vals = _min_signed_offsets(dst_ly)

    def _source_weights(offset: int, length: int) -> list[tuple[int, float]]:
        if length % 2 == 0 and abs(offset) == length // 2:
            # Nyquist displacement +-L/2 represents the same folded boundary index on source.
            return [(length // 2, 0.5)]
        if abs(offset) <= length // 2:
            return [(offset % length, 1.0)]
        return []

    in_mask = np.zeros((dst_lx, dst_ly), dtype=bool)
    for dx_t, sx in enumerate(sx_vals):
        wx = _source_weights(int(sx), src_lx)
        if not wx:
            continue
        for dy_t, sy in enumerate(sy_vals):
            wy = _source_weights(int(sy), src_ly)
            if not wy:
                continue
            in_mask[dx_t, dy_t] = True
            for ix, cx in wx:
                for iy, cy in wy:
                    dst_grid[..., dx_t, dy_t] += (cx * cy) * src_grid[..., ix, iy]

    if boundary_fill == "ring_mean":
        src_sx = np.abs(_min_signed_offsets(src_lx))[:, None]
        src_sy = np.abs(_min_signed_offsets(src_ly))[None, :]
        ring_mask = (src_sx == src_lx // 2) | (src_sy == src_ly // 2)
        ring_vals = src_grid[..., ring_mask]
        fill_val = np.mean(ring_vals, axis=-1, keepdims=True)
        for dx_t in range(dst_lx):
            for dy_t in range(dst_ly):
                if not in_mask[dx_t, dy_t]:
                    dst_grid[..., dx_t, dy_t] = fill_val[..., 0]
    elif boundary_fill != "zero":
        raise ValueError(f"Unknown boundary_fill={boundary_fill!r}")

    return dst_grid.reshape(*prefix_shape, dst_lx * dst_ly)


def transfer_relpair_variables(
    src_variables: Any,
    src_lattice: SquareTorusLattice,
    dst_lattice: SquareTorusLattice,
    *,
    dst_template_variables: Any | None = None,
) -> Any:
    """Transfer PeriodicRelPairTransformer or ComplexRelPair variables across torus sizes.

    Works identically across matching architectures (8x8 -> 8x8 exact roundtrip,
    8x8 -> 12x12 -> 16x16 relative-kernel expansion, and Stage 4 -> ComplexRelPair).
    """
    src_unfrozen = unfreeze(src_variables)
    src_params = src_unfrozen.get("params", src_unfrozen)

    if dst_template_variables is not None:
        dst_unfrozen = unfreeze(dst_template_variables)
        has_params_wrapper = "params" in dst_unfrozen
        dst_params = dst_unfrozen["params"] if has_params_wrapper else dst_unfrozen
    else:
        has_params_wrapper = "params" in src_unfrozen
        dst_params = {}

    def _copy_leaf(src_leaf: Any, name: str) -> np.ndarray:
        arr = np.asarray(src_leaf)
        if name in RELATIVE_VECTOR_ZERO_PAD_KEYS:
            return transfer_torus_relative_array(
                arr, src_lattice.lx, src_lattice.ly, dst_lattice.lx, dst_lattice.ly, boundary_fill="zero"
            )
        if name == "rel_bias":
            return transfer_torus_relative_array(
                arr,
                src_lattice.lx,
                src_lattice.ly,
                dst_lattice.lx,
                dst_lattice.ly,
                boundary_fill="ring_mean",
            )
        return arr.copy()

    def _merge_tree(src_node: dict[str, Any], dst_node: dict[str, Any]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        keys = set(dst_node.keys()) | set(src_node.keys()) if dst_template_variables is None else set(dst_node.keys())
        for key in keys:
            if key not in src_node:
                out[key] = dst_node[key]
                continue
            s_val = src_node[key]
            d_val = dst_node.get(key)
            if isinstance(s_val, dict):
                out[key] = _merge_tree(s_val, d_val if isinstance(d_val, dict) else {})
            else:
                mapped = _copy_leaf(s_val, key)
                if d_val is not None:
                    d_arr = np.asarray(d_val)
                    if mapped.shape != d_arr.shape:
                        raise ValueError(
                            f"Shape mismatch transferring key {key!r}: mapped {mapped.shape} vs target {d_arr.shape}"
                        )
                    mapped = mapped.astype(d_arr.dtype, copy=False)
                out[key] = jnp.asarray(mapped)
        return out

    wants_frozen = (
        isinstance(dst_template_variables, FrozenDict)
        if dst_template_variables is not None
        else isinstance(src_variables, FrozenDict)
    )

    def _finalize(tree: dict[str, Any]) -> Any:
        return freeze(tree) if wants_frozen else tree

    merged_params = _merge_tree(src_params, dst_params)
    merged_params = {
        k: v for k, v in merged_params.items()
    }
    if has_params_wrapper:
        result = dict(dst_unfrozen) if dst_template_variables is not None else dict(src_unfrozen)
        result["params"] = merged_params
        return _finalize(result)
    return _finalize(merged_params)


def load_stage4_variables_from_path(
    path: str | Path,
    *,
    checkpoint_tag: str = "latest",
) -> tuple[Any, dict[str, Any]]:
    """Load raw Stage 4 Flax variables dict & meta.json from a run dir, ckpt dir, or zip archive."""
    src = Path(path)
    if not src.exists():
        raise FileNotFoundError(f"Transfer source not found: {src}")

    if src.is_file() and src.suffix == ".zip":
        with zipfile.ZipFile(src, "r") as zf:
            names = set(zf.namelist())
            var_candidates = [
                f"checkpoints/{checkpoint_tag}/variables.mpack",
                f"{checkpoint_tag}/variables.mpack",
                "variables.mpack",
            ]
            meta_candidates = [
                f"checkpoints/{checkpoint_tag}/meta.json",
                f"{checkpoint_tag}/meta.json",
                "meta.json",
            ]
            var_name = next((n for n in var_candidates if n in names), None)
            if var_name is None:
                var_name = next((n for n in sorted(names) if n.endswith(f"/{checkpoint_tag}/variables.mpack")), None)
            if var_name is None:
                raise FileNotFoundError(f"Could not locate {checkpoint_tag}/variables.mpack in {src}")
            meta_name = var_name[: -len("variables.mpack")] + "meta.json"
            raw_vars = serialization.msgpack_restore(zf.read(var_name))
            meta = json.loads(zf.read(meta_name).decode("utf-8")) if meta_name in names else {}
            return freeze(raw_vars), meta

    if (src / "variables.mpack").exists():
        ckpt_dir = src
    elif (src / "checkpoints" / checkpoint_tag / "variables.mpack").exists():
        ckpt_dir = src / "checkpoints" / checkpoint_tag
    elif (src / checkpoint_tag / "variables.mpack").exists():
        ckpt_dir = src / checkpoint_tag
    else:
        raise FileNotFoundError(f"Could not locate variables.mpack for tag={checkpoint_tag!r} under {src}")

    raw_vars = serialization.msgpack_restore((ckpt_dir / "variables.mpack").read_bytes())
    meta_path = ckpt_dir / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    return freeze(raw_vars), meta
