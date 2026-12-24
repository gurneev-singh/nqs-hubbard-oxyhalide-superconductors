"""Custom optimizer helpers and clip-consistent SPRING recursion for NetKet VMC_SR."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import netket as nk
import numpy as np
import optax


def tree_l2_norm(pytree: Any) -> float:
    """Compute global L2 norm of a JAX PyTree in float32."""
    leaves = jax.tree_util.tree_leaves(pytree)
    if not leaves:
        return 0.0
    sq = sum(float(jnp.sum(jnp.square(jnp.asarray(x, dtype=jnp.float32)))) for x in leaves)
    return float(np.sqrt(sq))


def pairing_submodule_norms(tree: dict[str, Any]) -> dict[str, float]:
    """Compute per-submodule L2 norms for pairing-transformer parameter/update trees."""
    jas = {k: v for k, v in tree.items() if k.startswith("jastrow")}
    njas = {k: v for k, v in tree.items() if k.startswith("njastrow")}
    g0 = {k: v for k, v in tree.items() if k in ("g0", "g_rel")}
    proj = {k: v for k, v in tree.items() if k.startswith("pair_proj") or k.startswith("ln_") or k == "R_rel"}
    trans = {k: v for k, v in tree.items() if k not in jas and k not in njas and k not in g0 and k not in proj}
    return {
        "total": tree_l2_norm(tree),
        "jas": tree_l2_norm(jas),
        "njas": tree_l2_norm(njas),
        "g0": tree_l2_norm(g0),
        "proj": tree_l2_norm(proj),
        "trans": tree_l2_norm(trans),
    }


def build_clip_first_optimizer(lr_schedule: Any, max_dp_norm: float):
    """Build optax optimizer that clips ||dp|| before applying learning-rate decay."""
    if max_dp_norm > 0.0:
        return optax.chain(
            optax.clip_by_global_norm(float(max_dp_norm)),
            optax.sgd(learning_rate=lr_schedule),
        )
    return optax.sgd(learning_rate=lr_schedule)


class ClipConsistentSPRINGCallback(nk.callbacks.AbstractCallback):
    """Rescale VMC_SR._old_updates by the pre-lr clip ratio so SPRING does not wind up."""

    max_dp_norm: float = nk.utils.struct.field(pytree_node=False)

    def __init__(self, max_dp_norm: float = 5.0) -> None:
        self.max_dp_norm = float(max_dp_norm)

    @property
    def callback_order(self) -> int:
        # Execute before loggers and checkpointing so _old_updates matches clipped dp
        return -10

    def on_step_end(self, step: int, log_data: dict, driver) -> None:
        if driver._old_updates is None or self.max_dp_norm <= 0.0:
            return
        dp_norm = tree_l2_norm(driver._dp)
        if not np.isfinite(dp_norm) or dp_norm <= self.max_dp_norm:
            return
        clip_ratio = self.max_dp_norm / dp_norm
        driver._old_updates = jax.tree_util.tree_map(
            lambda x: x * jnp.asarray(clip_ratio, dtype=x.dtype),
            driver._old_updates,
        )
