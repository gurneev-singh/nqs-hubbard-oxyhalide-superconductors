"""Stage 1 WSL2 JAX + NetKet GPU verification script."""

from __future__ import annotations

import os
import platform
import sys
import time

# Ensure preallocation stays off even if script is launched outside setup_wsl_nqs.sh
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", ".75")

import jax
import jax.numpy as jnp
import netket as nk
import numpy as np
import scipy


def main() -> int:
    print(f"Python: {sys.version.split()[0]} ({platform.platform()})")
    print(f"NumPy:  {np.__version__}")
    print(f"SciPy:  {scipy.__version__}")
    print(f"JAX:    {jax.__version__}")
    print(f"NetKet: {nk.__version__}")
    print(f"Backend: {jax.default_backend()}")
    print(f"Devices: {jax.devices()}")

    if jax.default_backend() != "gpu":
        print("ERROR: JAX did not detect a CUDA GPU backend.", file=sys.stderr)
        return 1

    # Stage 4 scale batched slogdet check: chunk_size=256, 28x28 spin sector (8x8 N=56)
    key = jax.random.PRNGKey(42)
    batch, n_elec = 256, 28
    mat = jax.random.normal(key, (batch, n_elec, n_elec), dtype=jnp.float32)

    @jax.jit
    def eval_slogdet(x: jax.Array) -> tuple[jax.Array, jax.Array]:
        return jnp.linalg.slogdet(x)

    # Compile + warmup
    sign, logabs = eval_slogdet(mat)
    sign.block_until_ready()

    t0 = time.perf_counter()
    for _ in range(20):
        sign, logabs = eval_slogdet(mat)
    sign.block_until_ready()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0 / 20.0

    # Row-swap antisymmetry check
    swapped = mat.at[:, [0, 1], :].set(mat[:, [1, 0], :])
    sign_swap, logabs_swap = eval_slogdet(swapped)
    sign_swap.block_until_ready()

    sign_flip_ok = bool(jnp.all(sign * sign_swap == -1.0))
    max_logabs_err = float(jnp.max(jnp.abs(logabs - logabs_swap)))

    if not sign_flip_ok or max_logabs_err > 1e-4:
        print("ERROR: Stage 1 JAX/NetKet verification check failed.", file=sys.stderr)
        return 1

    print(f"Batched slogdet ({batch}x{n_elec}x{n_elec}, FP32): {elapsed_ms:.3f} ms/call")
    print(
        f"Row-swap antisymmetry: sign_flip_ok={sign_flip_ok}, "
        f"max |log|det| diff|={max_logabs_err:.3e}"
    )

    print("STAGE 1 WSL2 + JAX + NETKET CHECK PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
