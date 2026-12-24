"""Stage 2: 2x4 exact-diagonalization benchmark and NetKet operator cross-check."""

from __future__ import annotations

import os
from pathlib import Path
import time

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", ".75")

import numpy as np
import scipy.sparse.linalg as spla

from nqs_hubbard.ed import solve_hubbard_ed
from nqs_hubbard.hamiltonian import build_hubbard_hilbert, build_hubbard_operator
from nqs_hubbard.lattice import build_square_torus


def main() -> int:
    lx, ly = 2, 4
    n_up, n_dn = 4, 3
    t, t_prime, u = 1.0, -0.2, 8.0

    lattice = build_square_torus(lx, ly)
    print(
        f"Lattice: {lx}x{ly} periodic torus ({lattice.n_sites} sites) | "
        f"unique NN edges={len(lattice.nn_edges)}, unique NNN edges={len(lattice.nnn_edges)}"
    )
    print(f"Parameters: U={u}, t={t}, t'={t_prime} | electrons: {n_up} up, {n_dn} down")

    t0 = time.perf_counter()
    ed = solve_hubbard_ed(lattice, n_up, n_dn, t=t, t_prime=t_prime, u=u, k_states=6)
    dt_ed = time.perf_counter() - t0

    assert ed.dense_eigenvalues is not None
    lanczos_dense_err = float(np.max(np.abs(ed.eigenvalues - ed.dense_eigenvalues)))

    print(f"Hilbert space dim: {ed.dim} | ED solve time: {dt_ed:.4f} s")
    print(f"Hermiticity error: {ed.hermiticity_err:.3e}")
    print(f"Lanczos vs dense max diff (lowest 6): {lanczos_dense_err:.3e}")
    print(f"E0 (total):    {ed.e0:.12f} t")
    print(f"E0 (per site): {ed.e0_per_site:.12f} t")
    print("Lowest 6 eigenvalues:", np.array2string(ed.eigenvalues, precision=12, separator=", "))

    # Cross-check against NetKet's FermionOperator2nd
    hilbert = build_hubbard_hilbert(lattice, n_up, n_dn)
    assert hilbert.n_states == ed.dim
    ha_nk = build_hubbard_operator(hilbert, lattice, t=t, t_prime=t_prime, u=u)
    h_nk_sparse = ha_nk.to_sparse()
    nk_evals = np.sort(spla.eigsh(h_nk_sparse, k=6, which="SA", tol=1e-13)[0])
    nk_ed_err = float(np.max(np.abs(nk_evals - ed.eigenvalues)))
    print(f"NetKet FermionOperator2nd vs SciPy ED max diff (lowest 6): {nk_ed_err:.3e}")

    if ed.hermiticity_err > 1e-12 or lanczos_dense_err > 1e-11 or nk_ed_err > 1e-11:
        raise RuntimeError("Stage 2 ED cross-check tolerance exceeded!")

    out_dir = Path(__file__).resolve().parents[1] / "data"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "ed_2x4_u8_tp-0.2.npz"
    np.savez(
        out_path,
        lx=lx,
        ly=ly,
        n_up=n_up,
        n_dn=n_dn,
        t=t,
        t_prime=t_prime,
        u=u,
        e0=ed.e0,
        e0_per_site=ed.e0_per_site,
        eigenvalues=ed.eigenvalues,
        psi0=ed.psi0,
    )
    print(f"Saved reference ground truth to {out_path}")
    print("STAGE 2 EXACT DIAGONALIZATION PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
