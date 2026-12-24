"""Fast 1 atm (0 GPa) structural relaxation and stability checks via foundation MACE potentials."""

from __future__ import annotations

import tempfile
import warnings
from dataclasses import dataclass

import numpy as np
from ase.filters import FrechetCellFilter
from ase.optimize import BFGS
from ase.vibrations import Vibrations
from pymatgen.core import Structure
from pymatgen.io.ase import AseAtomsAdaptor

from .topology import SublatticeTopologyResult, analyze_active_sublattice

_CALC_CACHE: dict[tuple[str, str, str], object] = {}


@dataclass(frozen=True)
class MaceRelaxResult:
    """Summary of 0 GPa MACE structural relaxation and post-relaxation geometry retention."""

    formula: str
    model_name: str
    energy_eV: float
    energy_per_atom_eV: float
    max_force_eV_A: float
    pressure_GPa: float
    volume_change_pct: float
    converged: bool
    n_steps: int
    topology_after: SublatticeTopologyResult
    min_gamma_freq_thz: float | None = None
    dynamically_stable_gamma: bool | None = None
    stability_status: str = "not_checked"
    relaxed_structure: Structure | None = None


def get_mace_calculator(
    model_name: str = "medium-mpa-0",
    device: str | None = None,
    default_dtype: str = "float64",
):
    """Load and cache a MACE-MP calculator with float64 default for geometry optimization."""
    import torch
    from mace.calculators import mace_mp

    resolved_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    key = (model_name, resolved_device, default_dtype)
    if key not in _CALC_CACHE:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _CALC_CACHE[key] = mace_mp(
                model=model_name,
                device=resolved_device,
                default_dtype=default_dtype,
            )
    return _CALC_CACHE[key]


def _analyze_gamma_vibrations(
    structure: Structure,
    calc,
    delta: float = 0.02,
    imag_tol_thz: float = -0.35,
) -> tuple[float, bool, np.ndarray | None]:
    """Compute Gamma-point modes and optionally return the softest imaginary atomic displacement."""
    atoms = AseAtomsAdaptor.get_atoms(structure)
    atoms.calc = calc
    with tempfile.TemporaryDirectory(prefix="mace_vib_") as tmpdir:
        vib = Vibrations(atoms, name=f"{tmpdir}/vib", delta=delta)
        vib.run()
        vdata = vib.get_vibrations()
        freqs_cm = np.asarray(vdata.get_frequencies(), dtype=complex)
        modes = np.asarray(vdata.get_modes(all_atoms=True), dtype=complex)
        vib.clean()

    # Convert cm^-1 -> THz (negative for imaginary modes)
    freqs_thz: list[float] = []
    for z in freqs_cm:
        if abs(z.imag) > abs(z.real):
            freqs_thz.append(-float(abs(z.imag)) * 0.0299792458)
        else:
            freqs_thz.append(float(z.real) * 0.0299792458)

    # Drop the 3 acoustic translational modes closest to 0 Hz
    indexed = sorted(enumerate(freqs_thz), key=lambda pair: abs(pair[1]))
    optical = indexed[3:] if len(indexed) > 3 else indexed
    if not optical:
        return 0.0, True, None

    soft_idx, min_opt = min(optical, key=lambda pair: pair[1])
    soft_vec: np.ndarray | None = None
    if min_opt < imag_tol_thz:
        vec = np.real(modes[soft_idx]).astype(float)
        max_norm = float(np.max(np.linalg.norm(vec, axis=1)))
        if max_norm > 1e-12:
            soft_vec = vec / max_norm
    return float(min_opt), bool(min_opt >= imag_tol_thz), soft_vec


def check_gamma_phonons_mace(
    structure: Structure,
    calc,
    delta: float = 0.02,
    imag_tol_thz: float = -0.35,
) -> tuple[float, bool]:
    """Compute Gamma-point vibrational frequencies with MACE inside a temporary directory.

    Ignores the 3 acoustic translational modes closest to 0 Hz and flags imaginary modes below
    ``imag_tol_thz`` (in THz, negative values denote imaginary unstable modes).
    """
    min_opt, dyn_ok, _ = _analyze_gamma_vibrations(
        structure, calc, delta=delta, imag_tol_thz=imag_tol_thz
    )
    return min_opt, dyn_ok


def _run_cell_bfgs(atoms, fmax: float, max_steps: int) -> int:
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="logm result may be inaccurate.*")
        ecf = FrechetCellFilter(atoms, scalar_pressure=0.0)
        opt = BFGS(ecf, logfile=None, maxstep=0.05)
        opt.run(fmax=fmax, steps=max_steps)
    return int(opt.nsteps)


def relax_structure_mace(
    structure: Structure,
    model_name: str = "medium-mpa-0",
    default_dtype: str = "float64",
    fmax: float = 0.02,
    max_steps: int = 120,
    rattle_std: float = 0.0,
    check_gamma_phonons: bool = False,
    relax_soft_modes: bool = True,
    max_soft_restarts: int = 2,
) -> MaceRelaxResult:
    """Relax lattice vectors and internal coordinates at 0 GPa (1 atm) using MACE + BFGS.

    Optional ``rattle_std`` breaks high-symmetry saddle points prior to relaxation. When
    ``check_gamma_phonons`` runs, small imaginary zone-center modes (-4.5..-0.35 THz) are flagged
    as ``soft_tilt_candidate`` (typical of un-tilted HTT perovskites like I4/mmm La2CuO4), while
    severe modes (< -4.5 THz) indicate ``unstable_collapse``.
    """
    calc = get_mace_calculator(model_name=model_name, default_dtype=default_dtype)
    atoms = AseAtomsAdaptor.get_atoms(structure)
    if rattle_std > 0.0:
        atoms.rattle(stdev=rattle_std, seed=42)
    atoms.calc = calc
    vol_init = float(atoms.get_volume())

    total_steps = _run_cell_bfgs(atoms, fmax=fmax, max_steps=max_steps)
    relaxed = AseAtomsAdaptor.get_structure(atoms)

    min_freq_thz: float | None = None
    dyn_ok: bool | None = None
    stability_status = "not_checked"
    if check_gamma_phonons:
        min_freq_thz, dyn_ok, soft_vec = _analyze_gamma_vibrations(relaxed, calc)
        restarts = 0
        while relax_soft_modes and not dyn_ok and soft_vec is not None and restarts < max_soft_restarts:
            restarts += 1
            atoms.positions = atoms.positions + 0.08 * soft_vec
            total_steps += _run_cell_bfgs(atoms, fmax=min(fmax, 0.005), max_steps=max_steps)
            relaxed = AseAtomsAdaptor.get_structure(atoms)
            min_freq_thz, dyn_ok, soft_vec = _analyze_gamma_vibrations(relaxed, calc)
        if dyn_ok:
            stability_status = "gamma_stable"
        elif min_freq_thz >= -4.5:
            stability_status = "soft_tilt_candidate"
        else:
            stability_status = "unstable_collapse"

    energy = float(atoms.get_potential_energy())
    forces = np.asarray(atoms.get_forces(), dtype=float)
    max_force = float(np.max(np.linalg.norm(forces, axis=1)))
    stress_voigt = np.asarray(atoms.get_stress(voigt=True), dtype=float)
    pressure_gpa = float(-np.mean(stress_voigt[:3]) * 160.21766208)

    vol_final = float(atoms.get_volume())
    vol_change_pct = 100.0 * (vol_final - vol_init) / max(vol_init, 1e-9)
    topo_after = analyze_active_sublattice(relaxed)

    converged = bool(max_force <= fmax * 1.25 and abs(pressure_gpa) < 0.5)
    return MaceRelaxResult(
        formula=relaxed.composition.reduced_formula,
        model_name=model_name,
        energy_eV=energy,
        energy_per_atom_eV=energy / len(relaxed),
        max_force_eV_A=max_force,
        pressure_GPa=pressure_gpa,
        volume_change_pct=vol_change_pct,
        converged=converged,
        n_steps=total_steps,
        topology_after=topo_after,
        min_gamma_freq_thz=min_freq_thz,
        dynamically_stable_gamma=dyn_ok,
        stability_status=stability_status,
        relaxed_structure=relaxed,
    )
