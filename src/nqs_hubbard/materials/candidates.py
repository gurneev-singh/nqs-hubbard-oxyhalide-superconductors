"""Materials Project API puller, offline layered prototype generator, and MACE convex-hull screener."""

from __future__ import annotations

import gzip
import json
import os
from dataclasses import asdict, dataclass
from itertools import combinations, product
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from pymatgen.analysis.phase_diagram import PDEntry, PhaseDiagram
from pymatgen.core import Composition, Element, Lattice, Structure

from .relax_mace import MaceRelaxResult, get_mace_calculator, relax_structure_mace
from .smact_screen import CompositionScreenResult, screen_d9_layered_composition
from .topology import SublatticeTopologyResult, analyze_active_sublattice

DEFAULT_ACTIVE_METALS: tuple[str, ...] = ("Cu", "Ni", "Ag", "Pd", "Au")


@dataclass(frozen=True)
class CandidateRecord:
    """Serialized candidate entry from Materials Project or offline prototype generation."""

    candidate_id: str
    source: str
    formula: str
    space_group: str
    theoretical: bool | None
    mp_e_above_hull: float | None
    mp_band_gap: float | None
    mp_is_metal: bool | None
    smact_reason: str
    formal_active_valence: float | None
    doping_delta: float | None
    structure_dict: dict


def load_mp_api_key() -> str:
    """Load MP_API_KEY from environment, ~/.env, or Windows $HOME\\.env without logging it."""
    key = os.environ.get("MP_API_KEY", "").strip()
    if key:
        return key

    candidates = [Path.home() / ".env"]
    win_users = Path("/mnt/c/Users")
    if win_users.is_dir():
        candidates.extend(sorted(win_users.glob("*/.env")))

    for env_file in candidates:
        if env_file.is_file():
            load_dotenv(env_file, override=True)
            key = os.environ.get("MP_API_KEY", "").strip()
            if key:
                return key

    raise RuntimeError(
        "MP_API_KEY not found in environment, ~/.env, or Windows $HOME/.env. "
        "Configure MP_API_KEY safely before querying Materials Project."
    )


def fetch_mp_d9_candidates(
    cache_path: str | Path,
    active_metals: tuple[str, ...] = DEFAULT_ACTIVE_METALS,
    max_e_hull: float = 0.10,
    max_sites: int = 24,
    max_elements: int = 5,
    allow_doped_deviation: float = 0.35,
    force_refresh: bool = False,
) -> list[CandidateRecord]:
    """Pull SMACT-filtered MP/GNoME d^9 candidates using a two-step metadata-first query."""
    cache_file = Path(cache_path)
    if cache_file.exists() and not force_refresh:
        with gzip.open(cache_file, "rt", encoding="utf-8") as f:
            raw = json.load(f)
        return [CandidateRecord(**item) for item in raw]

    from mp_api.client import MPRester

    api_key = load_mp_api_key()
    meta_by_id: dict[str, tuple[object, CompositionScreenResult]] = {}

    with MPRester(api_key=api_key, mute_progress_bars=True) as mpr:
        for tm in active_metals:
            docs = mpr.materials.summary.search(
                elements=[tm],
                energy_above_hull=(0.0, max_e_hull),
                num_sites=(2, max_sites),
                num_elements=(2, max_elements),
                deprecated=False,
                include_gnome=True,
                fields=[
                    "material_id",
                    "formula_pretty",
                    "energy_above_hull",
                    "band_gap",
                    "is_metal",
                    "theoretical",
                    "symmetry",
                    "nsites",
                ],
                chunk_size=1000,
            )
            for doc in docs:
                mid = str(doc.material_id)
                if mid in meta_by_id:
                    continue
                sc = screen_d9_layered_composition(
                    doc.formula_pretty,
                    allow_doped_deviation=allow_doped_deviation,
                )
                if sc.passed:
                    meta_by_id[mid] = (doc, sc)

        selected_ids = sorted(meta_by_id.keys())
        records: list[CandidateRecord] = []
        batch_size = 150
        for i in range(0, len(selected_ids), batch_size):
            batch = selected_ids[i : i + batch_size]
            struct_docs = mpr.materials.summary.search(
                material_ids=batch,
                include_gnome=True,
                fields=["material_id", "structure"],
                chunk_size=batch_size,
            )
            for sdoc in struct_docs:
                mid = str(sdoc.material_id)
                doc, sc = meta_by_id[mid]
                sym = getattr(doc, "symmetry", None)
                sg_str = f"{getattr(sym, 'symbol', '?')} (#{getattr(sym, 'number', '?')})"
                records.append(
                    CandidateRecord(
                        candidate_id=mid,
                        source="materials_project",
                        formula=str(doc.formula_pretty),
                        space_group=sg_str,
                        theoretical=getattr(doc, "theoretical", None),
                        mp_e_above_hull=(
                            float(doc.energy_above_hull)
                            if getattr(doc, "energy_above_hull", None) is not None
                            else None
                        ),
                        mp_band_gap=(
                            float(doc.band_gap)
                            if getattr(doc, "band_gap", None) is not None
                            else None
                        ),
                        mp_is_metal=getattr(doc, "is_metal", None),
                        smact_reason=sc.reason,
                        formal_active_valence=sc.formal_active_valence,
                        doping_delta=sc.doping_delta,
                        structure_dict=sdoc.structure.as_dict(),
                    )
                )

    cache_file.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(cache_file, "wt", encoding="utf-8") as f:
        json.dump([asdict(r) for r in records], f)
    return records


def _bond_length_guess(m_el: str, x_el: str) -> float:
    """Rough initial M-X bond distance (Angstrom) for ionic prototype scaffolding."""
    r_m = {"Cu": 0.71, "Ni": 0.69, "Ag": 0.94, "Pd": 0.86, "Au": 0.85}.get(m_el, 0.75)
    r_x = {"O": 1.24, "F": 1.19, "Cl": 1.67, "Br": 1.82, "S": 1.70, "Se": 1.84, "N": 1.32, "H": 1.10}.get(x_el, 1.30)
    return float(r_m + r_x)


def _build_layered_prototype_structure(
    motif: str,
    m_el: str,
    x_eq: str,
    spacer_a: str,
    x_ap: str | None = None,
    spacer_b: str | None = None,
) -> Structure:
    """Construct an unrelaxed layered quasi-2D square-plaquette prototype cell cleanly."""
    d_eq = _bond_length_guess(m_el, x_eq)
    a = 2.0 * d_eq

    if motif == "inf_layer":
        # AMX2 (P4/mmm, e.g., NdNiO2, CaCuO2)
        d_ap = _bond_length_guess(spacer_a, x_eq)
        c = max(3.0, 2.0 * np.sqrt(max(d_ap**2 - 2.0 * (d_eq * 0.75) ** 2, 1.5)) + 0.3)
        return Structure.from_spacegroup(
            "P4/mmm",
            Lattice.tetragonal(a, float(c)),
            [m_el, spacer_a, x_eq],
            [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5], [0.5, 0.0, 0.0]],
        )

    if motif == "214_T":
        # A2MX2Y2 (I4/mmm K2NiF4/La2CuO4 or Sr2CuO2Cl2 oxyhalide)
        ap = x_ap or x_eq
        d_ap = _bond_length_guess(m_el, ap) * 1.28
        d_sp_ap = _bond_length_guess(spacer_a, ap)
        c = max(11.5, 2.0 * (d_ap + d_sp_ap + 1.4))
        z_ap = float(np.clip(d_ap / c, 0.15, 0.25))
        z_sp = float(np.clip((d_ap + d_sp_ap * 0.95) / c, 0.31, 0.41))
        return Structure.from_spacegroup(
            "I4/mmm",
            Lattice.tetragonal(a, float(c)),
            [m_el, spacer_a, x_eq, ap],
            [[0.0, 0.0, 0.0], [0.0, 0.0, z_sp], [0.5, 0.0, 0.0], [0.0, 0.0, z_ap]],
        )

    if motif == "1201":
        # B A2 M X_eq2 X_ap2 (P4/mmm HgBa2CuO4-type)
        assert spacer_b is not None
        ap = x_ap or x_eq
        d_cu_ap = _bond_length_guess(m_el, ap) * 1.38
        d_b_ap = _bond_length_guess(spacer_b, ap)
        c = max(8.8, 2.0 * (d_cu_ap + d_b_ap))
        z_ap = float(np.clip(d_cu_ap / c, 0.22, 0.34))
        z_a = float(np.clip((d_cu_ap - 0.85) / c, 0.16, 0.26))
        return Structure.from_spacegroup(
            "P4/mmm",
            Lattice.tetragonal(a, float(c)),
            [m_el, spacer_b, spacer_a, x_eq, ap],
            [[0.0, 0.0, 0.0], [0.0, 0.0, 0.5], [0.5, 0.5, z_a], [0.5, 0.0, 0.0], [0.0, 0.0, z_ap]],
        )

    raise ValueError(f"Unknown prototype motif: {motif}")


def generate_layered_prototypes(
    exclude_formulas: set[str] | None = None,
    max_candidates: int = 250,
) -> list[CandidateRecord]:
    """Enumerate strictly charge-balanced novel layered quasi-2D d^9 prototype swaps."""
    skip = exclude_formulas or set()
    active_list = ("Cu", "Ni", "Ag", "Pd")
    spacers_1 = ("Na", "K", "Rb", "Cs")
    spacers_2 = ("Mg", "Ca", "Sr", "Ba", "Zn", "Cd", "Hg", "Pb")
    spacers_3 = ("Sc", "Y", "La", "Nd", "Gd", "Bi", "Tl")
    eq_anions = ("O", "F", "N")
    ap_anions = ("O", "F", "Cl", "Br", "S", "Se", "H")

    records: list[CandidateRecord] = []
    seen_formulas: set[str] = set()

    def _try_add(motif: str, m_el: str, x_eq: str, sp_a: str, x_ap: str | None = None, sp_b: str | None = None) -> None:
        if len(records) >= max_candidates:
            return
        if motif == "inf_layer":
            formula_str = f"{sp_a}{m_el}{x_eq}2"
        elif motif == "214_T":
            ap = x_ap or x_eq
            formula_str = f"{sp_a}2{m_el}{x_eq}4" if ap == x_eq else f"{sp_a}2{m_el}{x_eq}2{ap}2"
        else:
            ap = x_ap or x_eq
            formula_str = f"{sp_b}{sp_a}2{m_el}{x_eq}4" if ap == x_eq else f"{sp_b}{sp_a}2{m_el}{x_eq}2{ap}2"

        comp = Composition(formula_str)
        red = comp.reduced_formula
        if red in seen_formulas or red in skip:
            return
        sc = screen_d9_layered_composition(comp, allow_doped_deviation=0.05)
        if not sc.passed:
            return
        st = _build_layered_prototype_structure(motif, m_el, x_eq, sp_a, x_ap=x_ap, spacer_b=sp_b).get_primitive_structure()
        if not st.is_valid(tol=1.1):
            return
        seen_formulas.add(red)
        records.append(
            CandidateRecord(
                candidate_id=f"proto_{motif}_{red}",
                source=f"prototype_{motif}",
                formula=red,
                space_group=motif,
                theoretical=True,
                mp_e_above_hull=None,
                mp_band_gap=None,
                mp_is_metal=None,
                smact_reason=sc.reason,
                formal_active_valence=sc.formal_active_valence,
                doping_delta=sc.doping_delta,
                structure_dict=st.as_dict(),
            )
        )

    for m_el in active_list:
        for x_eq in eq_anions:
            for sp_a in (*spacers_1, *spacers_2, *spacers_3):
                _try_add("inf_layer", m_el, x_eq, sp_a)
                for x_ap in ap_anions:
                    if x_eq == "N" and x_ap not in ("O", "F", "Cl", "N"):
                        continue
                    _try_add("214_T", m_el, x_eq, sp_a, x_ap=x_ap)
            for sp_a in (*spacers_2,):
                for sp_b in ("Hg", "Tl", "Pb", "Bi", "Cd", "Zn", "Mg", "Ca", "B"):
                    for x_ap in ("O", "F", "Cl", "S"):
                        _try_add("1201", m_el, x_eq, sp_a, x_ap=x_ap, sp_b=sp_b)

    return records


def compute_mace_e_above_hull(
    candidate_structure: Structure,
    candidate_energy_eV: float,
    hull_cache: dict[str, tuple[Composition, float]],
    model_name: str = "medium-mpa-0",
    default_dtype: str = "float64",
) -> float:
    """Compute self-consistent MACE E_above_hull by relaxing competing MP ground-state phases."""
    from mp_api.client import MPRester

    elements = sorted({el.symbol for el in candidate_structure.composition.elements})
    api_key = load_mp_api_key()
    sub_chemsys = [
        "-".join(combo)
        for k in range(1, len(elements) + 1)
        for combo in combinations(elements, k)
    ]

    pd_entries: list[PDEntry] = []
    with MPRester(api_key=api_key, mute_progress_bars=True) as mpr:
        docs = mpr.materials.summary.search(
            chemsys=sub_chemsys,
            energy_above_hull=(0.0, 0.01),
            num_sites=(1, 64),
            include_gnome=False,
            deprecated=False,
            fields=["material_id", "formula_pretty", "energy_above_hull", "nsites", "structure"],
            chunk_size=500,
        )
        # Ensure every elemental endmember is present even if unit cell > 64 sites
        present_els = {
            doc.structure.composition.reduced_formula
            for doc in docs
            if getattr(doc, "structure", None) is not None and len(doc.structure.composition.elements) == 1
        }
        missing_unaries = [el for el in elements if Composition(el).reduced_formula not in present_els]
        if missing_unaries:
            extra = mpr.materials.summary.search(
                chemsys=missing_unaries,
                energy_above_hull=(0.0, 0.01),
                include_gnome=False,
                deprecated=False,
                fields=["material_id", "formula_pretty", "energy_above_hull", "nsites", "structure"],
                chunk_size=100,
            )
            docs = list(docs) + list(extra)

    best_per_comp: dict[str, object] = {}
    for doc in docs:
        if getattr(doc, "structure", None) is None:
            continue
        red = doc.structure.composition.reduced_formula
        ehull = float(getattr(doc, "energy_above_hull", 0.0) or 0.0)
        ns = int(getattr(doc, "nsites", 999) or 999)
        if red not in best_per_comp:
            best_per_comp[red] = doc
        else:
            prev_eh = float(getattr(best_per_comp[red], "energy_above_hull", 1.0) or 1.0)
            prev_ns = int(getattr(best_per_comp[red], "nsites", 999) or 999)
            if (ehull, ns) < (prev_eh, prev_ns):
                best_per_comp[red] = doc

    for red, doc in best_per_comp.items():
        mid = str(doc.material_id)  # type: ignore[attr-defined]
        if mid not in hull_cache:
            prim = doc.structure.get_primitive_structure()  # type: ignore[attr-defined]
            rel = relax_structure_mace(
                prim,
                model_name=model_name,
                default_dtype=default_dtype,
                fmax=0.03,
                max_steps=80,
                check_gamma_phonons=False,
            )
            hull_cache[mid] = (prim.composition, rel.energy_eV)
        comp_cached, e_cached = hull_cache[mid]
        pd_entries.append(PDEntry(comp_cached, e_cached, name=mid))

    cand_entry = PDEntry(candidate_structure.composition, candidate_energy_eV, name="candidate")
    pd_entries.append(cand_entry)
    pd = PhaseDiagram(pd_entries)
    return float(pd.get_e_above_hull(cand_entry))
