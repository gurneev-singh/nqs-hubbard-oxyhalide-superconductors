"""Strict SMACT + redox composition screening for quasi-2D single-band Hubbard candidates."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

from pymatgen.core import Composition
from smact import Element

# Strict closed-shell anion oxidation states avoid false positives from hyperoxides/peroxides (e.g., O^{-1}).
ANION_OXIDATIONS: dict[str, tuple[int, ...]] = {
    "O": (-2,),
    "F": (-1,),
    "Cl": (-1,),
    "Br": (-1,),
    "I": (-1,),
    "S": (-2,),
    "Se": (-2,),
    "Te": (-2,),
    "N": (-3,),
    "H": (-1,),
}

# Active square-planar transition metals supporting near-d^9 (hole/electron-doped) correlated bands.
ACTIVE_TM_OXIDATIONS: dict[str, tuple[int, ...]] = {
    "Cu": (2,),       # 3d^9 parent (hole-doped Cu^{2+delta} checked via doping_window)
    "Ni": (1,),       # 3d^9 infinite-layer parent (RNiO2)
    "Ag": (2,),       # 4d^9 fluorides / oxides (e.g., AgF2)
    "Pd": (1,),       # 4d^9 analog
    "Au": (2,),       # 5d^9 (rare; checked carefully)
}

# Fixed valence spacer/charge-reservoir cations (no multi-valent magnetic parasitic bands where avoidable).
SPACER_OXIDATIONS: dict[str, tuple[int, ...]] = {
    "Li": (1,),
    "Na": (1,),
    "K": (1,),
    "Rb": (1,),
    "Cs": (1,),
    "Mg": (2,),
    "Ca": (2,),
    "Sr": (2,),
    "Ba": (2,),
    "Sc": (3,),
    "Y": (3,),
    "La": (3,),
    "Ce": (3, 4),
    "Pr": (3,),
    "Nd": (3,),
    "Sm": (3,),
    "Eu": (2, 3),
    "Gd": (3,),
    "Tb": (3,),
    "Dy": (3,),
    "Ho": (3,),
    "Er": (3,),
    "Tm": (3,),
    "Yb": (2, 3),
    "Lu": (3,),
    "Zn": (2,),
    "Cd": (2,),
    "Hg": (2,),
    "Al": (3,),
    "Ga": (3,),
    "In": (3,),
    "Tl": (1, 3),
    "Pb": (2, 4),
    "Bi": (3, 5),
    "Sb": (3, 5),
    "Sn": (2, 4),
    "B": (3,),
    "C": (4,),
    "Si": (4,),
    "Ge": (4,),
}


@dataclass(frozen=True)
class CompositionScreenResult:
    """Result of strict chemical/valence screening for quasi-2D Hubbard host compositions."""

    formula: str
    passed: bool
    reason: str
    active_elements: tuple[str, ...]
    anion_elements: tuple[str, ...]
    formal_active_valence: float | None = None
    doping_delta: float | None = None


def _valid_pauling_ordering(
    cations: list[tuple[str, float]],
    anions: list[tuple[str, float]],
) -> bool:
    """Require all anions to have strictly higher Pauling electronegativity than every cation."""
    if not cations or not anions:
        return False
    min_anion_en = min(en for _, en in anions)
    max_cat_en = max(en for _, en in cations)
    return min_anion_en > max_cat_en


def screen_d9_layered_composition(
    composition: Composition | str,
    allow_doped_deviation: float = 0.35,
    require_target_tm: bool = True,
) -> CompositionScreenResult:
    """Screen a composition for strict charge-balanced d^9 (or doped d^{9+/-delta}) parent chemistry.

    Unlike default `smact_validity`, this rejects unphysical peroxide stoichiometries (e.g., La2CuO10),
    non-d^9 band insulators (e.g., SrTiO3), and reversed electronegativity assignments.
    """
    comp = Composition(composition) if isinstance(composition, str) else composition
    reduced = comp.reduced_composition
    el_counts = {el.symbol: float(amt) for el, amt in reduced.items()}
    formula = reduced.reduced_formula

    active_els = tuple(sorted(el for el in el_counts if el in ACTIVE_TM_OXIDATIONS))
    anion_els = tuple(sorted(el for el in el_counts if el in ANION_OXIDATIONS))
    spacer_els = tuple(sorted(el for el in el_counts if el in SPACER_OXIDATIONS))
    unknown_els = sorted(
        el
        for el in el_counts
        if el not in ACTIVE_TM_OXIDATIONS and el not in ANION_OXIDATIONS and el not in SPACER_OXIDATIONS
    )

    if require_target_tm and not active_els:
        return CompositionScreenResult(
            formula=formula,
            passed=False,
            reason=f"No target d^9 active element in {sorted(el_counts)}",
            active_elements=active_els,
            anion_elements=anion_els,
        )
    if not anion_els:
        return CompositionScreenResult(
            formula=formula,
            passed=False,
            reason="No recognized coordinating anion (O, F, Cl, Br, I, S, Se, Te, N, H)",
            active_elements=active_els,
            anion_elements=anion_els,
        )
    if unknown_els:
        return CompositionScreenResult(
            formula=formula,
            passed=False,
            reason=f"Contains unsupported/non-closed-shell elements: {unknown_els}",
            active_elements=active_els,
            anion_elements=anion_els,
        )

    # Check Pauling electronegativity ordering cleanly.
    cat_ens = [(el, Element(el).pauling_eneg) for el in (*spacer_els, *active_els)]
    an_ens = [(el, Element(el).pauling_eneg) for el in anion_els]
    if any(en is None for _, en in (*cat_ens, *an_ens)):
        return CompositionScreenResult(
            formula=formula,
            passed=False,
            reason="Missing Pauling electronegativity data",
            active_elements=active_els,
            anion_elements=anion_els,
        )
    if not _valid_pauling_ordering(
        [(el, float(en)) for el, en in cat_ens],
        [(el, float(en)) for el, en in an_ens],
    ):
        return CompositionScreenResult(
            formula=formula,
            passed=False,
            reason="Fails Pauling electronegativity ordering (anion not more electronegative than all cations)",
            active_elements=active_els,
            anion_elements=anion_els,
        )

    # Check exact charge balance via formal d^9 oxidation OR doped window around target oxidation.
    n_active_total = sum(el_counts[el] for el in active_els)
    spacer_combos = product(*(SPACER_OXIDATIONS[el] for el in spacer_els)) if spacer_els else [()]
    anion_combos = product(*(ANION_OXIDATIONS[el] for el in anion_els))

    best_match: tuple[float, float, float] | None = None
    for s_ox, a_ox in product(spacer_combos, anion_combos):
        spacer_charge = sum(ox * el_counts[el] for el, ox in zip(spacer_els, s_ox, strict=True))
        anion_charge = sum(ox * el_counts[el] for el, ox in zip(anion_els, a_ox, strict=True))
        needed_active_charge = -(spacer_charge + anion_charge)
        if n_active_total <= 0:
            continue

        # Target formal parent valence (mean over active sites if a single active species)
        if len(active_els) == 1:
            target_ox = float(ACTIVE_TM_OXIDATIONS[active_els[0]][0])
        else:
            target_ox = sum(ACTIVE_TM_OXIDATIONS[el][0] * el_counts[el] for el in active_els) / n_active_total

        implied_valence = needed_active_charge / n_active_total
        delta = implied_valence - target_ox
        if abs(delta) <= allow_doped_deviation + 1e-9:
            candidate = (abs(delta), implied_valence, delta)
            if best_match is None or candidate[0] < best_match[0]:
                best_match = candidate

    if best_match is None:
        return CompositionScreenResult(
            formula=formula,
            passed=False,
            reason="Fails strict anion/spacer charge balance within target d^9 valence window",
            active_elements=active_els,
            anion_elements=anion_els,
        )

    _, formal_val, delta = best_match
    return CompositionScreenResult(
        formula=formula,
        passed=True,
        reason="exact_d9_parent" if abs(delta) < 1e-6 else f"doped_d9(delta={delta:+.3f})",
        active_elements=active_els,
        anion_elements=anion_els,
        formal_active_valence=round(formal_val, 4),
        doping_delta=round(delta, 4),
    )
