"""Stage 5b real-material screening, geometry topology, MACE relaxation, and DFT/Wannier downfolding."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .candidates import (
        DEFAULT_ACTIVE_METALS,
        CandidateRecord,
        compute_mace_e_above_hull,
        fetch_mp_d9_candidates,
        generate_layered_prototypes,
        load_mp_api_key,
    )
    from .dft_wannier import (
        STAGE5A_8X8_POINTS,
        HubbardMaterialScore,
        WannierHubbardParams,
        estimate_stage5a_pdd_vertex,
        extract_fermi_energy_eV,
        load_sssp_metadata,
        orient_structure_for_dx2y2,
        parse_projwfc_ef_weights,
        parse_wannier90_hr,
        score_hubbard_material,
        write_qe_wannier_deck,
    )
    from .relax_mace import (
        MaceRelaxResult,
        check_gamma_phonons_mace,
        get_mace_calculator,
        relax_structure_mace,
    )
    from .smact_screen import (
        CompositionScreenResult,
        screen_d9_layered_composition,
    )
    from .topology import (
        SublatticeTopologyResult,
        analyze_active_sublattice,
    )

_SUBMODULE_EXPORTS: dict[str, tuple[str, ...]] = {
    ".candidates": (
        "CandidateRecord",
        "DEFAULT_ACTIVE_METALS",
        "compute_mace_e_above_hull",
        "fetch_mp_d9_candidates",
        "generate_layered_prototypes",
        "load_mp_api_key",
    ),
    ".dft_wannier": (
        "HubbardMaterialScore",
        "STAGE5A_8X8_POINTS",
        "WannierHubbardParams",
        "estimate_stage5a_pdd_vertex",
        "extract_fermi_energy_eV",
        "load_sssp_metadata",
        "orient_structure_for_dx2y2",
        "parse_projwfc_ef_weights",
        "parse_wannier90_hr",
        "score_hubbard_material",
        "write_qe_wannier_deck",
    ),
    ".relax_mace": (
        "MaceRelaxResult",
        "check_gamma_phonons_mace",
        "get_mace_calculator",
        "relax_structure_mace",
    ),
    ".smact_screen": (
        "CompositionScreenResult",
        "screen_d9_layered_composition",
    ),
    ".topology": (
        "SublatticeTopologyResult",
        "analyze_active_sublattice",
    ),
}

_SYMBOL_TO_MODULE = {
    symbol: module_name
    for module_name, symbols in _SUBMODULE_EXPORTS.items()
    for symbol in symbols
}

__all__ = sorted(_SYMBOL_TO_MODULE)


def __getattr__(name: str):
    module_name = _SYMBOL_TO_MODULE.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = import_module(module_name, __name__)
    value = getattr(module, name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
