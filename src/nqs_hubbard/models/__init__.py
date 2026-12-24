"""Neural and variational wavefunction ansatzes for spin-1/2 Hubbard models."""

from nqs_hubbard.models.backflow import (
    PeriodicConvBackflow,
    compute_uhf_orbitals,
    uhf_multidet_orbitals,
)
from nqs_hubbard.models.slater_jastrow import (
    SlaterJastrow,
    free_fermion_orbitals,
    log_slater_from_indices,
)
from nqs_hubbard.models.complex_relpair import PeriodicComplexRelPairTransformer
from nqs_hubbard.models.relpair_transformer import (
    PeriodicRelPairTransformer,
    bcs_relative_geminal,
    build_relative_pair_kernels,
)
from nqs_hubbard.models.transformer_pairing import FactoredTorusBlock, PeriodicTransformerPairing

__all__ = [
    "FactoredTorusBlock",
    "PeriodicComplexRelPairTransformer",
    "PeriodicConvBackflow",
    "PeriodicRelPairTransformer",
    "PeriodicTransformerPairing",
    "SlaterJastrow",
    "bcs_relative_geminal",
    "build_relative_pair_kernels",
    "compute_uhf_orbitals",
    "free_fermion_orbitals",
    "log_slater_from_indices",
    "uhf_multidet_orbitals",
]
