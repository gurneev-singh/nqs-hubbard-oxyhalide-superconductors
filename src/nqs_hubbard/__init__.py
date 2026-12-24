"""NQS Hubbard lattice, exact diagonalization, VMC, and backflow modules."""

from __future__ import annotations

import os

# Must be set before importing jax/netket so XLA does not OOM on 4 GB GTX 1650 under WSL2.
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", ".75")
