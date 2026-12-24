#!/usr/bin/env bash
set -euo pipefail

# Bootstrap NQS Hubbard Stage 4 on Kaggle T4x2 (or Colab) from the repo root.
# Usage inside a Kaggle notebook cell:
#   !bash scripts/kaggle_setup.sh
#   !bash scripts/run_stage4_8x8.sh

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

export XLA_PYTHON_CLIENT_PREALLOCATE=false
export NETKET_ENABLE_X64=0

python3 -m pip install -q --upgrade netket optax flax
python3 -m pip install -q --no-deps -e "$REPO_DIR"

python3 -c "import os; os.environ['NETKET_ENABLE_X64']='0'; import jax, netket as nk; print('JAX:', jax.__version__, 'NetKet:', nk.__version__, 'Devices:', jax.devices())"
