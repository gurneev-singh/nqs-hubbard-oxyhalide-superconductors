#!/usr/bin/env bash
set -euo pipefail

# Resumable 3-stage 8x8 runner (each stage starts in a fresh Python process so BFC VRAM stays unfragmented).
# Works both locally in WSL2 (~/.venvs/nqs) and on Kaggle T4x2 (set PYTHON_BIN=python3).

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/home/harsh/.venvs/nqs/bin/python}"
if [ ! -x "$PYTHON_BIN" ]; then
    PYTHON_BIN="$(command -v python3)"
fi

RUN_NAME="${RUN_NAME:-hubbard_8x8_u8_tp-0.2_relpair4k}"
ARCH="${ARCH:-relpair_transformer}"
N_DET="${N_DET:-4}"
N_PAIR_CHANNELS="${N_PAIR_CHANNELS:-8}"
CHUNK_SIZE="${CHUNK_SIZE:-512}"
CHUNK_SIZE_BWD="${CHUNK_SIZE_BWD:-256}"
N_CHAINS="${N_CHAINS:-16}"
START_STAGE="${START_STAGE:-main}"

export XLA_PYTHON_CLIENT_PREALLOCATE=false
export NETKET_ENABLE_X64=0

if [ "$START_STAGE" = "warmup" ]; then
    "$PYTHON_BIN" -u "$SCRIPT_DIR/train_stage4_8x8.py" \
        --stage warmup --arch "$ARCH" --n-pair-channels "$N_PAIR_CHANNELS" --run-name "$RUN_NAME" --n-det "$N_DET" --chunk-size "$CHUNK_SIZE" --chunk-size-bwd "$CHUNK_SIZE_BWD" --n-chains "$N_CHAINS"
    "$PYTHON_BIN" -u "$SCRIPT_DIR/train_stage4_8x8.py" \
        --stage main --arch "$ARCH" --n-pair-channels "$N_PAIR_CHANNELS" --resume --run-name "$RUN_NAME" --n-det "$N_DET" --chunk-size "$CHUNK_SIZE" --chunk-size-bwd "$CHUNK_SIZE_BWD" --n-chains "$N_CHAINS"
elif [ "$START_STAGE" = "main" ]; then
    "$PYTHON_BIN" -u "$SCRIPT_DIR/train_stage4_8x8.py" \
        --stage main --arch "$ARCH" --n-pair-channels "$N_PAIR_CHANNELS" --run-name "$RUN_NAME" --n-det "$N_DET" --chunk-size "$CHUNK_SIZE" --chunk-size-bwd "$CHUNK_SIZE_BWD" --n-chains "$N_CHAINS"
fi

"$PYTHON_BIN" -u "$SCRIPT_DIR/train_stage4_8x8.py" \
    --stage eval --arch "$ARCH" --n-pair-channels "$N_PAIR_CHANNELS" --resume --run-name "$RUN_NAME" --n-det "$N_DET" --chunk-size 256 --n-chains "$N_CHAINS" --eval-samples 8192
