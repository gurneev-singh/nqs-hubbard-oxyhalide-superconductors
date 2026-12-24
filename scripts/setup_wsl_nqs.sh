#!/usr/bin/env bash
set -euo pipefail

# Run inside WSL2 Ubuntu 24.04 after rebooting Windows.
# Keep only your Windows NVIDIA driver; NEVER install a Linux NVIDIA driver inside WSL2.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
VENV_DIR="$HOME/.venvs/nqs"

export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=.75

if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "ERROR: nvidia-smi not found inside WSL2. Check Windows NVIDIA driver and restart WSL." >&2
    exit 1
fi

nvidia-smi

# Persist XLA memory settings for future shells if not already configured
if ! grep -q "XLA_PYTHON_CLIENT_PREALLOCATE" "$HOME/.bashrc" 2>/dev/null; then
    {
        echo ""
        echo "# NQS JAX/NetKet VRAM settings for 4 GB GTX 1650 sharing display with Windows"
        echo "export XLA_PYTHON_CLIENT_PREALLOCATE=false"
        echo "export XLA_PYTHON_CLIENT_MEM_FRACTION=.75"
    } >> "$HOME/.bashrc"
fi

# Install native Linux uv if missing (ignore Windows uv.exe exposed via WSL interop PATH)
UV_BIN="$(command -v uv || true)"
if [ -z "$UV_BIN" ] || [[ "$UV_BIN" == *.exe ]]; then
    if [ ! -x "$HOME/.local/bin/uv" ]; then
        curl -LsSf https://astral.sh/uv/install.sh | sh
    fi
    export PATH="$HOME/.local/bin:$PATH"
    UV_BIN="$HOME/.local/bin/uv"
fi

# Create venv on Linux ext4 (~/.venvs/nqs) for fast I/O and clean symlinks
mkdir -p "$(dirname "$VENV_DIR")"
"$UV_BIN" venv "$VENV_DIR" --python 3.11

# Install NetKet with CUDA JAX stack
"$UV_BIN" pip install --python "$VENV_DIR/bin/python" "netket[cuda]" numpy scipy

# Run Stage 1 GPU verification
"$VENV_DIR/bin/python" "$SCRIPT_DIR/verify_gpu_jax.py"
