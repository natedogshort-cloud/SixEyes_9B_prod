#!/usr/bin/env bash
set -euo pipefail

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$APP_DIR"

# Load optional local .env file if present (without overriding explicit RunPod env vars)
if [ -f "$APP_DIR/.env" ]; then
  set -a
  # shellcheck disable=SC1091
  source "$APP_DIR/.env"
  set +a
elif [ -f "/workspace/.env" ]; then
  set -a
  # shellcheck disable=SC1091
  source "/workspace/.env"
  set +a
fi

export PORT="${PORT:-8000}"
export HOST="${HOST:-0.0.0.0}"
export WORKSPACE_DIR="${WORKSPACE_DIR:-/workspace}"
export PYTHONUNBUFFERED=1
export USE_HUB_KERNELS="${USE_HUB_KERNELS:-0}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

# Prefer RAM-disk staged base weights when present on this pod (avoids slow network-volume mmap)
if [ -f "/dev/shm/Qwen3.5-9B/.download_complete" ]; then
  export BASE_WEIGHTS_DIR="/dev/shm/Qwen3.5-9B"
fi

# Keep RunPod SSH alive if running inside a standard RunPod base image
if [ -x "/start.sh" ] && [ "${RUNPOD_START_SSH:-1}" = "1" ] && ! pgrep -x sshd >/dev/null 2>&1; then
  if [ -n "${PUBLIC_KEY:-}" ]; then
    mkdir -p /root/.ssh
    chmod 700 /root/.ssh
    echo "$PUBLIC_KEY" >> /root/.ssh/authorized_keys
    chmod 600 /root/.ssh/authorized_keys
  fi
  service ssh start >/dev/null 2>&1 || true
fi

# Optionally persist Python packages on /workspace so pod restarts don't re-install
PYTHON_BIN="${PYTHON_BIN:-python3}"
if [ "${USE_WORKSPACE_VENV:-1}" = "1" ] && [ -d "/workspace" ]; then
  VENV_DIR="${WORKSPACE_VENV_DIR:-/workspace/.sixeyes-venv}"
  if [ ! -x "$VENV_DIR/bin/python" ]; then
    echo "[sixeyes] Creating venv at $VENV_DIR (inheriting system CUDA PyTorch)..."
    "$PYTHON_BIN" -m venv --system-site-packages "$VENV_DIR"
  fi
  PYTHON_BIN="$VENV_DIR/bin/python"
fi

REQ_STAMP="${WORKSPACE_DIR}/.sixeyes_deps_installed"
REQ_HASH="$("$PYTHON_BIN" -c "import hashlib, pathlib; print(hashlib.sha256(pathlib.Path('requirements.txt').read_bytes()).hexdigest())")"

if [ ! -f "$REQ_STAMP" ] || [ "$(cat "$REQ_STAMP" 2>/dev/null || true)" != "$REQ_HASH" ]; then
  echo "[sixeyes] Installing web & inference dependencies..."
  CONSTRAINTS_FILE="/tmp/sixeyes-pip-constraints.txt"
  "$PYTHON_BIN" -c "import torch, triton; print(f'torch=={torch.__version__}\ntriton=={triton.__version__}')" > "$CONSTRAINTS_FILE" 2>/dev/null || true
  PIP_CACHE_DIR="${PIP_CACHE_DIR_LOCAL:-/tmp/pip-cache}" "$PYTHON_BIN" -m pip install --no-cache-dir -c "$CONSTRAINTS_FILE" -r "$APP_DIR/requirements.txt"

  # Best-effort install of Qwen3.5 Gated DeltaNet fast kernels if missing (0.5.2 matches triton 3.4)
  if [ "${INSTALL_DELTA_KERNELS:-1}" = "1" ]; then
    "$PYTHON_BIN" -c "import fla" 2>/dev/null || \
      PIP_CACHE_DIR="${PIP_CACHE_DIR_LOCAL:-/tmp/pip-cache}" "$PYTHON_BIN" -m pip install --no-cache-dir -c "$CONSTRAINTS_FILE" flash-linear-attention==0.5.2 fla-core==0.5.2 || \
      echo "[sixeyes] Note: flash-linear-attention install skipped (will use PyTorch fallback)"
    "$PYTHON_BIN" -c "import causal_conv1d" 2>/dev/null || \
      PIP_CACHE_DIR="${PIP_CACHE_DIR_LOCAL:-/tmp/pip-cache}" "$PYTHON_BIN" -m pip install --no-cache-dir --no-build-isolation causal-conv1d || \
      echo "[sixeyes] Note: causal-conv1d install skipped (will use PyTorch fallback)"
  fi

  mkdir -p "$(dirname "$REQ_STAMP")"
  echo "$REQ_HASH" > "$REQ_STAMP"
fi

echo "[sixeyes] Launching SixEyes 9B5.1 web app on ${HOST}:${PORT}..."
exec "$PYTHON_BIN" -m uvicorn app.main:app \
  --host "$HOST" \
  --port "$PORT" \
  --proxy-headers \
  --forwarded-allow-ips="*"
