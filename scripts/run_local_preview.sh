#!/usr/bin/env bash
set -euo pipefail

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$APP_DIR"

export MOCK_MODEL=1
export HOST="${HOST:-127.0.0.1}"
export PORT="${PORT:-8000}"
export APP_USERNAME="${APP_USERNAME:-ethan}"
export APP_PASSWORD="${APP_PASSWORD:-preview}"
export SESSION_SECRET="${SESSION_SECRET:-local-preview-only-secret-change-on-runpod}"

exec "$APP_DIR/.venv/bin/python" -m uvicorn app.main:app --host "$HOST" --port "$PORT"
