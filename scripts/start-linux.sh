#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
export PYTHONUTF8=1
export COSMIC_PORT="${COSMIC_PORT:-1234}"

PYTHON_BIN="${COSMIC_PYTHON:-$(command -v python3)}"
echo "=== CosmicVLLM V2.0.1 (Linux Edition) ==="
echo "Root    : ${ROOT_DIR}"
echo "Python  : ${PYTHON_BIN}"
echo "Gateway : http://0.0.0.0:${COSMIC_PORT}"

if [[ ! -f "${ROOT_DIR}/desktop/dist/renderer/index.html" ]]; then
  echo "[CosmicVLLM] Building desktop renderer..."
  (cd "${ROOT_DIR}/desktop" && npm install && npm run build)
fi

if [[ -x "${ROOT_DIR}/desktop/node_modules/.bin/electron" && -n "${DISPLAY:-${WAYLAND_DISPLAY:-}}" ]]; then
  cd "${ROOT_DIR}/desktop"
  exec ./node_modules/.bin/electron .
else
  cd "${ROOT_DIR}"
  exec "${PYTHON_BIN}" -m cosmicvllm serve --host 0.0.0.0 --port "${COSMIC_PORT}"
fi
