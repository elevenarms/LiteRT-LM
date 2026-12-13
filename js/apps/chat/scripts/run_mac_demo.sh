#!/usr/bin/env bash
# Copyright 2026 The ODML Authors.
#
# Cleanly rebuilds @litert-lm/core + WASM runtime, terminates any stale Vite
# dev server still holding port 5173, optionally prepares the <4.0 GiB local
# MedGemma 2 E4B WebGPU bundle, and launches the Biosafety Docs Web Demo.
#
# Usage:
#   bash js/apps/chat/scripts/run_mac_demo.sh
#   bash js/apps/chat/scripts/run_mac_demo.sh --prepare-medgemma2

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CHAT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
JS_DIR="$(cd "${CHAT_DIR}/../.." && pwd)"
REPO_ROOT="$(cd "${JS_DIR}/.." && pwd)"

PREPARE_MEDGEMMA2=0
PORT="${PORT:-5173}"

for arg in "$@"; do
  case "$arg" in
    --prepare-medgemma2|--with-medgemma2)
      PREPARE_MEDGEMMA2=1
      ;;
    --help|-h)
      echo "Usage: bash js/apps/chat/scripts/run_mac_demo.sh [--prepare-medgemma2]"
      exit 0
      ;;
  esac
done

echo "==> [1/4] Stopping any stale Vite server on port ${PORT}..."
if command -v lsof >/dev/null 2>&1; then
  STALE_PIDS="$(lsof -ti tcp:"${PORT}" -sTCP:LISTEN || true)"
  if [[ -n "${STALE_PIDS}" ]]; then
    echo "    Terminating stale listener PID(s) on port ${PORT}: ${STALE_PIDS}"
    kill ${STALE_PIDS} 2>/dev/null || true
    sleep 1
  fi
fi

echo "==> [2/4] Clearing stale Vite & Turborepo caches..."
rm -rf \
  "${CHAT_DIR}/node_modules/.vite" \
  "${JS_DIR}/node_modules/.vite" \
  "${JS_DIR}/.turbo" \
  "${JS_DIR}/packages/core/.turbo" \
  "${CHAT_DIR}/.turbo"

echo "==> [3/4] Building @litert-lm/core & verifying WASM runtime..."
if [[ ! -d "${JS_DIR}/node_modules" ]]; then
  npm --prefix "${JS_DIR}" install
fi
npm --prefix "${JS_DIR}" run build

MEDGEMMA_WEB="${CHAT_DIR}/models/medgemma-2-e4b-it-web.litertlm"
if [[ "${PREPARE_MEDGEMMA2}" -eq 1 ]]; then
  echo "==> [3b/4] Preparing local <4.0 GiB MedGemma 2 E4B WebGPU bundle..."
  VENV_DIR="${REPO_ROOT}/.venv-medgemma"
  if [[ ! -x "${VENV_DIR}/bin/python" ]]; then
    python3 -m venv "${VENV_DIR}"
  fi
  "${VENV_DIR}/bin/pip" install -q -U "litert-lm-builder>=0.20.1" huggingface_hub
  "${VENV_DIR}/bin/python" "${SCRIPT_DIR}/prepare_medgemma2_web.py"
elif [[ -f "${MEDGEMMA_WEB}" ]]; then
  echo "    Found local MedGemma 2 Web bundle: ${MEDGEMMA_WEB}"
else
  echo "    Note: Public Gemma 4 E2B/E4B & EmbeddingGemma-2 are ready immediately."
  echo "    To also build local <4.0 GiB MedGemma 2 E4B (requires HF HAI-DEF access):"
  echo "      export HF_TOKEN=hf_... && bash js/apps/chat/scripts/run_mac_demo.sh --prepare-medgemma2"
fi

echo "==> [4/4] Launching LiteRT-LM Biosafety Docs Web Demo on port ${PORT}..."
exec npm --prefix "${JS_DIR}" --workspace=litertlm_web_demo run dev -- \
  --port "${PORT}" \
  --strictPort \
  --force \
  --open "/?mode=biosafety"
