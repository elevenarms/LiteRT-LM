#!/usr/bin/env bash
# Copyright 2026 The ODML Authors.
#
# Cleanly rebuilds @litert-lm/core + WASM runtime, terminates any stale Vite
# dev server still holding port 5173, and launches the Biosafety Docs Web Demo.
#
# Modes:
#   bash js/apps/chat/scripts/run_mac_demo.sh
#       Public Gemma 4 E2B / E4B + EmbeddingGemma-2 in Chrome WebGPU.
#
#   bash js/apps/chat/scripts/run_mac_demo.sh --native-medgemma2
#       Recommended for MedGemma 2 E4B: starts a local 64-bit native LiteRT-LM
#       sidecar (`serve_medgemma2_mac.py`, zero 4.00 GiB wasm32 memory cap,
#       reuses your cached 4.69 GB `medgemma-2-e4b-it.litertlm` immediately)
#       and opens the Biosafety Docs Web Demo pre-connected to it!
#
#   bash js/apps/chat/scripts/run_mac_demo.sh --prepare-medgemma2
#       Rebuilds a stripped text-only `models/medgemma-2-e4b-it-web.litertlm`
#       (Audio + Vision + MTP Drafter removed, shared weights deduplicated) for
#       pure in-browser WebGPU experiments.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CHAT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
JS_DIR="$(cd "${CHAT_DIR}/../.." && pwd)"
REPO_ROOT="$(cd "${JS_DIR}/.." && pwd)"

PREPARE_MEDGEMMA2=0
NATIVE_MEDGEMMA2=0
NATIVE_BACKEND="${NATIVE_BACKEND:-auto}"
PORT="${PORT:-5173}"
SIDECAR_PORT="${SIDECAR_PORT:-9381}"
SIDECAR_PID=""

cleanup() {
  if [[ -n "${SIDECAR_PID}" ]] && kill -0 "${SIDECAR_PID}" 2>/dev/null; then
    echo ""
    echo "==> Stopping 64-bit native LiteRT-LM sidecar (PID ${SIDECAR_PID})..."
    kill "${SIDECAR_PID}" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

for arg in "$@"; do
  case "$arg" in
    --native-medgemma2|--native)
      NATIVE_MEDGEMMA2=1
      ;;
    --prepare-medgemma2|--with-medgemma2)
      PREPARE_MEDGEMMA2=1
      ;;
    --cpu)
      NATIVE_BACKEND="cpu"
      ;;
    --gpu)
      NATIVE_BACKEND="gpu"
      ;;
    --help|-h)
      echo "Usage: bash js/apps/chat/scripts/run_mac_demo.sh [--native-medgemma2 | --prepare-medgemma2] [--gpu|--cpu]"
      exit 0
      ;;
  esac
done

echo "==> [1/4] Stopping any stale servers on port ${PORT} (and ${SIDECAR_PORT} if needed)..."
if command -v lsof >/dev/null 2>&1; then
  STALE_PIDS="$(lsof -ti tcp:"${PORT}" -sTCP:LISTEN || true)"
  if [[ -n "${STALE_PIDS}" ]]; then
    echo "    Terminating stale Vite listener PID(s) on port ${PORT}: ${STALE_PIDS}"
    kill ${STALE_PIDS} 2>/dev/null || true
    sleep 1
  fi
  if [[ "${NATIVE_MEDGEMMA2}" -eq 1 ]]; then
    STALE_NATIVE="$(lsof -ti tcp:"${SIDECAR_PORT}" -sTCP:LISTEN || true)"
    if [[ -n "${STALE_NATIVE}" ]]; then
      echo "    Terminating stale sidecar PID(s) on port ${SIDECAR_PORT}: ${STALE_NATIVE}"
      kill ${STALE_NATIVE} 2>/dev/null || true
      sleep 1
    fi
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

OPEN_PATH="/?mode=biosafety"
VENV_DIR="${REPO_ROOT}/.venv-medgemma"

if [[ "${PREPARE_MEDGEMMA2}" -eq 1 ]]; then
  echo "==> [3b/4] Rebuilding text-only <4.0 GiB MedGemma 2 E4B WebGPU bundle (Audio + Vision + Drafter stripped)..."
  if [[ ! -x "${VENV_DIR}/bin/python" ]]; then
    python3 -m venv "${VENV_DIR}"
  fi
  "${VENV_DIR}/bin/pip" install -q -U "litert-lm-builder>=0.20.1" huggingface_hub
  "${VENV_DIR}/bin/python" "${SCRIPT_DIR}/prepare_medgemma2_web.py" --force
fi

if [[ "${NATIVE_MEDGEMMA2}" -eq 1 ]]; then
  echo "==> [3b/4] Starting 64-bit native MedGemma 2 E4B engine (bypasses Chrome's 4.00 GiB wasm32 limit)..."
  if [[ ! -x "${VENV_DIR}/bin/python" ]]; then
    python3 -m venv "${VENV_DIR}"
  fi
  "${VENV_DIR}/bin/pip" install -q -U "litert-lm-api>=0.20.1" huggingface_hub
  "${VENV_DIR}/bin/python" "${SCRIPT_DIR}/serve_medgemma2_mac.py" \
    --port "${SIDECAR_PORT}" \
    --backend "${NATIVE_BACKEND}" &
  SIDECAR_PID=$!

  echo "    Waiting for 64-bit native MedGemma 2 engine to finish loading..."
  READY=0
  for _ in $(seq 1 180); do
    if ! kill -0 "${SIDECAR_PID}" 2>/dev/null; then
      echo "ERROR: Native MedGemma 2 sidecar exited unexpectedly." >&2
      exit 1
    fi
    if curl -sf "http://127.0.0.1:${SIDECAR_PORT}/api/native-litert/health" >/dev/null 2>&1; then
      READY=1
      break
    fi
    sleep 1
  done
  if [[ "${READY}" -ne 1 ]]; then
    echo "ERROR: Timed out waiting for native MedGemma 2 sidecar." >&2
    exit 1
  fi
  OPEN_PATH="/?mode=biosafety&native_medgemma=1"
fi

echo "==> [4/4] Launching LiteRT-LM Biosafety Docs Web Demo on port ${PORT}..."
npm --prefix "${JS_DIR}" --workspace=litertlm_web_demo run dev -- \
  --port "${PORT}" \
  --strictPort \
  --force \
  --open "${OPEN_PATH}"
