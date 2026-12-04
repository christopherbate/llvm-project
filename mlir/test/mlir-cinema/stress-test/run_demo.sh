#!/usr/bin/env bash
# End-to-end demo and stress-test runner for IRHistoryRecorder and mlir-cinema.
# Compiles a pre-norm Transformer block from tensor/linalg through bufferization,
# SCF loops, CFG, and LLVM dialect while recording an IR history log, then plays
# it back, summarizes it, or exports an asciicast v2 (.cast) / GIF.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
INPUT_MLIR="${SCRIPT_DIR}/transformer_block_demo.mlir"

MODE="play"
BIN_DIR=""
OUT_DIR="/tmp/mlir-cinema-stress-test"
RECORD_GRANULARITY="pattern"
REPLAY_GRANULARITY="all"
SPEED="1.5"
THEME="tokyo-night"
COLS="132"
ROWS="40"
FPS="24"
MULTITHREADED="0"

usage() {
  cat <<'EOF'
Usage: run_demo.sh [MODE] [OPTIONS]

Modes:
  play         Record IR history and launch interactive mlir-cinema (default)
  record       Record IR history only and print summary
  summary      Record IR history and print mlir-cinema --summary
  report       Record IR history and generate self-contained HTML explorer
  export-cast  Record IR history and export deterministic asciicast v2 (.cast)
  gif          Record, export .cast, and render GIF using agg (requires agg)

Options:
  --bin-dir <dir>         Directory containing mlir-opt and mlir-cinema
  --out-dir <dir>         Output directory for generated artifacts
                          (default: /tmp/mlir-cinema-stress-test)
  --record-granularity <pass|iteration|pattern>
                          Capture granularity passed to mlir-opt (default: pattern)
  --granularity <all|iteration|pass>
                          Replay granularity passed to mlir-cinema (default: all)
  --speed <float>         Playback speed multiplier (default: 1.5)
  --theme <name>          Color theme (default: tokyo-night)
  --cols <int>            Export viewport columns (default: 132)
  --rows <int>            Export viewport rows (default: 40)
  --fps <int>             Export framerate (default: 24)
  --multithreaded         Run mlir-opt without --mlir-disable-threading
  -h, --help              Show this help message
EOF
}

if [[ $# -gt 0 ]]; then
  case "$1" in
    play|record|summary|report|export-cast|gif)
      MODE="$1"
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
  esac
fi

while [[ $# -gt 0 ]]; do
  case "$1" in
    --bin-dir)
      BIN_DIR="$2"
      shift 2
      ;;
    --out-dir)
      OUT_DIR="$2"
      shift 2
      ;;
    --record-granularity)
      RECORD_GRANULARITY="$2"
      shift 2
      ;;
    --granularity)
      REPLAY_GRANULARITY="$2"
      shift 2
      ;;
    --speed)
      SPEED="$2"
      shift 2
      ;;
    --theme)
      THEME="$2"
      shift 2
      ;;
    --cols)
      COLS="$2"
      shift 2
      ;;
    --rows)
      ROWS="$2"
      shift 2
      ;;
    --fps)
      FPS="$2"
      shift 2
      ;;
    --multithreaded)
      MULTITHREADED="1"
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage >&2
      exit 1
      ;;
  esac
done

# Auto-detect mlir-opt / mlir-cinema if --bin-dir was not provided.
if [[ -z "${BIN_DIR}" ]]; then
  REPO_ROOT="$(cd "${SCRIPT_DIR}/../../../.." && pwd)"
  for candidate in \
    "${REPO_ROOT}/build/base/llvm/bin" \
    "${REPO_ROOT}/build/bin" \
    "${REPO_ROOT}/build/llvm/bin"; do
    if [[ -x "${candidate}/mlir-opt" && -x "${candidate}/mlir-cinema" ]]; then
      BIN_DIR="${candidate}"
      break
    fi
  done
fi

if [[ -n "${BIN_DIR}" ]]; then
  MLIR_OPT="${BIN_DIR}/mlir-opt"
  MLIR_CINEMA="${BIN_DIR}/mlir-cinema"
else
  MLIR_OPT="$(command -v mlir-opt || true)"
  MLIR_CINEMA="$(command -v mlir-cinema || true)"
fi

if [[ -z "${MLIR_OPT}" || ! -x "${MLIR_OPT}" ]]; then
  echo "error: mlir-opt not found; pass --bin-dir <path-to-build-bin>" >&2
  exit 1
fi
if [[ -z "${MLIR_CINEMA}" || ! -x "${MLIR_CINEMA}" ]]; then
  echo "error: mlir-cinema not found; pass --bin-dir <path-to-build-bin>" >&2
  exit 1
fi

mkdir -p "${OUT_DIR}"
HISTORY_FILE="${OUT_DIR}/transformer_block.mlir-history.jsonl"
LOWERED_MLIR="${OUT_DIR}/transformer_block.llvm.mlir"
REPORT_FILE="${OUT_DIR}/transformer_block_report.html"
CAST_FILE="${OUT_DIR}/transformer_block.cast"
GIF_FILE="${OUT_DIR}/transformer_block.gif"
REPORT_SCRIPT="$(cd "${SCRIPT_DIR}/../../../tools/mlir-cinema" && pwd)/mlir-history-report.py"

PIPELINE="builtin.module(\
symbol-dce,\
func.func(canonicalize,cse,linalg-fuse-elementwise-ops,canonicalize,cse),\
one-shot-bufferize{bufferize-function-boundaries=true},\
buffer-results-to-out-params,\
func.func(convert-linalg-to-loops,canonicalize,cse,loop-invariant-code-motion,convert-scf-to-cf,canonicalize,cse),\
convert-math-to-llvm,\
convert-arith-to-llvm,\
convert-cf-to-llvm,\
finalize-memref-to-llvm,\
convert-func-to-llvm,\
reconcile-unrealized-casts,\
llvm.func(canonicalize,cse))"

THREAD_FLAGS=()
if [[ "${MULTITHREADED}" == "0" ]]; then
  THREAD_FLAGS+=(--mlir-disable-threading)
fi

echo "[1/2] Recording IR history with ${MLIR_OPT}..."
"${MLIR_OPT}" "${INPUT_MLIR}" \
  "${THREAD_FLAGS[@]}" \
  --pass-pipeline="${PIPELINE}" \
  --ir-history-granularity="${RECORD_GRANULARITY}" \
  --record-ir-history-to="${HISTORY_FILE}" \
  -o "${LOWERED_MLIR}"

echo "      Recorded: ${HISTORY_FILE} ($(du -h "${HISTORY_FILE}" | cut -f1))"

case "${MODE}" in
  record|summary)
    echo "[2/2] Summarizing history..."
    "${MLIR_CINEMA}" "${HISTORY_FILE}" --granularity="${REPLAY_GRANULARITY}" --summary
    ;;
  report)
    echo "[2/2] Generating self-contained HTML explorer to ${REPORT_FILE}..."
    python3 "${REPORT_SCRIPT}" "${HISTORY_FILE}" -o "${REPORT_FILE}"
    ;;
  play)
    echo "[2/2] Launching interactive mlir-cinema..."
    exec "${MLIR_CINEMA}" "${HISTORY_FILE}" \
      --granularity="${REPLAY_GRANULARITY}" \
      --speed="${SPEED}" \
      --theme="${THEME}"
    ;;
  export-cast)
    echo "[2/2] Exporting asciicast v2 to ${CAST_FILE}..."
    "${MLIR_CINEMA}" "${HISTORY_FILE}" \
      --granularity="${REPLAY_GRANULARITY}" \
      --speed="${SPEED}" \
      --theme="${THEME}" \
      --cols="${COLS}" \
      --rows="${ROWS}" \
      --fps="${FPS}" \
      --export-cast="${CAST_FILE}"
    echo "      Wrote: ${CAST_FILE} ($(du -h "${CAST_FILE}" | cut -f1))"
    ;;
  gif)
    AGG_BIN="$(command -v agg || true)"
    if [[ -z "${AGG_BIN}" ]]; then
      echo "error: 'agg' not found on PATH; install agg to render GIFs" >&2
      exit 1
    fi
    echo "[2/3] Exporting asciicast v2 to ${CAST_FILE}..."
    "${MLIR_CINEMA}" "${HISTORY_FILE}" \
      --granularity="${REPLAY_GRANULARITY}" \
      --speed="${SPEED}" \
      --theme="${THEME}" \
      --cols="${COLS}" \
      --rows="${ROWS}" \
      --fps="${FPS}" \
      --export-cast="${CAST_FILE}"
    echo "[3/3] Rendering GIF to ${GIF_FILE}..."
    "${AGG_BIN}" \
      --font-size 14 \
      --line-height 1.15 \
      --fps-cap "${FPS}" \
      "${CAST_FILE}" "${GIF_FILE}"
    echo "      Wrote: ${GIF_FILE} ($(du -h "${GIF_FILE}" | cut -f1))"
    ;;
esac
