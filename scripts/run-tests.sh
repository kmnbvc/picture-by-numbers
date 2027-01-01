#!/usr/bin/env bash
set -euo pipefail

# Install the worker/API packages in editable mode, then run the test suites.
# Extra arguments are forwarded to pytest.
#
# Usage:
#   ./scripts/run-tests.sh
#   ./scripts/run-tests.sh -k ocr
#   ./scripts/run-tests.sh --integration  # real PaddleOCR tests (cached models)
#   PYTHON_BIN=/path/to/python3.12 ./scripts/run-tests.sh

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

if [[ -n "${PYTHON_BIN:-}" ]]; then
  PY="$PYTHON_BIN"
elif [[ -x "$ROOT_DIR/.venv/bin/python" ]]; then
  PY="$ROOT_DIR/.venv/bin/python"
else
  PY="python3.12"
fi

if [[ "$PY" == */* ]]; then
  if [[ ! -x "$PY" ]]; then
    printf '[run-tests][error] Python not found or not executable: %s\n' "$PY" >&2
    exit 1
  fi
elif ! command -v "$PY" >/dev/null 2>&1; then
  printf '[run-tests][error] Python not found: %s (set PYTHON_BIN=...)\n' "$PY" >&2
  exit 1
fi

PY_VERSION="$("$PY" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
if [[ "$PY_VERSION" != "3.12" ]]; then
  printf '[run-tests][error] Python 3.12 is required, got %s (%s)\n' "$PY_VERSION" "$PY" >&2
  exit 1
fi

if [[ "${1:-}" == "--integration" ]]; then
  shift
  export PBS_RUN_REAL_OCR_TESTS=1
  set -- -m integration "$@"
fi

printf '[run-tests] Installing editable packages with %s...\n' "$PY"
"$PY" -m pip install -e services/worker -e 'services/api[dev]'

printf '[run-tests] Running test suites...\n'
"$PY" -m pytest services/worker/tests services/api/tests -q "$@"
