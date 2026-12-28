#!/usr/bin/env bash
# Thin shell entrypoint: all pipeline logic lives in run_pipeline.py.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec "${PYTHON_BIN:-python3}" "$SCRIPT_DIR/run_pipeline.py" "$@"
