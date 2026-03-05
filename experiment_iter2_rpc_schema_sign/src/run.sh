#!/usr/bin/env bash
# Run method.py with libgomp available for LightGBM
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LGBM_LIB="$SCRIPT_DIR/.venv/lib/python3.11/site-packages/lightgbm"
export LD_LIBRARY_PATH="$LGBM_LIB:${LD_LIBRARY_PATH:-}"
exec "$SCRIPT_DIR/.venv/bin/python" "$SCRIPT_DIR/method.py" "$@"
