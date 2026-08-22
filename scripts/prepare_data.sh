#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
python -m data.prepare_cfg_opd --output-dir "$ROOT/data/processed" "$@"
