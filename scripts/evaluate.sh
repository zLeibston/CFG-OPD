#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python "$ROOT/main.py" eval --config "$ROOT/eval/configs/eval_benchmark.yaml" "$@"
