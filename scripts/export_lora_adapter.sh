#!/usr/bin/env bash
# Convert one VERL FSDP LoRA checkpoint into a standard PEFT adapter directory.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ $# -ne 2 ]]; then
  echo "Usage: $0 <checkpoint-actor-dir> <export-dir>" >&2
  echo "Example: $0 results/train/cfg_opd/checkpoints/global_step_100/actor results/train/cfg_opd/adapters/step_100" >&2
  exit 2
fi
if [[ -z "${CONDA_PREFIX:-}" || "$(basename "$CONDA_PREFIX")" != "aig" ]]; then
  echo "ERROR: activate the aig conda environment first: conda activate aig" >&2
  exit 2
fi

export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export VERL_ROOT="${VERL_ROOT:-$ROOT/third_party/verl}"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib/python3.10/site-packages/torch/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

python -m verl.model_merger merge \
  --backend fsdp \
  --local_dir "$1" \
  --target_dir "$2"

echo "PEFT adapter written to: $2/lora_adapter"
