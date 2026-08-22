#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export VERL_ROOT="${VERL_ROOT:-$ROOT/third_party/verl}"
if [[ -z "${CONDA_PREFIX:-}" || "$(basename "$CONDA_PREFIX")" != "aig" ]]; then
  echo "ERROR: activate the aig conda environment first: conda activate aig" >&2
  exit 2
fi
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib/python3.10/site-packages/torch/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
# Load only the W&B API key from the project-local .env.  Do not ``source``
# the file: an experiment config should not be able to execute shell code.
# Explicit shell exports take precedence.  Support the standard W&B spelling
# and the existing local ``WANDB_APIKEY`` spelling.
if [[ -z "${WANDB_API_KEY:-}" && -r "$ROOT/.env" ]]; then
  _wandb_dotenv_value="$(awk '
    match($0, /^[[:space:]]*(export[[:space:]]+)?(WANDB_API_KEY|WANDB_APIKEY)[[:space:]]*=/) {
      value = substr($0, RLENGTH + 1)
      sub(/\r$/, "", value)
      sub(/^[[:space:]]+/, "", value)
      sub(/[[:space:]]+$/, "", value)
      if ((value ~ /^".*"$/) || (value ~ /^\047.*\047$/)) value = substr(value, 2, length(value) - 2)
      print value
      exit
    }
  ' "$ROOT/.env")"
  if [[ -n "$_wandb_dotenv_value" ]]; then
    export WANDB_API_KEY="$_wandb_dotenv_value"
    unset _wandb_dotenv_value
    echo "Loaded WANDB_API_KEY from $ROOT/.env." >&2
  fi
fi
# Do not let a missing interactive W&B login abort a long Ray job.  Supplying
# WANDB_API_KEY keeps normal online syncing; otherwise W&B persists the run
# locally and it can be synced later with ``wandb sync``.
if [[ -z "${WANDB_API_KEY:-}" && -z "${WANDB_MODE:-}" ]]; then
  export WANDB_MODE=offline
  echo "WANDB_API_KEY is not set; using offline W&B logging (run 'wandb sync' later to upload)." >&2
fi
python -m train.verl_entry --config-path "$ROOT/train/configs" --config-name verl_cfg_opd "$@"
