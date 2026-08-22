#!/usr/bin/env bash
# Bootstrap CFG-OPD in the existing `aig` Conda environment.
# It intentionally preserves aig's CUDA 12.8 PyTorch, vLLM and FlashAttention.
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VERL_ROOT="${VERL_ROOT:-$PROJECT_ROOT/third_party/verl}"
VERL_REPOSITORY="${VERL_REPOSITORY:-https://github.com/volcengine/verl.git}"
# Pinned to the vendored revision validated by CFG-OPD's tests.  Callers can
# still explicitly override this for controlled upgrades.
VERL_REF="${VERL_REF:-c4b389adadc58ce51cb2b63e70df497ca166d77f}"
TRANSFER_QUEUE_REF="${TRANSFER_QUEUE_REF:-3c3704c7ccdf4b43f9c5ef94e76f40d86b2a7a28}"

if ! command -v conda >/dev/null 2>&1; then
  echo "ERROR: conda was not found on PATH." >&2
  exit 1
fi

# `conda activate` is not available in non-interactive bash until its hook is loaded.
eval "$(conda shell.bash hook)"
conda activate aig

# flash-attn's wheel in aig needs Torch's shared libraries visible to the loader.
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib/python3.10/site-packages/torch/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PIP_NO_INPUT=1

echo "==> Using Python: $(command -v python)"
python - <<'PY'
import torch
assert torch.__version__.startswith("2.11.0"), f"Unexpected torch: {torch.__version__}"
assert torch.version.cuda == "12.8", f"Unexpected CUDA build: {torch.version.cuda}"
import flash_attn
import flash_attn_2_cuda
import vllm
print(f"Torch={torch.__version__}; vLLM={vllm.__version__}; flash-attn={flash_attn.__version__}")
PY

echo "==> Installing VERL's lightweight Python dependencies (without Torch/vLLM/FlashAttention)"
python -m pip install \
  'hydra-core>=1.3,<1.4' \
  'omegaconf>=2.3,<2.4' \
  'ray[default]>=2.40' \
  'tensordict>=0.8,<=0.10,!=0.9.0' \
  'torchdata>=0.11' \
  'fastapi[standard]>=0.133,<0.137' 'uvicorn>=0.30' \
  'pybind11>=2.13' 'pylatexenc>=2.10' \
  'codetiming>=1.4' \
  'dill>=0.3' \
  'pytest>=8' \
  'sympy>=1.13'

if [[ ! -e "$VERL_ROOT" ]]; then
  mkdir -p "$(dirname "$VERL_ROOT")"
  echo "==> Cloning VERL ($VERL_REF) into $VERL_ROOT"
  git clone --depth 1 --branch "$VERL_REF" "$VERL_REPOSITORY" "$VERL_ROOT"
elif [[ ! -d "$VERL_ROOT/.git" ]]; then
  echo "ERROR: VERL_ROOT exists but is not a git checkout: $VERL_ROOT" >&2
  exit 1
else
  echo "==> Reusing existing VERL checkout: $VERL_ROOT"
fi

echo "==> Installing VERL editable without dependency resolution"
python -m pip install --no-deps -e "$VERL_ROOT"

echo "==> Installing VERL V1 TransferQueue runtime"
python -m pip install "TransferQueue @ git+https://github.com/Ascend/TransferQueue.git@${TRANSFER_QUEUE_REF}"

echo "==> Installing CFG-OPD's non-accelerator dependencies"
python -m pip install \
  'transformers>=4.48' 'accelerate>=1.2' 'peft>=0.14' \
  'datasets>=3.2' 'pyarrow>=18' 'pandas>=2.2' 'PyYAML>=6.0' 'wandb>=0.19' 'einops>=0.8'

echo "==> Verifying imports and project tests"
cd "$PROJECT_ROOT"
python - <<'PY'
import flash_attn_2_cuda
import torch
import verl
import vllm
print("VERL:", getattr(verl, "__version__", "editable"))
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
PY
# VERL is vendored under third_party; its own optional-backend test suite is
# intentionally outside the CFG-OPD environment smoke test.
pytest tests -q
python -m compileall -q train eval data models main.py

cat <<EOF

Environment is ready.
For future shells, run:
  conda activate aig
  export LD_LIBRARY_PATH="\$CONDA_PREFIX/lib/python3.10/site-packages/torch/lib:\${LD_LIBRARY_PATH:-}"

Then launch training with:
  conda activate aig
  scripts/train.sh
EOF
