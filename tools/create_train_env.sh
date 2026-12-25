#!/usr/bin/env bash
# Based on LingBot-VLA 2.0.
# Modifications Copyright 2026 Ant Group Co., Ltd.
#
# Modified for QSafe: pin the SafeRobo reader and depth teacher dependencies.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

set -euo pipefail

export PYTHONNOUSERSITE=1
export PIP_NO_INPUT=1

ENV_NAME="qsafe"
RECREATE=0
RESUME=0
FLASH_ATTN_WHEEL="${FLASH_ATTN_WHEEL:-}"

usage() {
  cat <<'USAGE'
Usage: bash tools/create_train_env.sh [--env-name NAME] [--recreate] [--resume] [--flash-attn-wheel PATH]

Creates a Python 3.12 conda environment for QSafe training (default: qsafe).
Depth dependencies and local depth packages are always installed.
If --flash-attn-wheel or FLASH_ATTN_WHEEL is provided, flash-attn is installed
from that wheel. Otherwise flash-attn==2.8.3 is installed from pip.
Use --resume to continue installing into an existing environment.
USAGE
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --env-name)
      ENV_NAME="${2:?--env-name requires a value}"
      shift 2
      ;;
    --recreate)
      RECREATE=1
      shift
      ;;
    --resume)
      RESUME=1
      shift
      ;;
    --flash-attn-wheel)
      FLASH_ATTN_WHEEL="${2:?--flash-attn-wheel requires a value}"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

CONDA_BASE="$(conda info --base)"
eval "$(conda shell.bash hook)"

ENV_PREFIX="${CONDA_BASE}/envs/${ENV_NAME}"
ENV_EXISTS=0
if conda env list | awk '{print $1}' | grep -Fxq "${ENV_NAME}"; then
  ENV_EXISTS=1
fi

if [[ "${ENV_EXISTS}" == "1" || -d "${ENV_PREFIX}" ]]; then
  if [[ "${RECREATE}" == "1" ]]; then
    if [[ "${ENV_EXISTS}" == "1" ]]; then
      conda env remove -n "${ENV_NAME}" -y
    fi
    if [[ -d "${ENV_PREFIX}" ]]; then
      echo "Directory still exists after conda removal: ${ENV_PREFIX}. Please check it manually." >&2
      exit 1
    fi
    ENV_EXISTS=0
  elif [[ "${RESUME}" == "1" ]]; then
    echo "Resuming install in existing conda env: ${ENV_NAME}"
  else
    echo "Conda env already exists: ${ENV_NAME}" >&2
    echo "Pass --resume to continue installing into it, or --recreate to remove and rebuild it." >&2
    exit 1
  fi
fi

if [[ "${RESUME}" != "1" || "${ENV_EXISTS}" != "1" ]]; then
  conda create -n "${ENV_NAME}" python=3.12 pip -y
fi
conda activate "${ENV_NAME}"

python -m pip install -U pip setuptools wheel

assert_torch_stack() {
  python - <<'PY'
import torch

expected = "2.8.0"
actual = torch.__version__.split("+", 1)[0]
print("torch", torch.__version__, "cuda", torch.version.cuda, "available", torch.cuda.is_available())
assert actual == expected, f"torch version changed: expected {expected}, got {torch.__version__}"
assert torch.cuda.is_available(), "torch CUDA is not available"
PY
}

python -m pip install \
  torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 \
  torchdata==0.11.0 torchcodec==0.6.0
assert_torch_stack

python -m pip install -r "${REPO_ROOT}/requirements.txt" -r "${REPO_ROOT}/requirements-depth.txt"
assert_torch_stack

if [[ -n "${FLASH_ATTN_WHEEL}" ]]; then
  if [[ ! -f "${FLASH_ATTN_WHEEL}" ]]; then
    echo "flash-attn wheel not found: ${FLASH_ATTN_WHEEL}" >&2
    exit 1
  fi
  python -m pip install --no-deps "${FLASH_ATTN_WHEEL}"
else
  python -m pip install --no-build-isolation flash-attn==2.8.3
fi
assert_torch_stack

# Install only the LeRobot v2.1 reader and the two teacher models. Their full
# robot control and training stacks require different torch/numpy versions.
python -m pip install --no-deps lerobot==0.3.3 numpydantic==1.9.0
vision="${REPO_ROOT}/lingbotvla/models/vla/vision_models"
python -m pip install --no-deps -e "${REPO_ROOT}" -e "${vision}/lingbot-depth" -e "${vision}/MoGe"
assert_torch_stack

python - <<'PY'
import flash_attn
from lerobot.datasets.lerobot_dataset import CODEBASE_VERSION
from torchcodec.decoders import VideoDecoder
from mdm.model.v2 import MDMModel
from moge.model.v2 import MoGeModel
from lingbotvla.data.vla_data.base_dataset import VLADataset
from lingbotvla.utils.normalize import RunningStats

assert CODEBASE_VERSION == "v2.1", f"Expected LeRobot v2.1 reader, got {CODEBASE_VERSION}"
print("flash_attn", flash_attn.__version__, "LeRobot dataset", CODEBASE_VERSION)
PY
if ! python -m pip check; then
  echo "[WARN] Review dependency metadata above. LeRobot, numpydantic and the local teacher packages use --no-deps." >&2
fi

echo "Environment ready: ${ENV_NAME}"
