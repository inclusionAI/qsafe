#!/bin/bash
# Based on LingBot-VLA 2.0.
# Modifications Copyright 2026 Ant Group Co., Ltd.
#
# Modified for QSafe: preserve arguments, per-node logs and training exit codes.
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

if [[ ${1:-} == --help || ${1:-} == -h ]]; then
  echo 'Usage: bash train.sh ENTRY.py CONFIG.yaml [overrides ...]'
  echo 'Example: bash train.sh tasks/vla/train_lingbotvla.py configs/vla/real_robot/saferobo.yaml'
  exit 0
fi
if (( $# < 2 )); then
  echo 'Usage: bash train.sh ENTRY.py CONFIG.yaml [overrides ...]' >&2
  exit 2
fi

export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1
export DISABLE_TELEMETRY=1

NNODES=${NNODES:-1}
NODE_RANK=${NODE_RANK:-0}
if [[ $NNODES != 1 ]]; then
  : "${MASTER_ADDR:?Set MASTER_ADDR to the address of node 0 for multi-node training}"
fi

# torchrun's "gpu" uses one process per visible CUDA device.
log_dir=${TRAIN_LOG_DIR:-outputs/logs}
mkdir -p "$log_dir"
log_file=$(mktemp "$log_dir/$(date +%Y%m%d_%H%M%S)_node${NODE_RANK}_XXXXXX.log")
echo "Training log: $log_file"

torchrun --nnodes="$NNODES" --nproc-per-node="${NPROC_PER_NODE:-gpu}" \
  --node-rank="$NODE_RANK" --master-addr="${MASTER_ADDR:-127.0.0.1}" \
  --master-port="${MASTER_PORT:-62500}" "$@" 2>&1 | tee "$log_file"
