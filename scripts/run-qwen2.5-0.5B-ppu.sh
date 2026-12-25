#!/bin/bash

# Single-card Qwen2.5-0.5B quick start on PPU (SAIL): 1 rollout + 1 training
# step + colocated weight update, then exit. Validates the full pipeline end to end.

set -euxo pipefail

SLIME_DIR="${SLIME_DIR:-/root}"
export SLIME_DIR
MODEL_DIR="${MODEL_DIR:-/root/models}"
export MODEL_DIR
DATA_DIR="${DATA_DIR:-/root/datasets}"
export DATA_DIR

### PPU support ###
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-"0"}
export RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO=${RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO:-"0"}
###################

export PYTHONUNBUFFERED=1
export HF_ENDPOINT=${HF_ENDPOINT:-"https://hf-mirror.com"}

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
source "${SCRIPT_DIR}/models/qwen2.5-0.5B.sh"

CKPT_ARGS=(
   --hf-checkpoint ${MODEL_DIR}/Qwen2.5-0.5B-Instruct
   --ref-load ${MODEL_DIR}/Qwen2.5-0.5B-Instruct
)

ROLLOUT_ARGS=(
   --prompt-data ${DATA_DIR}/dapo-math-17k/dapo-math-17k.jsonl
   --input-key prompt
   --label-key label
   --apply-chat-template
   --rm-type deepscaler
   --num-rollout 1
   --rollout-batch-size 2
   --n-samples-per-prompt 4
   --num-steps-per-rollout 1
   --rollout-max-response-len 1024
)

GRPO_ARGS=(
   --use-kl-loss
   --kl-loss-type low_var_kl
   --eps-clip-high 0.28
)

OPTIMIZER_ARGS=(
   --lr 1e-6
   --lr-decay-style constant
   --weight-decay 0.1
   --adam-beta2 0.98
)

PERF_ARGS=(
   --tensor-model-parallel-size 1
   --pipeline-model-parallel-size 1
   --use-dynamic-batch-size
   --max-tokens-per-gpu 2048
)

SGLANG_ARGS=(
   --sglang-mem-fraction-static 0.4
)

MISC_ARGS=(
   --attention-dropout 0.0
   --hidden-dropout 0.0
   --accumulate-allreduce-grads-in-fp32
   --attention-softmax-in-fp32
   --attention-backend flash
)

export MASTER_ADDR=${MASTER_ADDR:-"127.0.0.1"}
NUM_GPUS=$(echo ${CUDA_VISIBLE_DEVICES} | tr ',' '\n' | wc -l)
ray start --head --node-ip-address ${MASTER_ADDR} --num-gpus ${NUM_GPUS} --disable-usage-stats --dashboard-host=0.0.0.0 --dashboard-port=8265

ray job submit --address="http://127.0.0.1:8265" \
   --runtime-env-json='{
     "env_vars": {
        "PYTHONPATH": "/root/Megatron-LM/",
        "CUDA_DEVICE_MAX_CONNECTIONS": "1"
     }
   }' \
   -- python3 train.py \
   --actor-num-nodes 1 \
   --actor-num-gpus-per-node ${NUM_GPUS} \
   --colocate \
   ${MODEL_ARGS[@]} \
   ${CKPT_ARGS[@]} \
   ${ROLLOUT_ARGS[@]} \
   ${OPTIMIZER_ARGS[@]} \
   ${GRPO_ARGS[@]} \
   ${PERF_ARGS[@]} \
   ${SGLANG_ARGS[@]} \
   ${MISC_ARGS[@]}