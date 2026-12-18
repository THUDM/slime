#!/bin/bash

# for rerun the task
pkill -9 sglang
sleep 3
ray stop --force
pkill -9 ray
pkill -9 python
sleep 3
pkill -9 ray
pkill -9 python


set -euxo pipefail


### GCU (Enflame) Support ###
SLIME_DIR="${SLIME_DIR:-/root}" # Default path if not set in environment
export SLIME_DIR

MODEL_DIR="${MODEL_DIR:-/root}" # Default path if not set in environment
export MODEL_DIR

DATA_DIR="${DATA_DIR:-/root}"  # Default path if not set in environment
export DATA_DIR

# Vendor adaptation layer for Megatron / TransformerEngine / SGLang
export ENFLAME_ENABLE_AUTO_MIGRATION=1
export ENFLAME_MIGRATION_ENABLE_SGLANG=1
export ENFLAME_MIGRATION_ENABLE_SGLANG_PATCHES=1
# Path to the SGLang GCU overlay, if the vendor ships one separately
# export ENFLAME_MIGRATION_SGLANG_OVERLAY=/path/to/sglang-overlay

# torch.compile / inductor
export TORCHGCU_INDUCTOR_ENABLE=1
# inductor compiles Triton kernels in forked worker processes by default, which the
# GCU runtime does not allow ("Cannot re-initialize GCU in forked subprocess")
export TORCHINDUCTOR_COMPILE_THREADS=1

# flashinfer is CUDA-only
export SGLANG_IS_FLASHINFER_AVAILABLE=false

# ECCL / GLOO collectives bind to this interface
export ECCL_SOCKET_IFNAME=${ECCL_SOCKET_IFNAME:-eth0}
export GLOO_SOCKET_IFNAME=${GLOO_SOCKET_IFNAME:-eth0}

NUM_GPUS=${NUM_GPUS:-8}
####################


# will prevent ray from buffering stdout/stderr
export PYTHONUNBUFFERED=1

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
source "${SCRIPT_DIR}/models/qwen3-4B-Instruct-2507.sh"

# Use the 256K-context Instruct-2507 checkpoint and its converted training weights.
CKPT_ARGS=(
   --hf-checkpoint ${MODEL_DIR}/Qwen3-4B-Instruct-2507
   --ref-load ${MODEL_DIR}/Qwen3-4B-Instruct-2507_torch_dist
   --load ${MODEL_DIR}/Qwen3-4B-Instruct-2507_slime/
   --save ${MODEL_DIR}/Qwen3-4B-Instruct-2507_slime/
   --save-interval 20
)

ROLLOUT_ARGS=(
   --prompt-data ${DATA_DIR}/dapo-math-17k/dapo-math-17k.jsonl
   --input-key prompt
   --label-key label
   --apply-chat-template
   --rollout-shuffle
   --rm-type dapo
   --reward-key score
   --num-rollout 25          # smoke default; raise for a full training run
   --rollout-batch-size 8
   --n-samples-per-prompt 4
   --rollout-max-response-len 4096
   --rollout-temperature 1

   --global-batch-size 32
   --balance-data
)

PERF_ARGS=(
   --tensor-model-parallel-size 2
   --sequence-parallel
   --pipeline-model-parallel-size 1
   --context-parallel-size 1
   --expert-model-parallel-size 1
   --expert-tensor-parallel-size 1

   --recompute-granularity full
   --recompute-method uniform
   --recompute-num-layers 1

   # --micro-batch-size 1
   --use-dynamic-batch-size
   --log-probs-chunk-size 1024
   --max-tokens-per-gpu 4096
)

GRPO_ARGS=(
   --advantage-estimator grpo
   --use-kl-loss
   --kl-loss-coef 0.00
   --kl-loss-type low_var_kl
   --entropy-coef 0.00
   --eps-clip 0.2
   --eps-clip-high 0.28
)

OPTIMIZER_ARGS=(
   --optimizer adam
   --lr 1e-6
   --lr-decay-style constant
   --weight-decay 0.1
   --adam-beta1 0.9
   --adam-beta2 0.98
)

WANDB_ARGS=(
   # --use-wandb
   # --wandb-project slime-dev
   # --wandb-group qwen3-4B-test
   # --wandb-key ${WANDB_KEY}
)

SGLANG_ARGS=(
   --rollout-num-gpus-per-engine 2
   --sglang-mem-fraction-static 0.5
   ### GCU Support ###
   # CUDA attention backends are not available on GCU
   --sglang-attention-backend torch_native
   # CUDA graph capture is not enabled on GCU
   --sglang-disable-cuda-graph
   ###################
)

MISC_ARGS=(
   # default dropout in megatron is 0.1
   --attention-dropout 0.0
   --hidden-dropout 0.0
   # should be good for model performance
   --accumulate-allreduce-grads-in-fp32
   --attention-softmax-in-fp32
   # need to comment this when using model with MLA
   --attention-backend flash
)

# launch the master node of ray in container
export MASTER_ADDR=${MASTER_ADDR:-"127.0.0.1"}

ray start --head --node-ip-address ${MASTER_ADDR} --num-gpus ${NUM_GPUS} --disable-usage-stats --dashboard-host=0.0.0.0 --dashboard-port=8265


# "PYTHONPATH": "/root/Megatron-LM/",
MEGATRON_LM_PATH=$(pip list | grep megatron-core | awk '{print $NF}')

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
   --no-offload-train \
   ${MODEL_ARGS[@]} \
   ${CKPT_ARGS[@]} \
   ${ROLLOUT_ARGS[@]} \
   ${OPTIMIZER_ARGS[@]} \
   ${GRPO_ARGS[@]} \
   ${WANDB_ARGS[@]} \
   ${PERF_ARGS[@]} \
   ${SGLANG_ARGS[@]} \
   ${MISC_ARGS[@]}
