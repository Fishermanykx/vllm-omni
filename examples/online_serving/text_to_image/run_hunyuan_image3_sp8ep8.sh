#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Activate CANN and ATB first. Send num_inference_steps=8 with each Distil request.
set -eu
ROOT="$(cd -- "$(dirname -- "$0")/../../.." && pwd)"
MODEL_PATH="${MODEL_PATH:-/mnt/weight/HunyuanImage-3.0-Instruct-Distil}"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
# Set HY3_DYNAMIC_EPLB=0 for the original static layout. Replay returns only row zero.
export HY3_DYNAMIC_EPLB="${HY3_DYNAMIC_EPLB:-1}"
export HY3_REPLAY_BS="${HY3_REPLAY_BS:-1}"
export HY3_SP8_EP8=1 VLLM_ASCEND_ENABLE_FLASHCOMM1=0
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export VLLM_VERSION=0.26.0 VLLM_WORKER_MULTIPROC_METHOD=spawn
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export CPU_AFFINITY_CONF=2 TASK_QUEUE_ENABLE=1
export HCCL_OP_EXPANSION_MODE="CCU_MS"
export HCCL_INTRA_ROCE_ENABLE=1
export DIFFUSION_ATTENTION_BACKEND=FLASH_ATTN ASCEND_LAUNCH_BLOCKING=0
export DIT_FUSE_SWIGLU=1
export VLLM_OMNI_HUNYUAN_IMAGE3_COMPRESSED_KV=1
export VLLM_OMNI_HUNYUAN_IMAGE3_BSND_ATTENTION=1
export VLLM_OMNI_HUNYUAN_IMAGE3_FUSED_ROPE=1
export VLLM_OMNI_HUNYUAN_IMAGE3_ROPE_PREEXPAND=1
export VLLM_OMNI_HUNYUAN_IMAGE3_FUSED_ADD_RMS_NORM=1
export VLLM_OMNI_HUNYUAN_IMAGE3_FUSED_VIT=1
export VLLM_OMNI_HUNYUAN_IMAGE3_VIT_DATA_PARALLEL=1
export VLLM_ASCEND_ENABLE_NZ=0 VLLM_ASCEND_ENABLE_FUSED_MC2=0
export DIT_ENABLE_MEGA_MOE=0
export HY_IMAGE_3_ENABLE_NPU_FUSION_ATTENTION=1
export HY_IMAGE_3_ENABLE_FLASHCOMM1=0
export HY3_DUMP=0

CONFIG="$ROOT/vllm_omni/deploy/hunyuan_image3_sp8ep8.yaml"
cmd=(
  vllm serve "$MODEL_PATH"
  --omni --host "${HOST:-127.0.0.1}" --port "${PORT:-8199}"
  --served-model-name "${MODEL_NAME:-hyimage3}"
  --trust-remote-code --init-timeout "${INIT_TIMEOUT:-1800}"
)
if [[ "$HY3_REPLAY_BS" == 12 ]]; then
  # Keep the scheduler at one request. The pipeline replicates its inputs.
  replay_config="$(mktemp --suffix=.yaml)"
  trap 'rm -f -- "$replay_config"' EXIT
  sed 's/max_num_seqs: 4/max_num_seqs: 1/' "$CONFIG" > "$replay_config"
  "${cmd[@]}" --deploy-config "$replay_config"
else
  exec "${cmd[@]}" --deploy-config "$CONFIG"
fi
