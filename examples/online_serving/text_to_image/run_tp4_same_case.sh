#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run inside the Ascend container. Set DEVICES, CASES_FILE, CASE_ID or SLA_S to override.
set -eo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../../.." && pwd)"
cd "$repo"
export DEVICES="${DEVICES:-4,5,6,7}" PORT="${PORT:-18299}"
export CASES_FILE="${CASES_FILE:-$repo/prepared_cases.json}"
export MODEL_PATH="${MODEL_PATH:-/mnt/weight/HunyuanImage-3.0-Instruct-Distil}"
test -r "$CASES_FILE" && test -d "$MODEL_PATH" || { echo "Check CASES_FILE and MODEL_PATH" >&2; exit 1; }
export PATH="${ENV_BIN:-/usr/local/python3.12.16/bin}:$PATH"
unset PYTHONHOME ASCEND_CUSTOM_OPP_PATH
export PYTHONPATH=""
source "${ATB_ENV:-/usr/local/Ascend/nnal/atb/latest/atb/set_env.sh}"
source "${CANN_ENV:-/usr/local/Ascend/cann/set_env.sh}"
set -eu
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
export ASCEND_RT_VISIBLE_DEVICES="$DEVICES" MASTER_PORT="${MASTER_PORT:-29653}" VLLM_PORT="${VLLM_PORT:-30500}"
export VLLM_ASCEND_ENABLE_FLASHCOMM1=0
export VLLM_VERSION=0.26.0 VLLM_WORKER_MULTIPROC_METHOD=spawn
export CPU_AFFINITY_CONF=2 TASK_QUEUE_ENABLE=1
export HCCL_OP_EXPANSION_MODE="${HCCL_OP_EXPANSION_MODE:-AIV}"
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
export VLLM_ASCEND_ENABLE_NZ=2 VLLM_ASCEND_ENABLE_FUSED_MC2=0
export DIT_ENABLE_MEGA_MOE=0
export HY_IMAGE_3_ENABLE_NPU_FUSION_ATTENTION=1
export HY_IMAGE_3_ENABLE_FLASHCOMM1=0
export HY3_DUMP=0
mkdir -p "${OUT_ROOT:-/tmp}"
out="$(mktemp -d "${OUT_ROOT:-/tmp}/hy3-tp4-XXXXXX")"
export HY3_SAME_CASE_ROWS_FILE="$out/rows"
echo 1 > "$HY3_SAME_CASE_ROWS_FILE"
echo "Output: $out"
npu-smi info > "$out/npu-before.txt"
IFS=, read -ra cards <<< "$DEVICES"
[[ ${#cards[@]} == 4 && $(printf '%s\n' "${cards[@]}" | sort -u | wc -l) == 4 ]] || exit 2
for card in "${cards[@]}"; do
    [[ "$card" =~ ^[0-9]+$ ]] && grep -Eq "No running processes found in NPU $card[[:space:]]" "$out/npu-before.txt" || {
        echo "NPU $card busy or unavailable" >&2; exit 2;
    }
done
python -c 'import socket,os; s=socket.socket(); s.bind(("127.0.0.1",int(os.environ["PORT"])))'
setsid vllm serve "$MODEL_PATH" --omni --host 127.0.0.1 --port "$PORT" --served-model-name hyimage3 \
    --trust-remote-code --init-timeout 1800 --deploy-config "$repo/vllm_omni/deploy/hunyuan_image3_tp4_same_case.yaml" \
    > "$out/server.log" 2>&1 &
pid=$!
cleanup() {
    kill -TERM "$pid" 2>/dev/null || true
    for _ in {1..30}; do
        kill -0 -- "-$pid" 2>/dev/null || break
        sleep 1
    done
    kill -TERM -- "-$pid" 2>/dev/null || true
    npu-smi info > "$out/npu-after.txt" || true
}
trap cleanup EXIT
trap 'exit 130' INT TERM
echo "$pid" > "$out/server.pid"
python -u "$here/tp4_same_case_sweep.py" "$pid" | tee "$out/run.log"
