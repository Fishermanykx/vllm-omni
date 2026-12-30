#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Inside the Ascend container, run from the directory containing prepared_cases.json.
set -eo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
export CASES_FILE="${CASES_FILE:-$PWD/prepared_cases.json}"
export MODEL_PATH="${MODEL_PATH:-/mnt/weight/HunyuanImage-3.0-Instruct-Distil}"
export PATH="${ENV_BIN:-/usr/local/python3.12.16/bin}:$PATH"
unset PYTHONHOME ASCEND_CUSTOM_OPP_PATH
export PYTHONPATH=""
source "${ATB_ENV:-/usr/local/Ascend/nnal/atb/latest/atb/set_env.sh}"
source "${CANN_ENV:-/usr/local/Ascend/cann/set_env.sh}"
set -eu
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export HOST=127.0.0.1 PORT="${PORT:-18299}" MODEL_NAME=hyimage3
export HY3_DYNAMIC_EPLB=1 HY3_REPLAY_BS=12 PROFILE=0
export MASTER_PORT="${MASTER_PORT:-29653}" VLLM_PORT="${VLLM_PORT:-30500}"
mkdir -p "${OUT_ROOT:-/tmp}"
out="$(mktemp -d "${OUT_ROOT:-/tmp}/hy3-sp8ep8-XXXXXX")"
echo "Output: $out"
export HY3_REPLAY_READY_FILE="$out/replay-ready"
npu-smi info > "$out/npu-before.txt"
for card in {0..7}; do
    grep -Eq "No running processes found in NPU $card[[:space:]]" "$out/npu-before.txt" || {
        echo "NPU $card busy or unavailable" >&2
        exit 2
    }
done
trap 'npu-smi info > "$out/npu-after.txt" || true' EXIT
python -u "$here/sp8ep8_same_case.py" "$out" | tee "$out/run.log"
