#!/usr/bin/env bash
set -eo pipefail
src=$(cd "$1" && pwd)
model=$(cd "$2" && pwd)
here=$(cd "$(dirname "$0")" && pwd)
rev=99bbb851147b64a8d316cd91227b9b5cd1a236bb
work=$(mktemp -d "$PWD/hy3-run.XXXXXXXX")
echo "Results directory: $work"
mkdir "$work/online-source"
git -C "$src" archive "$rev" | tar -xf - -C "$work/online-source"
(cd "$work/online-source" && git apply "$here/probe.patch")
cp "$here"/{case.json,dit-combined.yaml,dit_measure.py} "$work/"
cd "$work"
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3}"
export HCCL_NPU_SOCKET_PORT_RANGE="${HCCL_NPU_SOCKET_PORT_RANGE:-26000-26999}"
export HCCL_HOST_SOCKET_PORT_RANGE="${HCCL_HOST_SOCKET_PORT_RANGE:-27000-27999}"
export HCCL_IF_BASE_PORT="${HCCL_IF_BASE_PORT:-29000}"
export PYTHONPATH="$work/online-source:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1 VLLM_WORKER_MULTIPROC_METHOD=spawn
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HY4145_MODEL="$model" DIT_BENCH_TAG=combined
timeout -k 20 800 python -u dit_measure.py combined 2>&1 | tee engine.log
python "$here/verify.py" "$work"
