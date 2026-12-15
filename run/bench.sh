#!/usr/bin/env bash
set -e
run_dir=$1
case_name=$2
model=$3
tp=$4
sp=$5
ep=$6
modes=$7
shift 7
case_dir="$run_dir/$case_name"
mkdir "$case_dir"
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd "$run_dir/source"
export PYTHONPATH="$run_dir/run:$PWD:${PYTHONPATH:-}"
export HY3_BENCH_DIR="$case_dir" HY3_BENCH_MODES="$modes"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_WORKER_MULTIPROC_METHOD=spawn
extra=()
if [[ "$ep" == 1 ]]; then extra+=(--enable-expert-parallel); fi
timeout --signal=TERM --kill-after=45s 1000s python -u "$run_dir/run/benchmark.py" \
  --model "$model" --deploy-config vllm_omni/deploy/hunyuan_image3_dit.yaml \
  --tensor-parallel-size "$tp" --ulysses-degree "$sp" --ulysses-mode strict \
  --trust-remote-code --enforce-eager \
  --prompt "A red ceramic teapot on a wooden table in soft morning light." \
  --height 1024 --width 1024 --num-inference-steps 8 --guidance-scale 1.0 --seed 42 \
  --output "$case_dir/last.png" "${extra[@]}" "$@" > "$case_dir/engine.log" 2>&1
