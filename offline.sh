set -u
export ASCEND_RT_VISIBLE_DEVICES="$(cat assigned)" HCCL_ALGO=allgather:mesh HCCL_BUFFSIZE=64
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=1
export HY3_BENCH_WARMUPS=1 HY3_BENCH_REPEATS=3
bash run/bench.sh "$PWD" offline-ascend-config "${OFFLINE_MODEL:?}" 1 4 0 fused --quantization ascend --vae-use-tiling --vae-patch-parallel-size 4
rc=$?
printf '%s\n' "$rc" > mxfp8-dit.exit
exit "$rc"
