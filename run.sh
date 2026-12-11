set -euo pipefail
cd /home/omni-pr11867-a2-p50
root=$PWD
trap 'echo "ALL_EXIT=$? $(date -Iseconds)"' EXIT
exec 8>/tmp/omni-bench-npu-2.lock
exec 9>/tmp/omni-bench-npu-3.lock
flock -n 8
flock -n 9
npu-smi info > npu-before.txt
for id in 2 3; do grep -Eq "No running processes found in NPU ${id}([[:space:]]|$)" npu-before.txt; done
last=0
for spec in 'old old-mindiesd run_dit.py' 'current new-mindiesd run_dit.py' 'current new-ascend run_dit_ascend.py'; do
 read -r dir name file <<< "$spec"
 echo "START $name $(date -Iseconds)"
 rc=0
 docker exec -w "$root/$dir" 0.34.0-dou bash -lc '
  set -e
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  export ASCEND_RT_VISIBLE_DEVICES=2,3 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
  repo="$PWD/repo"
  if [[ "$PWD" = */old ]]; then repo=/tmp/omni-int8-9011fbe1a/repo; fi
  export PYTHONPATH="$PWD:$repo:/tmp/omni-int8-9011fbe1a/deps:${PYTHONPATH:-}"
  python "$0"
 ' "$file" >"$name.log" 2>&1 || rc=$?
 echo "FINISH $name rc=$rc $(date -Iseconds)"
 if (( rc != 0 )); then last=$rc; fi
done
exit "$last"
