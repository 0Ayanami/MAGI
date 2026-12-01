#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
root=$(pwd -P)
stage="$root/data/mem"
suite="${1:?standard, smoke or full}"
batch="${2:?batch name}"
gpu="${3:?physical GPU index}"
[[ "$batch" =~ ^[A-Za-z0-9_-]+$ && "$gpu" =~ ^[0-9]+$ ]]
case "$suite" in
    standard) fraction=.70 ;;
    smoke) tasks=(0 2); states=(0) ;;
    full) tasks=(0 1 2 3 4 5); states=(1 2 3) ;;
    *) echo "Expected standard, smoke or full" >&2; exit 2 ;;
esac
IFS= read -r credential
out="$root/results/mem/$batch"
py="$stage/libero-env/bin/python"
if [[ ! -x "$py" || ! -x "$stage/openpi-env/bin/python" || ! -d "$stage/checkpoints/pi05_libero" || ! -d "$stage/tmp" ]]; then
    echo 'LIBERO or π0.5 runtime is missing. See docs/instructions/mem-libero.md for setup.' >&2
    exit 1
fi
exec 9>"$stage/tmp/libero-mem.lock"
flock -n 9
if [[ "$suite" == standard ]]; then
    libero_path="$stage/src/LIBERO-f78abd68ee283de9f9be3c8f7e2a9ad60246e95c"
    export LIBERO_CONFIG_PATH="$stage/config"
else
    libero_path="$stage/libero-mem:$stage/libero-mem/thirdparty/robosuite"
    export LIBERO_CONFIG_PATH="$stage/libero-mem-config"
fi
test -f "$LIBERO_CONFIG_PATH/config.yaml"
export PYTHONPATH="$libero_path:$root:$stage/src/openpi/src:$stage/src/openpi/packages/openpi-client/src"
export TMPDIR="$stage/tmp" XDG_CACHE_HOME="$stage/cache"
export HF_HOME="$stage/cache/hf" OPENPI_DATA_HOME="$stage/cache/openpi" HF_HUB_OFFLINE=1
export MPLCONFIGDIR="$stage/cache/matplotlib" NUMBA_CACHE_DIR="$stage/cache/numba"
export CUDA_CACHE_PATH="$stage/cache/cuda" TRITON_CACHE_DIR="$stage/cache/triton"
export MUJOCO_GL=egl PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES="$gpu" MUJOCO_EGL_DEVICE_ID="$gpu"
export XLA_PYTHON_CLIENT_MEM_FRACTION="${MEM_GPU_FRACTION:-${fraction:-.36}}"
export XLA_FLAGS="--xla_gpu_cuda_data_dir=$stage/openpi-env/lib/python3.11/site-packages/nvidia/cuda_nvcc"
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=3 PYTHONUNBUFFERED=1
export VLM_MODEL=qwen3.5-plus-2026-04-20 VOLO_QWEN_NONTHINKING=1
export VLM_BASE_URL="${DASHSCOPE_BASE_URL:-https://dashscope.aliyuncs.com/compatible-mode/v1}"
commit=$(git rev-parse HEAD)
batch_config=$(printf '%s\n' "$commit" "$suite" "$gpu" "$VLM_MODEL" "$VLM_BASE_URL" "$XLA_PYTHON_CLIENT_MEM_FRACTION")
if [[ -e "$out" || -L "$out" ]]; then
    if [[ ! -f "$out/run_config.txt" || "$(< "$out/run_config.txt")" != "$batch_config" ]]; then
        echo "Existing batch does not match this configuration: $out" >&2
        exit 1
    fi
else
    mkdir -p "$out"
    printf '%s\n' "$batch_config" > "$out/run_config.txt"
fi
policy=
proxy=
cleanup() {
    for pid in "$proxy" "$policy"; do
        if [[ -n "$pid" ]]; then
            kill "$pid" 2>/dev/null || true
            wait "$pid" 2>/dev/null || true
        fi
    done
    proxy=
    policy=
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

ready() {
    for ((attempt=0; attempt<150; attempt++)); do
        kill -0 "$1" 2>/dev/null || return 1
        if ss -Hltn "sport = :$2" | grep -q .; then return 0; fi
        sleep 2
    done
    return 1
}

run_case() {
    local benchmark="$1" task="$2" init="$3" relative_dir="$4" filter="${5:-}"
    local dir="$out/baseline/$relative_dir"
    if [[ -f "$dir/complete" ]]; then
        if [[ "$(head -1 "$dir/config.txt")" != "$commit" ]]; then
            echo "Existing result used a different commit: $dir" >&2
            return 1
        fi
        echo "$benchmark task=$task init=$init already complete"
        return 0
    fi
    if [[ -e "$dir" || -L "$dir" ]]; then
        echo "Incomplete result preserved at $dir. Use a new batch name to retry." >&2
        return 1
    fi
    if ss -Hltn 'sport = :18001' | grep -q . || ss -Hltn 'sport = :18002' | grep -q .; then
        echo 'A required service port is in use' >&2
        return 1
    fi
    mkdir -p "$(dirname "$dir")"
    mkdir "$dir"
    printf '%s\n' "$commit" "$gpu" "$benchmark" "$task" "$init" "$VLM_MODEL" "$VLM_BASE_URL" \
        "$XLA_PYTHON_CLIENT_MEM_FRACTION" > "$dir/config.txt"
    echo "$benchmark task=$task init=$init started $(date -Is)"
    "$stage/openpi-env/bin/python" "$stage/src/openpi/scripts/serve_policy.py" \
        --port 18002 policy:checkpoint --policy.config=pi05_libero \
        --policy.dir="$stage/checkpoints/pi05_libero" > "$dir/policy.log" 2>&1 &
    policy=$!
    ready "$policy" 18002
    VLM_API_KEY="$credential" "$stage/libero-env/bin/vlm-orchestrator" \
        --env libero --mode subgoal --failure-monitor vlm --recovery-mode replan \
        --check-interval 40 \
        --subgoal-timeout 9999 --vlm-model "$VLM_MODEL" --vlm-base-url "$VLM_BASE_URL" \
        --vla-port 18002 --host 127.0.0.1 --port 18001 --log-dir "$dir" > "$dir/proxy.log" 2>&1 &
    proxy=$!
    ready "$proxy" 18001
    local start=$SECONDS
    if [[ "$benchmark" == libero_mem ]]; then
        "$py" examples/libero/run_mem_eval.py --host 127.0.0.1 --port 18001 \
            --task-ids "$task" --initial-state-offset "$init" --num-trials-per-task 1 --seed 7 \
            --replan-steps 5 --camera-calibration --score-progress > "$dir/eval.log" 2>&1
    else
        "$py" examples/libero/libero_eval_client.py --host 127.0.0.1 --port 18001 \
            --task-suite-name "$benchmark" --task-filter "$filter" --max-tasks 1 \
            --num-trials-per-task 1 --seed 7 --replan-steps 5 --score-placements --camera-calibration \
            > "$dir/eval.log" 2>&1
        if grep -q 'Exception during episode:' "$dir/eval.log"; then
            echo "Infrastructure exception in $dir/eval.log" >&2
            return 1
        fi
    fi
    echo "$(( SECONDS - start ))" > "$dir/eval_wall_s"
    test "$(find "$dir" -name eval_metadata.json | wc -l)" -eq 1
    "$py" - "$dir" "$task" "$init" <<'PY'
import json
import sys
from pathlib import Path

directory = Path(sys.argv[1])
metadata = json.loads(next(directory.rglob("eval_metadata.json")).read_text())
assert metadata["task_id"] == int(sys.argv[2])
assert metadata.get("init_state_idx", metadata.get("episode_idx")) == int(sys.argv[3])
assert metadata["executed_steps"]
PY
    if [[ "$benchmark" != libero_mem ]]; then
        "$py" scripts/mem_score.py "$dir" > "$dir/score.json"
    fi
    cleanup
    touch "$dir/complete"
    echo "$benchmark task=$task init=$init complete $(date -Is)"
}

if [[ "$suite" == standard ]]; then
    total=0
    while IFS=$'\t' read -r id benchmark task filter; do
        run_case "$benchmark" "$task" 0 "$id" "$filter"
        seconds=$(< "$out/baseline/$id/eval_wall_s")
        total=$((total + seconds))
    done < scripts/libero_baseline_tasks.tsv
    printf '%s\n' "$total" > "$out/baseline/eval_wall_s"
    "$py" scripts/mem_score.py "$out/baseline" > "$out/score.json"
else
    for init in "${states[@]}"; do
        for task in "${tasks[@]}"; do
            run_case libero_mem "$task" "$init" "task-$task/init-$init"
        done
    done
    "$py" scripts/mem_sequence_score.py "$out"
fi
