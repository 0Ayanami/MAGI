#!/usr/bin/env bash
set -euo pipefail

usage() {
    echo "Usage: $0 PROJECT_DIR check | $0 PROJECT_DIR {direct|A|tools} GPU {smoke|tasks}"
}
if (( $# < 2 )); then usage >&2; exit 2; fi
project=$(realpath "$1")
mode=$2
case "$mode" in
    check) if (( $# != 2 )); then usage >&2; exit 2; fi ;;
    direct|A|tools) if (( $# != 4 )); then usage >&2; exit 2; fi ;;
    *) usage >&2; exit 2 ;;
esac
runtime="$project/runtime"
config="$project/config/pilot.env"
source "$config"
repo=$(cd -- "$(dirname -- "$0")/../.." && pwd -P)
sim_python=${ROBOCASA_SIM_PYTHON:-"$runtime/sim-env/bin/python"}
policy_python=${ROBOCASA_POLICY_PYTHON:-"$runtime/policy-env/bin/python"}
checkpoint="$runtime/checkpoints/$ROBOCASA_CHECKPOINT_REL"
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export XDG_CACHE_HOME="$runtime/cache" HF_HOME="$runtime/cache/huggingface"

for program in "$sim_python" "$policy_python"; do
    if [[ ! -x "$program" ]]; then echo "Runtime incomplete: $program" >&2; exit 1; fi
done
for spec in "robocasa:$ROBOCASA_SIM_REV" "robosuite:$ROBOCASA_ROBOSUITE_REV" "openpi:$ROBOCASA_OPENPI_REV"; do
    name=${spec%%:*}
    expected=${spec#*:}
    actual=$(git -C "$runtime/src/$name" rev-parse HEAD)
    if [[ "$actual" != "$expected" ]]; then echo "$name SHA mismatch: $actual" >&2; exit 1; fi
done
for asset in textures generative_textures objaverse aigen_objs fixtures_lightwheel objects_lightwheel; do
    if [[ ! -s "$runtime/cache/assets/$asset.sha256" ]]; then
        echo "Asset archive pending: $asset" >&2
        exit 1
    fi
done
if [[ ! -f "$runtime/checkpoints/.inference_ready" ]]; then
    echo "Policy checkpoint download pending: $checkpoint" >&2
    exit 1
fi
"$sim_python" - "${ROBOCASA_TASKS[@]}" <<'PY'
import gymnasium
import robocasa
from robocasa.utils.dataset_registry_utils import get_task_horizon
import sys

for task in sys.argv[1:]:
    gymnasium.spec(f"robocasa/{task}")
    print(task, get_task_horizon(task))
PY
if [[ "$mode" == check ]]; then exit 0; fi

gpu=$3
selection=$4
tasks=("${ROBOCASA_TASKS[@]}")
case "$selection" in
    smoke) tasks=("${tasks[0]}") ;;
    tasks) ;;
    *) usage >&2; exit 2 ;;
esac
if [[ "$mode" != direct && -z "${VLM_API_KEY:-}" ]]; then
    echo "Set VLM_API_KEY through the RSI credential injection path." >&2
    exit 2
fi
nvidia-smi -i "$gpu" --query-gpu=index,memory.free --format=csv
mkdir -p "$runtime/tmp" "$project/results"
exec 9>"$runtime/tmp/gpu-$gpu.lock"
flock -n 9 || { echo "RoboCasa GPU $gpu is already reserved." >&2; exit 1; }
result=$(mktemp -d "$project/results/$(date -u +%Y%m%dT%H%M%SZ)-$mode-$selection-XXXX")
cp "$config" "$result/pilot.env"
{
    git -C "$repo" rev-parse HEAD
    git -C "$repo" status --short
    echo "gpu=$gpu mode=$mode selection=$selection"
    if [[ "$mode" == tools ]]; then echo 'tools=inspect_right,release_gripper'; fi
} > "$result/run.txt"
echo "Artifacts: $result"
export CUDA_VISIBLE_DEVICES="$gpu" MUJOCO_EGL_DEVICE_ID="$gpu"
export XLA_PYTHON_CLIENT_PREALLOCATE=false VOLO_QWEN_NONTHINKING=1
export OPENPI_DATA_HOME="$runtime/cache/openpi"
policy_env=$(dirname "$(dirname "$policy_python")")
export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_cuda_data_dir=$policy_env/lib/python3.11/site-packages/nvidia/cuda_nvcc"
read -r policy_port proxy_port < <("$sim_python" - <<'PY'
from socket import socket
with socket() as policy, socket() as proxy:
    policy.bind(("127.0.0.1", 0))
    proxy.bind(("127.0.0.1", 0))
    print(policy.getsockname()[1], proxy.getsockname()[1])
PY
)
pids=()
cleanup() {
    if (( ${#pids[@]} )); then
        kill "${pids[@]}" 2>/dev/null || true
        wait "${pids[@]}" 2>/dev/null || true
    fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
wait_port() {
    "$sim_python" - "$1" "$2" <<'PY'
import os
from socket import create_connection
import sys
import time

port, pid = map(int, sys.argv[1:])
deadline = time.monotonic() + 600
while time.monotonic() < deadline:
    os.kill(pid, 0)
    try:
        with create_connection(("127.0.0.1", port), timeout=1):
            break
    except OSError:
        time.sleep(1)
else:
    raise SystemExit(f"Timed out waiting for port {port}")
PY
}

"$policy_python" - "$policy_port" "$ROBOCASA_OPENPI_CONFIG" "$checkpoint" >"$result/policy.log" 2>&1 <<'PY' &
import logging
import sys
from openpi.policies import policy_config
from openpi.serving import websocket_policy_server
from openpi.training import config

logging.basicConfig(level=logging.INFO)
port, config_name, checkpoint = sys.argv[1:]
policy = policy_config.create_trained_policy(config.get_config(config_name), checkpoint)
websocket_policy_server.WebsocketPolicyServer(
    policy, host="127.0.0.1", port=int(port), metadata=policy.metadata,
).serve_forever()
PY
pids+=("$!")
wait_port "$policy_port" "$!"
eval_port=$policy_port
eval_options=()
if [[ "$mode" != direct ]]; then
    recovery_mode=replan
    if [[ "$mode" == tools ]]; then
        recovery_mode=robocasa_tools
        eval_options+=(--recovery-tools)
    fi
    "$sim_python" -m vlm_orchestrator.cli --host 127.0.0.1 --port "$proxy_port" \
        --vla-port "$policy_port" --env libero --mode subgoal \
        --failure-monitor vlm --recovery-mode "$recovery_mode" --check-interval 40 --subgoal-timeout 9999 \
        --vlm-model "$ROBOCASA_QWEN_MODEL" --vlm-base-url "$ROBOCASA_QWEN_URL" \
        --log-dir "$result/proxy" >"$result/proxy.log" 2>&1 &
    pids+=("$!")
    wait_port "$proxy_port" "$!"
    eval_port=$proxy_port
fi
"$sim_python" "$repo/examples/robocasa/robocasa_eval_client.py" \
    --port "$eval_port" --tasks "${tasks[@]}" --split "$ROBOCASA_SPLIT" \
    --seed "$ROBOCASA_SEED" --num-trials 1 --official-horizon \
    --replan-steps "$ROBOCASA_REPLAN_STEPS" --log-dir "$result/eval" \
    "${eval_options[@]}" \
    2>&1 | tee "$result/eval.log"
