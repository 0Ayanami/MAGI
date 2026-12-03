"""Launch isolated LIBERO evaluation attempts for a pre-registered RSI batch."""

import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
LIBERO_REV = "f78abd68ee283de9f9be3c8f7e2a9ad60246e95c"
OPENPI_REV = "215abfb217dbac7d5f1273282331b9b1866c0479"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, row):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(row, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_head(path):
    return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()


def workspace_path(value):
    path = (ROOT / value).resolve()
    if ROOT not in path.parents:
        raise ValueError(f"Path must resolve inside project: {path}")
    return path


def ready(process, port, cancel=None):
    deadline = time.monotonic() + 300
    while time.monotonic() < deadline:
        if cancel is not None and cancel.is_set():
            raise RuntimeError("Experiment interrupted during service startup")
        if process.poll() is not None:
            raise RuntimeError(f"service on port {port} exited with status {process.returncode}")
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=1):
                return
        except OSError:
            time.sleep(1)
    raise RuntimeError(f"service on port {port} did not become ready")


def stop(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def launch(stack, command, stream, env):
    process = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT, env=env)
    stack.callback(stop, process)
    return process


def trial(batch, row, frozen, args, commands, env, key, *, policy_path=None, cancel=None, require_controls=False):
    trial_dir = batch / "trials" / row["trial"]
    trial_dir.mkdir(parents=True, exist_ok=True)
    previous = sorted(trial_dir.glob("attempt-*"))
    policy_path = policy_path or batch / "configs" / f"{row['arm']}.json"
    policy_data = read_json(policy_path)
    for path in previous:
        ledger = path / "attempt.json"
        if ledger.exists() and read_json(ledger)["status"] == "complete":
            config = read_json(path / "config.json")
            if config["trial"] != row or config["policy"] != policy_data:
                raise ValueError(f"Completed trial differs from the current policy or registration: {path}")
            return True
    if previous and not args.retry:
        print(f"{row['trial']}: preserved interrupted attempt. Use --retry with a reason.", flush=True)
        return False
    attempt = trial_dir / f"attempt-{len(previous) + 1:02d}"
    attempt.mkdir()
    port_proxy, port_policy = args.proxy_port, args.policy_port
    policy, proxy, evaluator = commands
    proxy = proxy + ["--rsi-policy", str(policy_path), "--log-dir", str(attempt)]
    evaluator = evaluator + ["--task-suite-name", row["suite"], "--task-filter", row["task_filter"],
        "--initial-state-index", str(row["initial_state_index"]), "--seed", str(row["seed"]),
        "--video-out-path", str(attempt / "videos")]
    runtime = frozen | {"trial": row, "gpu": args.gpu, "policy": policy_data,
                        "commands": {"policy": policy, "proxy": proxy, "eval": evaluator}}
    write_json(attempt / "config.json", runtime)
    result = {"status": "infrastructure_error", "started_at": datetime.now(timezone.utc).isoformat()}
    if previous:
        result["rerun_reason"] = args.retry
    start = time.monotonic()
    print(f"{row['trial']}: starting {attempt.name}", flush=True)
    try:
        for port in (port_proxy, port_policy):
            with socket.socket() as probe:
                probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                probe.bind(("127.0.0.1", port))
        with ExitStack() as stack:
            def log(name):
                return stack.enter_context((attempt / f"{name}.log").open("wb"))

            process = launch(stack, policy, log("policy"), env)
            ready(process, port_policy, cancel)
            process = launch(stack, proxy, log("proxy"), env | {"VLM_API_KEY": key})
            ready(process, port_proxy, cancel)
            start_eval = time.monotonic()
            process = launch(stack, evaluator, log("eval"), env)
            if cancel is None:
                status = process.wait()
            else:
                while process.poll() is None:
                    if cancel.wait(0.5):
                        raise RuntimeError("Experiment interrupted during evaluation")
                status = process.returncode
            result["episode_wall_s"] = round(time.monotonic() - start_eval, 3)
            if status:
                raise RuntimeError(f"LIBERO evaluator exited with status {status}")
        metadata, = attempt.rglob("eval_metadata.json")
        episode = read_json(metadata)
        if episode.get("infrastructure_error"):
            raise RuntimeError(episode["infrastructure_error"])
        if (episode["task_id"] != row["task_id"]
                or episode["initial_state_index"] != row["initial_state_index"]
                or episode["seed"] != row["seed"]
                or type(episode["success"]) is not bool or episode["action_steps"] <= 0):
            raise RuntimeError("LIBERO metadata failed pre-registered trial checks")
        if "case_id" in row:
            if (episode["max_action_steps"] != row["max_action_steps"]
                    or not episode.get("initial_state_sha256")
                    or ("initial_state_sha256" in row
                        and episode["initial_state_sha256"] != row["initial_state_sha256"])):
                raise RuntimeError("LIBERO action budget or initial state differs from registration")
            camera_files = ("rollout_primary_camera.mkv", "rollout_wrist_camera.mkv", "camera_frames.jsonl")
            if (episode.get("camera_archive_error")
                    or episode.get("camera_frame_count") != episode["action_steps"] + 1
                    or any(not (metadata.parent / name).is_file() for name in camera_files)):
                raise RuntimeError("Missing complete two-camera observation archive")
            if require_controls and not (metadata.parent / "executed_controls.jsonl").is_file():
                raise RuntimeError("Missing numerical control trace")
        event_log = metadata.with_name("rewrites.jsonl")
        events = [json.loads(line) for line in event_log.read_text(encoding="utf-8").splitlines()]
        if any(event["type"] == "cloud_error" for event in events):
            raise RuntimeError("Cloud API request failed during rollout")
        responses = [event for event in events if event["type"] == "cloud_response"]
        if not responses or any(event["served_model"] != args.model for event in responses):
            raise RuntimeError("Cloud API responses did not confirm the frozen model")
        if not any(event["type"] == "skill_dispatch" for event in events):
            raise RuntimeError("Missing actual policy dispatch log")
        result["status"] = "complete"
        print(f"{row['trial']}: LIBERO success={episode['success']}, action_steps={episode['action_steps']}",
              flush=True)
    except Exception as error:
        result["reason"] = f"{type(error).__name__}: {error}"
        print(f"{row['trial']}: {result['reason']}", flush=True)
    finally:
        result["wall_s"] = round(time.monotonic() - start, 3)
        write_json(attempt / "attempt.json", result)
    return result["status"] == "complete"


def checkpoint_manifest(stage, checkpoint, pinned, expected_digest):
    manifest = stage / "checkpoints/manifest.json"
    if not manifest.is_file() or not checkpoint.is_dir():
        raise ValueError("Verified checkpoint assets missing")
    if digest(pinned) != expected_digest:
        raise ValueError("Registered checkpoint manifest differs from the freeze record")
    fields = ("name", "generation", "size", "md5Hash", "crc32c")
    def signatures(path):
        return sorted(tuple(item.get(field) for field in fields) for item in read_json(path))

    if signatures(manifest) != signatures(pinned):
        raise ValueError("Downloaded checkpoint manifest differs from the registered generation")
    for item in read_json(manifest):
        path = checkpoint / item["name"].removeprefix("checkpoints/pi05_libero/")
        if path.stat().st_size != int(item["size"]):
            raise ValueError(f"Checkpoint object has an unexpected size: {path}")
    if git_head(stage / "src/openpi") != OPENPI_REV:
        raise ValueError("OpenPI git revision mismatch")
    return manifest


def runtime_commands(args, stage, checkpoint, *, xla_memory_fraction=0.70, ffmpeg="/usr/bin/ffmpeg"):
    py = str(stage / "libero-env/bin/python")
    openpi = stage / "src/openpi"
    env = os.environ.copy() | {
        "LIBERO_CONFIG_PATH": str(stage / "config"),
        "PYTHONPATH": os.pathsep.join(map(str, (stage / f"src/LIBERO-{LIBERO_REV}", ROOT,
                                              openpi / "src", openpi / "packages/openpi-client/src"))),
        "TMPDIR": str(stage / "tmp"), "XDG_CACHE_HOME": str(stage / "cache"),
        "HF_HOME": str(stage / "cache/hf"), "OPENPI_DATA_HOME": str(stage / "cache/openpi"),
        "MPLCONFIGDIR": str(stage / "cache/matplotlib"), "NUMBA_CACHE_DIR": str(stage / "cache/numba"),
        "CUDA_CACHE_PATH": str(stage / "cache/cuda"), "TRITON_CACHE_DIR": str(stage / "cache/triton"),
        "JAX_COMPILATION_CACHE_DIR": str(stage / "cache/jax"),
        "HF_HUB_OFFLINE": "1", "MUJOCO_GL": "egl", "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONHASHSEED": "0", "CUDA_VISIBLE_DEVICES": str(args.gpu), "MUJOCO_EGL_DEVICE_ID": str(args.gpu),
        "XLA_PYTHON_CLIENT_MEM_FRACTION": str(xla_memory_fraction), "JAX_PLATFORMS": "cuda",
        "XLA_FLAGS": f"--xla_gpu_cuda_data_dir={stage}/openpi-env/lib/python3.11/site-packages/nvidia/cuda_nvcc",
        "OMP_NUM_THREADS": "3", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "3",
        "PYTHONUNBUFFERED": "1", "VOLO_QWEN_NONTHINKING": "1", "VOLO_RSI_IPV4": "1",
        "IMAGEIO_FFMPEG_EXE": str(ffmpeg),
    }
    commands = [
        [str(stage / "openpi-env/bin/python"), "scripts/rsi_policy.py", "--port",
         str(args.policy_port), "--checkpoint", str(checkpoint)],
        [py, "-m", "vlm_orchestrator.cli", "--env", "libero", "--mode", "subgoal",
         "--failure-monitor", "vlm", "--recovery-mode", "replan", "--check-interval", "40",
         "--subgoal-timeout", "9999", "--vlm-model", args.model, "--vlm-base-url", args.base_url,
         "--vlm-temperature", "0", "--vla-port", str(args.policy_port), "--host", "127.0.0.1",
         "--port", str(args.proxy_port), "--robolab-output-dir", ""],
        [py, "examples/libero/libero_eval_client.py", "--host", "127.0.0.1", "--port",
         str(args.proxy_port), "--max-tasks", "1", "--num-trials-per-task", "1", "--replan-steps", "5",
         "--score-placements", "--camera-calibration", "--rsi-audit"],
    ]
    return commands, env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("red", "cross"))
    parser.add_argument("batch")
    parser.add_argument("--runtime", default="data/rsi/runtime")
    parser.add_argument("--checkpoint")
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--proxy-port", type=int, default=18101)
    parser.add_argument("--policy-port", type=int, default=18102)
    parser.add_argument("--model", default="qwen3.5-plus-2026-04-20")
    parser.add_argument("--base-url", default="https://dashscope.aliyuncs.com/compatible-mode/v1")
    parser.add_argument("--retry")
    args = parser.parse_args()
    batch = workspace_path(Path("results/rsi") / args.batch)
    if batch.parent != ROOT / "results" / "rsi":
        parser.error("Batch must be a single directory under results/rsi")
    stage = workspace_path(args.runtime)
    checkpoint = workspace_path(args.checkpoint or stage / "checkpoints/pi05_libero")
    plan = read_json(batch / "plan.json")
    frozen = read_json(batch / "freeze.json")
    if (frozen["commit"] != git_head(ROOT) or frozen["plan_sha256"] != digest(batch / "plan.json")
            or frozen["model"] != args.model or frozen["base_url"] != args.base_url):
        parser.error("Runtime does not match the freeze record")
    for arm in "ABCD":
        if digest(batch / "configs" / f"{arm}.json") != frozen["policies"][arm]:
            parser.error(f"Configuration was modified after freeze: {arm}")
    manifest = checkpoint_manifest(stage, checkpoint, batch / "checkpoint_expected.json",
                                   frozen["checkpoint_archive_manifest_sha256"])
    if args.phase == "cross" and not read_json(batch / "transfer_gate.json")["proceed"]:
        parser.error("Cross-task phase is gated on an observed C execution change")
    key = sys.stdin.readline().strip()
    if not key or any(char.isspace() for char in key):
        parser.error("Provide the cloud credential on stdin")
    commands, env = runtime_commands(args, stage, checkpoint)
    frozen |= {"openpi_rev": OPENPI_REV, "libero_rev": LIBERO_REV, "policy_seed": 0,
               "checkpoint_manifest_sha256": digest(manifest)}
    def interrupt(_signum, _frame):
        raise RuntimeError("Operator or connection interrupted the attempt")

    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGHUP, interrupt)
    with (stage / "tmp" / f"gpu-{args.gpu}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for row in plan["trials"]:
            if row["phase"].startswith("red_") == (args.phase == "red"):
                if not trial(batch, row, frozen, args, commands, env, key):
                    raise SystemExit(1)


if __name__ == "__main__":
    main()
