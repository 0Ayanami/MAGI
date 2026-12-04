"""Screen stock LIBERO failures and run matched iterative RSI retries."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from datetime import datetime, timezone
import fcntl
from itertools import islice
from pathlib import Path
import signal
import subprocess
import sys
from threading import Event

from rsi_run import (
    LIBERO_REV, OPENPI_REV, ROOT, checkpoint_manifest, digest, git_head, read_json,
    runtime_commands, trial, workspace_path, write_json,
)


STOCK = {"prompts": {}}
RESUME_SETUP_FILES = {"scripts/rsi_iter_run.py", "scripts/rsi_launch.py", "scripts/rsi_matched_run.py"}


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def frozen_write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if read_json(path) != data:
            raise ValueError(f"Frozen record differs on resume: {path}")
    else:
        write_json(path, data)


def outcome(batch, trial_id):
    folder = batch / "trials" / trial_id
    attempts = sorted(folder.glob("attempt-*/attempt.json"))
    valid = [path for path in attempts if read_json(path)["status"] == "complete"]
    if len(valid) != 1:
        raise ValueError(f"Expected one valid attempt for {trial_id}; found {len(valid)}")
    path, = valid[0].parent.rglob("eval_metadata.json")
    result = read_json(path)
    if result.get("camera_archive_error") or result.get("camera_frame_count") != result["action_steps"] + 1:
        raise ValueError(f"Actual camera evidence is incomplete: {path}")
    return path, result


class Campaign:
    def __init__(self, batch, args, freeze, stage, checkpoint, key, cancel):
        self.batch = batch
        self.freeze = freeze
        self.key = key
        self.cancel = cancel
        self.pool = read_json(batch / "pool.json")
        self.stock = batch / "configs" / "stock.json"
        if read_json(self.stock) != STOCK:
            raise ValueError("Stock configuration contains a modification")
        self.runners = {}
        for gpu in args.gpus:
            worker = argparse.Namespace(**vars(args), gpu=gpu, proxy_port=18220 + 2 * gpu,
                                        policy_port=18221 + 2 * gpu)
            commands, env = runtime_commands(worker, stage, checkpoint,
                                             xla_memory_fraction=freeze["xla_memory_fraction"],
                                             ffmpeg=freeze["ffmpeg"])
            self.runners[gpu] = worker, commands, env

    def run_trial(self, case, gpu, round_index, arm, policy, *, phase=None, require_controls=False):
        if self.cancel.is_set():
            raise RuntimeError("Experiment interrupted")
        trial_id = f"{case['case_id']}-r{round_index:02d}-{arm}"
        row = {**case, "trial": trial_id, "phase": phase or ("screen" if arm == "S" else "retry"),
               "round": round_index, "arm": arm}
        worker, commands, env = self.runners[gpu]
        if not trial(self.batch, row, self.freeze, worker, commands, env, self.key,
                     policy_path=policy, cancel=self.cancel, require_controls=require_controls):
            raise RuntimeError(f"{trial_id} did not complete; see attempt logs")
        path, result = outcome(self.batch, trial_id)
        if (result["max_action_steps"] != case["max_action_steps"]
                or not result.get("initial_state_sha256")):
            raise ValueError(f"{trial_id} differs from the registered action budget or initial state")
        return trial_id, path, result

    def screen_one(self, case, gpu):
        trial_id, path, result = self.run_trial(case, gpu, 0, "S", self.stock)
        return {**case, "gpu": gpu, "screen_trial": trial_id, "success": result["success"],
                "initial_state_sha256": result["initial_state_sha256"],
                "screen_eval_metadata": path.relative_to(self.batch).as_posix(),
                "screen_eval_sha256": digest(path)}

    def screen(self):
        admission_path = self.batch / "admission.json"
        if admission_path.exists():
            self.admitted()
            print("Existing admission matches the recorded screening failures", flush=True)
            return
        screened = []
        cases = iter(self.pool["cases"])
        gpus = tuple(self.runners)
        with ThreadPoolExecutor(max_workers=len(gpus)) as executor:
            while wave := list(islice(cases, len(gpus))):
                tasks = [executor.submit(self.screen_one, case, gpu) for case, gpu in zip(wave, gpus)]
                screened.extend(task.result() for task in tasks)
                failed = [case for case in screened if case["success"] is False]
                print(f"Screened {len(screened)} cases, {len(failed)} valid failures", flush=True)
                if len(failed) >= self.pool["eligible_count"]:
                    write_json(admission_path, {
                        "pool_sha256": self.freeze["pool_sha256"], "registered_at": utc_now(),
                        "selected": failed[:self.pool["eligible_count"]], "screened": screened,
                    })
                    return
        raise RuntimeError(f"Only {len(failed)} eligible failures in the registered screening pool")

    def admitted(self):
        record = read_json(self.batch / "admission.json")
        if record["pool_sha256"] != self.freeze["pool_sha256"]:
            raise ValueError("Admission was made against a different screen pool")
        screened = record["screened"]
        pool_cases = self.pool["cases"]
        if not screened or len(screened) > len(pool_cases):
            raise ValueError("Admission contains an invalid number of screen cases")
        for expected, actual in zip(pool_cases, screened):
            if any(actual[field] != value for field, value in expected.items()):
                raise ValueError("Screening order or case changed after registration")
            path, result = outcome(self.batch, actual["screen_trial"])
            if (path.relative_to(self.batch).as_posix() != actual["screen_eval_metadata"]
                    or digest(path) != actual["screen_eval_sha256"]
                    or result["success"] is not actual["success"]
                    or result["initial_state_sha256"] != actual["initial_state_sha256"]):
                raise ValueError("Saved screening outcome differs from the admission record")
        failures = [case for case in screened if case["success"] is False]
        selected = record["selected"]
        count = self.pool["eligible_count"]
        if len(selected) != count or selected != failures[:count]:
            raise ValueError("Admission must use the first registered failures")
        return selected

    def propose(self, case, step, episode_path, episode, policy, history):
        from rsi_iter_propose import (
            pack_iteration, recover_truncated_iteration, submit_iteration, updated_policy,
        )

        if episode["success"] is not False:
            raise ValueError("Candidate diagnosis requires an independently failed episode")
        directory = self.batch / "proposals" / case["case_id"] / f"r{step:02d}"
        pack_iteration(directory, episode_path.parent, task=episode["task_description"],
                       current_policy=policy, patch_history=history, model=self.freeze["model"],
                       endpoint=self.freeze["base_url"], failed=True)
        submission = submit_iteration(directory, key=self.key)
        if submission["status"] == "invalid_response":
            submission = recover_truncated_iteration(directory, key=self.key)
        if submission["status"] != "complete":
            raise RuntimeError(f"{case['case_id']} round {step}: diagnosis {submission['status']}")
        proposal = submission["proposal"]
        policy = updated_policy(policy, proposal)
        history.append({"iteration": step, "patch": proposal["patch"]})
        path = self.batch / "policies" / case["case_id"] / f"r{step:02d}.json"
        frozen_write(path, policy)
        return path, policy

    def retry_case(self, selected, gpu):
        case = {key: value for key, value in selected.items() if key not in {
            "gpu", "screen_trial", "success", "screen_eval_metadata", "screen_eval_sha256",
        }}
        previous_path, previous_c = outcome(self.batch, selected["screen_trial"])
        first_success = {"A": None, "C": None}
        policy = STOCK
        history = []
        max_rounds = self.pool["max_retries"]
        for step in range(1, max_rounds + 1):
            order = "AC" if (case["order"] + step) % 2 == 0 else "CA"
            for arm in order:
                if first_success[arm] is not None:
                    continue
                path = self.stock
                if arm == "C":
                    path, policy = self.propose(case, step, previous_path, previous_c, policy, history)
                _, ep_path, result = self.run_trial(case, gpu, step, arm, path)
                if result["initial_state_sha256"] != case["initial_state_sha256"]:
                    raise ValueError(f"{case['case_id']} {arm} round {step} used a different initial state")
                if result["success"]:
                    first_success[arm] = step
                if arm == "C":
                    previous_path, previous_c = ep_path, result
            if all(value is not None for value in first_success.values()):
                break
        frozen_write(self.batch / "case_results" / f"{case['case_id']}.json", {
            "case_id": case["case_id"], "gpu": gpu, "first_success": first_success, "last_round": step,
        })
        print(f"{case['case_id']}: first successful retry {first_success}", flush=True)

    def iterate(self):
        selected = self.admitted()
        gpus = tuple(self.runners)

        def run_slot(gpu, cases):
            errors = []
            for case in cases:
                if self.cancel.is_set():
                    break
                try:
                    self.retry_case(case, gpu)
                except Exception as error:
                    print(f"{case['case_id']}: {type(error).__name__}: {error}", flush=True)
                    errors.append(case["case_id"])
            return errors

        with ThreadPoolExecutor(max_workers=len(gpus)) as executor:
            tasks = [executor.submit(run_slot, gpu, selected[index::len(gpus)])
                     for index, gpu in enumerate(gpus)]
            failures = [case_id for task in tasks for case_id in task.result()]
        if failures or self.cancel.is_set():
            raise RuntimeError(f"Iterative phase interrupted or incomplete: {failures}")


def operational_resume(freeze, current_commit):
    original = freeze["commit"]
    if original == current_commit:
        return True
    git = ["git", "-C", str(ROOT)]
    if subprocess.run([*git, "merge-base", "--is-ancestor", original, current_commit], check=False).returncode:
        return False
    changed = subprocess.check_output([*git, "diff", "--name-only", original, current_commit], text=True)
    return bool(changed) and set(changed.splitlines()) <= RESUME_SETUP_FILES


def main(campaign_type=Campaign, *, expected_retries=5, expected_cases=8, allow_worker_subset=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("screen", "iterate"))
    parser.add_argument("batch")
    parser.add_argument("--gpus", type=int, nargs="+", required=True)
    if allow_worker_subset:
        parser.add_argument("--worker-gpus", type=int, nargs="+",
                            help="Resume on the available subset of the registered GPUs")
    parser.add_argument("--runtime", default="data/rsi/runtime")
    parser.add_argument("--checkpoint")
    parser.add_argument("--model", default="qwen3.5-plus-2026-04-20")
    parser.add_argument("--base-url", default="https://dashscope.aliyuncs.com/compatible-mode/v1")
    parser.add_argument("--retry")
    args = parser.parse_args()
    batch = workspace_path(Path("results/rsi") / args.batch)
    if batch.parent != ROOT / "results" / "rsi":
        parser.error("Batch must be a single directory under results/rsi")
    stage = workspace_path(args.runtime)
    checkpoint = workspace_path(args.checkpoint or stage / "checkpoints/pi05_libero")
    freeze = read_json(batch / "freeze.json")
    pool = read_json(batch / "pool.json")
    worker_gpus = getattr(args, "worker_gpus", None)
    current_commit = git_head(ROOT)
    if worker_gpus:
        if (args.phase != "iterate" or not args.retry or len(worker_gpus) != len(set(worker_gpus))
                or not set(worker_gpus) <= set(args.gpus) or not operational_resume(freeze, current_commit)):
            parser.error("A GPU subset requires a registered matched resume with an operational-only source change")
    elif freeze["commit"] != current_commit:
        parser.error("Runtime commit does not match frozen registration")
    if (freeze["pool_sha256"] != digest(batch / "pool.json")
            or freeze["stock_sha256"] != digest(batch / "configs" / "stock.json")
            or freeze["model"] != args.model or freeze["base_url"] != args.base_url
            or (freeze.get("gpus") is not None and freeze["gpus"] != args.gpus)):
        parser.error("Runtime does not match frozen registration")
    cases = pool["cases"]
    if (pool["eligible_count"] != expected_cases or pool["max_retries"] != expected_retries
            or len(cases) < pool["eligible_count"]
            or len({case["case_id"] for case in cases}) != len(cases)
            or len({case["task_filter"] for case in cases}) != len(cases)
            or [case["order"] for case in cases] != list(range(1, len(cases) + 1))):
        parser.error("Invalid registered task pool")
    manifest = checkpoint_manifest(stage, checkpoint, batch / "checkpoint_expected.json",
                                   freeze["checkpoint_archive_manifest_sha256"])
    freeze |= {"openpi_rev": OPENPI_REV, "libero_rev": LIBERO_REV, "policy_seed": 0,
               "checkpoint_manifest_sha256": digest(manifest)}
    key = sys.stdin.readline().strip()
    if not key or any(char.isspace() for char in key):
        parser.error("Provide the cloud credential on stdin")
    if len(set(args.gpus)) != len(args.gpus) or any(not 0 <= gpu <= 99 for gpu in args.gpus):
        parser.error("Use distinct physical GPU indices")
    if worker_gpus:
        freeze |= {"execution_commit": current_commit, "worker_gpus": worker_gpus}
        args.gpus = worker_gpus
    fraction = freeze.get("xla_memory_fraction", 0.70)
    min_free = freeze.get("gpu_min_free_mib", 18000)
    ffmpeg = workspace_path(freeze["ffmpeg"]) if "ffmpeg" in freeze else Path("/usr/bin/ffmpeg")
    if (type(fraction) not in (float, int) or not 0 < fraction <= 1
            or type(min_free) is not int or min_free <= 0):
        parser.error("Invalid frozen CUDA allocation settings")
    if not ffmpeg.is_file() or not ffmpeg.with_name("ffprobe").is_file():
        parser.error("The registered FFmpeg and FFprobe executables are missing")
    freeze |= {"xla_memory_fraction": fraction, "gpu_min_free_mib": min_free, "ffmpeg": str(ffmpeg)}
    stats = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.total,memory.free", "--format=csv,noheader,nounits"],
        text=True,
    )
    devices = {gpu: (total, free) for gpu, total, free in (map(int, row.split(",")) for row in stats.splitlines())}
    if any(gpu not in devices or devices[gpu][1] < max(min_free, devices[gpu][0] * fraction + 512)
           for gpu in args.gpus):
        parser.error("A registered GPU has insufficient free memory to start the phase")
    cancel = Event()
    signal.signal(signal.SIGTERM, lambda *_: cancel.set())
    signal.signal(signal.SIGHUP, lambda *_: cancel.set())
    with ExitStack() as locks:
        lock = locks.enter_context((stage / "tmp" / f"batch-{batch.name}.lock").open("a"))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for gpu in sorted(args.gpus):
            lock = locks.enter_context((stage / "tmp" / f"gpu-{gpu}.lock").open("a"))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if worker_gpus:
            print(f"Operational resume at {current_commit} on GPUs {worker_gpus} "
                  f"with scientific registration {freeze['commit']}", flush=True)
        campaign = campaign_type(batch, args, freeze, stage, checkpoint, key, cancel)
        if args.phase == "screen":
            campaign.screen()
        else:
            campaign.iterate()


if __name__ == "__main__":
    main()
