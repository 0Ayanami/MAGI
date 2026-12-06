# SPDX-License-Identifier: Apache-2.0

"""Compare the LIBERO stage verifier against the existing B path on two frozen cases."""

from __future__ import annotations

import argparse
import fcntl
import re
import signal
import subprocess
import sys
from pathlib import Path
from threading import Event

from scripts.rsi_skill_ab_rollout import LaunchProfile, run_rollout
from scripts.rsi_skill_ab_run import (
    ROOT,
    SKILLS,
    STOCK,
    _slots,
    digest,
    read_json,
    seal,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch")
    parser.add_argument("--source-freeze", required=True, type=Path)
    parser.add_argument("--gpu", required=True, type=int)
    parser.add_argument("--task", type=int, choices=(23, 65), nargs="+", default=(65, 23))
    parser.add_argument("--observation-recovery", action="store_true", help="Compare guarded Task23 with and without recovery views")
    parser.add_argument("--retry", help="Reason for retrying an infrastructure failure")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.batch):
        parser.error("Invalid batch name")
    if args.observation_recovery and set(args.task) != {23}:
        parser.error("Use --task 23 for the observation recovery comparison")
    source = read_json(args.source_freeze)
    cases = {case["task_id"]: case for case in source["cases"] if case["task_id"] in args.task}
    if set(cases) != set(args.task):
        parser.error("Every requested task must be part of the registered source experiment")
    runtime = Path(source["runtime_directory"])
    catalog = SKILLS / "catalog_v1.json"
    ffmpeg = Path(source["ffmpeg"])
    output = ROOT / "results/rsi" / args.batch
    if output != output.resolve() or args.source_freeze.resolve().parent == output:
        parser.error("Use a separate results directory")
    key = sys.stdin.readline(4097)
    if not key.endswith("\n") or not 0 < len(key.strip()) < 4096 or len(key.split()) != 1:
        parser.error("Provide one cloud credential on stdin")
    active = Event()
    for symbol in (signal.SIGINT, signal.SIGTERM):
        signal.signal(symbol, lambda *_: active.set())
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".lock").open("a") as batch_lock, (runtime / "tmp" / f"gpu-{args.gpu}.lock").open("a") as gpu_lock:
        for lock in (batch_lock, gpu_lock):
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ports = _slots([args.gpu])[args.gpu]
        policy = output / "stock.json"
        seal(policy, STOCK)
        seal(output / "freeze.json", {
            "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "source_sha256": digest(args.source_freeze), "catalog_sha256": digest(catalog),
            "gpu": args.gpu, "cases": list(cases.values()), "runtime": source["runtime"],
            "observation_recovery_comparison": args.observation_recovery,
        })
        outcomes = {}
        for task_id, arms in ((65, (False, True)), (23, (True, False))):
            if task_id not in cases:
                continue
            for enabled in arms:
                recovery = args.observation_recovery and enabled
                accepted = args.observation_recovery or enabled
                profile = LaunchProfile(runtime, runtime / "checkpoints/pi05_libero", ffmpeg, policy,
                                        catalog=catalog, skill_context=True, stage_acceptance=accepted,
                                        observation_recovery=recovery)
                label = "guarded" if accepted else "parent"
                if recovery:
                    label = "guarded_with_observation"
                cell = output / label
                _, stats = run_rollout(cell, cases[task_id], source["runtime"], profile, gpu=args.gpu, ports=ports,
                                       key=key.strip(), cancel=active, retry=args.retry)
                outcomes.setdefault(str(task_id), {})[label] = stats
                seal(output / f"task{task_id}-{label}.json", stats)
                print(task_id, label, stats["success"], stats["stage_acceptance"], stats["recovery_views"], flush=True)
        seal(output / "report.json", outcomes)


if __name__ == "__main__":
    main()
