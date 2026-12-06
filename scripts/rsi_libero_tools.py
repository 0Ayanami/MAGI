
# SPDX-License-Identifier: Apache-2.0

"""Run a frozen LIBERO A/B comparison of the VLM recovery action menu."""

from __future__ import annotations

import argparse
import fcntl
import re
import signal
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from threading import Event

from scripts import rsi_run
from scripts.rsi_skill_ab_report import _effects, _score
from scripts.rsi_skill_ab_rollout import LaunchProfile, RolloutIncomplete, run_rollout
from scripts.rsi_skill_ab_run import FAILED, PASSED, ROOT, ROUNDS, STOCK, _slots, digest, load_cohort, read_json, seal


def summarize(rows: list[dict], planned: int) -> dict:
    pairs = [(row["A"], row["B"]) for row in rows if "A" in row and "B" in row]
    b_rows = [row["B"] for row in rows if "B" in row]
    return {
        "planned_pairs": planned,
        "recorded_pairs": len(rows),
        "scored_pairs": len(pairs),
        "incomplete_pairs": len(rows) - len(pairs),
        "success": _score([(a["success"], b["success"]) for a, b in pairs]),
        "efficiency": _effects(pairs),
        "tools": {
            "inspect_recovery_view": {
                "requested": sum(b["recovery_views"]["requested"] for b in b_rows),
                "used": sum(len(b["recovery_views"]["used"]) for b in b_rows),
            },
            "release_gripper": {
                "requested": sum(b["release_gripper"]["requested"] for b in b_rows),
                "executed": sum(b["release_gripper"]["executed"] for b in b_rows),
            },
        },
        "per_task": {
            str(task): _score([
                (row["A"]["success"], row["B"]["success"])
                for row in rows if row["task_id"] == task and "A" in row and "B" in row
            ])
            for task in sorted({row["task_id"] for row in rows})
        },
        "cohorts": {
            label: _score([
                (row["A"]["success"], row["B"]["success"])
                for row in rows if row["task_id"] in tasks and "A" in row and "B" in row
            ])
            for label, tasks in (("historical_failure", FAILED), ("historical_success", PASSED))
        },
        "rounds": {
            str(number): _score([
                (row["A"]["success"], row["B"]["success"])
                for row in rows if row["round"] == number and "A" in row and "B" in row
            ])
            for number in sorted({row["round"] for row in rows})
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch")
    parser.add_argument("--source-freeze", required=True, type=Path)
    parser.add_argument("--gpu", type=int, nargs="+", required=True)
    parser.add_argument("--resume", help="Reason for resuming an interrupted batch")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.batch):
        parser.error("Invalid batch name")
    if len(args.gpu) != len(set(args.gpu)):
        parser.error("GPU indices must be distinct")

    source = read_json(args.source_freeze)
    suite_source, original_cases = load_cohort(Path(source["source_directory"]))
    cases = source["cases"]
    if cases != original_cases or source["rounds"] != ROUNDS:
        raise ValueError("The source freeze differs from the historical 13-case cohort and five rounds")
    runtime = dict(source["runtime"], commit=rsi_run.git_head(ROOT))
    stage = Path(source["runtime_directory"])
    checkpoint = stage / "checkpoints/pi05_libero"
    checkpoint_index = rsi_run.checkpoint_manifest(
        stage, checkpoint, Path(source["source_directory"]) / "checkpoint_expected.json",
        suite_source["checkpoint_archive_manifest_sha256"],
    )
    if digest(checkpoint_index) != runtime["checkpoint_manifest_sha256"]:
        raise ValueError("The checkpoint differs from the scored source campaign")
    ffmpeg = Path(source["ffmpeg"])
    output = ROOT / "results/rsi" / args.batch
    if output != output.resolve() or args.source_freeze.resolve().parent == output:
        parser.error("Use a separate results directory")
    key = sys.stdin.readline(4097)
    if not key.endswith("\n") or not 0 < len(key.strip()) < 4096 or len(key.split()) != 1:
        parser.error("Provide one cloud credential on stdin")
    cancel = Event()
    for symbol in (signal.SIGINT, signal.SIGTERM):
        signal.signal(symbol, lambda *_: cancel.set())

    output.mkdir(parents=True, exist_ok=True)
    with ExitStack() as locks:
        for path in [output / ".lock", *(stage / "tmp" / f"gpu-{gpu}.lock" for gpu in args.gpu)]:
            fcntl.flock(locks.enter_context(path.open("a")), fcntl.LOCK_EX | fcntl.LOCK_NB)
        ports = _slots(args.gpu)
        print(f"Allocated GPU indices: {args.gpu}", flush=True)
        planned = ROUNDS * len(cases)
        seal(output / "freeze.json", {
            "source_freeze_sha256": digest(args.source_freeze), "cases": cases, "rounds": ROUNDS,
            "planned_pairs": planned, "runtime": runtime, "runtime_directory": str(stage), "ffmpeg": str(ffmpeg),
            "A": {"recovery_mode": "replan"}, "B": {"recovery_mode": "libero_tools"}, "offline_updates": False,
        })
        policy = output / "stock.json"
        seal(policy, STOCK)
        profiles = {
            "A": LaunchProfile(stage, checkpoint, ffmpeg, policy),
            "B": LaunchProfile(stage, checkpoint, ffmpeg, policy, libero_recovery_tools=True),
        }

        def run_cases(gpu: int, tasks: list[dict], number: int) -> None:
            for case in tasks:
                if cancel.is_set():
                    return
                wave = output / f"round-{number:02d}"
                receipt = wave / "pairs" / f"{case['case_id']}.json"
                if receipt.exists():
                    existing = read_json(receipt)
                    if "A" in existing and "B" in existing:
                        continue
                row = {"round": number, "task_id": case["task_id"], "case_id": case["case_id"], "gpu": gpu}
                arms = ("A", "B") if (number + case["order"]) % 2 else ("B", "A")
                for arm in arms:
                    if cancel.is_set():
                        break
                    for retry in (args.resume, "automatic retry of one infrastructure failure"):
                        try:
                            _, row[arm] = run_rollout(
                                wave / arm, case, runtime, profiles[arm], gpu=gpu, ports=ports[gpu],
                                key=key.strip(), cancel=cancel, retry=retry,
                            )
                            break
                        except RolloutIncomplete as error:
                            print(f"{case['case_id']} round {number} {arm}: {error}", flush=True)
                            if cancel.is_set():
                                break
                    if arm not in row:
                        row[f"{arm}_status"] = "incomplete"
                receipt.parent.mkdir(parents=True, exist_ok=True)
                rsi_run.write_json(receipt, row)

        with ThreadPoolExecutor(max_workers=len(args.gpu)) as workers:
            for number in range(1, ROUNDS + 1):
                if cancel.is_set():
                    break
                futures = [
                    workers.submit(run_cases, gpu, cases[index::len(args.gpu)], number)
                    for index, gpu in enumerate(args.gpu)
                ]
                for future in futures:
                    future.result()
                rows = [read_json(path) for path in sorted(output.glob("round-*/pairs/*.json"))]
                report = summarize(rows, planned)
                report["status"] = (
                    "complete" if report["scored_pairs"] == planned
                    else "finished_with_missing_pairs" if number == ROUNDS and not cancel.is_set()
                    else "interrupted" if cancel.is_set() else "running"
                )
                rsi_run.write_json(output / "report.json", report)
                print(f"Round {number}: {report['scored_pairs']}/{planned} matched pairs", flush=True)


if __name__ == "__main__":
    main()
