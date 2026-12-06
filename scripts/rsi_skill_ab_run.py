# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run the frozen two-arm LIBERO skill and post-episode improvement experiment."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import signal
import socket
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path
from threading import Event

from vlm_orchestrator.skills import releases
from vlm_orchestrator.strategies.macro_mining import mine_macro_candidates

ROOT = Path(__file__).resolve().parents[1]
SKILLS = ROOT / "examples/libero/skills"
FAILED = {65, 34, 89, 16, 8, 23, 76, 3}
PASSED = {63, 38, 68, 72, 67}
# Gate-only tasks outside the 13 scored cases. Pair a neighboring pick-and-place
# binding with a different object/placement so regression has positive coverage.
HOLDOUT_TASKS = (19, 36)
IDENTITY = ("suite", "task_id", "initial_state_index", "initial_state_sha256", "seed", "max_action_steps")
ROUNDS = 5
MEMORY_FRACTION = 0.44
MIN_FREE_MIB = 12_500
STOCK = {"prompts": {}}


def read_json(path: Path) -> dict:
    return json.loads(path.read_bytes())


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def seal(path: Path, data: dict) -> None:
    """Persist a frozen registration or verify it on resume."""
    if path.exists():
        if read_json(path) != data:
            raise ValueError(f"Frozen record differs on resume: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    scratch = path.with_suffix(".writing")
    scratch.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    scratch.replace(path)


def load_cohort(source: Path) -> tuple[dict, list[dict]]:
    """Use the registered 8+5 task/state/seed roster and preserve its order."""
    freeze = read_json(source / "freeze.json")
    if digest(source / "pool.json") != freeze["pool_sha256"]:
        raise ValueError("Historical cohort digest differs from the registration")
    stock = source / "configs/stock.json"
    if digest(stock) != freeze["stock_sha256"] or read_json(stock) != STOCK:
        raise ValueError("Original agent policy does not match the historical stock configuration")
    pool = read_json(source / "pool.json")
    cases = pool["cases"]
    expected = {"historical_failure": FAILED, "historical_success": PASSED}
    if len(cases) != 13 or len({case["case_id"] for case in cases}) != 13:
        raise ValueError("Expected exactly 13 distinct registered cases")
    for cohort, tasks in expected.items():
        subset = [row["task_id"] for row in cases if row["cohort"] == cohort and row["suite"] == "libero_90"]
        if len(subset) != len(tasks) or set(subset) != tasks:
            raise ValueError(f"Frozen cohort does not match the selected tasks: {cohort}")
    return freeze, [
        dict(case, initial_state_sha256=case["expected_initial_state_sha256"]) for case in cases
    ]


def _held_out(runtime: Path, cases: list[dict]) -> list[dict]:
    import numpy as np

    from scripts.rsi_run import LIBERO_REV

    os.environ["LIBERO_CONFIG_PATH"] = str(runtime / "config")
    sys.path.insert(0, str(runtime / f"src/LIBERO-{LIBERO_REV}"))
    from libero.libero import benchmark

    suite = benchmark.get_benchmark_dict()["libero_90"]()
    for case in cases:
        if suite.get_task(case["task_id"]).name != case["task_filter"]:
            raise ValueError(f"Frozen task ID and exact name disagree: {case['case_id']}")
    states = []
    for task_id in HOLDOUT_TASKS:
        task = suite.get_task(task_id)
        if any(task_id == row["task_id"] for row in cases):
            raise ValueError("Gate holdout overlaps the scored cohort")
        states.append({
            "id": f"holdout-libero_90-task{task_id}", "split": "held_out",
            "suite": "libero_90", "task_id": task_id, "task_filter": task.name,
            "initial_state_index": 0, "seed": 7, "max_action_steps": 400,
            "initial_state_sha256": hashlib.sha256(np.ascontiguousarray(suite.get_task_init_states(task_id)[0])).hexdigest(),
        })
    return states


def registration(args: argparse.Namespace, batch: Path) -> dict:
    from scripts import rsi_run

    source, cases = load_cohort(args.source)
    checkpoint = args.runtime / "checkpoints/pi05_libero"
    checkpoint_index = rsi_run.checkpoint_manifest(
        args.runtime, checkpoint, args.source / "checkpoint_expected.json", source["checkpoint_archive_manifest_sha256"],
    )
    catalog = SKILLS / "catalog_v1.json"
    template = SKILLS / "pick_place_v1.json"
    runtime = {
        "commit": rsi_run.git_head(ROOT),
        "model": source["model"],
        "base_url": source["base_url"],
        "policy_seed": 0,
        "checkpoint_manifest_sha256": digest(checkpoint_index),
        "libero_rev": rsi_run.LIBERO_REV,
        "openpi_rev": rsi_run.OPENPI_REV,
        "xla_memory_fraction": MEMORY_FRACTION,
    }
    frozen = {
        "schema_version": 1, "cases": cases, "rounds": ROUNDS, "planned_scored_rollouts": 2 * ROUNDS * len(cases),
        "runtime": runtime, "gpus": args.gpus, "runtime_directory": str(args.runtime), "ffmpeg": str(args.ffmpeg),
        "source_directory": str(args.source), "source_pool_sha256": source["pool_sha256"],
        "source_freeze_sha256": digest(args.source / "freeze.json"),
        "stock_sha256": source["stock_sha256"], "baseline_catalog_sha256": digest(catalog),
        "skill_template_sha256": digest(template), "gate_holdouts": _held_out(args.runtime, cases),
        "protocol": {
            "A": "stock VoLoAgent and empty stock policy in every round",
            "B": "P4 catalog and P5 context from round 1. After each wave, restricted case-local prompt feedback "
                 "from failed B episodes and isolated P6 candidates subject to paired P7 validation.",
            "order": "Alternate A/B order by the frozen case order and round. Pin each pair to the same GPU.",
            "stop": "Score five rounds (one initial round and four reruns) for each case and arm.",
            "prompt_policy": "Stage a schema-checked appendix for the failed B case and an observed stage. Allow "
                             "one same-stage format repair. Compare parent and candidate on the same frozen case, "
                             "GPU and next-round catalog. Require candidate-linked applied controls and a "
                             "failure-to-success outcome. Retain the parent if the gate cannot establish a repair.",
            "skill_policy": "Only a passed P7 result may change the experimental B catalog. "
                            "Holdouts are outside the scored cohort. Candidate activation stays inside this batch.",
        },
    }
    seal(batch / "freeze.json", frozen)
    seal(batch / "configs/stock.json", STOCK)
    return frozen


def _slots(gpus: list[int]) -> dict[int, tuple[int, int]]:
    rows = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.total,memory.free", "--format=csv,noheader,nounits"], text=True,
    )
    stats = {gpu: (total, free) for gpu, total, free in (map(int, row.split(",")) for row in rows.splitlines())}
    slots = {}
    with ExitStack() as stack:
        for gpu in gpus:
            total, free = stats[gpu]
            if free < max(MIN_FREE_MIB, total * MEMORY_FRACTION + 512):
                raise ValueError(f"GPU {gpu} has only {free} MiB free of {total} MiB")
            ports = []
            for _ in range(2):
                listener = stack.enter_context(socket.socket())
                listener.bind(("127.0.0.1", 0))
                ports.append(listener.getsockname()[1])
            slots[gpu] = ports[0], ports[1]
    return slots


def _gate_case(case: dict, split: str) -> dict:
    return {"id": case.get("id", case.get("case_id")), "split": split} | {key: case[key] for key in IDENTITY}


def _cost(rows: list[dict], *, kind: str, duration: float) -> dict:
    result = {"kind": kind, "calls": sum(row.get("vlm_calls", 1) for row in rows), "duration_s": duration}
    for field in ("input_tokens", "output_tokens", "total_tokens"):
        values = [row.get(field) for row in rows]
        result[field] = sum(values) if all(type(value) is int for value in values) else None
    return result


class Campaign:
    def __init__(self, batch: Path, frozen: dict, args: argparse.Namespace, key: str, slots: dict, cancel: Event):
        self.batch, self.frozen, self.args, self.key, self.slots, self.cancel = batch, frozen, args, key, slots, cancel
        self.stock = batch / "configs/stock.json"
        self.store = batch / "registry"
        self.runtime = frozen["runtime"]
        self.cases = frozen["cases"]

    def profile(self, policy: Path, catalog: Path | None):
        from scripts.rsi_skill_ab_rollout import LaunchProfile

        return LaunchProfile(
            stage=self.args.runtime, checkpoint=self.args.runtime / "checkpoints/pi05_libero",
            ffmpeg=self.args.ffmpeg, policy=policy, catalog=catalog, skill_context=catalog is not None,
        )

    def rollout(self, folder: Path, case: dict, profile, gpu: int) -> tuple[Path, dict]:
        from scripts.rsi_skill_ab_rollout import RolloutIncomplete, run_rollout

        try:
            return run_rollout(folder, case, self.runtime, profile, gpu=gpu, ports=self.slots[gpu],
                               key=self.key, cancel=self.cancel, retry=self.args.retry)
        except RolloutIncomplete:
            if self.cancel.is_set() or self.args.retry:
                raise
            return run_rollout(folder, case, self.runtime, profile, gpu=gpu, ports=self.slots[gpu],
                               key=self.key, cancel=self.cancel, retry="one retry after a recorded infrastructure error")

    def run_wave(self, number: int, catalog: Path, policies: dict[str, Path]) -> dict:
        def run_slot(gpu, assigned):
            finished = {}
            for case in assigned:
                case_id = case["case_id"]
                order = "AB" if (case["order"] + number) % 2 == 0 else "BA"
                outcomes = {}
                for arm in order:
                    case_rows = case | {"round": number, "arm": arm}
                    profile = self.profile(self.stock, None) if arm == "A" else self.profile(policies[case_id], catalog)
                    folder = self.batch / "rollouts" / arm / f"round-{number:02d}"
                    outcomes[arm] = self.rollout(folder, case_rows, profile, gpu)
                finished[case_id] = outcomes
            return finished

        devices = self.frozen["gpus"]
        with ThreadPoolExecutor(max_workers=len(devices)) as workers:
            waves = [workers.submit(run_slot, gpu, self.cases[index::len(devices)]) for index, gpu in enumerate(devices)]
            return {case_id: outcomes for wave in waves for case_id, outcomes in wave.result().items()}

    def _gate_prompt(
        self, number: int, case: dict, directory: Path, policy: Path, candidate: Path, catalog: Path, target: str,
    ) -> dict:
        from scripts.rsi_skill_ab_prompt import evaluate_prompt_pair
        from scripts.rsi_skill_ab_rollout import RolloutIncomplete
        from vlm_orchestrator.strategies.rsi import RSIPolicy, prompt_digest

        gpu = self.frozen["gpus"][(case["order"] - 1) % len(self.frozen["gpus"])]
        report_file = directory / "gate" / "report.json"
        appendix_sha = prompt_digest(RSIPolicy.load(candidate).appendices[target])
        registration = {"target": target, "appendix_sha256": appendix_sha, "gpu": gpu,
                        "catalog_sha256": digest(catalog), "parent_policy_sha256": digest(policy),
                        "candidate_policy_sha256": digest(candidate)}
        if report_file.exists():
            report = read_json(report_file)
            if any(report[key] != value for key, value in registration.items()):
                raise ValueError("Prompt gate changed after its pair was scored")
            return report
        arms = [("parent", policy), ("candidate", candidate)]
        if (case["order"] + number) % 2:
            arms.reverse()
        pair, costs, errors = {}, [], {}
        started = time.monotonic()
        for arm, path in arms:
            try:
                _, stats = self.rollout(directory / "gate" / arm, case, self.profile(path, catalog), gpu)
                pair[arm] = stats
                costs.append(stats)
            except RolloutIncomplete as error:
                if self.cancel.is_set():
                    raise
                errors[arm] = str(error)

        cost_file = directory / "gate" / "cost.json"
        if not cost_file.exists():
            seal(cost_file, _cost(costs, kind="prompt_gate", duration=time.monotonic() - started))
        report = evaluate_prompt_pair(pair, target, appendix_sha)
        report.update(registration, errors=errors)
        seal(report_file, report)
        return report

    def update_prompt(self, number: int, case: dict, episode: Path, metrics: dict, policy: Path, catalog: Path) -> Path:
        case_id = case["case_id"]
        directory = self.batch / "updates" / f"round-{number:02d}" / "prompts" / case_id
        receipt = directory / "receipt.json"
        if receipt.is_file():
            record = read_json(receipt)
            current = (self.batch / record["policy"]).resolve()
            if self.batch not in current.parents or digest(current) != record["policy_sha256"]:
                raise ValueError("Saved case-local policy changed after update")
            return current
        start = time.monotonic()
        next_policy, status, usage, validation = policy, "success_retained", [], {}
        directory.mkdir(parents=True, exist_ok=True)
        if not metrics["success"]:
            outcome = read_json(episode / "eval_metadata.json")
            predecessor = self.batch / "rollouts/B" / f"round-{number:02d}" / "trials" / case_id
            if not episode.resolve().is_relative_to(predecessor.resolve()) or (
                outcome["task_id"] != case["task_id"] or outcome["initial_state_sha256"] != case["initial_state_sha256"]
                or outcome["success"] is not False
            ):
                raise ValueError("Prompt update requires this case's failed B predecessor")
            seal(directory / "lineage.json", {
                "scope": case_id, "parent_arm": "B", "parent_round": number,
                "episode": episode.relative_to(self.batch).as_posix(), "evidence_sha256": digest(episode / "eval_metadata.json"),
                "parent_policy_sha256": digest(policy),
            })
            from rsi_iter_propose import updated_policy

            from scripts.rsi_skill_ab_prompt import propose_case_prompt

            history = []
            for earlier in range(1, number):
                previous = self.batch / "updates" / f"round-{earlier:02d}" / "prompts" / case_id / "receipt.json"
                if previous.is_file():
                    previous_record = read_json(previous)
                    if previous_record["status"] == "deployed_case_local":
                        history.append({"iteration": earlier, "patch": previous_record["patch"]})
            patch = None
            try:
                submission = propose_case_prompt(
                    directory / "proposal", episode, task=outcome["task_description"],
                    current_policy=read_json(policy), patch_history=history, model=self.runtime["model"],
                    endpoint=self.runtime["base_url"], key=self.key, ffmpeg=str(self.args.ffmpeg),
                )
                status = submission["status"]
                usage, validation = submission["usages"], submission["validation"]
                if status == "complete":
                    proposal = submission["proposal"]
                    updated = updated_policy(read_json(policy), proposal)
                    if updated != read_json(policy):
                        patch = proposal["patch"]
                        candidate_policy = directory / "policy.json"
                        seal(candidate_policy, updated)
                        gate = self._gate_prompt(number, case, directory, policy, candidate_policy, catalog, patch["target"])
                        validation = validation | {"paired_gate": gate}
                        if gate["passed"]:
                            next_policy = candidate_policy
                            status = "deployed_case_local"
                        else:
                            status = "rejected_case_local"
                    else:
                        status = "no_change"
            except (OSError, RuntimeError, TypeError, ValueError) as error:
                status = "proposal_unavailable"
                seal(directory / "proposal-error.json", {"type": type(error).__name__, "detail": str(error)})
        else:
            patch = None
        cost_path = directory / "cost.json"
        if not cost_path.exists():
            seal(cost_path, _cost(usage, kind="prompt", duration=time.monotonic() - start))
        seal(receipt, {"status": status, "patch": patch, "validation": validation,
                       "policy": next_policy.relative_to(self.batch).as_posix(),
                       "policy_sha256": digest(next_policy)})
        return next_policy

    def gate_pairs(self, folder: Path, stage: dict, parent: Path, candidate: Path) -> tuple[dict, list[dict]]:
        from scripts.rsi_skill_ab_rollout import RolloutIncomplete

        devices = self.frozen["gpus"]
        rows = {case["case_id"]: case for case in self.cases}
        rows.update({case["id"]: case for case in self.frozen["gate_holdouts"]})
        indexed = list(enumerate(stage["plan"]["cases"]))

        def probe_slot(gpu: int, assigned: list) -> tuple[dict, list[dict]]:
            pairs, costs = {}, []
            for index, case in assigned:
                case_id = case["id"]
                row = rows[case_id] | {"case_id": case_id, "stage_id": stage["stage_id"]}
                arms = (("baseline", parent), ("candidate", candidate))
                if index % 2:
                    arms = arms[::-1]
                pair = {}
                for arm, catalog in arms:
                    try:
                        episode, stats = self.rollout(folder / "gate" / arm, row, self.profile(self.stock, catalog), gpu)
                        costs.append(stats)
                        pair[arm] = str(episode)
                    except RolloutIncomplete as error:
                        if self.cancel.is_set():
                            raise
                        print(f"Skill gate {case_id}/{arm}: {error}", flush=True)
                pairs[case_id] = pair
            return pairs, costs

        with ThreadPoolExecutor(max_workers=len(devices)) as executor:
            probes = [
                executor.submit(probe_slot, gpu, indexed[index::len(devices)]) for index, gpu in enumerate(devices)
            ]
            batches = [probe.result() for probe in probes]
        return (
            {case_id: pair for pairs, _ in batches for case_id, pair in pairs.items()},
            [row for _, costs in batches for row in costs],
        )

    def skill_gate(self, number: int, outcomes: dict) -> None:
        from scripts.rsi_skill_ab_update import finish_update, prepare_update

        folder = self.batch / "updates" / f"round-{number:02d}" / "skills"
        receipt = folder / "receipt.json"
        if receipt.exists():
            return
        folder.mkdir(parents=True, exist_ok=True)
        evidence = [outcomes[case["case_id"]]["B"][0] for case in self.cases]
        macro_path = folder / "tool-macro-report.json"
        seal(macro_path, mine_macro_candidates(evidence))
        for earlier in range(1, number):
            prior_trials = self.batch / "rollouts" / "B" / f"round-{earlier:02d}" / "trials"
            for case in self.cases:
                successful_attempts = [
                    ledger.parent for ledger in (prior_trials / case["case_id"]).glob("attempt-*/attempt.json")
                    if read_json(ledger)["status"] == "complete"
                ]
                attempt, = successful_attempts
                metadata, = attempt.rglob("eval_metadata.json")
                evidence.append(metadata.parent)
        start = time.monotonic()
        held_in = [_gate_case(case, "held_in") for case in self.cases]
        held_out = [_gate_case(case, "held_out") for case in self.frozen["gate_holdouts"]]
        plan_path = folder / "proposal.json"
        if plan_path.exists():
            proposal = read_json(plan_path)
        else:
            proposal = prepare_update(self.store, evidence, SKILLS / "pick_place_v1.json", self.runtime, held_in, held_out)
            seal(plan_path, proposal)
        if proposal["status"] == "no_change":
            seal(receipt, {"status": "no_change", "reason": proposal["reason"]})
            return
        stage = proposal["stage"]
        stage_id = stage["stage_id"]
        parent = releases.snapshot_catalog(self.store, stage["parent_id"])
        candidate = self.store / "staging" / stage_id / "catalog.json"
        runs = folder / "runs.json"
        cost_path = folder / "cost.json"
        if not runs.exists():
            pairs, costs = self.gate_pairs(folder, stage, parent, candidate)
            if not cost_path.exists():
                seal(cost_path, _cost(costs, kind="skill_gate", duration=time.monotonic() - start))
            seal(runs, {"schema_version": 1, "stage_id": stage_id, "pairs": pairs})
        result = finish_update(self.store, stage_id, runs, folder / "gate-report.json")
        seal(receipt, result)
        print(f"Round {number:02d} skill gate {result['status']}", flush=True)

    def run(self) -> None:
        from scripts.rsi_run import write_json
        from scripts.rsi_skill_ab_report import summarize

        if not (self.store / "active.json").exists():
            releases.initialize(self.store, SKILLS / "catalog_v1.json")
        policies = {case["case_id"]: self.stock for case in self.cases}
        for number in range(1, self.frozen["rounds"] + 1):
            if self.cancel.is_set():
                raise RuntimeError("Cancelled campaign")
            round_plan = self.batch / "rounds" / f"round-{number:02d}.json"
            active = read_json(round_plan)["snapshot_id"] if round_plan.exists() else releases.active_catalog(self.store).parent.name
            catalog = releases.snapshot_catalog(self.store, active)
            seal(round_plan, {"snapshot_id": active, "policy_sha256": {key: digest(path) for key, path in policies.items()}})
            print(f"Round {number:02d}/{self.frozen['rounds']:02d}: B catalog {active}", flush=True)
            outcomes = self.run_wave(number, catalog, policies)
            write_json(self.batch / "report.json", summarize(self.batch))
            if number < self.frozen["rounds"]:
                self.skill_gate(number, outcomes)
                next_catalog = releases.active_catalog(self.store)
                policies = {
                    case["case_id"]: self.update_prompt(
                        number, case, *outcomes[case["case_id"]]["B"], policies[case["case_id"]], next_catalog,
                    )
                    for case in self.cases
                }
                write_json(self.batch / "report.json", summarize(self.batch))
        seal(self.batch / "finished.json", {"status": "complete", "rounds": self.frozen["rounds"]})
        print("LIBERO A/B campaign complete", flush=True)


def main() -> None:
    import fcntl

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch")
    parser.add_argument("--runtime", required=True, type=lambda path: Path(path).resolve())
    parser.add_argument("--source", required=True, type=lambda path: Path(path).resolve())
    parser.add_argument("--ffmpeg", required=True, type=lambda path: Path(path).resolve())
    parser.add_argument("--gpus", required=True, nargs="+", type=int)
    parser.add_argument("--retry", help="Explain an operational restart of an incomplete attempt")
    parser.add_argument("--prepare", action="store_true", help="Freeze registration without launching or reading credentials")
    args = parser.parse_args()
    if (
        not re.fullmatch(r"[A-Za-z0-9_-]+", args.batch) or len(set(args.gpus)) != len(args.gpus)
        or min(args.gpus) < 0 or not os.access(args.ffmpeg, os.X_OK)
        or not os.access(args.ffmpeg.with_name("ffprobe"), os.X_OK)
    ):
        parser.error("Provide a safe batch name, distinct GPUs and executable FFmpeg/FFprobe")
    batch = ROOT / "results/rsi" / args.batch
    if batch != batch.resolve() or batch == args.source or args.source in batch.parents:
        parser.error("Use a fresh results directory outside the historical archive")
    sys.path.insert(0, str(Path(__file__).parent))
    batch.mkdir(parents=True, exist_ok=True)
    with ExitStack() as locks:
        batch_lock = locks.enter_context((batch / ".lock").open("a"))
        fcntl.flock(batch_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        frozen = registration(args, batch)
        if args.prepare:
            print(json.dumps({"batch": str(batch), "runtime": frozen["runtime"], "planned": frozen["planned_scored_rollouts"]}))
            return
        if (batch / "finished.json").exists():
            raise ValueError("The frozen campaign is already complete")
        for gpu in sorted(args.gpus):
            gpu_lock = locks.enter_context((args.runtime / "tmp" / f"gpu-{gpu}.lock").open("a"))
            fcntl.flock(gpu_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        slots = _slots(args.gpus)
        credential = sys.stdin.readline(4097)
        key = credential.strip()
        if not credential.endswith("\n") or not 0 < len(key) < 4096 or any(char.isspace() for char in key):
            parser.error("Provide one cloud credential on stdin")
        cancel = Event()
        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, lambda *_: cancel.set())
        print(f"Registered {len(frozen['cases'])} cases, GPUs {args.gpus}, {datetime.now(timezone.utc).isoformat()}", flush=True)
        Campaign(batch, frozen, args, key, slots, cancel).run()


if __name__ == "__main__":
    main()
