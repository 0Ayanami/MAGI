"""Recompute the paired multi-round RSI results from independent LIBERO logs."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from rsi_batch import (
    METRICS,
    RESULTS,
    audit_attempt,
    file_record,
    read_json,
    sha256,
    write_csv,
    write_json,
)

CASE_FIELDS = ("case_id", "suite", "task_id", "task_filter", "initial_state_index", "seed")
ARTIFACTS = {
    "episodes.csv", "attempts.csv", "tasks.csv", "proposals.csv", "costs.csv",
    "decisions.jsonl", "summary.json", "raw_log_index.json", "report.md",
}


def read_attempts(batch: Path, cases: dict) -> tuple[list[dict], list[dict]]:
    attempts, timeline = [], []
    for config_path in sorted((batch / "trials").glob("*/attempt-*/config.json")):
        attempt_path = config_path.parent
        config = read_json(config_path)
        trial = config["trial"] | {"trial": attempt_path.parent.name}
        case = cases[trial["case_id"]]
        if any(trial[field] != case[field] for field in CASE_FIELDS):
            raise ValueError(f"Attempt {attempt_path}: case differs from the registration")
        if (
            trial["trial"] != f"{case['case_id']}-r{trial['round']:02d}-{trial['arm']}"
            or trial["phase"] != ("screen" if trial["round"] == 0 else "retry")
            or (trial["round"] == 0) != (trial["arm"] == "S")
            or trial["arm"] not in "SAC"
        ):
            raise ValueError(f"Attempt {attempt_path}: trial identifier or phase is inconsistent")
        row, events = audit_attempt(batch, trial, attempt_path)
        row["gpu"] = config.get("gpu")
        attempts.append(row)
        timeline.extend(events)
    return attempts, timeline


def checked_episodes(attempts: list[dict], cap: int, initial_hashes: dict) -> list[dict]:
    completed = {}
    states = {}
    for row in attempts:
        if not 0 <= row["round"] <= cap:
            raise ValueError(f"Round outside limit: {row['trial']}")
        if row["status"] != "complete":
            continue
        trial = row["trial"]
        if trial in completed:
            raise ValueError(f"Multiple scored attempts for {trial}")
        case = row["case_id"]
        observed = row["initial_state_sha256"]
        expected = states.setdefault(case, initial_hashes.get(case, observed))
        if observed != expected:
            raise ValueError(f"Initial state digest differs within case {case}")
        completed[trial] = row
    return list(completed.values())


def check_admission(batch: Path, cohort: dict, cases: dict, episodes: list[dict], target: int) -> None:
    if cohort["pool_sha256"] != sha256(batch / "pool.json"):
        raise ValueError("Admission does not match the pre-registered pool")
    selected = cohort["selected"]
    if len(selected) != target or len({row["case_id"] for row in selected}) != target:
        raise ValueError("Admission must contain the required number of distinct failed tasks")
    screened = {row["case_id"]: row for row in episodes if row["phase"] == "screen"}
    failures = [
        case_id for case_id in cases if case_id in screened and screened[case_id]["success"] is False
    ]
    if [row["case_id"] for row in selected] != failures[:target]:
        raise ValueError("Admission differs from first valid stock failures in registration order")
    for row in selected:
        actual = screened[row["case_id"]]
        if (
            actual["trial"] != row["screen_trial"]
            or actual["eval_metadata"] != row["screen_eval_metadata"]
            or sha256(batch / actual["eval_metadata"]) != row["screen_eval_sha256"]
            or actual["success"] is not False
        ):
            raise ValueError(f"{row['case_id']}: admission does not match independent round-zero evidence")


def per_arm(records: list[dict], cap: int) -> dict:
    ordered = sorted(records, key=lambda row: row["round"])
    if [row["round"] for row in ordered] != list(range(1, len(ordered) + 1)):
        raise ValueError("Scored retries for an arm are not consecutive")
    wins = [row["round"] for row in ordered if row["success"]]
    if wins and wins != [len(ordered)]:
        raise ValueError("An arm continued scored retries after first success")
    return {
        "runs": len(ordered),
        "first_success_round": wins[0] if wins else None,
        "status": "success" if wins else "exhausted" if len(ordered) == cap else "pending",
        "success_by_round": json.dumps([row["success"] for row in ordered]),
    }


def task_rows(selected: list[dict], episodes: list[dict], cap: int) -> list[dict]:
    retries = defaultdict(list)
    allowed = {row["case_id"] for row in selected}
    for episode in episodes:
        if episode["phase"] == "retry":
            if episode["case_id"] not in allowed:
                raise ValueError(f"Scored retry for unadmitted case {episode['case_id']}")
            retries[(episode["case_id"], episode["arm"])].append(episode)
    rows = []
    for case in selected:
        case_id = case["case_id"]
        a = per_arm(retries[(case_id, "A")], cap)
        c = per_arm(retries[(case_id, "C")], cap)
        outcome = "incomplete"
        if "pending" not in (a["status"], c["status"]):
            outcome = {
                ("success", "success"): "both_success",
                ("success", "exhausted"): "A_only",
                ("exhausted", "success"): "C_only",
                ("exhausted", "exhausted"): "both_failure",
            }[(a["status"], c["status"])]
        rows.append({
            **{field: case[field] for field in CASE_FIELDS},
            "screen_trial": case["screen_trial"],
            **{f"A_{key}": value for key, value in a.items()},
            **{f"C_{key}": value for key, value in c.items()},
            "outcome": outcome,
        })
    return rows


def proposal_rows(batch: Path, cases: dict) -> list[dict]:
    rows = []
    directory = batch / "proposals"
    originals = list(directory.glob("*/r[0-9][0-9]/call.json"))
    recoveries = list(directory.glob("*/r[0-9][0-9]/format_retry/call.json"))
    for path in sorted(originals + recoveries):
        is_recovery = path.parent.name == "format_retry"
        round_dir = path.parent.parent if is_recovery else path.parent
        case, attempt = round_dir.parent.name, round_dir.name
        if case not in cases:
            raise ValueError(f"Unexpected improver call for {case}")
        applied = path.with_name("proposal.json")
        decision = read_json(applied) if applied.is_file() else {}
        patch = decision.get("patch") or {}
        call = read_json(path)
        rows.append({
            "case_id": case, "round": int(attempt[1:]), **call,
            "proposal_attempt": "format_retry" if is_recovery else "initial",
            "decision": decision.get("decision"),
            "target": patch.get("target"),
            "call_file": path.relative_to(batch).as_posix(),
            "proposal_file": applied.relative_to(batch).as_posix() if applied.is_file() else None,
        })
    return rows


def costs_by_outcome(attempts: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for row in attempts:
        key = (row["phase"], row["arm"], row["status"], row["success"])
        groups[key].append(row)
    costs = []
    for (phase, arm, status, success), rows in sorted(groups.items()):
        summary = {"phase": phase, "arm": arm, "status": status, "success": success, "count": len(rows)}
        for metric in METRICS:
            values = [row[metric] for row in rows if row.get(metric) is not None]
            summary[metric] = sum(values) if values else None
            summary[f"{metric}_observed"] = len(values)
        costs.append(summary)
    return costs


def manifest(batch: Path) -> list[dict]:
    paths = [path for path in batch.rglob("*") if path.is_file()]
    rows = (file_record(path, batch) for path in sorted(paths) if path.relative_to(batch).as_posix() not in ARTIFACTS)
    return sorted(rows, key=lambda row: row["path"])


def summarize(batch: Path) -> dict:
    pool = read_json(batch / "pool.json")
    cases = {row["case_id"]: row for row in pool["cases"]}
    distinct = {(row["suite"], row["task_id"]) for row in cases.values()}
    if len(cases) != len(pool["cases"]) or len(distinct) != len(cases):
        raise ValueError("The preregistered pool repeats a case or LIBERO task")
    preflight = batch / "preflight" / "screen_tasks.json"
    hashes = (
        {r["case_id"]: r["initial_state_0_sha256"] for r in read_json(preflight)["records"]}
        if preflight.is_file() else {}
    )
    attempts, timeline = read_attempts(batch, cases)
    episodes = checked_episodes(attempts, pool["max_retries"], hashes)
    admission = batch / "admission.json"
    cohort = read_json(admission) if admission.is_file() else None
    if cohort:
        check_admission(batch, cohort, cases, episodes, pool["eligible_count"])
    tasks = task_rows(cohort["selected"] if cohort else [], episodes, pool["max_retries"])
    proposals = proposal_rows(batch, cases)
    fields = (
        "trial", "phase", "round", "arm", *CASE_FIELDS, "gpu", "attempt", "status", "success",
        "infrastructure_reason", "rerun_reason", "initial_state_sha256", *METRICS, "cloud_responses",
        "candidate_trigger_steps", "candidate_request_changes", "executed_instruction_at_or_after_trigger",
        "proxy_skill_dispatches", "executed_instruction_segments", "eval_metadata", "rewrites",
    )
    write_csv(batch / "episodes.csv", fields, episodes)
    write_csv(batch / "attempts.csv", fields, attempts)
    write_csv(batch / "tasks.csv", (*CASE_FIELDS, "screen_trial", "A_runs", "A_first_success_round",
         "A_status", "A_success_by_round", "C_runs", "C_first_success_round", "C_status",
         "C_success_by_round", "outcome"), tasks)
    write_csv(batch / "proposals.csv", (
        "case_id", "round", "proposal_attempt", "status", "decision", "target", "requested_model", "response_model",
        "request_count", "input_tokens", "output_tokens", "total_tokens", "wall_seconds", "call_file",
        "proposal_file",
    ), proposals)
    cost_fields = tuple(field for metric in METRICS for field in (metric, f"{metric}_observed"))
    write_csv(
        batch / "costs.csv", ("phase", "arm", "status", "success", "count", *cost_fields),
        costs_by_outcome(attempts),
    )
    with (batch / "decisions.jsonl").open("w", encoding="utf-8", newline="\n") as output:
        for row in timeline:
            output.write(json.dumps(row, ensure_ascii=False) + "\n")

    screen = [row for row in episodes if row["phase"] == "screen"]
    pairs = Counter(row["outcome"] for row in tasks)
    summary = {
        "registered_cases": len(cases),
        "screen_scored": len(screen),
        "screen_stock_successes": sum(row["success"] for row in screen),
        "screen_stock_failures": sum(not row["success"] for row in screen),
        "admitted_cases": len(tasks),
        "paired_outcomes": dict(pairs),
        "A_successes": sum(row["A_status"] == "success" for row in tasks),
        "C_successes": sum(row["C_status"] == "success" for row in tasks),
        "cumulative_first_success": {
            arm: [
                sum(0 < (row[f"{arm}_first_success_round"] or 0) <= round_num for row in tasks)
                for round_num in range(1, pool["max_retries"] + 1)
            ]
            for arm in "AC"
        },
        "scored_retries": sum(row["phase"] == "retry" for row in episodes),
        "infrastructure_attempts": sum(row["status"] == "infrastructure_error" for row in attempts),
        "proposal_statuses": dict(Counter(row["status"] for row in proposals)),
        "proposal_decisions": dict(Counter(row["decision"] for row in proposals if row["decision"])),
    }
    write_json(batch / "summary.json", summary)
    write_json(batch / "raw_log_index.json", {"schema": 1, "files": manifest(batch)})
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("summarize", "verify"))
    parser.add_argument("batch", type=Path)
    args = parser.parse_args()
    batch = args.batch.resolve()
    if batch.parent != RESULTS:
        parser.error("batch must be a direct child of this workspace's results/rsi/")
    if args.command == "summarize":
        print(json.dumps(summarize(batch), ensure_ascii=False))
    else:
        recorded = read_json(batch / "raw_log_index.json")["files"]
        if manifest(batch) != recorded:
            raise ValueError("Raw index file set or SHA-256 differs")
        print(f"{len(recorded)} indexed files verified")


if __name__ == "__main__":
    main()
