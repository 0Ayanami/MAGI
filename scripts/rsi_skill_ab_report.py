# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Summarize the frozen LIBERO skill A/B campaign and its measured costs."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path

ARMS = ("A", "B")
COHORTS = ("historical_failure", "historical_success")
TOKEN_FIELDS = ("input_tokens", "output_tokens", "total_tokens")
ONLINE_FIELDS = ("duration_s", "action_steps", "vlm_calls", *TOKEN_FIELDS)
OFFLINE_FIELDS = ("duration_s", "calls", *TOKEN_FIELDS)
OFFLINE_KINDS = ("prompt", "skill_gate", "prompt_gate")
_CASE_ID = re.compile(r"[A-Za-z0-9_-]+")


def _validate_freeze(freeze: dict) -> tuple[list[dict], int]:
    cases, rounds = freeze["cases"], freeze["rounds"]
    if (
        type(freeze["schema_version"]) is not int or freeze["schema_version"] != 1
        or type(rounds) is not int or not 1 <= rounds <= 5
        or not isinstance(cases, list) or not cases
    ):
        raise ValueError("Invalid LIBERO A/B freeze")
    case_ids, tasks = set(), set()
    for case in cases:
        case_id, task_id = case["case_id"], case["task_id"]
        task = (case.get("suite"), task_id)
        if (
            not isinstance(case_id, str) or _CASE_ID.fullmatch(case_id) is None
            or type(task_id) is not int or task_id < 0 or case["cohort"] not in COHORTS
            or case_id in case_ids or task in tasks
        ):
            raise ValueError(f"Invalid or duplicate frozen case {case_id!r}")
        case_ids.add(case_id)
        tasks.add(task)
    return cases, rounds


def _read_object(path: Path) -> dict:
    value = json.loads(path.read_bytes())
    if not isinstance(value, dict):
        raise TypeError(f"{path}: expected a JSON object")
    return value


def _valid_measurement(name: str, value: object) -> bool:
    if name == "duration_s":
        return type(value) in (int, float) and value >= 0 and math.isfinite(value)
    if name in TOKEN_FIELDS and value is None:
        return True
    return type(value) is int and value >= 0


def _measurements(path: Path, row: dict, fields: tuple[str, ...]) -> dict:
    metrics = {name: row[name] for name in fields}
    if any(not _valid_measurement(name, value) for name, value in metrics.items()):
        raise ValueError(f"{path}: invalid cost or action measurement")
    return metrics


def _cell(run_dir: Path, arm: str, round_num: int, case_id: str) -> dict:
    path = run_dir / "rollouts" / arm / f"round-{round_num:02d}" / "trials" / case_id
    attempts = []
    scored = None
    for folder in sorted(path.glob("attempt-*")):
        if not folder.is_dir():
            continue
        receipt = folder / "attempt.json"
        status = _read_object(receipt)["status"] if receipt.is_file() else "pending"
        if not isinstance(status, str) or not status.strip():
            raise ValueError(f"{receipt}: expected an attempt status")
        attempt = {"path": folder.relative_to(run_dir).as_posix(), "status": status}
        attempts.append(attempt)
        if status != "complete":
            continue
        if scored is not None:
            raise ValueError(f"{path}: multiple completed attempts for one scored cell")
        metrics_path = folder / "metrics.json"
        metrics = _read_object(metrics_path)
        if type(metrics["success"]) is not bool:
            raise TypeError(f"{metrics_path}: success must be an independent boolean outcome")
        scored = {
            "attempt": attempt["path"],
            "success": metrics["success"],
            **_measurements(metrics_path, metrics, ONLINE_FIELDS),
        }
    states = {row["status"] for row in attempts}
    if scored is not None:
        state = "complete"
    elif states & {"pending", "running", "started"}:
        state = "pending"
    elif "infrastructure_error" in states:
        state = "infrastructure_error"
    else:
        state = "incomplete" if attempts else "missing"
    return {"status": state, "attempts": attempts, "scored": scored}


def _series_stats(values: list[int | float]) -> dict:
    if not values:
        return {"reported": 0, "total": None, "mean": None, "p50": None, "p95": None}
    ordered = sorted(values)
    count = len(values)

    def percentile(q: float) -> float:
        position = (count - 1) * q
        lower, upper = math.floor(position), math.ceil(position)
        return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)

    return {
        "reported": count,
        "total": sum(values),
        "mean": sum(values) / count,
        "p50": percentile(0.5),
        "p95": percentile(0.95),
    }


def _stats(rows: list[dict], fields: tuple[str, ...]) -> dict:
    count = len(rows)
    return {"records": count, "metrics": {
        key: _series_stats([row[key] for row in rows if row[key] is not None]) for key in fields
    }}


def _score(outcomes: list[tuple[bool, bool]]) -> dict:
    count = len(outcomes)
    a_wins, b_wins = (sum(pair[index] for pair in outcomes) for index in range(2))
    return {
        "denominator": count,
        "A": {"successes": a_wins, "rate": a_wins / count if count else None},
        "B": {"successes": b_wins, "rate": b_wins / count if count else None},
        "B_minus_A_percentage_points": 100 * (b_wins - a_wins) / count if count else None,
        "A_only": sum(a and not b for a, b in outcomes),
        "B_only": sum(b and not a for a, b in outcomes),
        "both_success": sum(a and b for a, b in outcomes),
        "both_failure": sum(not a and not b for a, b in outcomes),
    }


def _effects(pairs: list[tuple[dict, dict]]) -> dict:
    both_success = [(a, b) for a, b in pairs if a["success"] and b["success"]]
    return {
        label: {
            **{arm: _stats([pair[index] for pair in rows], ONLINE_FIELDS) for index, arm in enumerate(ARMS)},
            "paired_B_minus_A": {
                key: _series_stats([b[key] - a[key] for a, b in rows if a[key] is not None and b[key] is not None])
                for key in ONLINE_FIELDS
            },
        }
        for label, rows in (("all_pairs", pairs), ("both_success_pairs", both_success))
    }


def _case(run_dir: Path, registered: dict, rounds: int) -> dict:
    return registered | {
        "rounds": [
            {"round": n, **{arm: _cell(run_dir, arm, n, registered["case_id"]) for arm in ARMS}}
            for n in range(1, rounds + 1)
        ],
    }


def _scored_pair(round_row: dict) -> tuple[dict, dict] | None:
    a, b = (round_row[arm]["scored"] for arm in ARMS)
    return (a, b) if a is not None and b is not None else None


def _cohort(cases: list[dict], rounds: int) -> dict:
    scores, all_pairs = [], []
    for index in range(rounds):
        pairs = [pair for case in cases if (pair := _scored_pair(case["rounds"][index])) is not None]
        outcomes = [(a["success"], b["success"]) for a, b in pairs]
        all_pairs.extend(pairs)
        prefixes = [case["rounds"][:index + 1] for case in cases]
        cumulative = [
            tuple(any(row[arm]["scored"]["success"] for row in prefix) for arm in ARMS)
            for prefix in prefixes
            if all(_scored_pair(row) is not None for row in prefix)
        ]
        scores.append({
            "round": index + 1,
            "planned_pairs": len(cases),
            "score": _score(outcomes),
            "cumulative_task_score": _score(cumulative),
            "performance": _effects(pairs),
        })
    return {
        "registered_tasks": len(cases),
        "score": _score([(a["success"], b["success"]) for a, b in all_pairs]),
        "performance": _effects(all_pairs),
        "rounds": scores,
    }


def _offline_costs(run_dir: Path) -> list[dict]:
    receipts = []
    for path in sorted((run_dir / "updates").rglob("cost.json")):
        row = _read_object(path)
        kind = row["kind"]
        if kind not in OFFLINE_KINDS:
            raise ValueError(f"{path}: unknown offline cost kind {kind!r}")
        receipts.append({
            "path": path.relative_to(run_dir).as_posix(),
            "kind": kind,
            **_measurements(path, row, OFFLINE_FIELDS),
        })
    return receipts


def _costs(cells: dict[str, list[dict]], offline: list[dict]) -> dict:
    online = {arm: [cell["scored"] for cell in cells[arm] if cell["scored"] is not None] for arm in ARMS}
    online_costs = {
        arm: {
            "all_scored_episodes": _stats(rows, ONLINE_FIELDS),
            "successful_episodes": _stats([row for row in rows if row["success"]], ONLINE_FIELDS),
        }
        for arm, rows in online.items()
    }
    accounting_fields = ("duration_s", "vlm_calls", *TOKEN_FIELDS)
    offline_rows = [{**row, "vlm_calls": row["calls"]} for row in offline]
    return {
        "online": online_costs,
        "offline_B": {
            "all": _stats(offline, OFFLINE_FIELDS),
            "by_kind": {
                kind: _stats([row for row in offline if row["kind"] == kind], OFFLINE_FIELDS)
                for kind in OFFLINE_KINDS
            },
            "receipts": offline,
        },
        "online_and_offline": {
            "A": _stats(online["A"], accounting_fields),
            "B": _stats(online["B"] + offline_rows, accounting_fields),
        },
    }


def summarize(run_dir: Path) -> dict:
    """Build a read-only report from a frozen campaign and sealed receipts."""
    freeze_bytes = (run_dir / "freeze.json").read_bytes()
    freeze = json.loads(freeze_bytes)
    registered, rounds = _validate_freeze(freeze)
    cases = [_case(run_dir, case, rounds) for case in registered]
    cells = {arm: [row[arm] for case in cases for row in case["rounds"]] for arm in ARMS}
    planned_pairs = len(cases) * rounds
    paired_cells = sum(_scored_pair(row) is not None for case in cases for row in case["rounds"])
    status_counts = {arm: dict(Counter(cell["status"] for cell in cells[arm])) for arm in ARMS}
    attempt_counts = {
        arm: dict(Counter(attempt["status"] for cell in cells[arm] for attempt in cell["attempts"]))
        for arm in ARMS
    }
    return {
        "schema_version": 1,
        "run": run_dir.name,
        "freeze_sha256": hashlib.sha256(freeze_bytes).hexdigest(),
        "coverage": {
            "planned_cases": len(cases),
            "planned_rounds": rounds,
            "planned_rollouts": planned_pairs * 2,
            "planned_pairs": planned_pairs,
            "completed_rollouts": sum(counts.get("complete", 0) for counts in status_counts.values()),
            "completed_pairs": paired_cells,
            "cell_status_counts": status_counts,
            "attempt_status_counts": attempt_counts,
        },
        "measurement_rules": {
            "paired_score": "The denominator includes cases with scored A and B episodes in the same round.",
            "cumulative_task_score": (
                "Through round n, include cases with all n pairs scored. "
                "For each arm, count a task once if that arm succeeded in any of its first n episodes."
            ),
            "performance": "Paired episode statistics cover all matched pairs and the subset where both arms succeeded.",
            "costs": "Totals sum reported values. The reported and records counts show coverage. Combined durations sum episode and update durations across workers.",
        },
        "cohorts": {
            group: _cohort([case for case in cases if group == "all" or case["cohort"] == group], rounds)
            for group in ("all", *COHORTS)
        },
        "cases": cases,
        "costs": _costs(cells, _offline_costs(run_dir)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="A new JSON output path. The default is stdout.")
    args = parser.parse_args()
    try:
        report = json.dumps(summarize(args.run), indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        if args.output is None:
            print(report, end="")
        else:
            with args.output.open("x", encoding="utf-8") as output:
                output.write(report)
    except (KeyError, OSError, TypeError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
