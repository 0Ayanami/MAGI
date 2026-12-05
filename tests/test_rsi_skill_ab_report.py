# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Test matched result denominators and cost accounting for the formal campaign."""

import json

import pytest

from scripts.rsi_skill_ab_report import summarize


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


@pytest.fixture
def run_dir(tmp_path):
    _write(tmp_path / "freeze.json", {"schema_version": 1, "rounds": 5, "cases": [
        {"case_id": "known-failure", "task_id": 65, "cohort": "historical_failure"},
        {"case_id": "known-success", "task_id": 67, "cohort": "historical_success"},
    ]})
    return tmp_path


def _attempt(run_dir, case, arm, round_num, *, success=None, status="complete", number=1, **extra):
    path = run_dir / "rollouts" / arm / f"round-{round_num:02d}" / "trials" / case / f"attempt-{number:02d}"
    if status == "complete":
        _write(path / "metrics.json", {
            "success": success, "duration_s": 10, "action_steps": 100, "vlm_calls": 2,
            "input_tokens": 400, "output_tokens": 20, "total_tokens": 420, **extra,
        })
    if status is None:
        path.mkdir(parents=True)
    else:
        _write(path / "attempt.json", {"status": status})


def test_counts_only_paired_outcomes_and_complete_prefixes(run_dir):
    for arm in ("A", "B"):
        _attempt(run_dir, "known-failure", arm, 1, success=arm == "B")
        _attempt(run_dir, "known-success", arm, 1, success=True)
        _attempt(run_dir, "known-failure", arm, 2, success=arm == "A")
        _attempt(run_dir, "known-failure", arm, 4, success=True)
    _attempt(run_dir, "known-success", "A", 2, success=True)
    _attempt(run_dir, "known-success", "B", 2, status="infrastructure_error")

    report = summarize(run_dir)
    assert report["coverage"]["planned_rollouts"] == 20
    assert report["coverage"]["completed_rollouts"] == 9
    assert report["coverage"]["completed_pairs"] == 4
    assert report["coverage"]["cell_status_counts"]["B"]["infrastructure_error"] == 1
    cohort = report["cohorts"]["all"]
    assert cohort["rounds"][0]["score"]["B_minus_A_percentage_points"] == 50
    assert cohort["rounds"][1]["score"]["denominator"] == 1
    assert cohort["rounds"][1]["score"]["A_only"] == 1
    assert cohort["rounds"][1]["cumulative_task_score"]["both_success"] == 1
    assert cohort["rounds"][3]["score"]["both_success"] == 1
    assert cohort["rounds"][3]["cumulative_task_score"]["denominator"] == 0
    assert cohort["rounds"][3]["cumulative_task_score"]["A"]["rate"] is None
    assert report["cohorts"]["historical_success"]["rounds"][0]["score"]["denominator"] == 1


def test_retry_and_partial_token_accounting(run_dir):
    _attempt(run_dir, "known-success", "A", 1, status="infrastructure_error")
    _attempt(run_dir, "known-success", "A", 1, success=True, number=2, duration_s=14)
    _attempt(run_dir, "known-success", "B", 1, success=True, duration_s=7, vlm_calls=0,
             input_tokens=0, output_tokens=0, total_tokens=0)
    _attempt(run_dir, "known-failure", "B", 1, status=None)
    _write(run_dir / "updates" / "r02" / "prompt" / "cost.json", {
        "kind": "prompt", "calls": 1, "duration_s": 3, "input_tokens": 200, "output_tokens": 12, "total_tokens": 212,
    })
    _write(run_dir / "updates" / "r02" / "skill" / "cost.json", {
        "kind": "skill_gate", "calls": 3, "duration_s": 18,
        "input_tokens": None, "output_tokens": None, "total_tokens": None,
    })

    report = summarize(run_dir)
    assert report["coverage"]["attempt_status_counts"]["A"] == {"infrastructure_error": 1, "complete": 1}
    assert report["coverage"]["cell_status_counts"]["A"].get("infrastructure_error", 0) == 0
    assert report["coverage"]["cell_status_counts"]["B"]["pending"] == 1
    pair_cost = report["cohorts"]["all"]["performance"]["both_success_pairs"]
    assert pair_cost["paired_B_minus_A"]["duration_s"]["p95"] == -7
    assert pair_cost["B"]["metrics"]["total_tokens"]["total"] == 0
    costs = report["costs"]
    assert costs["offline_B"]["by_kind"]["skill_gate"]["metrics"]["input_tokens"]["reported"] == 0
    combined_B = costs["online_and_offline"]["B"]
    assert combined_B["records"] == 3
    assert combined_B["metrics"]["duration_s"]["total"] == 28
    assert combined_B["metrics"]["vlm_calls"]["total"] == 4
    assert combined_B["metrics"]["input_tokens"]["total"] == 200
    assert combined_B["metrics"]["input_tokens"]["reported"] == 2


def test_duplicate_scored_cell_is_rejected(run_dir):
    for number in (1, 2):
        _attempt(run_dir, "known-failure", "B", 1, success=True, number=number)
    with pytest.raises(ValueError, match="multiple completed attempts"):
        summarize(run_dir)


@pytest.mark.parametrize(("measurement", "value"), [("success", None), ("vlm_calls", True), ("duration_s", float("nan"))])
def test_completed_attempt_has_valid_metrics(run_dir, measurement, value):
    metrics = {"success": True, measurement: value}
    _attempt(run_dir, "known-failure", "A", 1, **metrics)
    with pytest.raises((TypeError, ValueError), match="success must be|invalid cost"):
        summarize(run_dir)


def test_freeze_rejects_out_of_scope_attempt_paths(run_dir):
    freeze_path = run_dir / "freeze.json"
    freeze = json.loads(freeze_path.read_bytes())
    freeze["cases"][0]["case_id"] = "../../outside"
    _write(freeze_path, freeze)
    with pytest.raises(ValueError, match="Invalid or duplicate frozen case"):
        summarize(run_dir)
