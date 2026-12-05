# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise a formal B-arm update through the real skill release gate."""

import json
from pathlib import Path

import pytest
from test_skill_gate import (
    CATALOG,
    RUNTIME,
    SKILLS,
    archive,
    case,
    read_json,
    recorded_runs,
    write_json,
    write_jsonl,
)

from scripts.rsi_skill_ab_update import finish_update, prepare_update
from vlm_orchestrator.skills import releases


@pytest.fixture
def campaign(tmp_path):
    store = tmp_path / "registry"
    releases.initialize(store, CATALOG)
    held_in = [case(72, "held_in"), case(67, "held_in")]
    held_out = [case(60, "held_out")]
    write_json(tmp_path / "freeze.json", {"cases": held_in})
    return store, held_in, held_out


def source(store, task_id, number, instruction):
    directory = (
        store.parent / "rollouts" / "B" / "round-01" / "trials" / f"case-{task_id}" /
        f"attempt-{number}" / "task" / "episode_1"
    )
    archive(directory, case(task_id, "held_in"), number)
    metadata = directory / "eval_metadata.json"
    write_json(metadata, read_json(metadata) | {"task_description": instruction})
    return directory


def evidence(store):
    return [
        source(store, 67, 1, "put the white mug on the left plate"),
        source(store, 72, 2, "put the white mug on the plate"),
        source(store, 8, 3, "put the bowl on the coaster"),
    ]


def prepare(store, sources, held_in, held_out):
    return prepare_update(store, sources, SKILLS / "pick_place_v1.json", RUNTIME, held_in, held_out)


def gate_runs(store, proposal, *, preserve_held_out=True):
    stage = proposal["stage"]
    root = store / "staging" / stage["stage_id"]
    runs = recorded_runs(root, stage, {
        "case-72": {"baseline": (True, 10.0), "candidate": (True, 8.0)},
        "case-60": {"baseline": (True, 9.0), "candidate": (preserve_held_out, 9.0)},
    })
    baseline = Path(read_json(runs)["pairs"]["case-72"]["baseline"]) / "rewrites.jsonl"
    events = [json.loads(line) for line in baseline.read_bytes().splitlines()]
    linked = {"vlm_call_id": 19, "model": RUNTIME["model"], "trace_episode_id": events[0]["trace_episode_id"]}
    events.extend([
        {"type": "cloud_request", **linked},
        {"type": "cloud_response", **linked, "served_model": RUNTIME["model"], "input_tokens": 30, "tokens": 35},
    ])
    write_jsonl(baseline, events)
    return runs


def test_only_changed_binding_is_probed_and_promoted(campaign):
    store, held_in, held_out = campaign
    sources = evidence(store)
    baseline_id = releases.active_catalog(store).parent.name
    proposal = prepare(store, sources, held_in, held_out)
    assert proposal["status"] == "staged"
    assert {row["task_id"] for row in proposal["candidate"]["evidence"]} == {67, 72}
    stage = proposal["stage"]
    assert [row["task_id"] for row in stage["plan"]["cases"]] == [72, 60]
    assert releases.active_catalog(store).parent.name == baseline_id

    runs = gate_runs(store, proposal)
    report_path = store.parent / "updates" / "round-01.json"
    result = finish_update(store, stage["stage_id"], runs, report_path)
    assert result["status"] == "promoted"
    assert result["active_snapshot_id"] == stage["snapshot_id"]
    assert result["report"]["held_in_gain"] == 30
    assert finish_update(store, stage["stage_id"], runs, report_path) == result
    assert prepare(store, sources, held_in, held_out)["reason"] == "candidate_matches_active_behavior"


def test_regression_rejects_and_suppresses_retesting_same_behavior(campaign):
    store, held_in, held_out = campaign
    baseline_id = releases.active_catalog(store).parent.name
    sources = evidence(store)
    proposal = prepare(store, sources, held_in, held_out)
    runs = gate_runs(store, proposal, preserve_held_out=False)
    result = finish_update(store, proposal["stage"]["stage_id"], runs, store.parent / "rejected.json")
    assert result["status"] == "rejected"
    assert result["active_snapshot_id"] == baseline_id

    extra = source(store, 72, 6, "put the white mug on the plate")
    subsequent = prepare(store, [*sources, extra], held_in, held_out)
    assert subsequent["reason"] == "same_behavior_already_assessed"
    assert subsequent["candidate"]["candidate_id"] != proposal["candidate"]["candidate_id"]


def test_existing_report_cannot_replace_gate_evidence(campaign):
    store, held_in, held_out = campaign
    proposal = prepare(store, evidence(store), held_in, held_out)
    runs = gate_runs(store, proposal)
    report_path = store.parent / "tampered.json"
    write_json(report_path, {"verdict": "pass"})
    with pytest.raises(ValueError, match="disagrees"):
        finish_update(store, proposal["stage"]["stage_id"], runs, report_path)
    assert releases.active_catalog(store).parent.name == proposal["stage"]["parent_id"]


def test_compiler_rejects_external_arm_and_held_out_cohort_overlap(campaign):
    store, held_in, held_out = campaign
    other_arm = store.parent / "rollouts" / "A"
    other_arm.mkdir(parents=True)
    with pytest.raises(ValueError, match="B-arm"):
        prepare(store, [other_arm], held_in, held_out)
    with pytest.raises(ValueError, match="outside the scored"):
        prepare(store, [], held_in, [held_in[0]])


def test_missing_probe_leaves_existing_catalog_active(campaign):
    store, held_in, held_out = campaign
    result = prepare(store, evidence(store), held_in[1:], held_out)
    assert result["status"] == "no_change"
    assert result["reason"] == "missing_frozen_probe_for_changed_binding"
