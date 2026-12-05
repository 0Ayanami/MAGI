# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise P7 gates against linked evaluator archives and staged catalogs."""

import json
from pathlib import Path

import pytest

from vlm_orchestrator.skills import gate, releases
from vlm_orchestrator.skills.catalog import SkillCatalog
from vlm_orchestrator.skills.distill import compile_skill_candidate
from vlm_orchestrator.skills.libero_pick_place import PickPlaceSkill

SKILLS = Path(__file__).resolve().parents[1] / "examples/libero/skills"
CATALOG = SKILLS / "catalog_v1.json"
RUNTIME = {
    "commit": "a" * 40,
    "model": "fixture-qwen",
    "checkpoint_manifest_sha256": "b" * 64,
    "policy_seed": 0,
}


def write_json(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def case(number, split, *, task_id=None, state_id=None):
    return {
        "id": f"case-{number}",
        "split": split,
        "suite": "libero_90",
        "task_id": number if task_id is None else task_id,
        "initial_state_index": 0,
        "initial_state_sha256": f"{number if state_id is None else state_id:064x}",
        "seed": 7,
        "max_action_steps": 80,
    }


def evaluation_plan(*cases, metric="success", min_gain=0.1):
    return {
        "schema_version": 1, "runtime": dict(RUNTIME),
        "objective": {"metric": metric, "min_gain": min_gain}, "cases": list(cases),
    }


def archive(
    directory, row, number, *, success=True, duration=10.0, catalog=None, entry_id=None,
):
    directory.mkdir(parents=True)
    trace_id = f"{number:032x}"
    target = "red mug" if row["task_id"] == 2 else "white mug"
    destination = "right plate" if target == "red mug" else "left plate"
    task = f"put the {target} on the {destination}"
    object_id = "red_mug_1" if target == "red mug" else "white_mug_1"
    events = []

    def event(kind, **payload):
        events.append({
            "type": kind,
            "trace_episode_id": trace_id,
            "trace_event_seq": len(events) + 1,
            "trace_request_id": 0,
            "sim_step": 10,
            **payload,
        })

    if catalog is not None:
        event(
            "skill_retrieval", catalog_sha256=catalog.sha256,
            decision="selected" if entry_id else "abstained", selected_entry_id=entry_id,
            reason="selected" if entry_id else "no_match",
            candidates=[
                {"entry_id": entry.id, "manifest_sha256": entry.manifest_sha256} for entry in catalog.entries
            ],
        )
    if entry_id is not None:
        event("skill_started", skill_id="libero_pick_place@1", entry_id=entry_id, phase="grasp")
    event("trace_plan", trace_plan_id=1, subgoals=[task], ordered=True)
    event("trace_dispatch", trace_plan_id=1, instruction=task, action_source="vla", chunk_length=2)
    write_jsonl(directory / "rewrites.jsonl", events)
    write_jsonl(directory / "executed_controls.jsonl", [
        {
            "sim_step": 10 + index, "control_phase": "policy",
            "trace_episode_id": trace_id, "trace_request_id": 0,
            "chunk_action_index": index, "action": [0.0] * 7,
        }
        for index in range(2)
    ])
    write_jsonl(directory / "camera_frames.jsonl", [
        {
            "sim_step": 10 + index, "frame_index": index,
            "observation_phase": "pre_action" if index < 2 else "endpoint",
        }
        for index in range(3)
    ])
    write_json(directory / "eval_metadata.json", {
        **{key: row[key] for key in (
            "task_id", "initial_state_index", "initial_state_sha256", "seed", "max_action_steps",
        )},
        "task_description": task, "action_steps": 2, "success": success, "duration_s": duration,
        "linked_trace": {"schema_version": 1, "status": "completed", "trace_episode_id": trace_id},
        "independent_physics": {
            "goals": [{
                "predicate": "on", "target_object": object_id, "target_destination": "plate_1",
                "first_satisfied_step": 11 if success else None, "final_satisfied": success,
            }],
            "held_intervals": [{"object": object_id, "first_step": 10, "last_step": 10}] if success else [],
        },
    })


@pytest.fixture
def candidate(tmp_path):
    sources = []
    for number in (1, 2):
        source = tmp_path / f"source-{number}"
        archive(source, case(number, "held_in"), number)
        sources.append(source)
    return compile_skill_candidate(sources, template=PickPlaceSkill.load(SKILLS / "pick_place_v1.json"))


def stage_for(tmp_path, candidate, plan):
    store = tmp_path / "releases"
    baseline = releases.initialize(store, CATALOG)
    freeze = gate.prepare_stage(store, candidate, plan)
    stage = store / "staging" / freeze["stage_id"]
    return store, baseline, stage, freeze


def recorded_runs(stage, freeze, outcomes, *, attributed=True):
    plan = freeze["plan"]
    baseline_catalog = stage.parents[1] / "releases" / freeze["parent_id"] / "catalog.json"
    catalogs = {"baseline": SkillCatalog.load(baseline_catalog), "candidate": SkillCatalog.load(stage / "catalog.json")}
    pairs = {}
    for index, row in enumerate(plan["cases"], start=1):
        supplied = outcomes[row["id"]]
        pairs[row["id"]] = {}
        for arm_index, arm in enumerate(("baseline", "candidate")):
            if arm not in supplied:
                continue
            success, duration = supplied[arm]
            planned = stage / "runs" / row["id"] / arm / "attempt-01"
            directory = planned / "task" / "episode_1"
            archive(
                directory, row, 10 + index * 2 + arm_index,
                success=success, duration=duration, catalog=catalogs[arm],
                entry_id=freeze["candidate_entry_id"] if arm == "candidate" and attributed else None,
            )
            write_json(planned / "config.json", {"trial": dict(row), **plan["runtime"]})
            write_json(planned / "attempt.json", {"status": "complete"})
            pairs[row["id"]][arm] = str(directory)
    runs = stage / "runs.json"
    write_json(runs, {"schema_version": 1, "stage_id": freeze["stage_id"], "pairs": pairs})
    return runs


@pytest.mark.parametrize(
    ("metric", "held_in", "held_out", "attributed", "expected"),
    [
        ("success", (False, True), (True, True), True, "pass"),
        ("duration_s", (True, True), (True, True), True, "pass"),
        ("duration_s", (False, False), (True, True), True, "reject"),
        ("success", (False, True), (True, False), True, "reject"),
        ("success", (False, True), (False, False), True, "reject"),
        ("success", (False, True), (True, True), False, "reject"),
    ],
)
def test_gate_requires_attributed_gain_without_held_out_losses(
    tmp_path, candidate, metric, held_in, held_out, attributed, expected,
):
    registered_in = case(1, "held_in")
    registered_out = case(3, "held_out")
    plan = evaluation_plan(registered_in, registered_out, metric=metric)
    store, _, stage, freeze = stage_for(tmp_path, candidate, plan)
    runs = recorded_runs(stage, freeze, {
        registered_in["id"]: {"baseline": (held_in[0], 10.0), "candidate": (held_in[1], 7.0)},
        registered_out["id"]: {"baseline": (held_out[0], 10.0), "candidate": (held_out[1], 8.0)},
    }, attributed=attributed)

    report = gate.evaluate_stage(store, freeze["stage_id"], runs)

    assert report["verdict"] == expected


@pytest.mark.parametrize("leak", [case(3, "held_out", task_id=2), case(3, "held_out", state_id=2)])
def test_held_out_registration_rejects_candidate_source_leakage(candidate, leak):
    plan = evaluation_plan(case(1, "held_in"), leak)
    with pytest.raises(ValueError):
        gate.validate_plan(candidate, plan)


def test_held_in_and_held_out_cannot_share_an_initial_state(candidate):
    plan = evaluation_plan(case(4, "held_in"), case(5, "held_out", state_id=4))
    with pytest.raises(ValueError):
        gate.validate_plan(candidate, plan)


@pytest.fixture
def passing_stage(tmp_path, candidate):
    held_in = case(1, "held_in")
    held_out = case(3, "held_out")
    plan = evaluation_plan(held_in, held_out)
    store, pointer, stage, freeze = stage_for(tmp_path, candidate, plan)
    runs = recorded_runs(stage, freeze, {
        held_in["id"]: {"baseline": (False, 10.0), "candidate": (True, 8.0)},
        held_out["id"]: {"baseline": (True, 10.0), "candidate": (True, 9.0)},
    })
    return store, pointer, stage, freeze, runs


@pytest.mark.parametrize("problem", ["missing_arm", "infrastructure_error", "wrong_seed", "wrong_model"])
def test_incomplete_or_mismatched_runs_cannot_change_active_catalog(passing_stage, problem):
    store, pointer, _, freeze, runs = passing_stage
    expected = releases.active_catalog(store)
    plan_runs = read_json(runs)
    candidate_run = Path(plan_runs["pairs"]["case-1"]["candidate"])
    attempt = candidate_run.parent.parent
    if problem == "missing_arm":
        del plan_runs["pairs"]["case-1"]["candidate"]
        write_json(runs, plan_runs)
    elif problem == "infrastructure_error":
        write_json(attempt / "attempt.json", {"status": "infrastructure_error"})
    elif problem == "wrong_seed":
        metadata = read_json(candidate_run / "eval_metadata.json")
        metadata["seed"] += 1
        write_json(candidate_run / "eval_metadata.json", metadata)
    else:
        config = read_json(attempt / "config.json")
        config["model"] = "another-fixture"
        write_json(attempt / "config.json", config)

    report, active = gate.promote_stage(store, freeze["stage_id"], runs)
    assert report["verdict"] in {"incomplete", "reject"}
    assert active is None
    assert releases.active_catalog(store) == expected
    assert read_json(store / "active.json") == pointer


def test_pass_installs_isolated_snapshot_and_rolls_back(passing_stage):
    store, baseline, stage, freeze, runs = passing_stage
    baseline_catalog = releases.active_catalog(store)
    baseline_contents = baseline_catalog.read_bytes()
    assert not (store / "releases" / freeze["snapshot_id"]).exists()

    report = gate.evaluate_stage(store, freeze["stage_id"], runs)
    assert report["verdict"] == "pass"
    assert releases.active_catalog(store) == baseline_catalog

    report, active = gate.promote_stage(store, freeze["stage_id"], runs)
    installed = releases.active_catalog(store)
    assert active["active_snapshot_id"] == freeze["snapshot_id"]
    assert active["history"] == [baseline["active_snapshot_id"]]
    assert installed != stage / "catalog.json"
    assert installed.read_bytes() == (stage / "catalog.json").read_bytes()
    assert baseline_catalog.read_bytes() == baseline_contents
    assert any(entry["id"] == freeze["candidate_entry_id"] for entry in read_json(installed)["entries"])

    with pytest.raises(ValueError):
        gate.promote_stage(store, freeze["stage_id"], runs)
    assert releases.active_catalog(store) == installed

    restored = releases.rollback(store)
    assert restored["active_snapshot_id"] == baseline["active_snapshot_id"]
    assert restored["history"] == []
    assert releases.active_catalog(store) == baseline_catalog
    assert installed.is_file()


def test_tampered_stage_cannot_activate_a_previously_passing_report(passing_stage):
    store, pointer, stage, freeze, runs = passing_stage
    report = gate.evaluate_stage(store, freeze["stage_id"], runs)
    assert report["verdict"] == "pass"
    path = stage / "candidate.json"
    proposal = read_json(path)
    proposal["reason"] = "edited after assessment"
    write_json(path, proposal)

    with pytest.raises(ValueError):
        gate.promote_stage(store, freeze["stage_id"], runs)
    assert read_json(store / "active.json") == pointer


def test_unexecuted_candidate_start_cannot_support_promotion(passing_stage):
    store, pointer, _, freeze, runs = passing_stage
    candidate_run = Path(read_json(runs)["pairs"]["case-1"]["candidate"])
    path = candidate_run / "rewrites.jsonl"
    events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    start, = (event for event in events if event["type"] == "skill_started")
    start["trace_request_id"] = 99
    write_jsonl(path, events)

    report = gate.evaluate_stage(store, freeze["stage_id"], runs)
    assert report["verdict"] != "pass"
    assert read_json(store / "active.json") == pointer


def test_report_is_recomputed_before_promotion_and_checks_manifest_provenance(passing_stage):
    store, pointer, _, freeze, runs = passing_stage
    stage_id = freeze["stage_id"]
    assert gate.evaluate_stage(store, stage_id, runs)["verdict"] == "pass"
    candidate_run = Path(read_json(runs)["pairs"]["case-1"]["candidate"])
    path = candidate_run / "rewrites.jsonl"
    events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    retrieval, = (event for event in events if event["type"] == "skill_retrieval")
    retrieval["candidates"][0]["manifest_sha256"] = "f" * 64
    write_jsonl(path, events)

    report, active = gate.promote_stage(store, stage_id, runs)
    assert report["verdict"] == "incomplete"
    assert active is None
    assert read_json(store / "active.json") == pointer


@pytest.mark.parametrize(("problem", "verdict"), [
    ("valid_savings", "pass"), ("missing_usage", "incomplete"), ("safety_stop", "reject"), ("held_out_cost", "reject"),
])
def test_token_objective_requires_receipts_and_net_improvement(tmp_path, candidate, problem, verdict):
    held_in, held_out = case(1, "held_in"), case(3, "held_out")
    plan = evaluation_plan(held_in, held_out, metric="input_tokens", min_gain=1)
    store, _, stage, freeze = stage_for(tmp_path, candidate, plan)
    runs = recorded_runs(stage, freeze, {
        row["id"]: {"baseline": (True, 10.0), "candidate": (True, 10.0)} for row in (held_in, held_out)
    })
    inputs = {("case-1", "baseline"): 100, ("case-3", "candidate"): 200 if problem == "held_out_cost" else 0}
    for (case_id, arm), tokens in inputs.items():
        if not tokens:
            continue
        archive_dir = Path(read_json(runs)["pairs"][case_id][arm])
        path = archive_dir / "rewrites.jsonl"
        events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        linked = {"trace_episode_id": events[0]["trace_episode_id"], "vlm_call_id": 90, "model": RUNTIME["model"]}
        events.extend([
            {"type": "cloud_request", **linked},
            {"type": "cloud_response", **linked, "input_tokens": None if problem == "missing_usage" else tokens,
             "output_tokens": 10, "tokens": tokens + 10, "served_model": RUNTIME["model"]},
        ])
        if problem == "safety_stop":
            events.append({"type": "safety_stop", "trace_episode_id": linked["trace_episode_id"]})
        write_jsonl(path, events)

    report = gate.evaluate_stage(store, freeze["stage_id"], runs)
    assert report["verdict"] == verdict
