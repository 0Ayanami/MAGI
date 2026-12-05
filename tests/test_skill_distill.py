# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate off-line candidate compilation from evaluator-linked evidence."""

import hashlib
import json
from pathlib import Path

import pytest

from vlm_orchestrator.skills.distill import compile_skill_candidate
from vlm_orchestrator.skills.libero_pick_place import PickPlaceSkill

MANIFEST = Path(__file__).resolve().parents[1] / "examples/libero/skills/pick_place_v1.json"


@pytest.fixture
def template():
    return PickPlaceSkill.load(MANIFEST)


def write_json(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def episode(
    root,
    episode_num,
    *,
    target="white mug",
    destination="left plate",
    initial_state=None,
    success=True,
    final_satisfied=True,
    held_target=True,
    retry=False,
):
    """Write a minimal P1 archive with two two-action VLA dispatches."""
    path = root / f"episode_{episode_num}"
    path.mkdir()
    trace_id = f"{episode_num:032x}"
    state_hash = f"{initial_state if initial_state is not None else episode_num:064x}"
    prompt = f"put the {target} on the {destination}"
    grasp = f"pick the {target}"
    object_id = target.replace(" mug", "_coffee_mug_1")
    destination_id = f"plate_{1 if destination == 'left plate' else 2}"
    rewrites = []

    def event(kind, step, request_id, **details):
        rewrites.append({
            "type": kind,
            "trace_episode_id": trace_id,
            "trace_request_id": request_id,
            "trace_event_seq": len(rewrites) + 1,
            "sim_step": step,
            **details,
        })

    event("skill_started", 10, 0, skill_id="libero_pick_place@1", target=target, destination=destination, phase="grasp")
    event("trace_plan", 10, 0, trace_plan_id=1, subgoals=[grasp, prompt], ordered=True)
    controls = []
    frames = []
    for request_id, first_step in enumerate((10, 12)):
        placing = success and request_id == 1
        if request_id == 1:
            if placing:
                event(
                    "skill_transition", first_step, request_id, skill_id="libero_pick_place@1",
                    from_phase="grasp", to_phase="place", reason="stable_contact_width_and_lift",
                    jaw_width_m=0.04, lift_m=0.03,
                )
            elif retry:
                event(
                    "skill_retry", first_step, request_id, skill_id="libero_pick_place@1",
                    from_phase="grasp", to_phase="grasp", reason="empty_grasp",
                    jaw_width_m=0.0, lift_m=0.0,
                )
        event(
            "trace_dispatch", first_step, request_id, trace_plan_id=1,
            chunk_length=2, action_source="vla", subgoal_idx=int(placing),
            instruction=prompt if placing else grasp,
        )
        for index in range(2):
            step = first_step + index
            frames.append({
                "sim_step": step, "frame_index": len(frames), "observation_phase": "pre_action",
                "observation_wall_time_s": float(step),
            })
            controls.append({
                "sim_step": step, "control_phase": "policy", "action": [0.0] * 7,
                "trace_episode_id": trace_id, "trace_request_id": request_id,
                "chunk_action_index": index, "action_sent_wall_time_s": step + 0.1,
                "observation_wall_time_s": step + 1.0,
            })
    frames.append({
        "sim_step": 14, "frame_index": len(frames), "observation_phase": "endpoint",
        "observation_wall_time_s": 14.0,
    })

    metadata = {
        "task_id": episode_num,
        "task_description": prompt,
        "action_steps": len(controls),
        "success": success,
        "initial_state_sha256": state_hash,
        "linked_trace": {"schema_version": 1, "status": "completed", "trace_episode_id": trace_id},
        "independent_physics": {
            "goals": [{
                "predicate": "on",
                "target_object": object_id,
                "target_destination": destination_id,
                "first_satisfied_step": 13 if success and final_satisfied else None,
                "final_satisfied": success and final_satisfied,
            }],
            "held_intervals": [{
                "object": object_id if held_target else "unrelated_mug_1",
                "first_step": 10,
                "last_step": 11,
            }] if success else [],
        },
    }
    write_json(path / "eval_metadata.json", metadata)
    write_jsonl(path / "rewrites.jsonl", rewrites)
    write_jsonl(path / "executed_controls.jsonl", controls)
    write_jsonl(path / "camera_frames.jsonl", frames)
    return path


def test_candidate_preserves_observed_pairs_and_bounds_repeat_failure(tmp_path, template):
    first = episode(tmp_path, 1)
    second = episode(tmp_path, 2, target="red mug", destination="right plate")
    failures = [episode(tmp_path, number, success=False, retry=True) for number in (3, 4)]

    result = compile_skill_candidate([first, second, *failures], template=template)

    assert result["status"] == "candidate"
    assert result["candidate_id"]
    assert sorted((item["target"], item["destination"]) for item in result["bindings"]) == [
        ("red mug", "right plate"),
        ("white mug", "left plate"),
    ]
    assert result["manifest"]["retry_empty_grasp"] is False
    branch = result["recovery"]["empty_grasp"]
    assert branch["action"] == "native_handoff"
    assert branch["max_retries"] == 0
    assert set(branch["source_episode_ids"]) == {f"{number:032x}" for number in (3, 4)}
    assert result["workflow"] and result["validation_cases"]
    assert result["validation_status"] == "pending"
    assert len(result["evidence"]) == 4
    proof = next(item for item in result["evidence"] if item["episode_id"] == f"{1:032x}")
    assert proof["keyframes"] == [10, 11, 14]
    assert proof["contact_control_step"] == 10
    assert proof["placement_control_step"] == 13
    assert proof["file_sha256"] == {
        name: hashlib.sha256((first / name).read_bytes()).hexdigest()
        for name in (
            "eval_metadata.json", "rewrites.jsonl", "executed_controls.jsonl", "camera_frames.jsonl",
        )
    }
    reversed_result = compile_skill_candidate([*reversed(failures), second, first], template=template)
    assert reversed_result["candidate_id"] == result["candidate_id"]


@pytest.mark.parametrize(
    "second",
    [None, {"initial_state": 1}, {"held_target": False}, {"final_satisfied": False}],
)
def test_insufficient_independent_success_returns_no_change(tmp_path, template, second):
    examples = [episode(tmp_path, 1)]
    if second is not None:
        examples.append(episode(tmp_path, 2, **second))

    result = compile_skill_candidate(examples, template=template)

    assert result["status"] == "no_change"
    assert result["reason"]
    assert "manifest" not in result


def test_duplicate_failure_cannot_trigger_native_handoff(tmp_path, template):
    first = episode(tmp_path, 1)
    second = episode(tmp_path, 2, target="red mug", destination="right plate")
    repeated_path = episode(tmp_path, 3, success=False, retry=True)

    result = compile_skill_candidate([first, repeated_path, second, repeated_path], template=template)

    assert result["status"] == "candidate"
    assert len(result["evidence"]) == 3
    assert result["manifest"]["retry_empty_grasp"] is True
    assert result["recovery"]["empty_grasp"]["action"] == "retry_once"
    assert result["recovery"]["empty_grasp"]["max_retries"] == 1


def test_unexecuted_retry_cannot_change_recovery_or_workflow(tmp_path, template):
    first = episode(tmp_path, 1)
    second = episode(tmp_path, 2, target="red mug", destination="right plate")
    observed = episode(tmp_path, 3, success=False, retry=True)
    dropped = episode(tmp_path, 4, success=False)
    path = dropped / "rewrites.jsonl"
    events = read_jsonl(path)
    trace_id = f"{4:032x}"
    ghost = {
        "trace_episode_id": trace_id, "trace_request_id": 2,
        "sim_step": 14,
    }
    events.extend([
        {
            **ghost, "trace_event_seq": len(events) + 1,
            "type": "skill_retry", "reason": "empty_grasp",
        },
        {
            **ghost, "trace_event_seq": len(events) + 2,
            "type": "trace_dispatch", "trace_plan_id": 1, "instruction": "unexecuted retry",
            "action_source": "vla", "chunk_length": 2,
        },
    ])
    write_jsonl(path, events)

    result = compile_skill_candidate([first, second, observed, dropped], template=template)

    assert result["status"] == "candidate"
    assert result["recovery"]["empty_grasp"]["max_retries"] == 1
    proof = next(item for item in result["evidence"] if item["episode_id"] == trace_id)
    assert proof["discarded_unexecuted_dispatches"] == 1
    assert proof["empty_grasp_retry_steps"] == []
    assert [segment["instruction"] for segment in proof["dispatch_segments"]] == ["pick the white mug"]


@pytest.mark.parametrize(
    ("filename", "row", "key", "value"),
    [
        ("rewrites.jsonl", 1, "trace_request_id", 99),
        ("rewrites.jsonl", 1, "sim_step", 11),
        ("executed_controls.jsonl", 0, "trace_request_id", 99),
        ("executed_controls.jsonl", 0, "trace_episode_id", "f" * 32),
        ("executed_controls.jsonl", 1, "chunk_action_index", 0),
        ("executed_controls.jsonl", 1, "action", [0.0] * 6),
        ("executed_controls.jsonl", 1, "action", [0.0] * 6 + [float("nan")]),
        ("camera_frames.jsonl", -1, "observation_phase", "pre_action"),
        ("camera_frames.jsonl", 1, "frame_index", 0),
    ],
)
def test_rejects_malformed_control_and_frame_links(tmp_path, template, filename, row, key, value):
    directory = episode(tmp_path, 1)
    path = directory / filename
    rows = read_jsonl(path)
    rows[row][key] = value
    write_jsonl(path, rows)

    with pytest.raises(ValueError):
        compile_skill_candidate([directory], template=template)


@pytest.mark.parametrize(("phase", "before_policy"), [("invented", True), ("settling", False)])
def test_rejects_nonpolicy_controls_outside_settling_prefix(tmp_path, template, phase, before_policy):
    directory = episode(tmp_path, 1)
    path = directory / "executed_controls.jsonl"
    rows = read_jsonl(path)
    rows.insert(0 if before_policy else len(rows), {
        "sim_step": 9 if before_policy else 14, "control_phase": phase, "action": [0.0] * 7,
    })
    write_jsonl(path, rows)

    with pytest.raises(ValueError):
        compile_skill_candidate([directory], template=template)


@pytest.mark.parametrize("contradiction", [None, "contact", "placement", "final"])
def test_raw_evaluator_steps_corroborate_physics_summary(tmp_path, template, contradiction):
    directory = episode(tmp_path, 1)
    path = directory / "eval_metadata.json"
    metadata = json.loads(path.read_text(encoding="utf-8"))
    goal, = metadata["independent_physics"]["goals"]
    goal["first_satisfied_step"] = 12
    target = goal["target_object"]
    steps = [
        {
            "step": step,
            "goals": [["on", target, goal["target_destination"]]],
            "instruction": "pick the white mug" if step < 12 else metadata["task_description"],
            "satisfied": [step == 13], "relative": [None], "held": [step in (11, 12)],
            "after": [step >= 12], "held_after": [step in (10, 11)],
            "grasped_objects_after": [target] if step in (10, 11) else [],
        }
        for step in range(10, 14)
    ]
    metadata["executed_steps"] = steps
    if contradiction == "contact":
        steps[0]["grasped_objects_after"] = []
        steps[0]["held_after"] = [False]
    elif contradiction == "placement":
        goal["first_satisfied_step"] = 11
    elif contradiction == "final":
        steps[-1]["after"] = [False]
    write_json(path, metadata)

    if contradiction is not None:
        with pytest.raises(ValueError):
            compile_skill_candidate([directory], template=template)
    else:
        result = compile_skill_candidate([directory], template=template)
        proof, = result["evidence"]
        assert proof["contact_control_step"] == 10
        assert proof["placement_control_step"] == 12


def test_interrupted_trace_is_not_a_failed_episode(tmp_path, template):
    directory = episode(tmp_path, 1)
    path = directory / "eval_metadata.json"
    metadata = json.loads(path.read_text(encoding="utf-8"))
    metadata["linked_trace"]["status"] = "interrupted"
    metadata["success"] = None
    write_json(path, metadata)

    with pytest.raises(ValueError):
        compile_skill_candidate([directory], template=template)
