# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise macro proposals using evaluator-linked native tool controls."""

import json
import shutil

import pytest
from test_skill_distill import episode, read_jsonl, write_json, write_jsonl

from vlm_orchestrator.strategies.macro_mining import mine_macro_candidates


def native_episode(
    root,
    number,
    *,
    target="white mug",
    destination="left plate",
    initial_state=None,
    backend="robolab",
    held_hint=None,
    grasp_stack=True,
    success=True,
    intervening_motion=False,
    unexecuted_place=False,
    failed_grasp=False,
    malformed_cloud=False,
    safety_stop=False,
):
    archive = episode(
        root, number, target=target, destination=destination, initial_state=initial_state, success=success,
    )
    if backend == "robolab":
        metadata_path = archive / "eval_metadata.json"
        metadata = json.loads(metadata_path.read_bytes())
        metadata["linked_trace"]["action_dim"] = 8
        write_json(metadata_path, metadata)
        controls_path = archive / "executed_controls.jsonl"
        controls = read_jsonl(controls_path)
        for row in controls:
            row["action"].append(0.0)
        write_jsonl(controls_path, controls)
    log_path = archive / "rewrites.jsonl"
    original = read_jsonl(log_path)
    trace_id = original[0]["trace_episode_id"]
    plan, = (row for row in original if row["type"] == "trace_plan")
    grasp, place = (row for row in original if row["type"] == "trace_dispatch")
    events = []

    def record(kind, step, request_id, **details):
        events.append({
            "type": kind, "sim_step": step, "trace_request_id": request_id, "trace_episode_id": trace_id,
            **details,
        })

    events.append(plan)
    record(
        "tool_registry_call", 10, 0, call_id=1, tool_id="grasp@1", validated=True, backend=backend,
        args={"target": target, "stack": grasp_stack},
    )
    events.append(grasp | {"action_source": "grasp", "tool_call_id": 1, "tool_id": "grasp@1"})

    place_request = 1
    if intervening_motion:
        controls_path = archive / "executed_controls.jsonl"
        controls = read_jsonl(controls_path)
        controls[1] |= {"trace_request_id": 1, "chunk_action_index": 0}
        for action in controls[2:]:
            action["trace_request_id"] = 2
        write_jsonl(controls_path, controls)
        events[-1]["chunk_length"] = 1
        place_request = 2

    record(
        "tool_registry_result", 11 if intervening_motion else 12, 1, call_id=1, tool_id="grasp@1",
        status="failed" if failed_grasp else "done",
        error_code="EXECUTION_FAILED" if failed_grasp else None,
        output={"phase": "failed" if failed_grasp else "done", "native_error": None},
    )
    if intervening_motion:
        events.append(grasp | {
            "trace_request_id": 1, "sim_step": 11, "chunk_length": 1, "action_source": "vla",
        })

    record("cloud_request", 12, place_request, vlm_call_id=70, model="qwen")
    record(
        "cloud_response", 12, place_request, vlm_call_id=71 if malformed_cloud else 70,
        model="qwen", served_model="qwen",
        elapsed_s=0.25, input_tokens=120, output_tokens=10, tokens=130,
    )
    record(
        "tool_registry_call", 12, place_request, call_id=2, tool_id="place@1", validated=True, backend=backend,
        args={"destination": destination, "stack": False, "held_object_hint": target if held_hint is None else held_hint},
    )
    linked_place = place | {"action_source": "place", "tool_call_id": 2, "tool_id": "place@1"}
    result_request = place_request + 1
    if unexecuted_place:
        events.extend([place, linked_place | {"sim_step": 14, "trace_request_id": place_request + 1}])
        result_request += 1
    else:
        events.append(linked_place | {"trace_request_id": place_request})
    record(
        "tool_registry_result", 14, result_request, call_id=2, tool_id="place@1",
        status="done", error_code=None, output={"phase": "done", "native_error": None},
    )
    if safety_stop:
        record("safety_stop", 14, result_request)
    for index, event in enumerate(events, start=1):
        event["trace_event_seq"] = index
    write_jsonl(log_path, events)
    return archive


def test_mines_repeated_native_handoff_across_distinct_bindings(tmp_path):
    first = native_episode(tmp_path, 1)
    second = native_episode(tmp_path, 2, target="red mug", destination="right plate")

    report = mine_macro_candidates([first, second])

    assert report["status"] == "candidate"
    candidate, = report["candidates"]
    assert candidate["validation_status"] == "pending"
    assert candidate["independent_states"] == 2
    assert candidate["contract"]["steps"] == [
        {"tool_id": "grasp@1", "arguments": {"target": {"input": "target"}, "stack": True}},
        {"tool_id": "place@1", "arguments": {
            "destination": {"input": "destination"}, "held_object_hint": {"input": "target"}, "stack": False,
        }},
    ]
    assert report["observed_bigrams"] == [
        {"backend": "robolab", "tool_ids": ["grasp@1", "place@1"], "occurrences": 2},
    ]
    for support in candidate["support"]:
        assert [call["applied_request_ids"] for call in support["calls"]] == [[0], [1]]
        assert support["interposed_cloud"] == [{"vlm_call_id": 70, "elapsed_s": 0.25}]
    assert len(report["episodes"]) == 2
    assert mine_macro_candidates([second, first, second])["candidates"] == report["candidates"]
    assert mine_macro_candidates([first, second], min_support=3)["status"] == "no_change"


@pytest.mark.parametrize("second", [
    {"backend": "libero"},
    {"initial_state": 1},
    {"held_hint": "unrelated mug"},
    {"grasp_stack": False},
    {"success": False},
    {"intervening_motion": True},
    {"unexecuted_place": True},
    {"failed_grasp": True},
    {"malformed_cloud": True},
    {"safety_stop": True},
])
def test_ineligible_trace_cannot_supply_independent_support(tmp_path, second):
    first = native_episode(tmp_path, 1)
    other = native_episode(tmp_path, 2, **second)

    report = mine_macro_candidates([first, other])

    assert report["status"] == "no_change"
    assert report["candidates"] == []


def test_dispatch_cannot_borrow_another_registered_call_id(tmp_path):
    first = native_episode(tmp_path, 1)
    second = native_episode(tmp_path, 2)
    log = second / "rewrites.jsonl"
    rows = read_jsonl(log)
    placed, = (row for row in rows if row["type"] == "trace_dispatch" and row["action_source"] == "place")
    placed["tool_call_id"] = 1
    write_jsonl(log, rows)

    assert mine_macro_candidates([first, second])["status"] == "no_change"


def test_stack_variants_get_separate_candidate_ids(tmp_path):
    archives = [native_episode(tmp_path, number, grasp_stack=number % 2 == 0) for number in range(1, 5)]

    report = mine_macro_candidates(archives)

    assert report["status"] == "candidate"
    assert len({item["candidate_id"] for item in report["candidates"]}) == 2
    assert {item["independent_states"] for item in report["candidates"]} == {2}
    assert {item["contract"]["steps"][0]["arguments"]["stack"] for item in report["candidates"]} == {False, True}


def test_vla_dispatches_do_not_count_as_native_tools(tmp_path):
    archives = [episode(tmp_path, number) for number in (1, 2)]

    report = mine_macro_candidates(archives)

    assert report["status"] == "no_change"
    assert report["candidates"] == []
    assert len(report["episodes"]) == 2


def test_conflicting_archives_for_one_episode_are_rejected(tmp_path):
    first = native_episode(tmp_path, 1)
    second = native_episode(tmp_path, 2)
    copy = tmp_path / "conflicting"
    shutil.copytree(first, copy)
    metadata_path = copy / "eval_metadata.json"
    metadata = json.loads(metadata_path.read_bytes())
    metadata["task_id"] = 999
    write_json(metadata_path, metadata)

    with pytest.raises(ValueError):
        mine_macro_candidates([first, second, copy])


def test_unlinked_control_cannot_be_compiled(tmp_path):
    first = native_episode(tmp_path, 1)
    second = native_episode(tmp_path, 2)
    controls_path = second / "executed_controls.jsonl"
    rows = read_jsonl(controls_path)
    rows[-1]["trace_request_id"] = 100
    write_jsonl(controls_path, rows)

    with pytest.raises(ValueError):
        mine_macro_candidates([first, second])
