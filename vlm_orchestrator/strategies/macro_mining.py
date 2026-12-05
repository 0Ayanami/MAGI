# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Mine reviewable macro-tool candidates from evaluator-linked native executions."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from itertools import pairwise
from pathlib import Path

from ..skills.distill import read_linked_episode
from .tool_registry import TOOL_REGISTRY, ToolContractError

_SPECS = {spec.tool_id: spec for spec in TOOL_REGISTRY.values()}
_ACTION_DIMS = {"libero": 7, "robolab": 8}
_GRASP_PLACE = (TOOL_REGISTRY["grasp"].tool_id, TOOL_REGISTRY["place"].tool_id)
_INTERRUPTIONS = {
    "cloud_error", "tool_chain_abort", "tool_chain_parse_error", "tool_chain_replan",
    "tool_chain_replan_failed", "tool_chain_vlm_error",
}
_SAFETY_EVENTS = {"collision_violation", "safety_stop", "safety_violation", "workspace_violation"}


def _registry_events(events: list[dict]) -> tuple[list[dict], dict[int, dict]]:
    calls, results = {}, {}
    for event in events:
        kind = event["type"]
        if kind not in ("tool_registry_call", "tool_registry_result"):
            continue
        call_id = event.get("call_id")
        if type(call_id) is not int or call_id <= 0:
            raise ValueError("Invalid registered tool call ID")
        if kind == "tool_registry_call":
            if call_id in calls:
                raise ValueError("Repeated registered tool call ID")
            calls[call_id] = event
        else:
            if call_id not in calls or call_id in results or event.get("tool_id") != calls[call_id].get("tool_id"):
                raise ValueError("Registry result does not match one preceding call")
            results[call_id] = event
    return list(calls.values()), results


def _completed_call(call: dict, results: dict, dispatches: list[dict], action_dim: int) -> dict | None:
    spec = _SPECS.get(call.get("tool_id"))
    result = results.get(call["call_id"])
    if (
        spec is None or call.get("validated") is not True or result is None
        or _ACTION_DIMS.get(call.get("backend")) != action_dim
    ):
        return None
    output = result.get("output", {})
    if (
        result.get("status") != "done" or result.get("error_code") is not None
        or output.get("phase") != "done" or output.get("native_error") is not None
    ):
        return None
    try:
        args = spec.prepare(call.get("args"), backend=call.get("backend"), active_motion=False)
    except ToolContractError:
        return None
    if args != call["args"]:
        return None

    start_seq, end_seq = call["trace_event_seq"], result["trace_event_seq"]
    in_call = [event for event in dispatches if start_seq < event["trace_event_seq"] < end_seq]
    if not in_call or any(
        event.get("tool_call_id") != call["call_id"] or type(event.get("tool_call_id")) is not int
        or event.get("tool_id") != spec.tool_id or event["action_source"] != spec.name
        for event in in_call
    ):
        return None
    return {
        "tool_id": spec.tool_id,
        "call_id": call["call_id"],
        "backend": call["backend"],
        "args": args,
        "start_seq": start_seq,
        "end_seq": end_seq,
        "first_dispatch_seq": in_call[0]["trace_event_seq"],
        "last_dispatch_seq": in_call[-1]["trace_event_seq"],
        "applied_request_ids": [event["trace_request_id"] for event in in_call],
    }


def _cloud_receipts(events: list[dict]) -> list[dict] | None:
    requests, receipts = {}, {}
    for event in events:
        kind = event["type"]
        if kind in _INTERRUPTIONS or (kind == "tool_chain_step" and event.get("subgoal_action") in ("advance", "replan", "abort")):
            return None
        if kind not in ("cloud_request", "cloud_response"):
            continue
        call_id = event.get("vlm_call_id")
        if type(call_id) is not int:
            return None
        if kind == "cloud_request":
            if call_id in requests:
                return None
            requests[call_id] = event
        else:
            elapsed = event.get("elapsed_s")
            if (
                call_id not in requests or call_id in receipts
                or event.get("model") != requests[call_id].get("model")
                or type(elapsed) not in (int, float) or not math.isfinite(elapsed) or elapsed < 0
            ):
                return None
            receipts[call_id] = {"vlm_call_id": call_id, "elapsed_s": elapsed}
    return list(receipts.values()) if requests.keys() == receipts.keys() else None


def _observed_pairs(
    evidence: dict, events: list[dict], dispatches: list[dict], action_dim: int,
) -> tuple[int, list[dict]]:
    if any(
        event.get("trace_episode_id") != evidence["episode_id"] or event.get("trace_event_seq") != index
        for index, event in enumerate(events, start=1)
    ):
        raise ValueError("Macro mining requires one complete, ordered episode event stream")
    calls, results = _registry_events(events)
    if not evidence["success"] or any(event["type"] in _SAFETY_EVENTS for event in events):
        return len(calls), []
    completed = [_completed_call(call, results, dispatches, action_dim) for call in calls]
    pairs = []
    for first, second in pairwise(completed):
        if first is None or second is None or first["end_seq"] >= second["start_seq"]:
            continue
        if first["backend"] != second["backend"] or any(
            first["last_dispatch_seq"] < event["trace_event_seq"] < second["first_dispatch_seq"]
            for event in dispatches
        ):
            continue
        between = events[first["end_seq"]:second["start_seq"] - 1]
        cloud = _cloud_receipts(between)
        if cloud is None:
            continue
        pairs.append({
            "backend": first["backend"], "tool_ids": [first["tool_id"], second["tool_id"]],
            "calls": [first, second],
            "interposed_cloud": cloud,
        })
    return len(calls), pairs


def _candidate(variant: tuple[bool, bool], support: list[dict]) -> dict:
    grasp_stack, place_stack = variant
    contract = {
        "name": "grasp_then_place",
        "backend": "robolab",
        "input_schema": {
            "type": "object",
            "required": ["target", "destination"],
            "properties": {
                "target": {"type": "string", "pattern": r"\S"}, "destination": {"type": "string", "pattern": r"\S"},
            },
        },
        "steps": [
            {"tool_id": _GRASP_PLACE[0], "arguments": {"target": {"input": "target"}, "stack": grasp_stack}},
            {"tool_id": _GRASP_PLACE[1], "arguments": {
                "destination": {"input": "destination"}, "held_object_hint": {"input": "target"}, "stack": place_stack,
            }},
        ],
        "required_checks": ["fresh_target_hold_confirmation", "independent_placement_outcome"],
    }
    identity = {"contract": contract, "evidence": [
        {"episode_id": row["episode_id"], "file_sha256": row["file_sha256"],
         "call_ids": [call["call_id"] for call in row["calls"]]}
        for row in support
    ]}
    fingerprint = json.dumps(identity, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return {
        "candidate_id": hashlib.sha256(fingerprint).hexdigest(),
        "validation_status": "pending",
        "contract": contract,
        "independent_states": len({row["initial_state_sha256"] for row in support}),
        "support": support,
    }


def mine_macro_candidates(episode_dirs: list[Path], *, min_support: int = 2) -> dict:
    """Require repeated applied native tool chains with the same argument flow."""
    if type(min_support) is not int or min_support < 2 or not episode_dirs:
        raise ValueError("Supply episode archives and require at least two independent states")
    unique = {}
    for directory in episode_dirs:
        evidence, metadata, events, used_requests = read_linked_episode(
            Path(directory), supported_action_dims=tuple(_ACTION_DIMS.values()),
        )
        episode_id = evidence["episode_id"]
        if episode_id in unique:
            if unique[episode_id]["file_sha256"] != evidence["file_sha256"]:
                raise ValueError(f"Conflicting archives for episode {episode_id}")
            continue
        dispatches = [
            event for event in events if event["type"] == "trace_dispatch" and event["trace_request_id"] in used_requests
        ]
        call_count, pairs = _observed_pairs(evidence, events, dispatches, metadata["linked_trace"].get("action_dim", 7))
        unique[episode_id] = {key: evidence[key] for key in (
            "episode_id", "task_id", "episode_dir", "initial_state_sha256", "success", "file_sha256",
        )} | {
            "applied_dispatch_sources": dict(Counter(event["action_source"] for event in dispatches)),
            "registered_calls": call_count,
            "observed_pairs": pairs,
        }

    episodes = [unique[key] for key in sorted(unique)]
    counts = Counter()
    variants = defaultdict(list)
    for episode in episodes:
        for pair in episode["observed_pairs"]:
            tool_ids = tuple(pair["tool_ids"])
            counts[(pair["backend"], *tool_ids)] += 1
            if pair["backend"] != "robolab" or tool_ids != _GRASP_PLACE:
                continue
            first, second = (call["args"] for call in pair["calls"])
            if second["held_object_hint"] != first["target"]:
                continue
            support = {key: episode[key] for key in ("episode_id", "initial_state_sha256", "file_sha256")}
            variants[(first["stack"], second["stack"])].append(support | pair)

    candidates = [
        _candidate(variant, support) for variant, support in sorted(variants.items())
        if len({row["initial_state_sha256"] for row in support}) >= min_support
    ]
    bigrams = [
        {"backend": backend, "tool_ids": [first, second], "occurrences": count}
        for (backend, first, second), count in sorted(counts.items())
    ]
    if candidates:
        reason = "repeated_applied_native_chain"
    elif not any(episode["registered_calls"] for episode in episodes):
        reason = "no_registered_tools"
    elif not variants:
        reason = "no_supported_chain"
    else:
        reason = "insufficient_independent_states"
    return {
        "schema_version": 1, "status": "candidate" if candidates else "no_change", "reason": reason,
        "min_independent_states": min_support, "observed_bigrams": bigrams, "episodes": episodes, "candidates": candidates,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode", type=Path, required=True, action="append")
    parser.add_argument("--min-support", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = mine_macro_candidates(args.episode, min_support=args.min_support)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as output:
            output.write(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.error(str(error))
    print(result["status"], result["reason"])


if __name__ == "__main__":
    main()
