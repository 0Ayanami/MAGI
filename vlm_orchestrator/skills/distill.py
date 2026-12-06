# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build a staged LIBERO skill candidate from completed linked traces."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from dataclasses import asdict
from pathlib import Path

from .libero_pick_place import PickPlaceSkill, parse_pick_place_instruction

_METADATA = "eval_metadata.json"
_EVENTS = "rewrites.jsonl"
_CONTROLS = "executed_controls.jsonl"
_FRAMES = "camera_frames.jsonl"


def _json_lines(raw: bytes) -> list[dict]:
    return [json.loads(line) for line in raw.splitlines()]


def _executed_controls(
    trace_id: str, controls: list[dict], events: list[dict], frames: list[dict], expected_actions: int, action_dim: int,
) -> tuple[list[dict], dict[int, dict]]:
    plans: dict[int, tuple[int, int]] = {}
    dispatches: dict[int, dict] = {}
    for event in events:
        kind = event["type"]
        if kind not in {"trace_plan", "trace_dispatch"}:
            continue
        if event["trace_episode_id"] != trace_id:
            raise ValueError("Proxy plan or dispatch has a different episode ID")
        plan_id = event["trace_plan_id"]
        request = event["trace_request_id"]
        step = event["sim_step"]
        if type(plan_id) is not int or type(request) is not int or request < 0 or type(step) is not int or step < 0:
            raise ValueError("Invalid request ID or simulator step")
        if kind == "trace_plan":
            if plan_id in plans:
                raise ValueError("Invalid or duplicate trace plan")
            plans[plan_id] = request, step
            continue
        plan = plans.get(plan_id)
        if (
            request in dispatches or plan is None or request < plan[0] or step < plan[1]
            or type(event["chunk_length"]) is not int
            or event["chunk_length"] <= 0 or not isinstance(event["instruction"], str)
            or not isinstance(event["action_source"], str)
        ):
            raise ValueError("Trace dispatch is invalid or lacks a preceding plan")
        dispatches[request] = event

    policy = [row for row in controls if row["control_phase"] == "policy"]
    if not policy or len(policy) != expected_actions:
        raise ValueError("Policy control count disagrees with evaluator metadata")
    first = policy[0]["sim_step"]
    if type(first) is not int or first < 0:
        raise ValueError("Invalid first policy step")
    settling = controls[:len(controls) - len(policy)]
    if (
        any(row["control_phase"] != "settling" for row in settling)
        or [row["sim_step"] for row in settling] != list(range(first - len(settling), first))
        or len(settling) > first
    ):
        raise ValueError("Unexpected control phase or out-of-order settling")
    last = first + len(policy)
    if (
        len(frames) != len(policy) + 1
        or [row["sim_step"] for row in frames] != list(range(first, last + 1))
        or [row["frame_index"] for row in frames] != list(range(len(frames)))
        or frames[-1]["observation_phase"] != "endpoint"
        or any(row["observation_phase"] != "pre_action" for row in frames[:-1])
    ):
        raise ValueError("Frames do not align with policy controls and the terminal frame")

    offsets: dict[int, int] = {}
    for step, row, post_frame in zip(range(first, last), policy, frames[1:], strict=True):
        request = row["trace_request_id"]
        dispatch = dispatches.get(request)
        offset = row["chunk_action_index"]
        action = row["action"]
        if (
            row["trace_episode_id"] != trace_id or type(request) is not int or dispatch is None
            or type(offset) is not int or offset != offsets.get(request, 0)
            or offset >= dispatch["chunk_length"] or step != dispatch["sim_step"] + offset
            or row["sim_step"] != step
            or not isinstance(action, list) or len(action) != action_dim
            or any(type(value) not in (int, float) or not math.isfinite(value) for value in action)
            or ("observation_wall_time_s" in row and
                row["observation_wall_time_s"] != post_frame.get("observation_wall_time_s"))
        ):
            raise ValueError(f"Policy control at step {step} does not link to its dispatch")
        if dispatch["action_source"] == "release_gripper" and action != [0.0] * 6 + [-1.0]:
            raise ValueError(f"Release control at step {step} differs from the LIBERO open command")
        offsets[request] = offset + 1
    return policy, dispatches


def _physical_landmarks(metadata: dict, first: int, last: int) -> tuple[int, int] | None:
    """Find evaluator-only contact and placement checkpoints for one on-plate goal."""
    physics = metadata.get("independent_physics", {})
    goals = physics.get("goals", [])
    if len(goals) != 1:
        return None
    goal = goals[0]
    target = goal.get("target_object")
    placed = goal.get("first_satisfied_step")
    if (
        goal.get("predicate") != "on" or goal.get("final_satisfied") is not True
        or not target or type(placed) is not int or not first <= placed <= last
    ):
        return None
    contacts = [
        interval["first_step"] for interval in physics.get("held_intervals", [])
        if interval.get("object") == target and type(interval.get("first_step")) is int
        and type(interval.get("last_step")) is int
        and first <= interval["first_step"] <= interval["last_step"] <= last
        and interval["first_step"] < placed
    ]
    if not contacts:
        return None
    contact = max(contacts)
    postconditions = metadata.get("executed_steps")
    if postconditions is not None:
        by_step = {row["step"]: row for row in postconditions}
        if (
            target not in by_step.get(contact, {}).get("grasped_objects_after", [])
            or by_step.get(placed, {}).get("after") != [True]
            or by_step.get(last, {}).get("after") != [True]
        ):
            raise ValueError("Independent physics summary disagrees with per-action evidence")
    return contact, placed


def read_linked_episode(
    directory: Path, *, supported_action_dims: tuple[int, ...] = (7,),
) -> tuple[dict, dict, list[dict], set[int]]:
    """Read one archive and verify that its planned actions were applied."""
    try:
        files = {name: (directory / name).read_bytes() for name in (_METADATA, _EVENTS, _CONTROLS, _FRAMES)}
        metadata = json.loads(files[_METADATA])
        linked = metadata["linked_trace"]
        trace_id = linked["trace_episode_id"]
        action_dim = linked.get("action_dim", 7)
        initial = metadata["initial_state_sha256"]
        if (
            type(linked["schema_version"]) is not int
            or linked["schema_version"] != 1 or linked["status"] != "completed"
            or type(action_dim) is not int or action_dim not in supported_action_dims
            or not isinstance(trace_id, str) or not trace_id
            or type(metadata["success"]) is not bool or type(metadata["action_steps"]) is not int
            or metadata.get("infrastructure_error") is not None
            or not isinstance(initial, str) or re.fullmatch("[0-9a-f]{64}", initial) is None
        ):
            raise ValueError("Expected a completed linked LIBERO episode with an independent result")

        events = _json_lines(files[_EVENTS])
        frames = _json_lines(files[_FRAMES])
        controls, dispatches = _executed_controls(
            trace_id, _json_lines(files[_CONTROLS]), events, frames, metadata["action_steps"], action_dim,
        )
        used = {row["trace_request_id"] for row in controls}
        boundaries = []
        for row in controls:
            dispatch = dispatches[row["trace_request_id"]]
            descriptor = (dispatch["instruction"], dispatch["action_source"], dispatch["trace_plan_id"])
            if not boundaries or descriptor != tuple(boundaries[-1][key] for key in ("instruction", "source", "plan_id")):
                boundaries.append({
                    "first_step": row["sim_step"], "last_step": row["sim_step"],
                    "instruction": descriptor[0], "source": descriptor[1], "plan_id": descriptor[2],
                })
            else:
                boundaries[-1]["last_step"] = row["sim_step"]

        recovery_events = []
        for event in events:
            if event.get("type") not in {"skill_retry", "skill_fallback"}:
                continue
            request = event.get("trace_request_id")
            if (
                event.get("trace_episode_id") == trace_id and request in used
                and event.get("sim_step") == dispatches[request]["sim_step"]
            ):
                recovery_events.append({
                    "type": event["type"], "reason": event["reason"],
                    "sim_step": event["sim_step"], "trace_request_id": request,
                })

        retries = [
            event["sim_step"] for event in recovery_events
            if event["type"] == "skill_retry" and event["reason"] == "empty_grasp"
        ]
        first, last = controls[0]["sim_step"], controls[-1]["sim_step"]
        binding = parse_pick_place_instruction(metadata["task_description"])
        if binding and not (binding[0].split()[-1] == "mug" and binding[1].split()[-1] == "plate"):
            binding = None
        landmarks = None
        if binding and metadata["success"] and all(segment["source"] == "vla" for segment in boundaries):
            landmarks = _physical_landmarks(metadata, first, last)
        contact, placement = landmarks if landmarks is not None else (None, None)
        keyframes = {first, last + 1, *(event["sim_step"] for event in recovery_events)}
        if landmarks is not None:
            keyframes.update((contact + 1, placement + 1))
        evidence = {
            "episode_id": trace_id, "task_id": metadata["task_id"], "success": metadata["success"],
            "initial_state_sha256": initial, "binding": binding,
            "episode_dir": str(directory.resolve()), "policy_controls": len(controls),
            "file_sha256": {name: hashlib.sha256(raw).hexdigest() for name, raw in files.items()},
            "dispatch_segments": boundaries, "discarded_unexecuted_dispatches": len(dispatches) - len(used),
            "keyframes": sorted(keyframes), "empty_grasp_retry_steps": retries,
            "recovery_events": recovery_events,
            "contact_control_step": contact, "placement_control_step": placement,
            "observed_grasp_steps": contact - first + 1 if contact is not None else None,
            "observed_place_steps": placement - contact if placement is not None else None,
        }
        return evidence, metadata, events, used
    except (OSError, KeyError, IndexError, TypeError, ValueError) as error:
        raise ValueError(f"{directory}: {error}") from error


def compile_skill_candidate(
    episode_dirs: list[Path], *, template: PickPlaceSkill,
) -> dict:
    """Compile exact demonstrated bindings and evidence for held-in validation."""
    unique = {}
    for directory in episode_dirs:
        row, _, _, _ = read_linked_episode(Path(directory))
        prior = unique.setdefault(row["episode_id"], row)
        if row["file_sha256"] != prior["file_sha256"]:
            raise ValueError(f'Conflicting archives for episode {row["episode_id"]}')
    evidence = [unique[episode_id] for episode_id in sorted(unique)]
    successes = []
    for row in evidence:
        if row["binding"] is None:
            eligibility = "outside_skill_family"
        elif not row["success"]:
            eligibility = "failed"
        elif row["contact_control_step"] is None:
            eligibility = "missing_physical_landmarks"
        elif row["observed_grasp_steps"] > template.grasp_steps or row["observed_place_steps"] > template.place_steps:
            eligibility = "outside_template_budgets"
        else:
            eligibility = "positive"
            successes.append(row)
        row["eligibility"] = eligibility
    parent = {
        "skill_id": template.skill_id, **asdict(template),
        "targets": list(template.targets), "destinations": list(template.destinations),
    }
    result = {"schema_version": 1, "template": parent, "evidence": evidence}
    if len({row["initial_state_sha256"] for row in successes}) < 2:
        return result | {"status": "no_change", "reason": "insufficient_independent_successes"}

    pairs = sorted({row["binding"] for row in successes})
    failures = [
        row for row in evidence if row["binding"] and not row["success"] and row["empty_grasp_retry_steps"]
    ]
    retry_successes = [row for row in successes if row["empty_grasp_retry_steps"]]
    # Repeated ineffective retries can motivate a gated handoff candidate.
    # This observation does not establish that an earlier handoff will repair the task.
    retry = template.retry_empty_grasp and (len(failures) < 2 or bool(retry_successes))
    manifest = {
        "skill_id": template.skill_id,
        "targets": sorted({target for target, _ in pairs}),
        "destinations": sorted({destination for _, destination in pairs}),
        "grasp_steps": template.grasp_steps, "place_steps": template.place_steps,
        "retry_empty_grasp": retry,
    }
    PickPlaceSkill.from_manifest(manifest)
    bindings = [{"target": target, "destination": destination} for target, destination in pairs]
    recovery = {"empty_grasp": {
        "action": "retry_once" if retry else "native_handoff",
        "max_retries": int(retry),
        "source_episode_ids": sorted({row["episode_id"] for row in failures + retry_successes}),
    }}
    payload = {
        "template": parent, "manifest": manifest, "bindings": bindings, "recovery": recovery,
        "source_hashes": [
            {"episode_id": row["episode_id"], "files": row["file_sha256"]} for row in evidence
        ],
    }
    fingerprint = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return result | {
        "status": "candidate", "reason": "independent_grasp_and_placement_evidence",
        "candidate_id": hashlib.sha256(fingerprint).hexdigest(),
        "manifest": manifest, "bindings": bindings, "recovery": recovery,
        "workflow": [
            {"phase": "grasp", "instruction": "pick the {target}", "assertion": "stable_contact_width_and_lift"},
            {"phase": "place", "instruction": "put the {target} on the {destination}",
             "assertion": "independent_environment_outcome"},
        ],
        "validation_cases": {
            "positive_episode_ids": [row["episode_id"] for row in successes],
            "recovery_episode_ids": [row["episode_id"] for row in failures],
        },
        "validation_status": "pending",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode", type=Path, action="append", required=True, help="Completed linked episode directory")
    parser.add_argument("--template", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New candidate JSON path")
    args = parser.parse_args()
    try:
        result = compile_skill_candidate(args.episode, template=PickPlaceSkill.load(args.template))
        contents = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as output:
            output.write(contents)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(result["status"], result.get("candidate_id", result["reason"]))


if __name__ == "__main__":
    main()
