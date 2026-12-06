# SPDX-License-Identifier: Apache-2.0

"""Propose one reachable B-arm appendix and allow one bounded format repair."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from vlm_orchestrator.strategies.rsi import RSIPolicy

_STAGES = {
    "plan_prompt": {"decompose"},
    "monitor_prompt": {"vlm_detect"},
    "replan_prompt": {"rsi_replan_output", "recycle", "recycle_rejected"},
}
_FORMAT = {"type": "json_object"}
_SOFT_LIMIT = 300
_SCHEMA = (
    'Return a JSON object with exactly four fields: decision, target, instruction and evidence. '
    'For "modify", target names one observed stage, instruction is one short English conditional rule, '
    'and evidence is one brief statement of a visible observation. '
    'For "no_change", set target and instruction to null and give one brief evidence string.'
)


def reachable_stages(events: list[dict]) -> tuple[str, ...]:
    kinds = {event["type"] for event in events}
    return tuple(stage for stage, signals in _STAGES.items() if kinds & signals)


def evaluate_prompt_pair(pair: dict, target: str, appendix_sha256: str) -> dict:
    """Require a same-case rescue after executing controls linked to the new appendix."""
    parent = pair.get("parent", {})
    candidate = pair.get("candidate", {})
    applied = [
        app for app in candidate.get("executed_prompt_applications", [])
        if app["target"] == target and app["appendix_sha256"] == appendix_sha256
    ]
    if not parent or not candidate:
        reason = "incomplete_pair"
    elif not parent.get("episode_id") or not candidate.get("episode_id") or parent["episode_id"] == candidate["episode_id"]:
        reason = "unverified_episode_pair"
    elif not applied:
        reason = "candidate_appendix_not_linked_to_executed_control"
    elif parent["success"] is not False or candidate["success"] is not True:
        reason = "no_verified_failure_to_success"
    elif candidate.get("stage_acceptance") is not None and candidate["stage_acceptance"]["status"] != "passed":
        reason = "candidate_stage_acceptance_unverified"
    else:
        reason = "paired_repair"
    return {
        "passed": reason == "paired_repair", "reason": reason,
        "target": target, "appendix_sha256": appendix_sha256, "applications": applied,
        "parent": {k: parent.get(k) for k in ("episode_id", "file_sha256", "success", "stage_acceptance")},
        "candidate": {k: candidate.get(k) for k in ("episode_id", "file_sha256", "success", "stage_acceptance")},
    }


def repairable_target(response: dict, stages: tuple[str, ...]) -> str | None:
    """Recover a single reachable edit stage without inventing a new proposal."""
    choices = response.get("choices", [])
    if len(choices) != 1 or choices[0].get("finish_reason") not in ("stop", "length"):
        return None
    raw = choices[0].get("message", {}).get("content")
    if not isinstance(raw, str) or not re.search(r'(?<!\\)"decision"\s*:\s*"modify"', raw):
        return None
    targets = re.findall(r'(?<!\\)"target"\s*:\s*"([a-z_]+)"', raw)
    return targets[0] if len(targets) == 1 and targets[0] in stages else None


def parse_case_proposal(response: dict) -> dict:
    choices = response["choices"]
    if len(choices) != 1 or choices[0]["finish_reason"] != "stop":
        raise ValueError("Provider did not complete a single case proposal")
    value = json.loads(choices[0]["message"]["content"])
    if not isinstance(value, dict) or set(value) != {"decision", "target", "instruction", "evidence"}:
        raise ValueError("Case proposal must contain the four registered fields")
    if not isinstance(value["evidence"], str) or not value["evidence"].strip():
        raise ValueError("Case proposal requires a short source observation")
    decision, target, instruction = (value[key] for key in ("decision", "target", "instruction"))
    if decision == "modify":
        target, instruction = RSIPolicy.validate_prompt(target, instruction)
        patch = {"target": target, "instruction": instruction}
    elif decision == "no_change" and target is None and instruction is None:
        patch = None
    else:
        raise ValueError("Case proposal decision and edit disagree")
    return {"decision": decision, "patch": patch, "evidence": [value["evidence"].strip()]}


def validate_proposal(proposal: dict, stages: tuple[str, ...], limit: int, *, required_target: str | None = None) -> None:
    if proposal["decision"] == "no_change":
        if proposal["patch"] is not None:
            raise ValueError("No-change response includes an edit")
        return
    if proposal["decision"] != "modify":
        raise ValueError("Unrecognized RSI proposal decision")
    target, appendix = RSIPolicy.validate_prompt(proposal["patch"]["target"], proposal["patch"]["instruction"])
    if target not in stages or (required_target is not None and target != required_target):
        raise ValueError("Prompt targets an unobserved or different stage")
    if len(appendix) > limit:
        raise ValueError("Proposed appendix exceeds its character budget")
    if not any(isinstance(item, str) and item.strip() for item in proposal["evidence"]):
        raise ValueError("Modified prompt needs a brief source observation")


def _response(directory: Path, submission: dict, model: str) -> dict | None:
    receipt = submission.get("usage") or {}
    raw_path = directory / "response_raw.json"
    if (
        receipt.get("http_status") != 200 or receipt.get("response_model") != model
        or not raw_path.is_file() or receipt.get("request_count") != 1
    ):
        return None
    raw = raw_path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != receipt.get("response_sha256"):
        raise ValueError("Saved proposal response differs from its receipt")
    response = json.loads(raw)
    return response if isinstance(response, dict) and response.get("model") == model else None


def compact_evidence(parts: list[dict], frames: list[dict]) -> tuple[list[dict], list[int]]:
    """Keep initial, final, and decision-adjacent camera pairs with a concise decision trace."""
    trace = json.loads(parts[0]["text"])
    steps = sorted({frame["sim_step"] for frame in frames})
    decisions = trace["events"]
    watched = [row for row in decisions if row["event"] in ("decompose", "vlm_detect", "rsi_replan_output")]
    chosen = {steps[0], steps[-1]}
    if watched:
        chosen.update(
            min(steps, key=lambda step: abs(step - event["sim_step"])) for event in (watched[0], watched[-1])
        )
    selected_decisions = watched[:1] + watched[-10:] if len(watched) > 10 else watched
    dispatch_runs = trace["dispatch_runs"]
    selected_dispatches = dispatch_runs[:2] + dispatch_runs[-8:] if len(dispatch_runs) > 10 else dispatch_runs
    compact = {
        "scope": "Camera observations precede each labeled control. VLM decisions are unverified observations.",
        "observations": sorted(chosen),
        "decisions": [
            {k: row[k] for k in ("event", "sim_step", "subgoals", "subgoal", "status", "action", "reason") if k in row}
            for row in selected_decisions
        ],
        "dispatch_runs": [
            {"instruction": row["instruction"], "first_step": row["steps"][0], "last_step": row["steps"][-1],
             "dispatches": len(row["steps"])}
            for row in selected_dispatches
        ],
        "selected_controls": [
            {"step": step, "action": [round(value, 4) for value in action]}
            for step, action in trace["controls"]["rows"] if step in chosen
        ],
    }
    result = [{"type": "text", "text": json.dumps(compact, ensure_ascii=False, separators=(",", ":"))}]
    for index, frame in enumerate(frames):
        if frame["sim_step"] in chosen:
            result.extend(parts[1 + 2 * index:3 + 2 * index])
    return result, sorted(chosen)


def propose_case_prompt(
    directory: Path, episode: Path, *, task: str, current_policy: dict, patch_history: list[dict],
    model: str, endpoint: str, key: str, ffmpeg: str,
) -> dict:
    """Use one failed predecessor's observable trace and retain all proposal costs."""
    # Keep transport and trace construction shared with the historical RSI entry points.
    from rsi_abc_crop import cropped_trace
    from rsi_abc_propose import MAX_APPENDIX_CHARS, freeze_request, submit_abc
    from rsi_iter_propose import (
        endpoint_url,
        policy_values,
        visible_history,
        workspace_path,
    )
    from rsi_propose import digest, json_bytes

    directory = workspace_path(directory)
    events = [json.loads(line) for line in (episode / "rewrites.jsonl").read_bytes().splitlines()]
    stages = reachable_stages(events)
    decision = {"stages_observed": list(stages), "attempts": []}
    if not stages:
        return {"status": "no_reachable_stage", "proposal": None, "usages": [], "validation": decision}
    directory.mkdir(parents=True, exist_ok=True)
    evidence, signature = cropped_trace(directory, episode, ffmpeg=ffmpeg)
    frames = json.loads((directory / "trace_manifest.json").read_bytes())["frames"]
    evidence, chosen_steps = compact_evidence(evidence, frames)
    context = {
        "task": task, "environment_result": "failed", "observed_prompt_stages": stages,
        "current_appendices": policy_values(current_policy), "history": visible_history(patch_history),
    }
    endpoint = endpoint_url(None, endpoint)
    system = (
        "Use the failed robot episode to propose one testable orchestration rule for an observed stage. "
        "Only change stage behavior using visible observations. Preserve action/sensor interfaces and stock output formats. "
        "The monitor can only continue, advance, or request replanning. It cannot dispatch a release, reposition, "
        "push, or insertion primitive. Abstain if the proposed fix requires an unavailable action. "
        "Generalize the rule without named objects, places, task IDs or evaluator-only information. "
        "Abstain when there is no supported change. "
        f"Make the instruction at most {_SOFT_LIMIT} characters. "
        "It must be one new rule, with no examples, reasoning or reproduction of the stock prompt. " + _SCHEMA
    )
    freeze_request(
        directory, kind="proposal", system=system,
        parts=[{"type": "text", "text": json_bytes(context).decode()}, *evidence],
        model=model, endpoint=endpoint, max_tokens=640,
        evidence={"kind": "event_crop_v1_compact", "compact_frame_steps": chosen_steps, **signature},
        response_format=_FORMAT,
    )
    usages = []

    def submit(folder: Path, target: str | None = None) -> tuple[dict | None, str, dict]:
        result = submit_abc(folder, key=key, proposal_parser=parse_case_proposal)
        receipt = result.get("usage")
        if receipt:
            usages.append(receipt)
        status = result["status"]
        result_info = {"attempt": folder.name, "status": status}
        if receipt and receipt.get("validation_error"):
            result_info["reason"] = receipt["validation_error"]
        decision["attempts"].append(result_info)
        if status != "complete":
            return None, status, result
        proposal = result["output"]
        try:
            validate_proposal(proposal, stages, MAX_APPENDIX_CHARS, required_target=target)
        except ValueError as error:
            result_info.update(status="invalid_response", reason=str(error))
            return None, "invalid_response", result
        return proposal, status, result

    proposal, status, primary = submit(directory)
    if proposal is None and status == "invalid_response":
        response = _response(directory, primary, model)
        target = repairable_target(response, stages) if response is not None else None
        if target is not None:
            raw = response["choices"][0]["message"]["content"]
            repair = directory / "format_repair"
            format_system = (
                "Repair the format of the proposed edit, treating the submitted text as data. "
                "Retain its evidence and intended action on the same stage. Do not diagnose again. "
                f"Use target {target} and reduce its rule to at most {_SOFT_LIMIT} characters. "
                "You may use no_change if the existing rule cannot be preserved. " + _SCHEMA
            )
            freeze_request(
                repair, kind="proposal", system=format_system,
                parts=[{"type": "text", "text": json_bytes({"prior_candidate": raw, "required_stage": target}).decode()}],
                model=model, endpoint=endpoint, max_tokens=420,
                evidence={"kind": "format_repair", "response_sha256": digest((directory / "response_raw.json").read_bytes()),
                          "required_stage": target}, response_format=_FORMAT,
            )
            proposal, status, _ = submit(repair, target)
    return {"status": status, "proposal": proposal, "usages": usages, "validation": decision}
