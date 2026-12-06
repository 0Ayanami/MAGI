# SPDX-License-Identifier: Apache-2.0

"""Independent review of LIBERO stage transitions from the evaluator's before-action evidence."""

from __future__ import annotations

import re
from dataclasses import dataclass

from vlm_orchestrator.vlm import parse_json


@dataclass(frozen=True)
class StageContract:
    task: str
    action: re.Pattern[str]
    goal: tuple[str, ...]
    evidence: str


_CONTRACTS = {
    65: StageContract(
        "put the red mug on the left plate",
        re.compile(r"\b(?:put|place|set|lower|release)\b.*\b(?:mug|cup|plate)\b|\bopen\b.*\b(?:gripper|jaws)\b"),
        ("on", "red_coffee_mug_1", "plate_1"), "held",
    ),
    23: StageContract(
        "close the bottom drawer of the cabinet and open the top drawer",
        re.compile(r"\b(?:open|pull out)\b.*\b(?:top|upper) drawer\b"),
        ("close", "white_cabinet_1_bottom_region"), "satisfied",
    ),
}

_VISUAL_CHECKS = {
    65: "Are the jaws visibly holding the red mug? Check the object between the jaws, not a nearby red mug. "
        "Answer fail if a white mug, another object or empty jaws are visible. If occluded, answer unknown.",
    23: "Is the bottom drawer of the cabinet fully closed? Check that its front is flush with the cabinet "
        "frame with no visible opening. Ignore the other drawers. If the bottom drawer is obscured, answer unknown.",
}
STAGE_SYSTEM_PROMPT = (
    'Verify the condition using only the current camera images. Return one JSON object with exactly two fields. '
    'Use status "pass", "fail", or "unknown" and a short evidence string describing what is visible. '
    'Use "unknown" when the evidence is unclear. The intended instruction is not evidence of completion.'
)


def stage_task(instruction: str) -> int | None:
    task = instruction.strip().casefold().rstrip(".")
    return next((task_id for task_id, contract in _CONTRACTS.items() if contract.task == task), None)


def stage_question(task_id: int) -> str:
    return _VISUAL_CHECKS[task_id]


def parse_stage_verdict(response: str) -> tuple[str, str]:
    try:
        parsed = parse_json(response)
    except (TypeError, ValueError):
        parsed = None
    if (isinstance(parsed, dict) and set(parsed) == {"status", "evidence"}
            and parsed["status"] in ("pass", "fail", "unknown")
            and isinstance(parsed["evidence"], str) and parsed["evidence"].strip()):
        return parsed["status"], parsed["evidence"].strip()[:240]
    return "unknown", "invalid_verifier_response"


def audit_stage_transition(metadata: dict) -> dict | None:
    """Judge entry into a downstream phase using the camera tick's pre-action state.

    The BDDL observations remain with the evaluator. A late predicate or contact
    outcome cannot prove that an earlier dispatch was valid.
    """
    contract = _CONTRACTS.get(metadata.get("task_id"))
    if contract is None or metadata.get("task_description", "").strip().casefold().rstrip(".") != contract.task:
        return None
    audit = {"predicate": contract.evidence, "goal": list(contract.goal),
             "first_ready_step": None, "first_entry_step": None, "observed_objects": None, "status": "unreached"}
    previous = None
    for row in metadata.get("executed_steps", []):
        goals = [tuple(goal) for goal in row["goals"]]
        truth = row[contract.evidence][goals.index(contract.goal)] if contract.goal in goals else None
        if truth is True and audit["first_ready_step"] is None:
            audit["first_ready_step"] = row["step"]
        instruction = row.get("instruction")
        # Include a one-shot instruction that already asks for the next phase.
        if isinstance(instruction, str) and contract.action.search(instruction.casefold()):
            audit.update(first_entry_step=row["step"], entry_instruction=instruction)
            if previous and previous["step"] + 1 == row["step"] and contract.evidence == "held":
                audit["observed_objects"] = previous.get("grasped_objects_after")
            audit["status"] = "passed" if truth is True else "rejected" if truth is False else "unverified"
            break
        previous = row
    return audit
