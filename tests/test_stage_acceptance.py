# SPDX-License-Identifier: Apache-2.0

import pytest

from scripts.rsi_skill_ab_prompt import evaluate_prompt_pair
from vlm_orchestrator.skills.stage_acceptance import (
    RECOVERY_VIEW_TOOL,
    audit_recovery_views,
    audit_stage_transition,
)


@pytest.mark.parametrize("proof", [True, False, None])
def test_task23_uses_state_before_the_first_top_open_control(proof):
    audit = audit_stage_transition({
        "task_id": 23, "task_description": "close the bottom drawer of the cabinet and open the top drawer",
        "executed_steps": [{
            "step": 25, "instruction": "Open the top drawer", "goals": [["close", "white_cabinet_1_bottom_region"]],
            "satisfied": [proof], "after": [True],
        }],
    })
    assert audit["first_entry_step"] == 25
    assert audit["status"] == {True: "passed", False: "rejected", None: "unverified"}[proof]


@pytest.mark.parametrize(("executed", "parent_success", "physical", "passed"), [
    (True, False, "passed", True), (False, False, "passed", False),
    (True, True, "passed", False), (True, False, "rejected", False),
])
def test_prompt_gate_requires_executed_receipt_and_observed_repair(executed, parent_success, physical, passed):
    receipt = {"target": "monitor_prompt", "appendix_sha256": "digest"}
    pair = {
        "parent": {"episode_id": "parent", "success": parent_success},
        "candidate": {"episode_id": "candidate", "success": True, "prompt_applications": [receipt],
                      "executed_prompt_applications": [receipt] if executed else [],
                      "stage_acceptance": {"status": physical}},
    }
    assert evaluate_prompt_pair(pair, "monitor_prompt", "digest")["passed"] is passed


def test_recovery_view_receipt_requires_matching_evaluator_capture():
    frames = {"sideview": "image-hash"}
    events = [
        {"type": "recovery_tool_requested", "tool_id": RECOVERY_VIEW_TOOL, "invocation_id": 2},
        {"type": "recovery_tool_result", "tool_id": RECOVERY_VIEW_TOOL, "invocation_id": 2,
         "status": "captured", "sim_step": 35, "frame_sha256": frames},
    ]
    record = {"invocation_id": 2, "step": 35, "frame_sha256": frames}
    assert audit_recovery_views(events, {"recovery_views": [record]})["used"][0]["step"] == 35
    with pytest.raises(ValueError, match="do not match"):
        audit_recovery_views(events, {"recovery_views": [record | {"step": 40}]})
