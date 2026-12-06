# SPDX-License-Identifier: Apache-2.0

from vlm_orchestrator.failure_handlers.vlm import (
    _ACTION_SETS,
    _build_system_prompt,
    _parse_vlm_detection,
)


def test_robocasa_prompt_and_parser_agree_on_tools():
    actions = _ACTION_SETS["robocasa_tools"]
    prompt = _build_system_prompt(actions)
    for tool in ("inspect_right", "release_gripper"):
        assert f'"{tool}"' in prompt
        raw = f'{{"status":"failure","action":"{tool}","reason":"wrong object"}}'
        assert _parse_vlm_detection(raw, actions).action == tool
        assert _parse_vlm_detection(raw, _ACTION_SETS["replan"]).action == "continue"
