
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import numpy as np

from vlm_orchestrator.failure_handlers.base import (
    ACTION_INSPECT_RECOVERY_VIEW,
    ACTION_RELEASE_GRIPPER,
    HandlerResult,
    STATUS_FAILURE,
    STATUS_IN_PROGRESS,
)
from vlm_orchestrator.failure_handlers.vlm import VLMFailureHandler
from vlm_orchestrator.proxy import _make_libero_release_chunk
from vlm_orchestrator.skills.stage_acceptance import RECOVERY_CAMERAS, audit_recovery_views, recovery_frame_hashes
from vlm_orchestrator.strategies.base import SessionState
from vlm_orchestrator.strategies.subgoal_base import SubgoalBaseStrategy


def test_inspection_bypasses_monitor_interval_and_logs_used_frames():
    calls = []
    image = np.zeros((256, 256, 3), dtype=np.uint8)
    views = {camera: image for camera in RECOVERY_CAMERAS}

    def respond(prompt, content):
        calls.append((prompt, content))
        return '{"status":"in_progress","action":"continue"}'

    def build(text, before, current, extras, **kwargs):
        return extras, kwargs["extra_labels"]

    handler = VLMFailureHandler(
        respond, build, lambda _: image, lambda _: [image],
        check_interval=40, recovery_mode="libero_tools", extra_labels=["Wrist"],
    )
    events = []
    state = SimpleNamespace(
        episode_step=20, infer_count=10, recovery_view_id=9, original_instruction="open drawer",
        subgoals=["check drawer"], current_subgoal_idx=0, initial_image=image,
        initial_extra_images=[image], libero_used_tools={ACTION_INSPECT_RECOVERY_VIEW},
        log=lambda row: events.append(dict(row, sim_step=20)),
    )
    handler.step({"__recovery_view": {"step": 20, "invocation_id": 9, "frames": views}}, state)

    assert state.recovery_view_id is None
    prompt, (images, labels) = calls[0]
    assert ACTION_INSPECT_RECOVERY_VIEW in prompt and ACTION_RELEASE_GRIPPER in prompt
    assert labels == ["Wrist", *(f"Requested LIBERO {camera}" for camera in views)]
    assert len(images) == 3
    result = events[0]
    used = audit_recovery_views(
        [dict(result, type="recovery_tool_requested"), result],
        {"recovery_views": [{"invocation_id": 9, "step": 20, "frame_sha256": recovery_frame_hashes(views)}]},
    )
    assert used["used"][0]["invocation_id"] == 9


def test_release_requires_failure_capability_and_budget():
    strategy = SimpleNamespace(_recovery_mode="libero_tools")
    state = SessionState()
    state.infer_count = 4
    action = HandlerResult(STATUS_IN_PROGRESS, ACTION_RELEASE_GRIPPER)
    request = SubgoalBaseStrategy._request_libero_tool
    request(strategy, {"__libero_tools": True}, state, action)
    assert state.libero_release_id is None
    action.status = STATUS_FAILURE
    request(strategy, {}, state, action)
    assert state.libero_release_id is None
    request(strategy, {"__libero_tools": True}, state, action)
    assert state.libero_release_id == 4 and state.flush_actions
    state.libero_release_id = None
    request(strategy, {"__libero_tools": True}, state, action)
    assert state.libero_release_id is None
    assert np.array_equal(_make_libero_release_chunk(), [[0, 0, 0, 0, 0, 0, -1]] * 5)
