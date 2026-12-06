# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the explicit LIBERO skill through the native subgoal strategy."""

from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from vlm_orchestrator.skills.libero_pick_place import PickPlaceSkill
from vlm_orchestrator.strategies.base import SessionState, StrategyContext
from vlm_orchestrator.strategies.subgoal import SubgoalConfig, SubgoalStrategy
from vlm_orchestrator.vlm import PassthroughVLM

MANIFEST = Path(__file__).resolve().parents[1] / "examples/libero/skills/pick_place_v1.json"
TASK = "put the white mug on the left plate"
GRASP = "pick the white mug"


@pytest.fixture
def make_strategy():
    def make(*, enabled=True, hitl=None, stages=False, observation_recovery=False):
        manifest = PickPlaceSkill.load(MANIFEST) if enabled else None
        initial = Mock()
        initial.process.side_effect = lambda obs, state: (obs, state)
        strategy = SubgoalStrategy(
            StrategyContext(vlm=PassthroughVLM()),
            SubgoalConfig(check_interval=5, skill_manifest=manifest, stage_acceptance=stages,
                          observation_recovery=observation_recovery),
            env_mode="libero",
            initial_strategy=initial,
            hitl_state=hitl,
        )

        def decompose(obs, state, prompt, image):
            state.subgoals = ["native planner subgoal"]
            state.rewritten_instruction = state.subgoals[0]

        strategy._decompose_and_setup = Mock(side_effect=decompose)
        strategy._check_subgoal = Mock(side_effect=lambda obs, state, image: (obs, state))
        return strategy

    return make


def tick(strategy, state, step, *, prompt=TASK, z=0.2, finger=0.04, **extra):
    obs = {"prompt": prompt, "observation/image": np.zeros((32, 32, 3), dtype=np.uint8)}
    if finger is not None:
        obs["observation/state"] = np.array([0.35, 0.05, z, 0, 0, 0, finger, -finger])
    obs.update(extra)
    state.episode_step = step
    state.flush_actions = False
    rewritten, _ = strategy.process(obs, state)
    state.infer_count += 1
    return rewritten["prompt"]


def event_count(state, kind):
    return sum(event["type"] == kind for event in state.log_entries)


def test_task65_requires_identity_before_dispatched_placement(make_strategy):
    strategy = make_strategy(stages=True)
    strategy._vlm_call = Mock(side_effect=['{"status":"fail","evidence":"white mug in jaws"}',
                                          '{"status":"pass","evidence":"red mug held between jaws"}'])
    state = SessionState(episode_id=1)
    task = "put the red mug on the left plate"
    pick = "pick the red mug"
    assert tick(strategy, state, 10, prompt=task) == pick
    assert tick(strategy, state, 15, prompt=task, z=.24, finger=.02) == pick
    assert tick(strategy, state, 20, prompt=task, z=.24, finger=.02) == pick
    assert tick(strategy, state, 25, prompt=task, z=.24, finger=.02) == pick
    assert tick(strategy, state, 40, prompt=task, z=.24, finger=.02) == pick
    assert strategy._vlm_call.call_count == 1
    assert not state.flush_actions
    assert tick(strategy, state, 45, prompt=task, z=.24, finger=.04) == pick
    assert tick(strategy, state, 50, prompt=task, z=.24, finger=.02) == pick
    assert tick(strategy, state, 55, prompt=task, z=.24, finger=.02) == task
    assert state.flush_actions
    assert event_count(state, "skill_transition") == 1


def test_task23_does_not_send_open_until_close_is_confirmed(make_strategy):
    strategy = make_strategy(stages=True)
    strategy._vlm_call = Mock(side_effect=['{"status":"unknown","evidence":"view blocked"}',
                                          '{"status":"pass","evidence":"bottom drawer looks flush"}',
                                          '{"status":"pass","evidence":"bottom drawer remains flush"}'])
    state = SessionState(episode_id=1)
    task = "close the bottom drawer of the cabinet and open the top drawer"
    close = "close the bottom drawer of the cabinet"
    assert tick(strategy, state, 10, prompt=task) == close
    assert tick(strategy, state, 15, prompt=task) == close
    assert tick(strategy, state, 20, prompt=task) == close
    assert tick(strategy, state, 35, prompt=task) == close
    assert tick(strategy, state, 40, prompt=task) == "open the top drawer"
    assert state.flush_actions
    strategy._decompose_and_setup.assert_not_called()


def test_task23_requests_and_uses_only_fresh_linked_camera_evidence(make_strategy):
    strategy = make_strategy(stages=True, observation_recovery=True)
    strategy._vlm_call = Mock(side_effect=[
        '{"status":"unknown","evidence":"gripper blocks the drawer","action":"capture_recovery_view"}',
        '{"status":"unknown","evidence":"view is still blocked"}',
        '{"status":"pass","evidence":"drawer is flush in the side view"}',
        '{"status":"pass","evidence":"drawer is still flush in a new frame"}',
    ])
    state = SessionState(episode_id=1)
    task = "close the bottom drawer of the cabinet and open the top drawer"
    close = "close the bottom drawer of the cabinet"
    assert tick(strategy, state, 10, prompt=task) == close
    assert tick(strategy, state, 15, prompt=task) == close
    request_id = state.recovery_view_id
    assert request_id is not None
    frame = np.zeros((256, 256, 3), dtype=np.uint8)
    obs = {"invocation_id": request_id, "step": 15, "frames": {"sideview": frame}}
    assert tick(strategy, state, 35, prompt=task, __recovery_view=obs) == close
    assert event_count(state, "recovery_tool_result") == 0
    assert tick(strategy, state, 55, prompt=task, __recovery_view=obs | {"step": 55}) == close
    assert tick(strategy, state, 60, prompt=task, __recovery_view=obs | {"step": 60}) == "open the top drawer"
    assert event_count(state, "recovery_tool_result") == 2
    assert any("sideview" in item.get("text", "") for item in strategy._vlm_call.call_args.args[1])
    assert state.recovery_view_id is None


def test_skill_switches_prompt_after_distinct_lifted_observations(make_strategy):
    strategy = make_strategy()
    state = SessionState(episode_id=1)

    assert tick(strategy, state, 10) == GRASP
    run = state.skill_run
    assert run.phase == "grasp"
    assert event_count(state, "skill_started") == 1

    # Use a lower pre-lift view and two distinct lifted contacts. A
    # duplicate simulator step must not serve as the second confirmation.
    assert tick(strategy, state, 15, z=0.18) == GRASP
    assert tick(strategy, state, 20, z=0.215, finger=0.0047) == GRASP
    assert tick(strategy, state, 20, z=0.215, finger=0.0047) == GRASP
    assert event_count(state, "skill_transition") == 0
    assert not state.flush_actions
    assert tick(strategy, state, 25, z=0.215, finger=0.0047) == TASK
    assert state.skill_run.phase == "place"
    assert event_count(state, "skill_transition") == 1
    assert state.flush_actions
    strategy.initial_strategy.process.assert_not_called()
    strategy._decompose_and_setup.assert_not_called()
    strategy._check_subgoal.assert_not_called()

    # Opening the jaws does not establish that the mug reached the plate.
    assert tick(strategy, state, 30, z=0.215, finger=0.04) == TASK
    fallback, = (event for event in state.log_entries if event["type"] == "skill_fallback")
    assert fallback["reason"] == "release_unconfirmed"

    # A repeated instruction on a new episode starts a fresh skill.
    state.episode_id = 2
    assert tick(strategy, state, 10) == GRASP
    assert state.skill_run is not run
    assert state.skill_run.phase == "grasp"
    assert event_count(state, "skill_started") == 2


def test_interleaved_sessions_keep_separate_skill_runs(make_strategy):
    strategy = make_strategy()
    first = SessionState(episode_id=1)
    second = SessionState(episode_id=2)
    assert tick(strategy, first, 10) == GRASP
    assert tick(strategy, second, 10) == GRASP

    assert tick(strategy, first, 15, prompt=GRASP, z=0.24, finger=0.02) == GRASP
    assert tick(strategy, second, 15) == GRASP
    assert tick(strategy, first, 20, z=0.24, finger=0.02) == TASK
    assert first.skill_run.phase == "place"
    assert second.skill_run.phase == "grasp"
    assert event_count(first, "skill_started") == 1
    assert event_count(second, "skill_started") == 1


def test_gt_flags_do_not_substitute_for_contact(make_strategy):
    strategy = make_strategy()
    state = SessionState(episode_id=1)
    assert tick(strategy, state, 10) == GRASP

    for step in (15, 20):
        assert tick(
            strategy, state, step, z=0.24, finger=0.0,
            gt_state={"grasped_objects": ["white mug"], "success": True},
            ground_truth_done=True,
        ) == GRASP

    assert state.skill_run.phase == "grasp"
    assert event_count(state, "skill_transition") == 0


def test_missing_runtime_observation_falls_back_despite_gt(make_strategy):
    strategy = make_strategy()
    state = SessionState(episode_id=1)
    assert tick(strategy, state, 10) == GRASP

    assert tick(
        strategy, state, 15, finger=None,
        gt_state={"grasped_objects": ["white mug"], "success": True},
        ground_truth_done=True,
    ) == TASK
    fallback, = (event for event in state.log_entries if event["type"] == "skill_fallback")
    assert fallback["reason"] == "observation_unavailable"
    assert event_count(state, "skill_transition") == 0


def test_empty_grasp_retries_once_then_resumes_native_monitor(make_strategy):
    strategy = make_strategy()
    state = SessionState(episode_id=1)
    assert tick(strategy, state, 10) == GRASP

    budget = strategy.config.skill_manifest.grasp_steps
    assert tick(strategy, state, 10 + budget - 1, finger=0.0) == GRASP
    assert event_count(state, "skill_retry") == 0
    assert tick(strategy, state, 10 + budget, finger=0.0) == GRASP
    assert event_count(state, "skill_retry") == 1
    assert event_count(state, "skill_fallback") == 0
    assert state.flush_actions

    assert tick(strategy, state, 10 + 2 * budget - 1, finger=0.0) == GRASP
    assert event_count(state, "skill_fallback") == 0
    assert tick(strategy, state, 10 + 2 * budget, finger=0.0) == TASK
    assert event_count(state, "skill_retry") == 1
    assert event_count(state, "skill_fallback") == 1
    assert event_count(state, "skill_transition") == 0
    assert state.flush_actions
    strategy._decompose_and_setup.assert_not_called()

    assert tick(strategy, state, 10 + 2 * budget + 5, finger=0.0) == TASK
    strategy._check_subgoal.assert_called()
    assert event_count(state, "skill_retry") == 1
    assert event_count(state, "skill_started") == 1


@pytest.mark.parametrize(
    ("enabled", "prompt"),
    [
        (False, TASK),
        (True, "do not put the white mug on the left plate"),
        (True, "put the white mug on the middle plate"),
    ],
)
def test_disabled_or_nonmatching_manifest_preserves_native_plan(make_strategy, enabled, prompt):
    strategy = make_strategy(enabled=enabled)
    state = SessionState(episode_id=1)

    assert tick(strategy, state, 10, prompt=prompt) == "native planner subgoal"
    assert state.skill_run is None
    assert event_count(state, "skill_started") == 0
    strategy.initial_strategy.process.assert_called_once()
    strategy._decompose_and_setup.assert_called_once()


def test_hitl_keeps_ownership_when_manifest_matches(make_strategy):
    strategy = make_strategy(hitl=Mock())
    strategy._hitl_wait_for_subgoals = Mock(side_effect=lambda obs, state, prompt: (obs, state))
    state = SessionState(episode_id=1)

    assert tick(strategy, state, 10) == TASK
    assert state.skill_run is None
    assert event_count(state, "skill_started") == 0
    strategy._hitl_wait_for_subgoals.assert_called_once()
    strategy.initial_strategy.process.assert_not_called()
    strategy._decompose_and_setup.assert_not_called()
