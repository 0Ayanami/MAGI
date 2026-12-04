# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Integration checks for native tool calls through the opt-in registry."""

import json
import sys
from unittest.mock import Mock

import numpy as np
import pytest

from vlm_orchestrator import cli
from vlm_orchestrator.grasp.tool import GraspPhase
from vlm_orchestrator.place import DestinationSpec, PlacePhase
from vlm_orchestrator.protocols.stub import StubBackend
from vlm_orchestrator.proxy import OrchestratorProxy
from vlm_orchestrator.strategies.base import SessionState, StrategyContext
from vlm_orchestrator.strategies.tool_chain import ToolChainConfig, ToolChainStrategy
from vlm_orchestrator.strategies.tool_registry import TOOL_REGISTRY, ToolContractError
from vlm_orchestrator.vlm import PassthroughVLM


class NativeExecutorFixture:
    """Stand in for hardware while exposing the native executor lifecycle."""

    def __init__(self, phases, *, start_error=None, immediate=False, ends_in_failure=False):
        self.phases = phases
        self.phase = phases.IDLE
        self.start_error = start_error
        self.immediate = immediate
        self.ends_in_failure = ends_in_failure
        self.status_message = ""
        self.failure_reason = ""
        self.start_calls = []
        self.reset_phases = []
        self._grasp_confidence = 0.8
        self._place_log = {}

    @property
    def is_active(self):
        return self.phase not in (self.phases.IDLE, self.phases.DONE, self.phases.FAILED)

    def start(self, *args, **kwargs):
        self.start_calls.append((args, kwargs))
        if self.start_error is not None:
            raise self.start_error
        self.phase = self.phases.PERCEIVING
        if self.immediate:
            self._finish()

    def step(self, obs, state):
        assert self.is_active
        self._finish()

    def _finish(self):
        if self.ends_in_failure:
            self.phase = self.phases.FAILED
            self.status_message = "native fixture failed"
            self.failure_reason = "fixture_failure"
        else:
            self.phase = self.phases.DONE
            self.status_message = "native fixture completed"

    def reset(self):
        self.reset_phases.append(self.phase)
        self.phase = self.phases.IDLE
        self.status_message = ""
        self.failure_reason = ""


def decision(tool="noop", args=None):
    return json.dumps({
        "tool": tool,
        "args": args if args is not None else {},
        "subgoal_action": "continue",
        "reason": "fixture step",
    })


@pytest.fixture
def tool_chain(monkeypatch):
    monkeypatch.delenv("STACK_FORCE", raising=False)

    def make(*, enabled=True, env="robolab", budget=30):
        strategy = ToolChainStrategy(
            StrategyContext(vlm=PassthroughVLM()),
            ToolChainConfig(tool_registry=enabled, max_tools_per_episode=budget),
            env_mode=env,
            stack_mode_enabled=True,
        )
        state = SessionState(
            episode_id=1,
            original_instruction="put cube in bowl",
            subgoals=["pick cube", "place cube in bowl"],
        )
        obs = {
            "observation/exterior_image_1_left": np.zeros((32, 32, 3), dtype=np.uint8),
            "observation/joint_position": np.zeros(7),
            "observation/gripper_position": np.array([0.5]),
            "observation/ee_pos": np.array([0.4, 0.0, 0.5]),
        }
        return strategy, state, obs

    return make


def registry_events(state, event_type):
    return [event for event in state.log_entries if event["type"] == event_type]


@pytest.mark.parametrize(
    ("tool", "phases", "args", "default_stack", "ends_in_failure"),
    [
        ("grasp", GraspPhase, {"target": " cube "}, True, False),
        ("place", PlacePhase, {"destination": " bowl ", "held_object_hint": " cube "}, False, True),
    ],
)
def test_uses_native_executor_and_captures_result_before_reset(
    tool_chain, tool, phases, args, default_stack, ends_in_failure,
):
    strategy, state, obs = tool_chain()
    executor = NativeExecutorFixture(phases, ends_in_failure=ends_in_failure)
    setattr(state, f"{tool}_tool_executor", executor)
    strategy._vlm_call = Mock(side_effect=[decision(tool, args), decision()])

    strategy._on_step(obs, state)
    assert getattr(state, f"{tool}_tool_active")
    assert state.flush_actions
    assert not registry_events(state, "tool_registry_result")
    call, = registry_events(state, "tool_registry_call")
    (positional, keywords), = executor.start_calls
    assert keywords["stack"] is default_stack
    if tool == "grasp":
        assert keywords["target_object"] == "cube"
    else:
        assert positional[0] == DestinationSpec(target_object="bowl")
        assert keywords["held_object_hint"] == "cube"
        assert keywords["instruction"] == "put cube in bowl"

    strategy._on_step(obs, state)
    assert strategy._vlm_call.call_count == 1
    assert not executor.reset_phases
    assert not registry_events(state, "tool_registry_result")

    # The proxy obtains the next action chunk from the active executor.
    executor.step(obs, state)
    terminal_phase = executor.phase
    strategy._on_step(obs, state)
    result, = registry_events(state, "tool_registry_result")
    assert call["tool_id"] == result["tool_id"] == f"{tool}@1"
    assert call["call_id"] == result["call_id"]
    assert result["status"] == terminal_phase.value
    assert result["output"]["phase"] == terminal_phase.value
    assert result.get("error_code") == ("EXECUTION_FAILED" if ends_in_failure else None)
    if ends_in_failure:
        assert result["output"]["native_error"] == "fixture_failure"
    assert executor.reset_phases == [terminal_phase]
    assert executor.phase is phases.IDLE
    assert not getattr(state, f"{tool}_tool_active")
    assert state.tool_chain_tool_calls == 1
    assert strategy._vlm_call.call_count == 2


@pytest.mark.parametrize("immediate", [False, True])
def test_start_failures_emit_one_result_and_spend_one_budget(tool_chain, immediate):
    strategy, state, obs = tool_chain(budget=1)
    state.grasp_tool_executor = NativeExecutorFixture(
        GraspPhase,
        start_error=None if immediate else RuntimeError("fixture start exception"),
        immediate=immediate,
        ends_in_failure=True,
    )
    strategy._vlm_call = Mock(return_value=decision("grasp", {"target": "cube"}))

    strategy._on_step(obs, state)
    result, = registry_events(state, "tool_registry_result")
    assert result["tool_id"] == "grasp@1"
    assert result["status"] == "failed"
    assert result["error_code"] == "START_FAILED"
    assert not state.grasp_tool_active

    strategy._on_step(obs, state)
    assert state.tool_chain_aborted
    assert state.tool_chain_tool_calls == 1
    assert strategy._vlm_call.call_count == 1
    assert registry_events(state, "tool_registry_result") == [result]


@pytest.mark.parametrize(
    ("env", "args", "code"),
    [
        ("robolab", {"destination": "bowl", "stack": "false"}, "INVALID_ARGUMENTS"),
        ("libero", {"destination": "bowl"}, "UNSUPPORTED_BACKEND"),
    ],
)
def test_registry_rejects_invalid_arguments_and_unsupported_backend(tool_chain, env, args, code):
    strategy, state, obs = tool_chain(env=env)
    state.place_tool_executor = NativeExecutorFixture(PlacePhase)
    strategy._vlm_call = Mock(return_value=decision("place", args))

    strategy._on_step(obs, state)

    result, = registry_events(state, "tool_registry_result")
    assert result["tool_id"] == "place@1"
    assert result["error_code"] == code
    assert not state.place_tool_executor.start_calls
    assert not state.place_tool_active
    assert not state.flush_actions


def test_registry_rejects_overlapping_motion():
    with pytest.raises(ToolContractError) as exc:
        TOOL_REGISTRY["grasp"].prepare(
            {"target": "cube"}, backend="robolab", active_motion=True,
        )
    assert exc.value.code == "PRECONDITION_FAILED"


def test_disabled_registry_preserves_legacy_tool_dispatch(tool_chain):
    strategy, state, obs = tool_chain(enabled=False)
    state.grasp_tool_executor = NativeExecutorFixture(GraspPhase)
    strategy._vlm_call = Mock(return_value=decision("grasp", {"target": "cube", "stack": "false"}))

    strategy._on_step(obs, state)

    (_, keywords), = state.grasp_tool_executor.start_calls
    assert keywords["stack"] is True
    assert state.grasp_tool_active
    assert state.tool_chain_pending_tool == "grasp"
    assert not registry_events(state, "tool_registry_call")
    assert not registry_events(state, "tool_registry_result")


def test_cli_enables_registry_in_native_tool_chain(monkeypatch, tmp_path):
    served = []
    monkeypatch.setattr(OrchestratorProxy, "serve_forever", lambda proxy: served.append(proxy))
    monkeypatch.setattr(cli, "_build_vlm", lambda args: PassthroughVLM())
    monkeypatch.setattr(sys, "argv", [
        "vlm-orchestrator", "--tool-registry", "--mode", "tool_chain", "--env", "robolab",
        "--motion-planner", "linear", "--log-dir", str(tmp_path),
    ])

    cli.main()

    proxy, = served
    assert isinstance(proxy.config.backend, StubBackend)
    assert isinstance(proxy.config.strategy, ToolChainStrategy)
    assert proxy.config.strategy._tc_config.tool_registry is True


@pytest.mark.parametrize(("mode", "env"), [("passthrough", "robolab"), ("tool_chain", "libero")])
def test_cli_rejects_registry_outside_supported_loop(monkeypatch, tmp_path, capsys, mode, env):
    monkeypatch.setattr(sys, "argv", [
        "vlm-orchestrator", "--tool-registry", "--mode", mode, "--env", env,
        "--log-dir", str(tmp_path),
    ])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 2
    assert "--tool-registry requires" in capsys.readouterr().err
