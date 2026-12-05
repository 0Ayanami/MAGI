# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise linked trace recording through the production proxy session."""

import asyncio
import json
from pathlib import Path

import numpy as np

from vlm_orchestrator.protocols.base import Backend, BackendConnection, FrontendSession
from vlm_orchestrator.proxy import OrchestratorProxy, ProxyConfig
from vlm_orchestrator.strategies.base import (
    OrchestrationStrategy,
    SessionState,
    StrategyContext,
)
from vlm_orchestrator.strategies.tool_registry import TOOL_REGISTRY, ToolCall
from vlm_orchestrator.vlm import PassthroughVLM


class RecordingBackend(Backend, BackendConnection):
    def __init__(self):
        self.observations = []
        self.actions = np.arange(21, dtype=np.float32).reshape(3, 7)

    async def connect(self):
        return self

    async def recv_metadata(self):
        return {"model": "fixture"}

    async def infer(self, canonical_obs):
        self.observations.append(dict(canonical_obs))
        return {"actions": self.actions.copy()}

    async def close(self):
        pass


class ObservingFrontend(FrontendSession):
    def __init__(self, observations):
        self.observations = iter(observations)
        self.responses = []
        self.logs_at_send = []

    async def send_metadata(self, metadata):
        self.metadata = metadata

    async def recv_obs(self):
        return next(self.observations, None)

    async def send_action(self, canonical_action):
        self.responses.append(canonical_action)
        log_path = Path(canonical_action["orchestrator_episode_log_dir"]) / "rewrites.jsonl"
        self.logs_at_send.append(load_events(log_path))


class FixedPlanStrategy(OrchestrationStrategy):
    def process(self, obs: dict, state: SessionState):
        state.subgoals = ["pick up the block", "place the block"]
        state.subgoals_ordered = True
        state.rewritten_instruction = state.subgoals[0]
        state.log({"type": "fixture_decision"})
        return self.ctx.set_prompt(obs, state.rewritten_instruction), state


def load_events(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def run_proxy(tmp_path, observations, strategy_type=FixedPlanStrategy):
    frontend = ObservingFrontend(observations)
    backend = RecordingBackend()
    strategy = strategy_type(StrategyContext(vlm=PassthroughVLM()))
    proxy = OrchestratorProxy(
        ProxyConfig(log_dir=str(tmp_path), strategy=strategy, backend=backend)
    )
    asyncio.run(proxy._handle_session(frontend))
    return frontend, backend


def test_linked_trace_is_persisted_before_dispatch_and_scoped_to_episode(tmp_path):
    prompt = "transfer the block"
    frontend, backend = run_proxy(
        tmp_path,
        [
            {"prompt": prompt, "__step": 10, "__episode_id": "1", "__trace_episode_id": "first"},
            {"prompt": prompt, "__step": 13, "__episode_id": "1", "__trace_episode_id": "first"},
            {"prompt": prompt, "__step": 10, "__episode_id": "1", "__trace_episode_id": "second"},
        ],
    )

    assert len(frontend.responses) == len(backend.observations) == 3
    assert backend.observations == [{"prompt": "pick up the block"}] * 3
    episode_dirs = [response["orchestrator_episode_log_dir"] for response in frontend.responses]
    assert episode_dirs[0] == episode_dirs[1]
    assert episode_dirs[1] != episode_dirs[2]

    trace_refs = []
    for response, events, trace_id, step, dispatch_count in zip(
        frontend.responses,
        frontend.logs_at_send,
        ("first", "first", "second"),
        (10, 13, 10),
        (1, 2, 1),
        strict=True,
    ):
        np.testing.assert_array_equal(response["actions"], backend.actions)
        ref = response["orchestrator_trace"]
        trace_refs.append(ref)
        assert ref["trace_episode_id"] == trace_id
        assert {event["trace_episode_id"] for event in events} == {trace_id}
        assert [event["trace_event_seq"] for event in events] == list(range(1, len(events) + 1))
        ticks = [event["monotonic_ns"] for event in events]
        assert ticks == sorted(ticks)

        plan, = (event for event in events if event["type"] == "trace_plan")
        assert plan["ordered"] is True
        assert plan["subgoals"] == ["pick up the block", "place the block"]
        assert plan["trace_plan_id"] == 1
        dispatches = [event for event in events if event["type"] == "trace_dispatch"]
        assert len(dispatches) == dispatch_count
        dispatch = dispatches[-1]
        assert dispatch["trace_request_id"] == ref["trace_request_id"]
        assert dispatch["trace_plan_id"] == plan["trace_plan_id"]
        assert plan["trace_event_seq"] < dispatch["trace_event_seq"]
        assert dispatch["sim_step"] == step
        assert dispatch["instruction"] == plan["subgoals"][dispatch["subgoal_idx"]]
        assert dispatch["action_source"] == "vla"
        assert dispatch["chunk_length"] == len(backend.actions)
        assert dispatch["elapsed_s"] >= 0

    assert trace_refs[0]["trace_request_id"] != trace_refs[1]["trace_request_id"]


def test_without_trace_marker_preserves_existing_actions_and_log(tmp_path):
    frontend, backend = run_proxy(
        tmp_path,
        [{"prompt": "transfer the block", "__step": 10, "__episode_id": "1"}],
    )

    response, = frontend.responses
    np.testing.assert_array_equal(response["actions"], backend.actions)
    assert backend.observations == [{"prompt": "pick up the block"}]
    assert "orchestrator_trace" not in response
    path = Path(response["orchestrator_episode_log_dir"]) / "rewrites.jsonl"
    event, = load_events(path)
    assert event["type"] == "fixture_decision"
    assert event["sim_step"] == 10
    assert "trace_episode_id" not in event


def test_registered_dispatch_propagates_actual_motion_call_id(tmp_path):
    class SimulatedGrasp:
        def step(self, _obs, _state):
            return {"actions": np.zeros((3, 7))}

    class RegisteredGraspStrategy(FixedPlanStrategy):
        def process(self, obs, state):
            if state.tool_registry_call is None:
                state.tool_registry_call = ToolCall(TOOL_REGISTRY["grasp"], 9, {"target": "block"}, 0.0)
                state.grasp_tool_executor = SimulatedGrasp()
                state.grasp_tool_active = True
            else:
                state.grasp_tool_active = False
            return super().process(obs, state)

    frontend, backend = run_proxy(tmp_path, [
        {"prompt": "transfer", "__step": step, "__episode_id": "1", "__trace_episode_id": "first"}
        for step in (10, 13)
    ], RegisteredGraspStrategy)

    assert len(backend.observations) == 1
    grasp, vla = [event for event in frontend.logs_at_send[-1] if event["type"] == "trace_dispatch"]
    assert (grasp["action_source"], grasp["tool_id"], grasp["tool_call_id"]) == ("grasp", "grasp@1", 9)
    assert vla["action_source"] == "vla"
    assert "tool_call_id" not in vla and "tool_id" not in vla
