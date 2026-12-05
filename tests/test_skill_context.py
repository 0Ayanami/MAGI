# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Use the real monitor and replan paths to check skill recovery context."""

import base64
import io
import sys
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image

from vlm_orchestrator import cli
from vlm_orchestrator.skills.catalog import SkillCatalog
from vlm_orchestrator.strategies.base import SessionState, StrategyContext
from vlm_orchestrator.strategies.subgoal import SubgoalConfig, SubgoalStrategy
from vlm_orchestrator.vlm import PassthroughVLM

CATALOG = Path(__file__).resolve().parents[1] / "examples/libero/skills/catalog_v1.json"
TASK = "put the white mug on the left plate"
UNMATCHED_TASK = "put the tea box on the tray"
MONITOR_REPLAN = '{"status":"failure","action":"replan","reason":"target needs a new approach"}'
REPLAN = '{"done":false,"subgoals":["reacquire the white mug"]}'
INITIAL = '{"subgoals":["find the tea box"],"ordered":true}'


def make_strategy(enabled, responses):
    strategy = SubgoalStrategy(
        StrategyContext(
            vlm=PassthroughVLM(),
            image_key="observation/image",
            extra_image_keys=["observation/wrist_image"],
        ),
        SubgoalConfig(
            check_interval=5,
            skill_catalog=SkillCatalog.load(CATALOG),
            skill_context=enabled,
        ),
        env_mode="libero",
        failure_monitor="vlm",
        recovery_mode="replan",
    )
    strategy._vlm_call = Mock(side_effect=responses)
    return strategy


def wire_obs(primary, wrist, *, prompt=TASK, proprioception=True):
    obs = {
        "prompt": prompt,
        "observation/image": np.full((16, 16, 3), 60, dtype=np.uint8),
        "observation/wrist_image": np.full((16, 16, 3), 75, dtype=np.uint8),
        "observation/image_raw": np.full((240, 480, 3), primary, dtype=np.uint8),
        "observation/wrist_image_raw": np.full((420, 210, 3), wrist, dtype=np.uint8),
    }
    if proprioception:
        obs["observation/state"] = np.array([0.35, 0.05, 0.20, 0, 0, 0, 0.04, -0.04])
    return obs


def tick(strategy, state, obs, step):
    state.episode_step = step
    state.flush_actions = False
    output, _ = strategy.process(obs, state)
    state.infer_count += 1
    return output


def events(state, kind):
    return [event for event in state.log_entries if event["type"] == kind]


def image_colors(content):
    colors = []
    for block in content:
        if block["type"] == "image_url":
            url = block["image_url"]["url"]
            _, encoded = url.split(",", 1)
            with Image.open(io.BytesIO(base64.b64decode(encoded))) as image:
                colors.append(image.getpixel((0, 0))[0])
    return colors


def text_blocks(content):
    return "\n".join(block["text"] for block in content if block["type"] == "text")


@pytest.mark.parametrize("enabled", [False, True])
def test_skill_recovery_context_keeps_native_vlm_actions_and_vla_observation(enabled):
    strategy = make_strategy(enabled, [MONITOR_REPLAN, REPLAN])
    state = SessionState(episode_id=1)

    assert tick(strategy, state, wire_obs(24, 42), 10)["prompt"] == "pick the white mug"
    assert tick(strategy, state, wire_obs(80, 90, proprioception=False), 15)["prompt"] == TASK
    fallback, = events(state, "skill_fallback")
    assert fallback["reason"] == "observation_unavailable"
    strategy._vlm_call.assert_not_called()

    # Proxy drains events between requests. Recovery context must survive
    # that drain and still select the current cameras on the next request.
    state.log_entries.clear()
    obs = wire_obs(192, 132)
    original = {key: value.copy() for key, value in obs.items() if isinstance(value, np.ndarray)}
    output = tick(strategy, state, obs, 20)

    monitor_call, replan_call = strategy._vlm_call.call_args_list
    monitor_system, monitor_content = monitor_call.args
    replan_system, replan_content = replan_call.args
    assert state.vlm_check_result["action"] == "replan"
    assert output["prompt"] == "reacquire the white mug"
    assert events(state, "recycle")
    assert state.flush_actions
    assert obs["prompt"] == TASK
    for key, value in original.items():
        np.testing.assert_array_equal(obs[key], value)
        np.testing.assert_array_equal(output[key], value)

    if enabled:
        assert image_colors(monitor_content) == [192, 132]
        assert image_colors(replan_content) == [192]
        assert "You receive two sets of images" not in monitor_system
        assert "Image 1 is BEFORE" not in text_blocks(replan_content)
        assert "observation_unavailable" in text_blocks(monitor_content)
        assert "white-mug-left-plate" in text_blocks(monitor_content)
        assert "JSON" in monitor_system and "JSON" in replan_system

        monitor, replan = events(state, "skill_context")
        assert [event["stage"] for event in (monitor, replan)] == ["monitor", "replan"]
        assert [event["image_count"] for event in (monitor, replan)] == [2, 1]
        assert [event["original_image_count"] for event in (monitor, replan)] == [4, 2]
        assert [view["source_size"] for view in monitor["views"]] == [[480, 240], [210, 420]]
        assert [view["sent_size"] for view in monitor["views"]] == [[320, 160], [160, 320]]
        assert replan["views"][0]["source_roi"] == [0, 0, 480, 240]
        for event in (monitor, replan):
            assert event["sim_step"] == 20
            assert event["fallback_step"] == 15
            assert event["entry_id"] == "white-mug-left-plate"
            assert event["candidate_count"] >= 1
            assert len(event["views"]) == event["image_count"]
    else:
        assert image_colors(monitor_content) == [24, 42, 192, 132]
        assert image_colors(replan_content) == [24, 192]
        assert "You receive two sets of images" in monitor_system
        assert "Image 1 is BEFORE" in text_blocks(replan_content)
        assert not events(state, "skill_context")


def test_unmatched_episode_drops_previous_skill_recovery_context():
    strategy = make_strategy(True, [INITIAL, MONITOR_REPLAN, REPLAN])
    state = SessionState(episode_id=1)
    tick(strategy, state, wire_obs(24, 42), 10)
    tick(strategy, state, wire_obs(80, 90, proprioception=False), 15)
    assert events(state, "skill_fallback")
    assert state.skill_recovery_context is not None

    state.episode_id = 2
    state.log_entries.clear()
    output = tick(strategy, state, wire_obs(60, 70, prompt=UNMATCHED_TASK), 10)
    assert state.skill_recovery_context is None
    assert output["prompt"] == "find the tea box"
    retrieval, = events(state, "skill_retrieval")
    assert retrieval["reason"] == "no_match"

    tick(strategy, state, wire_obs(190, 120, prompt=UNMATCHED_TASK), 15)
    _, monitor_call, replan_call = strategy._vlm_call.call_args_list
    assert image_colors(monitor_call.args[1]) == [60, 70, 190, 120]
    assert image_colors(replan_call.args[1]) == [60, 190]
    assert not events(state, "skill_context")


@pytest.mark.parametrize(
    "selection",
    [
        ["--failure-monitor", "vlm"],
        ["--skill-catalog", str(CATALOG), "--failure-monitor", "gt"],
    ],
)
def test_cli_requires_selected_skill_and_vlm_monitor_for_context(monkeypatch, tmp_path, capsys, selection):
    monkeypatch.setattr(sys, "argv", [
        "vlm-orchestrator", "--mode", "subgoal", "--env", "libero",
        "--skill-context", "--log-dir", str(tmp_path), *selection,
    ])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 2
    assert "--skill-context" in capsys.readouterr().err
