# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check frozen skill retrieval through the catalog and native strategy."""

import json
from collections import Counter
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from vlm_orchestrator.skills.catalog import SkillCatalog
from vlm_orchestrator.strategies.base import SessionState, StrategyContext
from vlm_orchestrator.strategies.subgoal import SubgoalConfig, SubgoalStrategy
from vlm_orchestrator.vlm import PassthroughVLM

MANIFEST = Path(__file__).resolve().parents[1] / "examples/libero/skills/pick_place_v1.json"
TASK = "put the white mug on the left plate"
WHITE_LEFT = {"target": "white mug", "destination": "left plate"}
RED_LEFT = {"target": "red mug", "destination": "left plate"}
RED_RIGHT = {"target": "red mug", "destination": "right plate"}


def entry(entry_id, *bindings):
    return {"id": entry_id, "manifest": MANIFEST.name, "bindings": list(bindings)}


def catalog_file(tmp_path, *entries, **settings):
    catalog = {
        "schema_version": 1,
        "min_score": 90,
        "min_margin": 10,
        "entries": list(entries),
    }
    catalog.update(settings)
    (tmp_path / MANIFEST.name).write_bytes(MANIFEST.read_bytes())
    path = tmp_path / "catalog.json"
    path.write_text(json.dumps(catalog), encoding="utf-8")
    return path


def wire_obs(prompt=TASK, *, image=True, state=True):
    obs = {"prompt": prompt}
    if image:
        obs["observation/image"] = np.zeros((32, 32, 3), dtype=np.uint8)
    if state:
        obs["observation/state"] = np.array([0.35, 0.05, 0.20, 0, 0, 0, 0.04, -0.04])
    return obs


def retrieve(catalog, prompt=TASK, *, backend="libero", image=True, state=True):
    return catalog.retrieve(
        prompt, wire_obs(prompt, image=image, state=state), 10,
        backend=backend, image_available=image,
    )


@pytest.mark.parametrize(
    ("min_score", "min_margin", "include_specific", "reason"),
    [
        (100, 10, True, "selected"),
        (100, 11, True, "ambiguous"),
        (90, 10, False, "selected"),
        (91, 10, False, "below_threshold"),
    ],
)
def test_requires_minimum_score_and_margin(tmp_path, min_score, min_margin, include_specific, reason):
    entries = [entry("broad", WHITE_LEFT, RED_LEFT)]
    if include_specific:
        entries.append(entry("specific", WHITE_LEFT))
    catalog = SkillCatalog.load(
        catalog_file(tmp_path, *entries, min_score=min_score, min_margin=min_margin)
    )

    result = retrieve(catalog)

    assert result.reason == reason
    assert len(result.candidates) == len(entries)
    if reason == "selected":
        assert result.entry is not None
        assert result.run.target == "white mug"
        assert result.run.destination == "left plate"
    else:
        assert result.entry is None
        assert result.run is None


@pytest.mark.parametrize(
    ("prompt", "backend", "image", "state", "reason"),
    [
        ("do not put the white mug on the left plate", "libero", True, True, "no_match"),
        ("put the yellow and white mug on the left plate", "libero", True, True, "no_match"),
        ("put the white mug on the right plate", "libero", True, True, "no_match"),
        ("put the red mug on the left plate", "libero", True, True, "no_match"),
        (TASK, "libero", False, True, "missing_observation"),
        (TASK, "libero", True, False, "missing_observation"),
        (TASK, "robolab", True, True, "unsupported_backend"),
    ],
)
def test_near_matches_and_missing_capabilities_abstain(tmp_path, prompt, backend, image, state, reason):
    catalog = SkillCatalog.load(catalog_file(tmp_path, entry("paired", WHITE_LEFT, RED_RIGHT)))

    result = retrieve(catalog, prompt, backend=backend, image=image, state=state)

    assert result.reason == reason
    assert result.entry is None
    assert result.run is None


@pytest.mark.parametrize(
    "settings",
    [{"min_score": -1}, {"min_score": 101}, {"min_margin": 0}, {"min_margin": 101}],
)
def test_catalog_rejects_out_of_range_thresholds(tmp_path, settings):
    path = catalog_file(tmp_path, entry("specific", WHITE_LEFT), **settings)
    with pytest.raises(ValueError):
        SkillCatalog.load(path)


@pytest.mark.parametrize(
    "entries",
    [
        [entry("same", WHITE_LEFT), entry("same", RED_RIGHT)],
        [entry("duplicated", WHITE_LEFT, WHITE_LEFT)],
        [entry("outside_manifest", {"target": "green cup", "destination": "left plate"})],
    ],
)
def test_catalog_rejects_duplicate_and_out_of_scope_entries(tmp_path, entries):
    path = catalog_file(tmp_path, *entries)
    with pytest.raises(ValueError):
        SkillCatalog.load(path)


def test_shared_manifest_is_read_once_and_catalog_stays_frozen(tmp_path, monkeypatch):
    path = catalog_file(tmp_path, entry("broad", WHITE_LEFT, RED_LEFT), entry("specific", WHITE_LEFT))
    manifest_path = (tmp_path / MANIFEST.name).resolve()
    catalog_path = path.resolve()
    reads = Counter()
    read_bytes = Path.read_bytes

    def count_reads(file_path, *args, **kwargs):
        resolved = file_path.resolve()
        if resolved in (manifest_path, catalog_path):
            reads[resolved] += 1
        return read_bytes(file_path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_bytes", count_reads)
    catalog = SkillCatalog.load(path)
    assert reads == {catalog_path: 1, manifest_path: 1}

    path.write_text("changed while running", encoding="utf-8")
    manifest_path.write_text("changed while running", encoding="utf-8")
    first = retrieve(catalog)
    second = retrieve(catalog)
    assert reads == {catalog_path: 1, manifest_path: 1}
    assert first.reason == second.reason == "selected"
    assert first.entry == second.entry
    assert first.run is not second.run


@pytest.mark.parametrize(
    ("other", "prompt", "image", "state_present", "reason"),
    [
        (entry("broad", WHITE_LEFT, RED_LEFT), TASK, True, True, "selected"),
        (entry("tie", WHITE_LEFT), TASK, True, True, "ambiguous"),
        (None, "put the red mug on the left plate", True, True, "no_match"),
        (None, TASK, True, False, "missing_observation"),
        (None, TASK, False, True, "missing_observation"),
    ],
)
def test_retrieval_strategy_uses_native_path_when_it_abstains(
    tmp_path, other, prompt, image, state_present, reason,
):
    entries = [entry("specific", WHITE_LEFT)]
    if other is not None:
        entries.append(other)
    catalog = SkillCatalog.load(catalog_file(tmp_path, *entries))
    strategy = SubgoalStrategy(
        StrategyContext(vlm=PassthroughVLM(), image_key="observation/image"),
        SubgoalConfig(skill_catalog=catalog),
        env_mode="libero",
    )

    def decompose(obs, state, instruction, image):
        state.subgoals = ["native planner subgoal"]
        state.rewritten_instruction = state.subgoals[0]

    strategy._decompose_and_setup = Mock(side_effect=decompose)
    obs = wire_obs(prompt, image=image, state=state_present)
    output, state = strategy.process(obs, SessionState(episode_id=1, episode_step=10))

    event, = (event for event in state.log_entries if event["type"] == "skill_retrieval")
    assert event["reason"] == reason
    started = [event for event in state.log_entries if event["type"] == "skill_started"]
    if reason == "selected":
        assert event["decision"] == "selected"
        assert event["selected_entry_id"] == "specific"
        assert event["score"] == 100
        assert event["margin"] == 10
        assert len(event["candidates"]) == 2
        started_event, = started
        assert started_event["entry_id"] == "specific"
        assert output["prompt"] == "pick the white mug"
        assert state.skill_run is not None
        strategy._decompose_and_setup.assert_not_called()
    else:
        assert event["decision"] == "abstained"
        assert event["selected_entry_id"] is None
        assert not started
        assert state.skill_run is None
        if image:
            assert output["prompt"] == "native planner subgoal"
            strategy._decompose_and_setup.assert_called_once()
        else:
            assert output["prompt"] == prompt
            strategy._decompose_and_setup.assert_not_called()
