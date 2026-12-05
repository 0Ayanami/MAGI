# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compile B-arm evidence and validate one isolated LIBERO skill update."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path

from vlm_orchestrator.skills import gate, releases
from vlm_orchestrator.skills.catalog import SkillCatalog
from vlm_orchestrator.skills.distill import compile_skill_candidate
from vlm_orchestrator.skills.libero_pick_place import (
    PickPlaceSkill,
    parse_pick_place_instruction,
)

_CASE_FIELDS = ("id", "suite", "task_id", "initial_state_index", "initial_state_sha256", "seed", "max_action_steps")
_PARAMETERS = ("grasp_steps", "place_steps", "retry_empty_grasp")
_OBJECTIVE = {"metric": "input_tokens", "min_gain": 1}


def _read_json(path: Path) -> dict:
    return json.loads(path.read_bytes())


def _independent_held_out(store: Path, held_out: list[dict]) -> None:
    freeze_path = store.parent / "freeze.json"
    if not freeze_path.is_file():
        return
    scored_cases = _read_json(freeze_path)["cases"]
    scored_tasks = {(case["suite"], case["task_id"]) for case in scored_cases}
    scored_states = {
        case.get("initial_state_sha256", case.get("expected_initial_state_sha256")) for case in scored_cases
    }
    for probe in held_out:
        if (
            (probe["suite"], probe["task_id"]) in scored_tasks
            or probe["initial_state_sha256"] in scored_states
        ):
            raise ValueError("Held-out update probes must be outside the scored campaign cohort")


def _family_episodes(store: Path, evidence: list[Path], template: PickPlaceSkill) -> list[Path]:
    root = store.parent.resolve() / "rollouts" / "B"
    directories = sorted({Path(path).resolve(strict=True) for path in evidence})
    if any(not path.is_relative_to(root) for path in directories):
        raise ValueError("Candidate synthesis may read only this campaign's B-arm rollouts")
    retained = []
    plate_scope = {"plate", *template.destinations}
    for path in directories:
        metadata = _read_json(path / "eval_metadata.json")
        binding = parse_pick_place_instruction(metadata["task_description"])
        if binding is not None and binding[0] in template.targets and binding[1] in plate_scope:
            retained.append(path)
    return retained


def _changed_bindings(catalog: SkillCatalog, candidate: dict) -> set[tuple[str, str]]:
    requested = {(row["target"], row["destination"]) for row in candidate["bindings"]}
    parameters = tuple(candidate["manifest"][key] for key in _PARAMETERS)
    changes = set()
    for binding in requested:
        current = sorted(
            (entry for entry in catalog.entries if binding in entry.bindings),
            key=lambda entry: entry.score,
            reverse=True,
        )
        if (
            not current or current[0].score < catalog.min_score
            or (len(current) > 1 and current[0].score - current[1].score < catalog.min_margin)
            or tuple(getattr(current[0].skill, key) for key in _PARAMETERS) != parameters
        ):
            changes.add(binding)
    return changes


def _proposed_plan(
    candidate: dict, changed: set[tuple[str, str]], runtime: dict, held_in: list[dict], held_out: list[dict],
) -> dict | None:
    supported_tasks = {
        row["task_id"]: tuple(row["binding"])
        for row in candidate["evidence"]
        if row["eligibility"] == "positive" and tuple(row["binding"]) in changed
    }
    probes = [case for case in held_in if case["task_id"] in supported_tasks]
    if {supported_tasks[case["task_id"]] for case in probes} != changed or not held_out:
        return None
    cases = [
        {key: case[key] for key in _CASE_FIELDS} | {"split": split}
        for split, group in (("held_in", probes), ("held_out", held_out))
        for case in group
    ]
    return {"schema_version": 1, "runtime": runtime, "objective": dict(_OBJECTIVE), "cases": cases}


def _assessment_path(store: Path, parent_id: str, candidate: dict, plan: dict) -> Path:
    effect = {
        "parent_id": parent_id,
        "manifest": candidate["manifest"],
        "bindings": candidate["bindings"],
        "plan": plan,
    }
    digest = hashlib.sha256(json.dumps(effect, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return store / "assessments" / f"{digest}.json"


def prepare_update(
    store: Path, evidence: list[Path], template: Path, runtime: dict,
    held_in: list[dict], held_out: list[dict],
) -> dict:
    """Stage a supported behavior change on the active campaign catalog."""
    _independent_held_out(store, held_out)
    skill = PickPlaceSkill.load(template)
    sources = _family_episodes(store, evidence, skill)
    if not sources:
        return {"status": "no_change", "reason": "no_eligible_b_family_evidence"}
    candidate = compile_skill_candidate(sources, template=skill)
    if candidate["status"] != "candidate":
        return {"status": "no_change", "reason": candidate["reason"], "candidate": candidate}
    active = releases.active_catalog(store)
    changed = _changed_bindings(SkillCatalog.load(active), candidate)
    if not changed:
        return {"status": "no_change", "reason": "candidate_matches_active_behavior", "candidate": candidate}
    plan = _proposed_plan(candidate, changed, runtime, held_in, held_out)
    if plan is None:
        return {"status": "no_change", "reason": "missing_frozen_probe_for_changed_binding", "candidate": candidate}
    assessment = _assessment_path(store, active.parent.name, candidate, plan)
    if assessment.is_file():
        return {
            "status": "no_change", "reason": "same_behavior_already_assessed",
            "candidate": candidate, "prior_assessment": _read_json(assessment),
        }
    stage = gate.prepare_stage(store, candidate, plan)
    return {"status": "staged", "reason": candidate["reason"], "candidate": candidate, "stage": stage}


def _record_assessment(path: Path, report: dict) -> None:
    """Publish the result of a completed probe without revising its receipt."""
    value = {key: report[key] for key in ("stage_id", "parent_id", "verdict")}
    if path.is_file():
        if _read_json(path) != value:
            raise ValueError("The behavior already has a different gate assessment")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".assessment-", delete=False) as stream:
        temp = Path(stream.name)
        try:
            stream.write((json.dumps(value, sort_keys=True) + "\n").encode())
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            temp.replace(path)
        finally:
            stream.close()
            temp.unlink(missing_ok=True)


def finish_update(store: Path, stage_id: str, runs_path: Path, report_path: Path) -> dict:
    """Apply the P7 gate and return the release to pin for the next B wave."""
    stage = releases.read_stage(store, stage_id)
    candidate = _read_json(store / "staging" / stage_id / "candidate.json")
    active = releases.active_catalog(store).parent.name
    report_path.parent.mkdir(parents=True, exist_ok=True)
    if report_path.is_file():
        report = gate.evaluate_stage(store, stage_id, runs_path)
        if report != _read_json(report_path):
            raise ValueError("Existing update report disagrees with the frozen paired rollouts")
        if report["verdict"] == "pass":
            if active == stage["snapshot_id"]:
                if _read_json(store / "receipts" / f"{stage_id}.json") != report:
                    raise ValueError("The active update lacks its matching promotion receipt")
            else:
                report, _ = gate.promote_stage(store, stage_id, runs_path)
    else:
        report, _ = gate.promote_stage(store, stage_id, runs_path, report_path=report_path)
    verdict = report["verdict"]
    if verdict in {"pass", "reject"}:
        assessment = _assessment_path(store, stage["parent_id"], candidate, stage["plan"])
        _record_assessment(assessment, report)
    return {
        "status": {"pass": "promoted", "reject": "rejected", "incomplete": "incomplete"}[verdict],
        "reason": "gate_passed" if verdict == "pass" else f"gate_{verdict}",
        "active_snapshot_id": releases.active_catalog(store).parent.name,
        "report": report,
    }
