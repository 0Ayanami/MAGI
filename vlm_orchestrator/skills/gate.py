# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Evaluate and promote staged LIBERO skills against frozen paired runs."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from pathlib import Path
from statistics import mean

from . import releases
from .catalog import SkillCatalog
from .distill import read_linked_episode
from .libero_pick_place import PickPlaceSkill

_CASE_FIELDS = (
    "task_id", "initial_state_index", "initial_state_sha256", "seed", "max_action_steps",
)
_METRICS = {"success", "duration_s", "input_tokens", "total_tokens", "action_steps"}
_RUNTIME_FIELDS = {"commit", "model", "checkpoint_manifest_sha256", "policy_seed"}
_SOURCE_FILES = {"eval_metadata.json", "rewrites.jsonl", "executed_controls.jsonl", "camera_frames.jsonl"}
_LINEAGE_FIELDS = ("stage_id", "parent_id", "candidate_id", "snapshot_id")
_SAFETY_EVENTS = {"safety_stop", "safety_violation", "workspace_violation", "collision_violation"}


def _digest(value: object, size: int = 64) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]+", value) is not None and len(value) == size


def _positive(value: object) -> bool:
    return (type(value) is int and value > 0) or (type(value) is float and math.isfinite(value) and value > 0)


def _text(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _json_object(path: Path) -> dict:
    value = json.loads(path.read_bytes())
    if not isinstance(value, dict):
        raise TypeError(f"Expected a JSON object in {path}")
    return value


def validate_candidate(candidate: dict) -> None:
    """Accept P6 manifest candidates and validate the compiled binding evidence."""
    try:
        if type(candidate["schema_version"]) is not int or candidate["schema_version"] != 1:
            raise ValueError("Unsupported candidate schema")
        if candidate["status"] != "candidate" or candidate["validation_status"] != "pending":
            raise ValueError("Expected a pending P6 skill candidate")
        manifest = PickPlaceSkill.from_manifest(candidate["manifest"])
        template = PickPlaceSkill.from_manifest(candidate["template"])
        if (
            manifest.grasp_steps != template.grasp_steps or manifest.place_steps != template.place_steps
            or (manifest.retry_empty_grasp and not template.retry_empty_grasp)
        ):
            raise ValueError("Candidate exceeds the template's action or retry budget")
        recovery = candidate["recovery"]["empty_grasp"]
        retry = manifest.retry_empty_grasp
        if (
            recovery["action"] != ("retry_once" if retry else "native_handoff")
            or type(recovery["max_retries"]) is not int or recovery["max_retries"] != int(retry)
        ):
            raise ValueError("Recovery metadata disagrees with the executable manifest")

        sources, source_ids, positive_states, positive_bindings = [], set(), set(), set()
        for row in candidate["evidence"]:
            episode_id, file_hashes = row["episode_id"], row["file_sha256"]
            if (
                not _text(episode_id) or episode_id in source_ids or type(row["task_id"]) is not int
                or not _digest(row["initial_state_sha256"]) or set(file_hashes) != _SOURCE_FILES
                or not all(_digest(value) for value in file_hashes.values())
            ):
                raise ValueError("Invalid or repeated candidate trace provenance")
            sources.append({"episode_id": episode_id, "files": file_hashes})
            source_ids.add(episode_id)
            if row["eligibility"] == "positive":
                if row["success"] is not True:
                    raise ValueError("Positive candidate trace lacks a successful outcome")
                positive_states.add(row["initial_state_sha256"])
                positive_bindings.add(tuple(row["binding"]))
        bindings = candidate["bindings"]
        pairs = {(binding["target"], binding["destination"]) for binding in bindings}
        if (
            not pairs or len(pairs) != len(bindings) or len(positive_states) < 2 or pairs != positive_bindings
            or {target for target, _ in pairs} != set(manifest.targets)
            or {destination for _, destination in pairs} != set(manifest.destinations)
            or not set(recovery["source_episode_ids"]) <= source_ids
        ):
            raise ValueError("Candidate bindings or recovery references lack matching trace evidence")
        identity = {key: candidate[key] for key in ("template", "manifest", "bindings", "recovery")}
        identity["source_hashes"] = sources
        content = json.dumps(identity, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        if hashlib.sha256(content).hexdigest() != candidate["candidate_id"]:
            raise ValueError("Candidate fingerprint does not match its contents")
    except (AttributeError, KeyError, TypeError) as error:
        raise ValueError(f"Invalid P6 candidate: {error}") from error


def validate_plan(candidate: dict, plan: dict) -> None:
    """Freeze case identities, paired runtime settings, and the promotion objective."""
    validate_candidate(candidate)
    if set(plan) != {"schema_version", "runtime", "objective", "cases"} or type(plan["schema_version"]) is not int:
        raise ValueError("Invalid gate plan fields")
    runtime, objective, cases = plan["runtime"], plan["objective"], plan["cases"]
    if (
        plan["schema_version"] != 1 or not isinstance(runtime, dict) or not _RUNTIME_FIELDS <= runtime.keys()
        or not _digest(runtime["commit"], 40) or not _text(runtime["model"])
        or not _digest(runtime["checkpoint_manifest_sha256"])
        or type(runtime["policy_seed"]) is not int or runtime["policy_seed"] < 0
    ):
        raise ValueError("Invalid frozen runtime settings")
    if (
        not isinstance(objective, dict) or set(objective) != {"metric", "min_gain"}
        or not _text(objective["metric"]) or objective["metric"] not in _METRICS
        or not _positive(objective["min_gain"])
        or (objective["metric"] == "success" and objective["min_gain"] > 1)
    ):
        raise ValueError("Invalid gate objective")
    if not isinstance(cases, list):
        raise TypeError("The gate plan needs a list of cases")

    source_tasks = {row["task_id"] for row in candidate["evidence"]}
    source_states = {row["initial_state_sha256"] for row in candidate["evidence"]}
    tasks: dict[str, set] = {"held_in": set(), "held_out": set()}
    states: dict[str, set] = {"held_in": set(), "held_out": set()}
    ids, identities = set(), set()
    numeric_fields = ("task_id", "initial_state_index", "seed", "max_action_steps")
    fields = {"id", "split", "suite", *_CASE_FIELDS}
    for row in cases:
        if (
            not isinstance(row, dict) or row.keys() != fields or not _text(row["id"])
            or row["split"] not in ("held_in", "held_out") or not _text(row["suite"])
            or not _digest(row["initial_state_sha256"])
            or any(type(row[key]) is not int or row[key] < 0 for key in numeric_fields)
            or row["max_action_steps"] == 0
        ):
            raise ValueError("Invalid frozen case identity or action budget")
        case_id, split = row["id"], row["split"]
        task = row["suite"], row["task_id"]
        state = row["initial_state_sha256"]
        identity = (*task, state, row["seed"])
        if case_id in ids or identity in identities:
            raise ValueError(f"Duplicate evaluation case {case_id}")
        if split == "held_out" and (row["task_id"] in source_tasks or state in source_states):
            raise ValueError(f"Held-out case {case_id} overlaps candidate synthesis evidence")
        tasks[split].add(task)
        states[split].add(state)
        ids.add(case_id)
        identities.add(identity)
    if not all(tasks.values()) or tasks["held_in"] & tasks["held_out"] or states["held_in"] & states["held_out"]:
        raise ValueError("Held-in and held-out must be nonempty with disjoint tasks and initial states")


def prepare_stage(store: Path, candidate: dict, plan: dict) -> dict:
    """Validate a proposal and freeze it against the active catalog."""
    validate_plan(candidate, plan)
    return releases.read_stage(store, releases.stage_candidate(store, candidate, plan).name)


def _cloud_metrics(events: list[dict], model: str) -> dict:
    requests, responses = {}, {}
    for event in events:
        kind = event["type"]
        if kind == "cloud_error":
            raise ValueError("Episode contains a cloud infrastructure error")
        if kind not in ("cloud_request", "cloud_response"):
            continue
        rows = requests if kind == "cloud_request" else responses
        call_id = event["vlm_call_id"]
        if type(call_id) is not int or call_id in rows or event["model"] != model:
            raise ValueError("Duplicate VLM call ID or wrong configured model")
        if kind == "cloud_response" and (call_id not in requests or event["served_model"] != model):
            raise ValueError("VLM response has no matching request or served a different model")
        rows[call_id] = event
    if requests.keys() != responses.keys():
        raise ValueError("VLM request/response pairs are incomplete")
    values = {"vlm_calls": len(requests)}
    for metric, field in (("input_tokens", "input_tokens"), ("output_tokens", "output_tokens"), ("total_tokens", "tokens")):
        usage = [row.get(field) for row in responses.values()]
        values[metric] = sum(usage) if all(type(value) is int and value >= 0 for value in usage) else None
    return values


def _read_arm(path: str, case: dict, runtime: dict, catalog: SkillCatalog, entry_id: str) -> dict:
    if not _text(path):
        raise ValueError("Missing recorded episode")
    directory = Path(path).resolve(strict=True)
    attempt_directory = directory.parents[1]
    attempt_files = ("config.json", "attempt.json")
    raw = {name: (attempt_directory / name).read_bytes() for name in attempt_files}
    config, attempt = (json.loads(raw[name]) for name in attempt_files)
    if attempt["status"] != "complete":
        raise ValueError("Attempt was not completed")
    same_runtime = all(type(config[key]) is type(value) and config[key] == value for key, value in runtime.items())
    if not same_runtime or config["trial"]["suite"] != case["suite"]:
        raise ValueError("Attempt runtime or suite differs from the frozen plan")

    evidence, metadata, events, used_requests = read_linked_episode(directory)
    if any(type(metadata[key]) is not type(case[key]) or metadata[key] != case[key] for key in _CASE_FIELDS):
        raise ValueError("Actual evaluator case differs from the frozen case")
    if evidence["policy_controls"] > case["max_action_steps"] or not _positive(metadata["duration_s"]):
        raise ValueError("Invalid elapsed time or execution exceeded the frozen action budget")
    episode_id = evidence["episode_id"]
    if any(event.get("trace_episode_id") != episode_id for event in events):
        raise ValueError("Event belongs to another episode")
    retrievals = [event for event in events if event["type"] == "skill_retrieval"]
    if len(retrievals) != 1 or retrievals[0]["catalog_sha256"] != catalog.sha256:
        raise ValueError("Episode did not retrieve from its frozen catalog")
    audited_manifests = {row["entry_id"]: row["manifest_sha256"] for row in retrievals[0]["candidates"]}
    if audited_manifests != {entry.id: entry.manifest_sha256 for entry in catalog.entries}:
        raise ValueError("Episode did not load the frozen catalog manifests")
    used_candidate = (
        retrievals[0]["decision"] == "selected" and retrievals[0]["selected_entry_id"] == entry_id
        and any(
            event["type"] == "skill_started" and event.get("entry_id") == entry_id
            and event.get("trace_request_id") in used_requests
            for event in events
        )
    )
    return {
        "episode_id": episode_id,
        "episode_dir": str(directory),
        "file_sha256": evidence["file_sha256"] | {
            name: hashlib.sha256(contents).hexdigest() for name, contents in raw.items()
        },
        "catalog_sha256": catalog.sha256,
        "selected_entry_id": retrievals[0].get("selected_entry_id"),
        "used_candidate": used_candidate,
        "safety_events": [event["type"] for event in events if event["type"] in _SAFETY_EVENTS],
        "success": evidence["success"],
        "duration_s": metadata["duration_s"],
        "action_steps": evidence["policy_controls"],
        **_cloud_metrics(events, runtime["model"]),
    }


def _summarize(pairs: list[dict], metric: str) -> dict:
    preserved_successes = [row for row in pairs if row["baseline"]["success"] and row["candidate"]["success"]]
    attributed = [row for row in preserved_successes if row["candidate"]["used_candidate"]]
    gains = [
        row["baseline"][metric] - row["candidate"][metric]
        for row in attributed if metric != "success" and row["baseline"][metric] is not None
        and row["candidate"][metric] is not None
    ]
    return {
        "pairs": len(pairs),
        "baseline_successes": sum(row["baseline"]["success"] for row in pairs),
        "candidate_successes": sum(row["candidate"]["success"] for row in pairs),
        "candidate_exposures": sum(row["candidate"]["used_candidate"] for row in pairs),
        "introduced_failures": [
            row["id"] for row in pairs if row["baseline"]["success"] and not row["candidate"]["success"]
        ],
        "attributed_repairs": [
            row["id"] for row in pairs if not row["baseline"]["success"]
            and row["candidate"]["success"] and row["candidate"]["used_candidate"]
        ],
        "comparable_attributed_cost_pairs": len(gains),
        "attributed_mean_cost_gain": mean(gains) if gains and metric != "success" else None,
    }


def evaluate_stage(store: Path, stage_id: str, runs_path: Path) -> dict:
    """Grade all frozen pairs and return a report without changing the active release."""
    freeze = releases.read_stage(store, stage_id)
    candidate = _json_object(store / "staging" / stage_id / "candidate.json")
    plan = freeze["plan"]
    validate_plan(candidate, plan)
    runs = _json_object(runs_path)
    if set(runs) != {"schema_version", "stage_id", "pairs"} or (
        type(runs["schema_version"]) is not int or runs["schema_version"] != 1
        or runs["stage_id"] != stage_id or not isinstance(runs["pairs"], dict)
    ):
        raise ValueError("Run index must refer to the requested frozen stage")
    report = {key: freeze[key] for key in _LINEAGE_FIELDS}
    report.update(schema_version=1, objective=plan["objective"], cases=[], reasons=[], verdict="incomplete")
    reasons = report["reasons"]
    remaining = set(runs["pairs"]) - {row["id"] for row in plan["cases"]}
    if remaining:
        reasons.append(f"Run index includes unregistered cases: {', '.join(sorted(remaining))}")
    episode_ids = {row["episode_id"] for row in candidate["evidence"]}
    catalogs = {
        "baseline": SkillCatalog.load(releases.snapshot_catalog(store, freeze["parent_id"])),
        "candidate": SkillCatalog.load(store / "staging" / stage_id / "catalog.json"),
    }
    for case in plan["cases"]:
        case_id = case["id"]
        archives = runs["pairs"].get(case_id, {})
        if not isinstance(archives, dict) or archives.keys() - {"baseline", "candidate"}:
            reasons.append(f"{case_id}: invalid arm records")
            continue
        row = {"id": case_id, "split": case["split"]}
        for arm in ("baseline", "candidate"):
            try:
                result = _read_arm(
                    archives.get(arm), case, plan["runtime"], catalogs[arm],
                    freeze["candidate_entry_id"],
                )
                if result["episode_id"] in episode_ids:
                    raise ValueError("Episode ID duplicates another arm or a source archive")
                episode_ids.add(result["episode_id"])
                row[arm] = result
            except (OSError, AttributeError, IndexError, KeyError, TypeError, ValueError) as error:
                reasons.append(f"{case_id}/{arm}: {error}")
        report["cases"].append(row)
    if reasons:
        return report

    metric, threshold = plan["objective"]["metric"], plan["objective"]["min_gain"]
    held_in = [row for row in report["cases"] if row["split"] == "held_in"]
    held_out = [row for row in report["cases"] if row["split"] == "held_out"]
    report["held_in"], report["held_out"] = (_summarize(rows, metric) for rows in (held_in, held_out))
    protected_costs = [
        row for row in report["cases"] if row["baseline"]["success"] and row["candidate"]["success"]
    ]
    if metric != "success" and any(row[arm][metric] is None for row in protected_costs for arm in ("baseline", "candidate")):
        reasons.append(f"Missing {metric} in one or more successful pairs")
        return report

    if any(row[arm]["safety_events"] for row in report["cases"] for arm in ("baseline", "candidate")):
        reasons.append("Safety stop or violation in a paired run")
    for split in ("held_in", "held_out"):
        if report[split]["introduced_failures"]:
            reasons.append(f"{split} loses previously successful cases")
    if report["held_out"]["baseline_successes"] == 0:
        reasons.append("Held-out includes no successful baseline cases")
    if metric == "success":
        gain = len(report["held_in"]["attributed_repairs"]) / len(held_in)
    else:
        gain = report["held_in"]["attributed_mean_cost_gain"]
        net = sum(row["baseline"][metric] - row["candidate"][metric] for row in protected_costs)
        report["net_cost_gain"] = net
        if net < 0:
            reasons.append("Selected cost metric worsens across the successful matched pairs")
    report["held_in_gain"] = gain
    if gain is None or gain < threshold:
        reasons.append("Held-in candidate-attributed gain falls below the frozen minimum")
    report["verdict"] = "reject" if reasons else "pass"
    return report


def _save_report(report: dict, path: Path | None) -> None:
    if path is not None:
        with path.open("x", encoding="utf-8") as output:
            output.write(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def promote_stage(
    store: Path, stage_id: str, runs_path: Path, *, report_path: Path | None = None,
) -> tuple[dict, dict | None]:
    """Recompute the report from run archives before attempting activation."""
    report = evaluate_stage(store, stage_id, runs_path)
    _save_report(report, report_path)
    pointer = releases._activate_staged(store, stage_id, report) if report["verdict"] == "pass" else None
    return report, pointer


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("init", "prepare", "evaluate", "promote", "active", "rollback"):
        command = commands.add_parser(name)
        command.add_argument("--store", type=Path, required=True)
        if name == "init":
            command.add_argument("--catalog", type=Path, required=True)
        elif name == "prepare":
            command.add_argument("--candidate", type=Path, required=True)
            command.add_argument("--plan", type=Path, required=True)
        elif name in ("evaluate", "promote"):
            command.add_argument("--stage-id", required=True)
            command.add_argument("--runs", type=Path, required=True)
            command.add_argument("--report", type=Path)
    return parser


def main() -> None:
    parser = _parser()
    args = parser.parse_args()
    try:
        if args.command == "init":
            result = releases.initialize(args.store, args.catalog)
        elif args.command == "prepare":
            candidate, plan = _json_object(args.candidate), _json_object(args.plan)
            result = prepare_stage(args.store, candidate, plan)
        elif args.command == "active":
            print(releases.active_catalog(args.store))
            return
        elif args.command == "rollback":
            result = releases.rollback(args.store)
        elif args.command == "evaluate":
            result = evaluate_stage(args.store, args.stage_id, args.runs)
            _save_report(result, args.report)
        else:
            result, _ = promote_stage(args.store, args.stage_id, args.runs, report_path=args.report)
        print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    except (OSError, TypeError, ValueError) as error:
        parser.error(str(error))
    if result.get("verdict") != "pass" and args.command in ("evaluate", "promote"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
