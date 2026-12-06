"""Run and verify one frozen, evaluator-linked LIBERO rollout."""

from __future__ import annotations

import hashlib
import json
import math
import re
import socket
import time
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from threading import Event
from types import SimpleNamespace

from vlm_orchestrator.skills.catalog import SkillCatalog
from vlm_orchestrator.skills.distill import read_linked_episode
from vlm_orchestrator.skills.gate import _cloud_metrics
from vlm_orchestrator.skills.stage_acceptance import (
    audit_recovery_views,
    audit_stage_transition,
)
from vlm_orchestrator.strategies.rsi import RSIPolicy, collect_prompt_applications

_CASE_FIELDS = ("task_id", "initial_state_index", "initial_state_sha256", "seed", "max_action_steps")
_CREDENTIALS = ("VLM_API_KEY", "DASHSCOPE_API_KEY", "OPENAI_API_KEY")
_ATTEMPT = re.compile(r"attempt-(\d+)")
_CASE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}")
_RECORD_FIELDS = {"trial", "profile", "gpu", "commands"}


class RolloutIncomplete(RuntimeError):
    """A rollout attempt was retained without a score."""


@dataclass(frozen=True)
class LaunchProfile:
    stage: Path
    checkpoint: Path
    ffmpeg: Path
    policy: Path
    catalog: Path | None = None
    skill_context: bool = False
    timeout_s: float = 600.0
    stage_acceptance: bool = False
    observation_recovery: bool = False
    libero_recovery_tools: bool = False


class _Deadline:
    def __init__(self, cancel: Event, seconds: float):
        self.cancel = cancel
        self.end = time.monotonic() + seconds

    def is_set(self) -> bool:
        return self.cancel.is_set() or time.monotonic() >= self.end

    def check(self) -> None:
        if self.cancel.is_set():
            raise RolloutIncomplete("Interrupted by experiment shutdown")
        if time.monotonic() >= self.end:
            raise RolloutIncomplete("Rollout exceeded its wall-time budget")

    def wait(self, seconds: float) -> None:
        self.cancel.wait(max(0.0, min(seconds, self.end - time.monotonic())))
        self.check()


def _read_json(path: Path) -> dict:
    return json.loads(path.read_bytes())


def _profile_receipt(profile: LaunchProfile, catalog: SkillCatalog | None) -> dict:
    return {
        "stage": str(profile.stage.resolve()),
        "checkpoint": str(profile.checkpoint.resolve()),
        "ffmpeg": str(profile.ffmpeg.resolve()),
        "policy": str(profile.policy.resolve()),
        "policy_sha256": hashlib.sha256(profile.policy.read_bytes()).hexdigest(),
        "catalog": str(profile.catalog.resolve()) if profile.catalog else None,
        "catalog_sha256": catalog.sha256 if catalog else None,
        "manifest_sha256": {entry.id: entry.manifest_sha256 for entry in catalog.entries} if catalog else {},
        "skill_context": profile.skill_context,
        "timeout_s": profile.timeout_s,
        **({"stage_acceptance": True} if profile.stage_acceptance else {}),
        **({"observation_recovery": True} if profile.observation_recovery else {}),
        **({"libero_recovery_tools": True} if profile.libero_recovery_tools else {}),
    }


def _score(
    attempt: Path, case: dict, model: str, catalog: SkillCatalog | None, policy: RSIPolicy,
    *, libero_recovery_tools: bool = False,
) -> tuple[Path, dict]:
    paths = sorted(attempt.glob("*/*/eval_metadata.json"))
    if len(paths) != 1:
        raise ValueError("Expected one evaluator metadata file two levels below the attempt")
    episode_path = paths[0].parent.resolve(strict=True)
    evidence, metadata, events, requests = read_linked_episode(episode_path)
    if any(type(metadata[field]) is not type(case[field]) or metadata[field] != case[field] for field in _CASE_FIELDS):
        raise ValueError("Evaluator identity differs from the frozen task, seed, initial state or action budget")
    duration = metadata["duration_s"]
    if (
        type(duration) not in (int, float) or not math.isfinite(duration) or duration <= 0
        or evidence["policy_controls"] > case["max_action_steps"]
    ):
        raise ValueError("Evaluator duration or action-step count differs from its budget")
    episode_id = evidence["episode_id"]
    if any(event.get("trace_episode_id") != episode_id for event in events):
        raise ValueError("Episode archive includes events from a different trace")
    retrievals = [event for event in events if event["type"] == "skill_retrieval"]
    started = [event for event in events if event["type"] == "skill_started"]
    selected = None
    if catalog is None:
        if retrievals or started:
            raise ValueError("Stock rollout unexpectedly used a skill catalog or started a skill")
    else:
        if len(retrievals) != 1 or retrievals[0]["catalog_sha256"] != catalog.sha256:
            raise ValueError("Rollout did not use the frozen skill catalog")
        expected = {entry.id: entry.manifest_sha256 for entry in catalog.entries}
        audited = {entry["entry_id"]: entry["manifest_sha256"] for entry in retrievals[0]["candidates"]}
        if audited != expected:
            raise ValueError("Rollout did not load the frozen skill manifests")
        selected = retrievals[0].get("selected_entry_id")
    active_skill = next(
        (
            event.get("entry_id") for event in started if event.get("entry_id") == selected
            and event.get("trace_request_id") in requests
        ),
        None,
    )
    applications = collect_prompt_applications(events, policy)
    tool_metrics = {}
    if libero_recovery_tools:
        release_ids = {
            event["invocation_id"] for event in events if event["type"] == "libero_release_requested"
        }
        releases = [
            event for event in events if event["type"] == "trace_dispatch"
            and event["action_source"] == "release_gripper" and event["trace_request_id"] in requests
        ]
        if len(release_ids) > 1 or any(event["trace_request_id"] not in release_ids for event in releases):
            raise ValueError("Executed release tool does not match an accepted request")
        tool_metrics = {"release_gripper": {"requested": len(release_ids), "executed": len(releases)}}
    return episode_path, {
        "episode": str(episode_path),
        "episode_id": episode_id,
        "file_sha256": evidence["file_sha256"],
        "success": evidence["success"],
        "duration_s": duration,
        "action_steps": evidence["policy_controls"],
        "catalog_sha256": catalog.sha256 if catalog else None,
        "selected_skill": selected,
        "applied_skill": active_skill,
        "prompt_applications": applications,
        "executed_prompt_applications": [app for app in applications if app["trace_request_id"] in requests],
        "stage_acceptance": audit_stage_transition(metadata),
        "recovery_views": audit_recovery_views(events, metadata),
        **tool_metrics,
        **_cloud_metrics(events, model),
    }


def _completed_attempt(paths: list[Path], frozen: dict) -> Path | None:
    complete = [
        path for path in paths
        if (path / "attempt.json").is_file() and _read_json(path / "attempt.json")["status"] == "complete"
    ]
    if len(complete) > 1:
        raise ValueError("More than one completed attempt is recorded for a scored rollout")
    if complete:
        config = _read_json(complete[0] / "config.json")
        if any(config.get(field) != value for field, value in frozen.items()):
            raise ValueError("Completed attempt differs from the frozen task, profile or runtime")
        return complete[0]
    return None


def _execute(attempt: Path, commands: dict, env: dict, key: str, ports: tuple[int, int], deadline: _Deadline) -> None:
    from scripts import rsi_run

    for port in ports:
        with socket.socket() as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            probe.bind(("127.0.0.1", port))
    try:
        with ExitStack() as stack:
            def start(name: str, service_env: dict):
                log = stack.enter_context((attempt / f"{name}.log").open("wb"))
                return rsi_run.launch(stack, commands[name], log, service_env)

            deadline.check()
            policy = start("policy", env)
            rsi_run.ready(policy, ports[1], deadline)
            proxy = start("proxy", env | {"VLM_API_KEY": key})
            rsi_run.ready(proxy, ports[0], deadline)
            evaluator = start("eval", env)
            while evaluator.poll() is None:
                if policy.poll() is not None or proxy.poll() is not None:
                    raise RolloutIncomplete("Policy or proxy service exited during evaluation")
                deadline.wait(0.5)
            if evaluator.returncode:
                raise RolloutIncomplete(f"LIBERO evaluator exited with status {evaluator.returncode}")
    except RuntimeError:
        deadline.check()
        raise


def run_rollout(
    batch: Path,
    case: dict,
    runtime: dict,
    profile: LaunchProfile,
    *,
    gpu: int,
    ports: tuple[int, int],
    key: str,
    cancel: Event,
    retry: str | None,
) -> tuple[Path, dict]:
    """Run a scored rollout or resume its single verified completed attempt."""
    from scripts import rsi_run

    case_id = case.get("case_id", case.get("id"))
    if not isinstance(case_id, str) or _CASE_ID.fullmatch(case_id) is None:
        raise ValueError("Invalid frozen case ID")
    if _RECORD_FIELDS.intersection(runtime):
        raise ValueError("Runtime keys conflict with reserved attempt fields")
    if profile.skill_context and profile.catalog is None:
        raise ValueError("Skill context requires a frozen skill catalog")
    if not math.isfinite(profile.timeout_s) or profile.timeout_s <= 0:
        raise ValueError("Rollout timeout must be a positive finite duration")
    if not key or any(char.isspace() for char in key):
        raise ValueError("Invalid cloud credential")
    catalog = SkillCatalog.load(profile.catalog) if profile.catalog else None
    prompt_policy = RSIPolicy.load(str(profile.policy))
    frozen = runtime | {"trial": case, "profile": _profile_receipt(profile, catalog)}
    case_dir = batch / "trials" / case_id
    previous = sorted(
        path for path in case_dir.glob("attempt-*") if path.is_dir() and _ATTEMPT.fullmatch(path.name)
    )
    complete = _completed_attempt(previous, frozen)
    if complete is not None:
        episode, metrics = _score(complete, case, runtime["model"], catalog, prompt_policy,
                                  libero_recovery_tools=profile.libero_recovery_tools)
        if _read_json(complete / "metrics.json") != metrics:
            raise ValueError("Completed metrics differ from the evaluator archive")
        return episode, metrics
    if previous and not (retry and retry.strip()):
        raise RolloutIncomplete(f"Preserved interrupted attempts for {case_id}; supply a retry reason")

    launch_args = SimpleNamespace(gpu=gpu, proxy_port=ports[0], policy_port=ports[1],
                                  model=runtime["model"], base_url=runtime["base_url"])
    commands, env = rsi_run.runtime_commands(
        launch_args, profile.stage, profile.checkpoint,
        xla_memory_fraction=runtime["xla_memory_fraction"], ffmpeg=profile.ffmpeg,
    )
    for variable in _CREDENTIALS:
        env.pop(variable, None)

    number = max((int(_ATTEMPT.fullmatch(path.name)[1]) for path in previous), default=0) + 1
    attempt = case_dir / f"attempt-{number:02d}"
    attempt.mkdir(parents=True)
    policy, proxy, evaluator = commands
    proxy += ["--rsi-policy", str(profile.policy), "--log-dir", str(attempt)]
    if profile.catalog:
        proxy += ["--skill-catalog", str(profile.catalog)]
    if profile.skill_context:
        proxy += ["--skill-context"]
    if profile.stage_acceptance:
        proxy += ["--stage-acceptance"]
    if profile.observation_recovery:
        proxy += ["--observation-recovery"]
        evaluator += ["--observation-recovery"]
    if profile.libero_recovery_tools:
        proxy[proxy.index("--recovery-mode") + 1] = "libero_tools"
        evaluator += ["--libero-recovery-tools"]
    evaluator += [
        "--task-suite-name", case["suite"], "--task-id", str(case["task_id"]),
        "--expected-task-name", case["task_filter"],
        "--initial-state-index", str(case["initial_state_index"]), "--seed", str(case["seed"]),
        "--video-out-path", str(attempt / "videos"), "--linked-trace",
    ]
    commands = {"policy": policy, "proxy": proxy, "eval": evaluator}
    rsi_run.write_json(attempt / "config.json", frozen | {"gpu": gpu, "commands": commands})
    ledger = {
        "status": "running",
        "started_at": datetime.now(timezone.utc).isoformat(),
        "gpu": gpu,
    }
    if previous:
        ledger["retry_reason"] = retry
    rsi_run.write_json(attempt / "attempt.json", ledger)
    print(f"{batch.name}/{case_id}: starting {attempt.name} on GPU {gpu}", flush=True)

    started_at = time.monotonic()
    try:
        _execute(attempt, commands, env, key, ports, _Deadline(cancel, profile.timeout_s))
        episode, metrics = _score(attempt, case, runtime["model"], catalog, prompt_policy,
                                  libero_recovery_tools=profile.libero_recovery_tools)
        rsi_run.write_json(attempt / "metrics.json", metrics)
    except (OSError, KeyError, TypeError, ValueError, RuntimeError) as error:
        ledger["status"] = "interrupted" if cancel.is_set() else "infrastructure_error"
        ledger["reason"] = f"{type(error).__name__}: {error}"
        raise RolloutIncomplete(f"{case_id}/{attempt.name}: {ledger['reason']}") from error
    else:
        ledger["status"] = "complete"
        print(f"{batch.name}/{case_id}: success={metrics['success']}, "
              f"steps={metrics['action_steps']}, VLM calls={metrics['vlm_calls']}", flush=True)
        return episode, metrics
    finally:
        ledger["wall_s"] = round(time.monotonic() - started_at, 3)
        ledger["finished_at"] = datetime.now(timezone.utc).isoformat()
        rsi_run.write_json(attempt / "attempt.json", ledger)
