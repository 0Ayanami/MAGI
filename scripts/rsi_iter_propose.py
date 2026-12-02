# SPDX-License-Identifier: Apache-2.0

"""Freeze and submit a stateless proposal based on one failed RSI episode."""

import base64
import bisect
import hashlib
import json
import math
import re
import time
from pathlib import Path

from rsi_propose import (
    BASELINE, ENDPOINTS, MODEL, ROOT, digest, json_bytes, now, parse_proposal, snapshot_sources,
)


STAGES = ("plan_prompt", "monitor_prompt", "replan_prompt")
MAX_IMAGES = 64
RECOVERY_MAX_APPENDIX = 850
FRAME_RULE = (
    "Select first/last observation and the closest observation at each monitor/replan step and "
    "five simulator steps before/after. Resolve ties to the earlier observation, deduplicate, "
    "retain exact-event/endpoint samples before evenly thinning window sides to at most 64 images, "
    "and order by simulator step then primary/wrist."
)
CAMERAS = ("primary", "wrist")
FRAME_FIELDS = ("frame_index", "sim_step", "observation_wall_time_s", "observation_phase")
OBSERVABLE_FIELDS = {
    "decompose": ("subgoals", "ordered", "vlm_raw", "fallback"),
    "vlm_detect": ("status", "action", "reason", "subgoal_idx", "subgoal", "vlm_raw"),
    "rsi_replan_output": ("vlm_raw",),
    "recycle": ("new_subgoals", "recycle_count"),
    "recycle_rejected": ("reason", "vlm_raw", "recycle_count"),
    "replan_failed": ("reason", "subgoal_idx"),
    "rsi_candidate": ("target", "request_changed"),
    "skill_dispatch": ("instruction",),
}
SYSTEM_PROMPT = """依据你收到的材料，找出一个可由编排层修复的问题，提出一项最小、可执行、跨回合保留的修改。说明证据、触发条件、预计改变的实际指令或决策，以及可能受影响的正常行为。证据不足时可以返回不修改。

You see the latest failed episode, the current prompt appendices, previous appendix edits, and the original interface source. Inspect the camera observations before attributing success or failure to object identity or position. Treat monitor and planner statements as model judgments. Trace the exact dispatched instructions and decide whether the latest trajectory supports one minimal change. Do not presume the prior edit helped. Keep the frozen models, action interfaces, sensors, skills, inference cadence and evaluation budget fixed. Use runtime observations, never evaluator-only information. The change must generalize. Do not hard-code the task, a named object or destination from this episode, task IDs, initial states, rewards, or simulator truth.

Return one JSON object with keys decision, evidence, trigger, expected_change, at_risk, patch. The decision is "modify" or "no_change"; evidence is an array of short strings; trigger, expected_change, at_risk are strings. For "no_change", patch is null. For "modify", patch contains only target and instruction. Select one of "plan_prompt", "monitor_prompt", "replan_prompt" and return the exact English appendix to add to the original prompt, or replace that stage's prior appendix in full. Other stages retain their current values. Return one change or no change."""


def policy_values(policy):
    if not isinstance(policy, dict) or set(policy) != {"prompts"} or not isinstance(policy["prompts"], dict):
        raise ValueError("Iterative policy must be an object with a prompts map")
    values = {}
    for stage, instruction in policy["prompts"].items():
        if stage not in STAGES or not isinstance(instruction, str) or len(instruction) > 4000:
            raise ValueError("Invalid iterative prompt appendix")
        if instruction.strip():
            values[stage] = instruction.strip()
    return values


def updated_policy(current_policy, proposal):
    """Return an independent policy with only the proposed stage added or replaced."""
    values = policy_values(current_policy)
    patch = proposal["patch"]
    if proposal["decision"] == "no_change" and patch is None:
        return {"prompts": values}
    if proposal["decision"] != "modify" or not isinstance(patch, dict) or set(patch) != {"target", "instruction"}:
        raise ValueError("Invalid iterative patch")
    values.update(policy_values({"prompts": {patch["target"]: patch["instruction"]}}))
    if not patch["instruction"].strip():
        raise ValueError("A modification requires a nonempty prompt appendix")
    return {"prompts": values}


def visible_history(history):
    """Only expose patch history, never prior evidence, outcomes or host context."""
    entries = []
    for entry in history:
        iteration = entry["iteration"]
        if type(iteration) is not int or iteration <= (entries[-1]["iteration"] if entries else 0):
            raise ValueError("Patch history must have strictly increasing positive iteration numbers")
        patch = entry["patch"]
        if patch is not None:
            stage, instruction = patch["target"], patch["instruction"]
            if not policy_values({"prompts": {stage: instruction}}):
                raise ValueError("Patch history contains an empty edit")
            patch = {"target": stage, "instruction": instruction}
        entries.append({"iteration": iteration, "patch": patch})
    return entries


def workspace_path(path):
    resolved = Path(path).resolve()
    if not resolved.is_relative_to(ROOT):
        raise ValueError("RSI artifacts must stay in the workspace")
    return resolved


def file_digest(path):
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def read_json(path):
    return json.loads(path.read_bytes())


def atomic_json(path, value):
    temporary = path.with_name(path.name + ".writing")
    temporary.write_bytes(json_bytes(value))
    temporary.replace(path)


def clean_events(raw):
    events = []
    for row in map(json.loads, raw.splitlines()):
        kind = row["type"]
        if kind not in OBSERVABLE_FIELDS:
            continue
        step = row["sim_step"]
        if type(step) is not int or (events and step < events[-1]["sim_step"]):
            raise ValueError("Episode decision steps must be ordered")
        event = {"event": kind, "sim_step": step, "timestamp": row["timestamp"]}
        event.update({key: row[key] for key in OBSERVABLE_FIELDS[kind] if key in row})
        events.append(event)
    if not any(event["event"] == "skill_dispatch" for event in events):
        raise ValueError("Missing actual skill_dispatch events in failed episode")
    return events


def read_frame_index(raw):
    rows = []
    for row in map(json.loads, raw.splitlines()):
        selected = {key: row[key] for key in FRAME_FIELDS}
        step = selected["sim_step"]
        clock = selected["observation_wall_time_s"]
        if (type(step) is not int or selected["frame_index"] != len(rows)
                or (rows and step <= rows[-1]["sim_step"])
                or not isinstance(clock, (float, int)) or not math.isfinite(clock)):
            raise ValueError("Camera frame index is not aligned to simulator steps")
        rows.append(selected)
    if (len(rows) < 2 or rows[-1]["observation_phase"] != "endpoint"
            or any(row["observation_phase"] != "pre_action" for row in rows[:-1])):
        raise ValueError("Camera frame index lacks the final observed endpoint")
    return rows


def chosen_indices(rows, events, views):
    steps = [row["sim_step"] for row in rows]
    limit = MAX_IMAGES // views

    def closest(step):
        index = bisect.bisect_left(steps, step)
        if index == len(steps):
            return index - 1
        if index and step - steps[index - 1] <= steps[index] - step:
            return index - 1
        return index

    triggers = {event["sim_step"] for event in events if event["event"] in {
        "vlm_detect", "rsi_replan_output", "recycle", "recycle_rejected", "replan_failed",
    }}
    if any(step < steps[0] or step > steps[-1] for step in triggers):
        raise ValueError("A monitor or replan event falls outside the raw camera capture")
    required = {0, len(rows) - 1} | {closest(step) for step in triggers}
    candidates = sorted({closest(step + shift) for step in triggers for shift in (-5, 5)} - required)
    slots = limit - len(required)
    if slots < 0:
        raise ValueError("Exact event samples exceed the frozen image budget")
    if 0 < slots < len(candidates):
        candidates = [candidates[(2 * i + 1) * len(candidates) // (2 * slots)] for i in range(slots)]
    return sorted(required.union(candidates[:slots]))


def sample_video(path, rows, indices, view, out):
    import cv2

    selected = set(indices)
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"Could not decode the unannotated {view} video")
    outputs = {}
    try:
        for index, row in enumerate(rows):
            ok, frame = capture.read()
            if not ok:
                raise ValueError(f"Unannotated {view} video ended before frame {index}")
            if index not in selected:
                continue
            ok, png = cv2.imencode(".png", frame)
            if not ok:
                raise ValueError(f"Could not encode unannotated {view} frame {index}")
            relative = f"frames/step_{row['sim_step']:04d}_{view}.png"
            data = png.tobytes()
            (out / relative).write_bytes(data)
            outputs[index] = ({**row, "view": view, "path": relative, "sha256": digest(data),
                               "size_px": list(reversed(frame.shape[:2]))}, data)
        if capture.read()[0]:
            raise ValueError(f"Unannotated {view} video contains extra frames without observation steps")
    finally:
        capture.release()
    return outputs


def endpoint_url(region, endpoint):
    if endpoint is None:
        return ENDPOINTS[region or "beijing"]
    endpoint = endpoint.rstrip("/")
    if not endpoint.endswith("/chat/completions"):
        endpoint += "/chat/completions"
    if endpoint not in ENDPOINTS.values() or (region and endpoint != ENDPOINTS[region]):
        raise ValueError("Use the frozen official DashScope completions endpoint")
    return endpoint


def pack_iteration(destination, episode_dir, *, task, current_policy, patch_history,
                   model=MODEL, region=None, endpoint=None, failed=True):
    """Freeze one paid-call input. The caller supplies the already-adjudicated failure bit."""
    if failed is not True or not isinstance(task, str) or not task.strip():
        raise ValueError("Diagnosis requires a completed failed episode and its task instruction")
    started = time.perf_counter()
    destination, episode_dir = workspace_path(destination), workspace_path(episode_dir)
    endpoint = endpoint_url(region, endpoint)
    policy = {"prompts": policy_values(current_policy)}
    history = visible_history(patch_history)
    paths = {view: workspace_path(episode_dir / f"rollout_{view}_camera.mkv") for view in CAMERAS}
    frame_index = workspace_path(episode_dir / "camera_frames.jsonl")
    log = workspace_path(episode_dir / "rewrites.jsonl")
    files = [log, frame_index, *paths.values()]
    hashes = {path.name: file_digest(path) for path in files}
    context = {"task_instruction": task, "episode_outcome": "failed",
               "active_policy": policy, "patch_history": history}
    signature = {
        "context_sha256": digest(json_bytes(context)), "episode_inputs": hashes,
        "source_commit": BASELINE, "model": model, "endpoint": endpoint, "frame_rule": FRAME_RULE,
        "system_prompt_sha256": digest(SYSTEM_PROMPT.encode("utf-8")),
    }
    manifest_path = destination / "input_manifest.json"
    if manifest_path.is_file():
        frozen = read_json(manifest_path)
        if (any(frozen.get(key) != value for key, value in signature.items())
                or frozen["request_sha256"] != file_digest(destination / "request.json")):
            raise ValueError("Frozen diagnostic input no longer matches the requested episode or policy")
        return frozen
    if (destination / "call.json").exists():
        raise ValueError("Reserved call without a verifiable frozen input")
    events = clean_events(log.read_bytes())
    rows = read_frame_index(frame_index.read_bytes())
    indices = chosen_indices(rows, events, views=len(paths))
    sources = json_bytes(snapshot_sources())
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "frames").mkdir(exist_ok=True)
    views = {view: sample_video(path, rows, indices, view, destination) for view, path in paths.items()}
    evidence = {
        **context,
        "time_source": "simulator-step and observation timestamps from the unannotated camera capture",
        "event_source": "raw planner, monitor, replan, and actual skill dispatch logs",
        "events": events,
    }
    trajectory = json_bytes(evidence)
    (destination / "source_excerpts.json").write_bytes(sources)
    (destination / "trajectory.json").write_bytes(trajectory)
    parts = [{"type": "text", "text": "Original interface source excerpts:\n" + sources.decode("utf-8")},
             {"type": "text", "text": trajectory.decode("utf-8")}]
    frames = []
    for index in indices:
        for view in paths:
            entry, data = views[view][index]
            frames.append(entry)
            label = (f"{view} camera, sim_step {entry['sim_step']}, "
                     f"{entry['observation_phase']}, observation time {entry['observation_wall_time_s']}.")
            parts.extend([
                {"type": "text", "text": label},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(data).decode("ascii")}},
            ])
    body = json_bytes({"model": model, "temperature": 0, "enable_thinking": False, "max_tokens": 1600,
                       "n": 1, "stream": False, "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                                                               {"role": "user", "content": parts}]})
    (destination / "request.json").write_bytes(body)
    manifest = {**signature, "request_sha256": digest(body), "request_bytes": len(body), "source_sha256": digest(sources),
                "trajectory_sha256": digest(trajectory), "event_count": len(events), "frame_count": len(frames),
                "frames": frames, "packed_at": now(), "pack_wall_seconds": time.perf_counter() - started}
    atomic_json(manifest_path, manifest)
    return manifest


def record_model_response(folder, call, raw, recovery=None):
    call.update({"response_sha256": digest(raw), "schema_valid": False})
    proposal = None
    if call.get("http_status") is not None and not 200 <= call["http_status"] < 300:
        call["status"] = "http_error"
    else:
        try:
            reply = json.loads(raw)
            usage = reply.get("usage") or {}
            call.update({"provider_request_id": call.get("provider_request_id") or reply.get("id"),
                         "response_model": reply.get("model"), "input_tokens": usage.get("prompt_tokens"),
                         "output_tokens": usage.get("completion_tokens"), "total_tokens": usage.get("total_tokens")})
            if call["response_model"] != call["requested_model"]:
                raise ValueError("Diagnostic reply did not confirm the frozen model")
            candidate = parse_proposal(reply)
            updated_policy({"prompts": {}}, candidate)
            if recovery is not None:
                patch = candidate["patch"]
                if candidate["decision"] != "modify" or patch["target"] != recovery["target"]:
                    raise ValueError("Format recovery changed the candidate stage")
                call["recovered_appendix_chars"] = len(patch["instruction"])
                call["compactness_target_met"] = len(patch["instruction"]) <= recovery["max_appendix_chars"]
            atomic_json(folder / "proposal.json", candidate)
            proposal = candidate
            call.update({"status": "complete", "schema_valid": True})
            call.pop("error_type", None)
        except (AttributeError, ValueError, KeyError, TypeError) as exc:
            call.update({"status": "invalid_response", "error_type": type(exc).__name__})
    atomic_json(folder / "call.json", call)
    return {"status": call["status"], "proposal": proposal, "usage": call}


def submit_iteration(destination, *, key):
    """Submit the frozen request at most once, reusing its persisted response on reentry."""
    import httpx2

    folder = workspace_path(destination)
    manifest = read_json(folder / "input_manifest.json")
    body = (folder / "request.json").read_bytes()
    sha = digest(body)
    if sha != manifest["request_sha256"] or manifest["endpoint"] not in ENDPOINTS.values():
        raise ValueError("Frozen request hash or endpoint failed validation")
    call_path = folder / "call.json"
    raw_path = folder / "response_raw.json"
    call = {"requested_model": manifest["model"], "request_sha256": sha, "request_count": 1,
            "started_at": now(), "status": "attempt_started"}
    if not call_path.exists() and (not isinstance(key, str) or not key or any(char.isspace() for char in key)):
        raise ValueError("Provide the runtime DashScope credential without whitespace")
    try:
        with call_path.open("xb") as reservation:
            reservation.write(json_bytes(call))
    except FileExistsError:
        call = read_json(call_path)
        if call.get("request_sha256") != sha or call.get("requested_model") != manifest["model"]:
            raise ValueError("Recorded candidate attempt does not match frozen request")
        if not raw_path.is_file():
            state = "unresolved_attempt" if call["status"] == "attempt_started" else call["status"]
            return {"status": state, "proposal": None, "usage": call}
        raw = raw_path.read_bytes()
        if call.get("response_sha256", digest(raw)) != digest(raw):
            raise ValueError("Raw candidate response no longer matches the receipt")
        return record_model_response(folder, call, raw, manifest.get("format_recovery"))

    started = time.perf_counter()
    try:
        transport = httpx2.HTTPTransport(local_address="0.0.0.0", retries=0)
        with httpx2.Client(transport=transport, timeout=120, follow_redirects=False, trust_env=False) as client:
            response = client.post(manifest["endpoint"], content=body, headers={
                "Authorization": f"Bearer {key}", "Content-Type": "application/json",
            })
        call.update({"http_status": response.status_code, "provider_request_id": response.headers.get("x-request-id")})
    except httpx2.TransportError as exc:
        call.update({"status": "transport_error", "error_type": type(exc).__name__, "finished_at": now(),
                     "wall_seconds": time.perf_counter() - started})
        atomic_json(call_path, call)
        return {"status": call["status"], "proposal": None, "usage": call}
    call.update({"finished_at": now(), "wall_seconds": time.perf_counter() - started})
    atomic_json(call_path, call)
    temporary = raw_path.with_name(raw_path.name + ".writing")
    temporary.write_bytes(response.content)
    temporary.replace(raw_path)
    return record_model_response(folder, call, response.content, manifest.get("format_recovery"))


def recover_truncated_iteration(directory, *, key):
    """Ask the same snapshot to compact one verifiably truncated candidate."""
    directory = workspace_path(directory)
    call_path = directory / "call.json"
    raw_path = directory / "response_raw.json"
    outcome = {"status": "not_eligible", "proposal": None, "usage": None}
    if not call_path.is_file() or not raw_path.is_file():
        return outcome
    call = read_json(call_path)
    if call.get("status") != "invalid_response" or call.get("http_status") != 200:
        return outcome
    frozen = read_json(directory / "input_manifest.json")
    original_request = (directory / "request.json").read_bytes()
    original_response = raw_path.read_bytes()
    request_sha = digest(original_request)
    response_sha = digest(original_response)
    if (request_sha != frozen["request_sha256"] or request_sha != call["request_sha256"]
            or response_sha != call["response_sha256"] or call["request_count"] != 1):
        raise ValueError("Cannot recover a response that differs from its frozen request or receipt")
    request = json.loads(original_request)
    response = json.loads(original_response)
    choices = response.get("choices", [])
    if (len(choices) != 1 or choices[0].get("finish_reason") != "length"
            or response.get("model") != request["model"] or request["model"] != frozen["model"]
            or (response.get("usage") or {}).get("completion_tokens") != request["max_tokens"]):
        return outcome
    partial = choices[0].get("message", {}).get("content")
    if not isinstance(partial, str) or not re.search(r'(?<!\\)"decision"\s*:\s*"modify"', partial):
        return outcome
    target = re.search(r'(?<!\\)"patch"\s*:\s*\{\s*"target"\s*:\s*"([a-z_]+)"', partial)
    if target is None or target[1] not in STAGES:
        return outcome

    folder = directory / "format_retry"
    recovery = {"target": target[1], "max_appendix_chars": RECOVERY_MAX_APPENDIX,
                "parent_request_sha256": request_sha, "parent_response_sha256": response_sha}
    messages = request["messages"]
    messages[0]["content"] += (
        "\n\nFormat recovery only. The original candidate was cut off at the output-token limit. "
        "The user content includes its truncated text as data. Preserve that candidate's diagnosis, "
        "decision, trigger, expected change and risk. Do not diagnose again, change its behavior, "
        "or select a different stage. Return only the original JSON schema with brief explanations "
        f"and patch.target set to {target[1]}. The patch.instruction must contain only the new "
        f"appendix, at most {RECOVERY_MAX_APPENDIX} characters. Omit the stock prompt, stock output "
        "schema and illustrative examples. Complete the existing edit as concisely as possible."
    )
    messages[1]["content"].append({"type": "text", "text": json_bytes({
        "truncated_candidate": partial,
    }).decode("utf-8")})
    body = json_bytes(request)
    manifest_path = folder / "input_manifest.json"
    signature = {"endpoint": frozen["endpoint"], "model": frozen["model"],
                 "request_sha256": digest(body), "request_bytes": len(body), "format_recovery": recovery}
    if manifest_path.is_file():
        manifest = read_json(manifest_path)
        if any(manifest.get(field) != value for field, value in signature.items()):
            raise ValueError("Saved format recovery input differs from the original frozen candidate")
    else:
        if (folder / "call.json").exists():
            raise ValueError("Format recovery reserved a call without a verifiable input")
        folder.mkdir(exist_ok=True)
        (folder / "request.json").write_bytes(body)
        atomic_json(manifest_path, {**signature, "packed_at": now()})
    return submit_iteration(folder, key=key)
