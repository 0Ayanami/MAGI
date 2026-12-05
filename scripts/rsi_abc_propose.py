# SPDX-License-Identifier: Apache-2.0

"""Isolated reason-only (B) and full-trajectory (C) cloud improvement calls."""

import base64
import json
import math
import re
import subprocess
import time
from pathlib import Path

from rsi_iter_propose import (
    OBSERVABLE_FIELDS, atomic_json, endpoint_url, file_digest, policy_values, read_frame_index,
    read_json, updated_policy, visible_history, workspace_path,
)
from rsi_propose import BASELINE, MODEL, digest, json_bytes, now, parse_proposal, snapshot_sources


VIDEO_FPS = 10
CAMERAS = ("primary", "wrist")
MAX_APPENDIX_CHARS = 850
MAX_REASON_CHARS = 1400
TRACE_FIELDS = OBSERVABLE_FIELDS | {
    "decompose": (*OBSERVABLE_FIELDS["decompose"], "instruction", "vlm_latency_s"),
    "vlm_detect": (*OBSERVABLE_FIELDS["vlm_detect"], "grasp_target", "vlm_latency_s", "step_count"),
    "cloud_request": ("model",),
    "cloud_response": ("model", "served_model", "input_tokens", "output_tokens", "tokens"),
}
REASON_PROMPT = f"""Diagnose why the recorded robot episode failed. The only inputs are its task instruction, final failure and raw observable trajectory. Consider the complete primary and wrist videos, the actual action stream, and the decision logs. Identify the strongest plausible proximate cause from these observations. Treat cloud decisions as hypotheses and say when evidence is uncertain. Write a concise standalone textual reason at most {MAX_REASON_CHARS} characters, with no image, transcript, event table, task ID, patch, or recommendations for the next attempt. Output only JSON with one key: {{"reason":"..."}}."""
SUCCESS_REASON_PROMPT = f"""The recorded episode completed its task. Review the supplied observable trajectory for one concrete, avoidable inefficiency, such as repeated instructions, idle handling or unnecessary retries. Preserve effective behavior and say when you find no supported improvement. Treat cloud judgments as hypotheses. Write a concise standalone textual diagnosis at most {MAX_REASON_CHARS} characters, with no image, transcript, event table, task ID, patch, or recommendations. Output only JSON with one key: {{"reason":"..."}}."""

IMPROVEMENT_PROMPT = f"""依据你收到的材料，找出一个可由编排层修复的问题，提出一项最小、可执行、跨回合保留的修改。说明证据、触发条件、预计改变的实际指令或决策，以及可能受影响的正常行为。证据不足时可以返回不修改。

Use the provided evidence and the current prompt appendices. Treat model judgments as hypotheses. Keep both frozen models, the action and observation interfaces, sensors, skills, inference cadence, and evaluation budget fixed. Generalize the edit across tasks using runtime observations. Do not bake the current task, identities or locations from the episode, task IDs, initial states, rewards or simulator truth into the appendix, including in illustrative examples.

Return one JSON object with keys decision, evidence, trigger, expected_change, at_risk, patch. The evidence is an array of brief strings; trigger, expected_change and at_risk are brief strings. For decision "no_change", patch is null. For decision "modify", patch contains only target and instruction. Select a single target "plan_prompt", "monitor_prompt", or "replan_prompt". For instruction, supply only the new English appendix, at most {MAX_APPENDIX_CHARS} characters, replacing any old appendix at that stage. Do not include the stock prompt or existing output schema. Other stages retain their current appendices. Return one change or no change."""


def json_text(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def trace_events(path):
    events = []
    for row in map(json.loads, path.read_bytes().splitlines()):
        kind = row["type"]
        if kind not in TRACE_FIELDS:
            continue
        step = row["sim_step"]
        if type(step) is not int or (events and step < events[-1]["sim_step"]):
            raise ValueError("Observable decision events were recorded out of sequence")
        events.append({"event": kind, "sim_step": step, "timestamp": row["timestamp"],
                       **{k: row[k] for k in TRACE_FIELDS[kind] if k in row}})
    if not any(e["event"] == "skill_dispatch" for e in events):
        raise ValueError("Execution trace is missing actual skill dispatches")
    return events


def checked_controls(path, frames):
    fields = ("sim_step", "control_phase", "action", "action_sent_wall_time_s", "observation_wall_time_s")
    rows = []
    first_policy = frames[0]["sim_step"]
    camera_times = {frame["sim_step"]: frame["observation_wall_time_s"] for frame in frames}
    for raw in map(json.loads, path.read_bytes().splitlines()):
        row = {k: raw[k] for k in fields}
        step = row["sim_step"]
        action = row["action"]
        expected_phase = "policy" if step >= first_policy else "settling"
        if (type(step) is not int or step != len(rows) or row["control_phase"] != expected_phase
                or not isinstance(action, list) or len(action) != 7
                or any(type(x) not in (float, int) or not math.isfinite(x) for x in action)):
            raise ValueError(f"Invalid applied control at step {step}")
        sent, observed = (row[k] for k in fields[-2:])
        if (any(type(t) not in (float, int) or not math.isfinite(t) for t in (sent, observed))
                or observed < sent or (step + 1 in camera_times and camera_times[step + 1] != observed)):
            raise ValueError(f"Applied control does not align to the observed frame at step {step}")
        rows.append(row)
    if len(rows) != frames[-1]["sim_step"]:
        raise ValueError("Applied controls and camera observations have different endpoints")
    return rows


def encode_video(source, destination, ffmpeg, observations):
    temporary = destination.with_suffix(".building.mp4")
    subprocess.run([
        str(ffmpeg), "-nostdin", "-y", "-hide_banner", "-loglevel", "error", "-i", str(source),
        "-map", "0:v:0", "-map_metadata", "-1", "-an", "-c:v", "libx264", "-crf", "15",
        "-pix_fmt", "yuv420p", "-threads", "1", "-vsync", "0", "-movflags", "+faststart",
        str(temporary),
    ], check=True, capture_output=True)
    ffprobe = Path(ffmpeg).with_name("ffprobe.exe" if str(ffmpeg).endswith(".exe") else "ffprobe")
    probe = subprocess.check_output([
        str(ffprobe), "-v", "error", "-count_frames", "-select_streams", "v:0", "-show_entries",
        "stream=codec_name,width,height,avg_frame_rate,nb_read_frames", "-of", "json", str(temporary),
    ])
    stream, = json.loads(probe)["streams"]
    if (stream["codec_name"] != "h264" or (stream["width"], stream["height"]) != (256, 256)
            or stream["avg_frame_rate"] != f"{VIDEO_FPS}/1" or int(stream["nb_read_frames"]) != observations):
        raise ValueError("Transport video does not preserve every raw observation at its original cadence")
    temporary.replace(destination)


def media_contents(directory, video_rows):
    parts = []
    for video in video_rows:
        mp4 = (directory / video["path"]).read_bytes()
        if digest(mp4) != video["sha256"]:
            raise ValueError("Complete transport video does not match its archived hash")
        data_uri = "data:video/mp4;base64," + base64.b64encode(mp4).decode("ascii")
        if len(data_uri) >= 10_000_000:
            raise ValueError("Complete Base64 video exceeds the endpoint's per-video limit")
        parts.extend([
            {"type": "text", "text": (
                f"Complete {video['view']} camera video. Frame i corresponds to observations[i] in the supplied "
                f"trace. All {video['frames']} observed frames are included at {VIDEO_FPS} fps."
            )},
            {"type": "video_url", "video_url": {"url": data_uri}, "fps": VIDEO_FPS},
        ])
    return parts


def full_trace(directory, episode_dir, *, ffmpeg):
    directory, episode_dir = workspace_path(directory), workspace_path(episode_dir)
    names = ("rewrites.jsonl", "camera_frames.jsonl", "executed_controls.jsonl",
             *(f"rollout_{view}_camera.mkv" for view in CAMERAS))
    episode_files = {name: workspace_path(episode_dir / name) for name in names}
    episode_hashes = {name: file_digest(path) for name, path in episode_files.items()}
    manifest_path = directory / "trace_manifest.json"
    trajectory_path = directory / "trajectory.json"
    if manifest_path.is_file():
        manifest = read_json(manifest_path)
        if manifest["episode_inputs"] != episode_hashes or manifest["trajectory_sha256"] != file_digest(trajectory_path):
            raise ValueError("Full trace changed after preparation")
    else:
        observations = read_frame_index(episode_files["camera_frames.jsonl"].read_bytes())
        steps = [row["sim_step"] for row in observations]
        if steps != list(range(steps[0], steps[-1] + 1)):
            raise ValueError("Full trace needs consecutive camera observations for every policy step")
        controls = checked_controls(episode_files["executed_controls.jsonl"], observations)
        events = trace_events(episode_files["rewrites.jsonl"])
        dispatch_count = sum(e["event"] == "skill_dispatch" for e in events)
        trace = {
            "observations": observations, "executed_controls": controls, "events": events,
            "alignment": "The control at step t follows observation t and produces observation t+1. "
                         "The initial settling controls precede primary/wrist recording. The final paired frames are "
                         "the observed endpoint after the final policy action. Skill dispatches are the exact "
                         "instructions sent to the low-level policy at the stated steps. VLM judgments are unverified.",
        }
        directory.mkdir(parents=True, exist_ok=True)
        trajectory_path.write_text(json_text(trace), encoding="utf-8")
        videos = []
        for view in CAMERAS:
            raw_name = f"rollout_{view}_camera.mkv"
            output = directory / f"{view}.mp4"
            encode_video(episode_files[raw_name], output, ffmpeg, len(observations))
            videos.append({"view": view, "path": output.name, "sha256": file_digest(output),
                           "fps": VIDEO_FPS, "frames": len(observations), "source_sha256": episode_hashes[raw_name]})
        manifest = {"episode_inputs": episode_hashes, "trajectory_sha256": file_digest(trajectory_path),
                    "videos": videos, "control_count": len(controls), "observation_count": len(observations),
                    "dispatch_count": dispatch_count, "event_count": len(events)}
        atomic_json(manifest_path, manifest)
    parts = [{"type": "text", "text": trajectory_path.read_text(encoding="utf-8")}]
    parts.extend(media_contents(directory, manifest["videos"]))
    return parts, manifest


def freeze_request(directory, *, kind, system, parts, model, endpoint, max_tokens, evidence, response_format=None):
    body = json_bytes({
        "model": model, "temperature": 0, "enable_thinking": False, "max_tokens": max_tokens,
        "n": 1, "stream": False, "messages": [{"role": "system", "content": system},
                                               {"role": "user", "content": parts}],
        **({"response_format": response_format} if response_format is not None else {}),
    })
    signature = {"kind": kind, "model": model, "endpoint": endpoint, "request_sha256": digest(body),
                 "request_bytes": len(body), "system_prompt_sha256": digest(system.encode("utf-8")),
                 "evidence": evidence}
    manifest = directory / "input_manifest.json"
    if manifest.is_file():
        old = read_json(manifest)
        if any(old.get(k) != v for k, v in signature.items()) or file_digest(directory / "request.json") != signature["request_sha256"]:
            raise ValueError("Frozen call input differs from the requested evidence")
        return
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / "call.json").exists():
        raise ValueError("Recorded API attempt lacks its frozen input")
    (directory / "request.json").write_bytes(body)
    atomic_json(manifest, {**signature, "packed_at": now()})


def read_reason(response):
    choice, = response["choices"]
    if choice["finish_reason"] != "stop":
        raise ValueError("Reason reply was truncated")
    content = choice["message"]["content"].strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", content, re.DOTALL)
    value = json.loads(fenced[1] if fenced else content)
    if not isinstance(value, dict) or set(value) != {"reason"}:
        raise ValueError("Reason-only reply must contain exactly one reason string")
    reason = value["reason"]
    if (not isinstance(reason, str) or not reason.strip() or len(reason) > MAX_REASON_CHARS
            or "data:" in reason.lower()):
        raise ValueError("Reason reply exceeds its scope or character limit")
    return value


def settle_call(directory, manifest, call, raw, *, proposal_parser=parse_proposal):
    call.update({"response_sha256": digest(raw), "schema_valid": False})
    output = None
    if call.get("http_status") != 200:
        call["status"] = "http_error"
    else:
        try:
            response = json.loads(raw)
            usage = response.get("usage") or {}
            call.update({"provider_request_id": call.get("provider_request_id") or response.get("id"),
                         "response_model": response.get("model"), "input_tokens": usage.get("prompt_tokens"),
                         "output_tokens": usage.get("completion_tokens"), "total_tokens": usage.get("total_tokens")})
            if call["response_model"] != manifest["model"]:
                raise ValueError("Response does not match the frozen model snapshot")
            if manifest["kind"] == "diagnosis":
                output = read_reason(response)
                name = "reason.json"
            elif manifest["kind"] == "transport_probe":
                choice, = response["choices"]
                if choice["finish_reason"] != "stop" or not choice["message"]["content"]:
                    raise ValueError("Transport probe did not finish with a video response")
                output = {"content": choice["message"]["content"]}
                name = "probe.json"
            else:
                proposal = proposal_parser(response)
                updated_policy({"prompts": {}}, proposal)
                if proposal["patch"] and len(proposal["patch"]["instruction"]) > MAX_APPENDIX_CHARS:
                    raise ValueError("Proposed appendix exceeds its character budget")
                output = proposal
                name = "proposal.json"
            atomic_json(directory / name, output)
            call.update({"status": "complete", "schema_valid": True})
        except (AttributeError, ValueError, KeyError, TypeError) as exc:
            call.update({"status": "invalid_response", "error_type": type(exc).__name__, "validation_error": str(exc)})
    atomic_json(directory / "call.json", call)
    return {"status": call["status"], "output": output, "usage": call}


def submit_abc(directory, *, key, proposal_parser=parse_proposal):
    import httpx2

    manifest = read_json(directory / "input_manifest.json")
    payload = (directory / "request.json").read_bytes()
    sha = digest(payload)
    if sha != manifest["request_sha256"] or endpoint_url(None, manifest["endpoint"]) != manifest["endpoint"]:
        raise ValueError("Invalid frozen API payload or endpoint")
    call_path, raw_path = directory / "call.json", directory / "response_raw.json"
    call = {"requested_model": manifest["model"], "kind": manifest["kind"], "request_sha256": sha,
            "request_count": 1, "status": "attempt_started", "started_at": now()}
    if not call_path.exists() and (not isinstance(key, str) or not key or any(c.isspace() for c in key)):
        raise ValueError("Provide the runtime DashScope credential without whitespace")
    try:
        with call_path.open("xb") as reservation:
            reservation.write(json_bytes(call))
    except FileExistsError:
        call = read_json(call_path)
        if call["request_sha256"] != sha or call["requested_model"] != manifest["model"]:
            raise ValueError("Archived call does not match its frozen input")
        if not raw_path.is_file():
            status = "unresolved_attempt" if call["status"] == "attempt_started" else call["status"]
            return {"status": status, "output": None, "usage": call}
        raw = raw_path.read_bytes()
        if call.get("response_sha256", digest(raw)) != digest(raw):
            raise ValueError("Archived raw output does not match its recorded hash")
        return settle_call(directory, manifest, call, raw, proposal_parser=proposal_parser)

    started = time.perf_counter()
    try:
        transport = httpx2.HTTPTransport(local_address="0.0.0.0", retries=0)
        with httpx2.Client(transport=transport, timeout=180, follow_redirects=False, trust_env=False) as client:
            reply = client.post(manifest["endpoint"], content=payload, headers={
                "Authorization": f"Bearer {key}", "Content-Type": "application/json",
            })
        call.update({"http_status": reply.status_code, "provider_request_id": reply.headers.get("x-request-id")})
    except httpx2.TransportError as exc:
        call.update({"status": "transport_error", "error_type": type(exc).__name__, "finished_at": now(),
                     "wall_seconds": time.perf_counter() - started})
        atomic_json(call_path, call)
        return {"status": call["status"], "output": None, "usage": call}
    call.update({"finished_at": now(), "wall_seconds": time.perf_counter() - started})
    atomic_json(call_path, call)
    temporary = raw_path.with_name(raw_path.name + ".writing")
    temporary.write_bytes(reply.content)
    temporary.replace(raw_path)
    return settle_call(directory, manifest, call, reply.content, proposal_parser=proposal_parser)


def propose_abc(arm, destination, episode_dir, *, task, current_policy, patch_history,
                model=MODEL, endpoint=None, key, ffmpeg="/usr/bin/ffmpeg", failed=True,
                c_evidence="full_trace"):
    """Run the selected isolated improver and retain distinct diagnostic costs."""
    if arm not in {"B", "C"} or type(failed) is not bool or not isinstance(task, str) or not task.strip():
        raise ValueError("An independent episode outcome and an arm B or C are required")
    if c_evidence not in {"full_trace", "event_crop_v1"}:
        raise ValueError(f"Unsupported C evidence format: {c_evidence!r}")
    directory = workspace_path(destination)
    endpoint = endpoint_url(None, endpoint)
    outcome = {"task_instruction": task, "episode_outcome": "failed" if failed else "succeeded"}
    policy = {"prompts": policy_values(current_policy)}
    history = visible_history(patch_history)
    sources = json_bytes(snapshot_sources())
    common = [{"type": "text", "text": json_text({**outcome, "active_policy": policy, "patch_history": history})},
              {"type": "text", "text": "Original interface source excerpts:\n" + sources.decode("utf-8")}]
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "source_excerpts.json").write_bytes(sources)
    diagnosis = None
    if arm == "B":
        diagnosis_dir = directory / "diagnosis"
        trace_parts, trace_manifest = full_trace(diagnosis_dir, episode_dir, ffmpeg=ffmpeg)
        freeze_request(diagnosis_dir, kind="diagnosis", system=REASON_PROMPT if failed else SUCCESS_REASON_PROMPT,
                       parts=[{"type": "text", "text": json_text(outcome)}, *trace_parts],
                       model=model, endpoint=endpoint, max_tokens=550, evidence={"full_trace": trace_manifest})
        diagnosis = submit_abc(diagnosis_dir, key=key)
        if diagnosis["status"] != "complete":
            return {"status": f"diagnosis_{diagnosis['status']}", "proposal": None,
                    "usage": None, "diagnosis_usage": diagnosis["usage"]}
        evidence_parts = [{"type": "text", "text": json_text(diagnosis["output"])}]
        evidence = {"kind": "reason_only", "reason_sha256": file_digest(diagnosis_dir / "reason.json")}
    elif c_evidence == "event_crop_v1":
        from rsi_abc_crop import cropped_trace

        evidence_parts, trace_manifest = cropped_trace(directory, episode_dir, ffmpeg=ffmpeg)
        evidence = {"kind": c_evidence, **trace_manifest}
    else:
        evidence_parts, trace_manifest = full_trace(directory, episode_dir, ffmpeg=ffmpeg)
        evidence = {"kind": "full_trace", **trace_manifest}
    evidence.update({"source_commit": BASELINE, "source_sha256": digest(sources)})
    system = IMPROVEMENT_PROMPT if failed else IMPROVEMENT_PROMPT + (
        "\n\nThe previous episode succeeded. Consider one observable inefficiency only if it can be "
        "addressed while preserving the successful task behavior. Use no_change when benefit is unsupported."
    )
    freeze_request(directory, kind="proposal", system=system, parts=[*common, *evidence_parts],
                   model=model, endpoint=endpoint, max_tokens=1600, evidence=evidence)
    submission = submit_abc(directory, key=key)
    return {"status": submission["status"], "proposal": submission["output"], "usage": submission["usage"],
            "diagnosis_usage": diagnosis["usage"] if diagnosis else None}
