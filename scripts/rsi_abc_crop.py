# SPDX-License-Identifier: Apache-2.0

"""Pack deterministic, bounded trajectory evidence from observable episode files."""

import base64
import io
import json
import re
import subprocess

from rsi_iter_propose import atomic_json, file_digest, read_frame_index, read_json, workspace_path
from rsi_propose import digest


CAMERAS = ("primary", "wrist")
SIZE = (256, 256)
MAX_PAIRED_TIMES = 32
MAX_TEXT_BYTES = 48_000
MAX_JPEG_BYTES = 24_000
JPEG_QUALITIES = (86, 78, 70, 62, 54)
EVENT_RADIUS = 5
CONTROL_RADIUS = 2
MAX_EVENT_TEXT_BYTES = 600
EVENT_ANCHORS = {"vlm_detect", "rsi_replan_output", "recycle", "recycle_rejected", "replan_failed"}
RULE = (
    "Keep endpoints, then exact monitor/replan steps, then changes in actually dispatched instructions, "
    "then +/-5 steps around those events, then both observations bracketing any crossing of zero by "
    "the gripper command. In each tier, remove duplicate times, sort by step and retain evenly spaced "
    "midpoints if the remaining time budget is smaller. Gripper transition labels track the command channel."
)


def json_text(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def select_steps(steps, controls, events):
    """Return selected steps and the source tier that retained each one."""
    by_step = set(steps)
    anchors = {event["sim_step"] for event in events if event["event"] in EVENT_ANCHORS}
    changes = set()
    previous_instruction = None
    for event in events:
        if event["event"] == "skill_dispatch" and event["instruction"] != previous_instruction:
            changes.add(event["sim_step"])
            previous_instruction = event["instruction"]
    if not anchors.union(changes) <= by_step:
        raise ValueError("Observable decision or dispatch has no aligned camera observation")
    nearby = {max(steps[0], min(steps[-1], step + offset))
              for step in anchors.union(changes) for offset in (-EVENT_RADIUS, EVENT_RADIUS)}
    gripper = set()
    for previous, current in zip(controls, controls[1:]):
        if (previous["action"][-1] > 0) != (current["action"][-1] > 0):
            gripper.update((current["sim_step"], current["sim_step"] + 1))
    selected = {}
    tiers = (
        ("endpoint", {steps[0], steps[-1]}), ("decision", anchors), ("dispatch_change", changes),
        ("event_context", nearby), ("gripper_command_transition", gripper & by_step),
    )
    for reason, candidates in tiers:
        slots = MAX_PAIRED_TIMES - len(selected)
        if not slots:
            break
        available = sorted(candidates.difference(selected))
        if slots < len(available):
            available = [available[(2 * i + 1) * len(available) // (2 * slots)] for i in range(slots)]
        selected.update((step, reason) for step in available)
    return dict(sorted(selected.items()))


def shorten(text, byte_limit=MAX_EVENT_TEXT_BYTES):
    encoded = text.encode("utf-8")
    return encoded[:byte_limit].decode("utf-8", errors="ignore")


def reported_fields(row, raw):
    """Keep provider fields that were not retained unchanged in the parsed event."""
    stripped = raw.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", stripped, re.DOTALL)
    try:
        reported = json.loads(fenced[1] if fenced else stripped)
    except json.JSONDecodeError:
        reported = None
    if not isinstance(reported, dict):
        prefix = shorten(raw)
        return {"raw_unparsed": prefix, "raw_unparsed_clipped": raw != prefix}
    keys = ("status", "action", "reason", "instruction", "grasp_target", "place_destination", "done",
            "subgoals", "remaining", "ordered")
    changed = {key: reported[key] for key in keys if key in reported and reported[key] != row.get(key)}
    compact = json_text(changed)
    if len(compact.encode("utf-8")) > 2 * MAX_EVENT_TEXT_BYTES:
        return {"reported_prefix": shorten(compact, 2 * MAX_EVENT_TEXT_BYTES), "reported_clipped": True}
    return {"reported": changed} if changed else {}


def compact_events(events):
    decisions, dispatch_runs = [], []
    for original in events:
        kind = original["event"]
        if kind == "skill_dispatch":
            instruction = original["instruction"]
            if not dispatch_runs or dispatch_runs[-1]["instruction"] != instruction:
                dispatch_runs.append({"instruction": instruction, "steps": []})
            dispatch_runs[-1]["steps"].append(original["sim_step"])
            continue
        if kind in {"cloud_request", "cloud_response"}:
            continue
        omitted = {"timestamp", "vlm_latency_s", "step_count", "vlm_raw"}
        row = {key: value for key, value in original.items() if key not in omitted}
        raw = original.get("vlm_raw")
        if isinstance(raw, str):
            row.update(reported_fields(row, raw))
        reason = row.get("reason")
        if isinstance(reason, str) and shorten(reason) != reason:
            row.update(reason=shorten(reason), reason_clipped=True)
        decisions.append(row)
    return decisions, dispatch_runs


def trajectory_text(frames, selected, controls, events, label_bytes):
    decisions, dispatch_runs = compact_events(events)
    observations = [{**frame, "selected_for": selected[frame["sim_step"]]}
                    for frame in frames if frame["sim_step"] in selected]
    trace = {
        "scope": "Event-cropped RGB observations and actual runtime decisions and executed controls. "
                 "Camera observations precede the control at the same step and include the final endpoint. "
                 "VLM judgments are unverified. The last action channel records commanded gripper input. "
                 "A reported action can differ from the executed decision.",
        "observations": observations,
        "events": decisions,
        "dispatch_runs": dispatch_runs,
        "controls": {"columns": ["sim_step", "action"], "radius_steps": CONTROL_RADIUS, "rows": []},
    }
    base = len(json_text(trace).encode("utf-8")) + label_bytes
    if base > MAX_TEXT_BYTES:
        raise ValueError("Observable decision and dispatch records exceed the frozen text budget")
    controls_by_step = {row["sim_step"]: row["action"] for row in controls}
    centers = sorted(selected, key=lambda step: selected[step] not in {"decision", "dispatch_change"})
    offsets = [0] + [signed for radius in range(1, CONTROL_RADIUS + 1) for signed in (-radius, radius)]
    ordered = dict.fromkeys(center + offset for offset in offsets for center in centers
                            if center + offset in controls_by_step)
    included = []
    used = base
    for step in ordered:
        control = [step, controls_by_step[step]]
        size = len(json_text(control).encode("utf-8")) + bool(included)
        if used + size <= MAX_TEXT_BYTES:
            included.append(control)
            used += size
    trace["controls"]["rows"] = sorted(included)
    return json_text(trace), len(included), len(ordered), len(decisions), sum(len(run["steps"]) for run in dispatch_runs)


def decode_ffmpeg(ffmpeg, path, indices):
    # PPM over a pipe preserves the raw RGB pixels and makes dimensions auditable.
    selection = "+".join(fr"eq(n\,{index})" for index in indices)
    result = subprocess.run([
        str(ffmpeg), "-nostdin", "-hide_banner", "-loglevel", "error", "-threads", "1", "-i", str(path),
        "-map", "0:v:0", "-vf", f"select={selection}", "-vsync", "0", "-c:v", "ppm", "-f", "image2pipe", "pipe:1",
    ], capture_output=True, check=False)
    if result.returncode:
        raise ValueError(f"FFmpeg could not decode cropped observations: {result.stderr.decode(errors='replace')}")
    stream = io.BytesIO(result.stdout)
    rgb_size = SIZE[0] * SIZE[1] * 3
    decoded = {}
    for index in indices:
        if (stream.readline().strip() != b"P6" or tuple(map(int, stream.readline().split())) != SIZE
                or stream.readline().strip() != b"255"):
            raise ValueError(f"FFmpeg frame {index} does not have the recorded RGB dimensions")
        data = stream.read(rgb_size)
        if len(data) != rgb_size:
            raise ValueError(f"FFmpeg frame {index} is incomplete")
        decoded[index] = data
    if stream.read(1):
        raise ValueError("FFmpeg returned extra frames outside the crop")
    return decoded


def decode_opencv(path, indices):
    """Local decoder for environments with OpenCV and no FFmpeg executable."""
    import cv2

    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"Could not open original camera recording {path.name}")
    decoded = {}
    expected = set(indices)
    try:
        for index in range(indices[-1] + 1):
            ok, frame = capture.read()
            if not ok or (frame.shape[1], frame.shape[0]) != SIZE:
                raise ValueError(f"Original frame {index} is missing or has unexpected dimensions")
            if index in expected:
                decoded[index] = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).tobytes()
        if capture.read()[0]:
            raise ValueError("Original camera has extra frames beyond the indexed endpoint")
    finally:
        capture.release()
    return decoded


def encode_frame(pixels):
    from PIL import Image

    photo = Image.frombytes("RGB", SIZE, pixels)
    for quality in JPEG_QUALITIES:
        buffer = io.BytesIO()
        photo.save(buffer, format="JPEG", quality=quality, subsampling=0, optimize=True, progressive=False)
        encoded = buffer.getvalue()
        if len(encoded) <= MAX_JPEG_BYTES:
            return encoded, quality
    raise ValueError("A complete selected observation exceeds its frozen JPEG byte budget")


def frame_label(frame):
    return f"Raw {frame['view']} camera, sim_step {frame['sim_step']}, {frame['observation_phase']}."


def image_contents(directory, entries):
    parts = []
    for frame in entries:
        jpeg = (directory / frame["path"]).read_bytes()
        if len(jpeg) != frame["bytes"] or len(jpeg) > MAX_JPEG_BYTES or digest(jpeg) != frame["sha256"]:
            raise ValueError("Cropped image does not match its frozen SHA or byte budget")
        parts.extend([
            {"type": "text", "text": frame_label(frame)},
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")}},
        ])
    return parts


def cropped_trace(directory, episode_dir, *, ffmpeg):
    """Return the crop's exact request content and its source/artifact manifest.

    ffmpeg may be an explicit executable path, including native Windows paths.
    Pass None to decode a local archive with OpenCV. Both decoders emit RGB24.
    """
    from rsi_abc_propose import checked_controls, trace_events

    directory, episode_dir = workspace_path(directory), workspace_path(episode_dir)
    names = ("rewrites.jsonl", "camera_frames.jsonl", "executed_controls.jsonl",
             *(f"rollout_{view}_camera.mkv" for view in CAMERAS))
    sources = {name: workspace_path(episode_dir / name) for name in names}
    signature = {
        "kind": "cropped_trace", "episode_inputs": {key: file_digest(path) for key, path in sources.items()},
        "selection_version": 1, "frame_rule": RULE, "max_paired_times": MAX_PAIRED_TIMES,
        "max_text_bytes": MAX_TEXT_BYTES, "max_jpeg_bytes_per_frame": MAX_JPEG_BYTES,
        "event_radius_steps": EVENT_RADIUS, "control_radius_steps": CONTROL_RADIUS,
        "decoder": "opencv_rgb24" if ffmpeg is None else "ffmpeg_ppm_rgb24",
        "jpeg": {"encoder": "Pillow", "quality_preference": list(JPEG_QUALITIES),
                 "subsampling": 0, "optimize": True, "progressive": False},
    }
    manifest_path, text_path = directory / "trace_manifest.json", directory / "trajectory.json"
    archived = manifest_path.is_file()
    if archived:
        manifest = read_json(manifest_path)
        if any(manifest.get(k) != v for k, v in signature.items()) or file_digest(text_path) != manifest["trajectory_sha256"]:
            raise ValueError("Cropped trace differs from the frozen raw evidence or crop rule")
    else:
        rows = read_frame_index(sources["camera_frames.jsonl"].read_bytes())
        steps = [row["sim_step"] for row in rows]
        if steps != list(range(steps[0], steps[-1] + 1)):
            raise ValueError("Cropped evidence requires contiguous observations for the whole episode")
        controls = checked_controls(sources["executed_controls.jsonl"], rows)
        events = trace_events(sources["rewrites.jsonl"])
        selected = select_steps(steps, controls, events)
        retained = [row for row in rows if row["sim_step"] in selected]
        indices = [row["frame_index"] for row in retained]
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "frames").mkdir(exist_ok=True)
        decoded = {}
        for view in CAMERAS:
            path = sources[f"rollout_{view}_camera.mkv"]
            decoded[view] = decode_opencv(path, indices) if ffmpeg is None else decode_ffmpeg(ffmpeg, path, indices)
        entries = []
        for row in retained:
            for view in CAMERAS:
                pixels = decoded[view][row["frame_index"]]
                encoded, quality = encode_frame(pixels)
                relative = f"frames/step_{row['sim_step']:04d}_{view}.jpg"
                (directory / relative).write_bytes(encoded)
                entries.append({**row, "view": view, "path": relative, "size_px": list(SIZE),
                                "sha256": digest(encoded), "source_rgb24_sha256": digest(pixels),
                                "bytes": len(encoded), "quality": quality})
        label_bytes = sum(len(frame_label(frame).encode("utf-8")) for frame in entries)
        trajectory, saved, eligible, decisions, dispatches = trajectory_text(rows, selected, controls, events, label_bytes)
        (directory / "trajectory.json").write_bytes(trajectory.encode("utf-8"))
        manifest = {**signature, "trajectory_sha256": digest(trajectory.encode("utf-8")),
                    "frames": entries, "frame_count": len(entries), "observation_count": len(retained),
                    "source_observation_count": len(rows), "control_count": saved, "eligible_control_count": eligible,
                    "source_control_count": len(controls), "event_count": decisions, "dispatch_count": dispatches,
                    "text_bytes": len(trajectory.encode("utf-8")) + label_bytes,
                    "jpeg_bytes": sum(frame["bytes"] for frame in entries)}
    parts = [{"type": "text", "text": text_path.read_text(encoding="utf-8")}]
    parts.extend(image_contents(directory, manifest["frames"]))
    text_bytes = sum(len(part["text"].encode("utf-8")) for part in parts if part["type"] == "text")
    if text_bytes != manifest["text_bytes"] or text_bytes > MAX_TEXT_BYTES or len(manifest["frames"]) > 2 * MAX_PAIRED_TIMES:
        raise ValueError("Archived crop exceeds its frozen text or image-count budget")
    serialized = json_text(parts).encode("utf-8")
    evidence = {"evidence_parts_bytes": len(serialized), "evidence_parts_sha256": digest(serialized)}
    if archived:
        if any(manifest.get(key) != value for key, value in evidence.items()):
            raise ValueError("Archived crop does not match its frozen evidence parts")
    else:
        manifest.update(evidence)
        atomic_json(manifest_path, manifest)
    return parts, manifest
