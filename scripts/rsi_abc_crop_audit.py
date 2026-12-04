# SPDX-License-Identifier: Apache-2.0

"""Rebuild and independently audit cropped C packets from archived A failures."""

import argparse
import base64
import hashlib
import io
import json
import re
import tempfile
from itertools import groupby
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
VIEWS = ("primary", "wrist")
MAX_PAIRED_TIMES = 32
MAX_TEXT_BYTES = 48_000
JPEG_QUALITIES = (86, 78, 70, 62, 54)
MAX_JPEG_BYTES = 24_000
OBSERVATION_KEYS = {"frame_index", "sim_step", "observation_wall_time_s", "observation_phase"}
DECISION_FIELDS = {
    "decompose": ("subgoals", "ordered", "fallback", "instruction"),
    "vlm_detect": ("status", "action", "reason", "subgoal_idx", "subgoal", "grasp_target"),
    "rsi_replan_output": (),
    "recycle": ("new_subgoals", "recycle_count"),
    "recycle_rejected": ("reason", "recycle_count"),
    "replan_failed": ("reason", "subgoal_idx"),
    "rsi_candidate": ("target", "request_changed"),
}
ANCHORS = {"vlm_detect", "rsi_replan_output", "recycle", "recycle_rejected", "replan_failed"}
REPORTED_FIELDS = (
    "status", "action", "reason", "instruction", "grasp_target", "place_destination", "done",
    "subgoals", "remaining", "ordered",
)
EVIDENCE_SCOPE = (
    "Event-cropped RGB observations and actual runtime decisions and executed controls. "
    "Camera observations precede the control at the same step and include the final endpoint. "
    "VLM judgments are unverified. The last action channel records commanded gripper input. "
    "A reported action can differ from the executed decision."
)
SOURCE_NAMES = (
    "rewrites.jsonl", "camera_frames.jsonl", "executed_controls.jsonl",
    *(f"rollout_{view}_camera.mkv" for view in VIEWS),
)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_bytes())


def read_lines(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def prefix(text, size):
    return text.encode("utf-8")[:size].decode("utf-8", errors="ignore")


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as content:
        for block in iter(lambda: content.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def archived_episodes(archive):
    admitted = read_json(archive / "admission.json")["selected"]
    check(len(admitted) == 8 and len({row["case_id"] for row in admitted}) == 8,
          "Expected eight distinct admitted archival cases")
    for case in admitted:
        metadata = (archive / case["screen_eval_metadata"]).resolve()
        check(metadata.is_relative_to(archive / "trials")
              and case["screen_trial"].endswith("-r01-A")
              and case["screen_trial"] in metadata.parts,
              f"Invalid admitted A path for {case['case_id']}")
        check(file_hash(metadata) == case["screen_eval_sha256"],
              f"Archived A evaluator digest differs for {case['case_id']}")
        trial = read_json(metadata.parents[2] / "config.json")["trial"]
        score = read_json(metadata)
        check(trial["arm"] == "A" and trial["round"] == 1 and trial["phase"] == "screen"
              and trial["case_id"] == case["case_id"] and score["success"] is False
              and score.get("infrastructure_error") is None,
              f"Archived A is not a scored baseline failure for {case['case_id']}")
        yield case["case_id"], metadata.parent


def decision_and_dispatch(source):
    dispatch = [row for row in source if row["type"] == "skill_dispatch"]
    grouped = [
        {"instruction": instruction, "steps": [row["sim_step"] for row in rows]}
        for instruction, rows in groupby(dispatch, key=lambda row: row["instruction"])
    ]
    decisions = []
    for raw in source:
        kind = raw["type"]
        if kind not in DECISION_FIELDS:
            continue
        event = {"event": kind, "sim_step": raw["sim_step"],
                 **{field: raw[field] for field in DECISION_FIELDS[kind] if field in raw}}
        content = raw.get("vlm_raw")
        if isinstance(content, str):
            fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", content.strip(), re.DOTALL)
            try:
                payload = json.loads(fence[1] if fence else content)
            except json.JSONDecodeError:
                payload = None
            if isinstance(payload, dict):
                changed = {field: payload[field] for field in REPORTED_FIELDS
                           if field in payload and payload[field] != event.get(field)}
                if len(compact(changed)) > 1200:
                    event.update(reported_prefix=prefix(compact(changed).decode("utf-8"), 1200),
                                 reported_clipped=True)
                elif changed:
                    event["reported"] = changed
            else:
                clipped = prefix(content, 600)
                event.update(raw_unparsed=clipped, raw_unparsed_clipped=clipped != content)
        reason = event.get("reason")
        if isinstance(reason, str) and len(reason.encode("utf-8")) > 600:
            event.update(reason=prefix(reason, 600), reason_clipped=True)
        decisions.append(event)
    return decisions, grouped


def expected_selection(frames, controls, decisions, dispatch_runs):
    all_steps = {frame["sim_step"] for frame in frames}
    begin, end = min(all_steps), max(all_steps)
    decision_steps = {row["sim_step"] for row in decisions if row["event"] in ANCHORS}
    dispatch_steps = {row["steps"][0] for row in dispatch_runs}
    around = {min(end, max(begin, step + delta)) for step in decision_steps | dispatch_steps
              for delta in (-5, 5)}
    gripper = set()
    for previous, current in zip(controls, controls[1:]):
        if (previous["action"][-1] > 0) != (current["action"][-1] > 0):
            gripper.update((current["sim_step"], current["sim_step"] + 1))
    selected = {}
    for name, tier in (
        ("endpoint", {begin, end}), ("decision", decision_steps), ("dispatch_change", dispatch_steps),
        ("event_context", around), ("gripper_command_transition", gripper & all_steps),
    ):
        candidates = sorted(tier.difference(selected))
        n = min(len(candidates), MAX_PAIRED_TIMES - len(selected))
        for i in range(n):
            index = ((2 * i + 1) * len(candidates)) // (2 * n)
            selected[candidates[index]] = name
    return dict(sorted(selected.items()))


def verify_controls(trace, source, selected, labels_bytes):
    packet = trace["controls"]
    check(set(packet) == {"columns", "radius_steps", "rows"}
          and packet["columns"] == ["sim_step", "action"] and packet["radius_steps"] == 2,
          "Unexpected compact control schema")
    source_by_step = {row["sim_step"]: row["action"] for row in source}
    centers = sorted(selected, key=lambda step: selected[step] not in {"decision", "dispatch_change"})
    possible = list(dict.fromkeys(step + delta for delta in (0, -1, 1, -2, 2) for step in centers
                                 if step + delta in source_by_step))
    empty = {**trace, "controls": {**packet, "rows": []}}
    remaining = MAX_TEXT_BYTES - labels_bytes - len(compact(empty))
    expected = []
    for step in possible:
        row = [step, source_by_step[step]]
        size = len(compact(row)) + int(bool(expected))
        if size <= remaining:
            expected.append(row)
            remaining -= size
    check(packet["rows"] == sorted(expected), "Applied control vectors or text-budget selection differ")
    return len(expected), len(possible)


def verify_frames(directory, episode, records, selected):
    import cv2
    from PIL import Image

    check([(row["sim_step"], row["view"]) for row in records]
          == [(step, view) for step in selected for view in VIEWS],
          "Media is not ordered as primary/wrist for every selected time")
    for view in VIEWS:
        source = episode / f"rollout_{view}_camera.mkv"
        wanted = {row["frame_index"]: row for row in records if row["view"] == view}
        capture = cv2.VideoCapture(str(source))
        check(capture.isOpened(), f"Unable to read raw lossless {view} camera")
        try:
            for index in range(max(wanted) + 1):
                success, frame = capture.read()
                check(success, f"Unannotated {view} source ended before frame {index}")
                if index not in wanted:
                    continue
                record = wanted[index]
                check(set(record) == OBSERVATION_KEYS | {
                    "view", "path", "size_px", "sha256", "source_rgb24_sha256", "bytes", "quality",
                }, "Unexpected frame manifest fields")
                path = directory / record["path"]
                check(path.resolve().is_relative_to(directory.resolve()),
                      "Rendered image points outside the evidence packet")
                content = path.read_bytes()
                check(record["size_px"] == [256, 256] and frame.shape == (256, 256, 3)
                      and len(content) == record["bytes"] <= MAX_JPEG_BYTES
                      and sha256(content) == record["sha256"], "Rendered image size or digest mismatch")
                rgb24 = frame[:, :, ::-1].tobytes()
                check(sha256(rgb24) == record["source_rgb24_sha256"],
                      f"Selected source RGB24 digest mismatch for {view} frame {index}")
                for quality in JPEG_QUALITIES:
                    with io.BytesIO() as buffer:
                        Image.frombytes("RGB", (256, 256), rgb24).save(
                            buffer, format="JPEG", quality=quality, optimize=True, subsampling=0,
                            progressive=False,
                        )
                        encoded = buffer.getvalue()
                    if len(encoded) <= MAX_JPEG_BYTES:
                        break
                check(quality == record["quality"] and encoded == content,
                      f"Image is not the budgeted exact re-encode of raw {view} frame {index}")
            check(not capture.read()[0], f"Raw {view} source has frames after the indexed endpoint")
        finally:
            capture.release()


def verify_request_parts(trajectory, records, parts):
    check(parts[0] == {"type": "text", "text": trajectory.decode("utf-8")},
          "Trace bytes differ from the request's first text part")
    check(len(parts) == 1 + 2 * len(records), "Unexpected evidence request parts")
    text_bytes = len(trajectory)
    for index, record in enumerate(records):
        label, image = parts[2 * index + 1:2 * index + 3]
        expected = f"Raw {record['view']} camera, sim_step {record['sim_step']}, {record['observation_phase']}."
        check(label == {"type": "text", "text": expected}, "Unexpected camera observation label")
        check(image["type"] == "image_url" and set(image) == {"type", "image_url"}
              and set(image["image_url"]) == {"url"}, "Unexpected evidence media fields")
        mime, data = image["image_url"]["url"].split(",", 1)
        check(mime == "data:image/jpeg;base64" and sha256(base64.b64decode(data, validate=True)) == record["sha256"],
              "Request image bytes or ordering changed")
        text_bytes += len(expected.encode("utf-8"))
    check(text_bytes <= MAX_TEXT_BYTES, "Evidence text exceeds the frozen budget")
    return text_bytes


def check_packet(directory, episode, parts, manifest):
    raw_frames = read_lines(episode / "camera_frames.jsonl")
    raw_by_step = {row["sim_step"]: row for row in raw_frames}
    trajectory = (directory / "trajectory.json").read_bytes()
    trace = json.loads(trajectory)
    check(set(trace) == {"scope", "observations", "events", "dispatch_runs", "controls"},
          "Unexpected trajectory schema")
    check(trace["scope"] == EVIDENCE_SCOPE, "Unexpected non-observation text in trajectory")
    check(all(set(row) == OBSERVATION_KEYS for row in raw_frames), "Unexpected source camera index fields")
    events, dispatch_runs = decision_and_dispatch(read_lines(episode / "rewrites.jsonl"))
    check(trace["events"] == events and trace["dispatch_runs"] == dispatch_runs,
          "Decision projection or actual dispatch-step accounting differs from raw evidence")
    controls = read_lines(episode / "executed_controls.jsonl")
    reasons = expected_selection(raw_frames, controls, events, dispatch_runs)
    selected = [row["sim_step"] for row in trace["observations"]]
    check(selected == sorted(set(selected)) and len(selected) <= MAX_PAIRED_TIMES,
          "Selected camera times are repeated, unsorted or over budget")
    check(selected[0] == raw_frames[0]["sim_step"] and selected[-1] == raw_frames[-1]["sim_step"],
          "Selected observations omit the starting or physical endpoint")
    check(trace["observations"] == [{**raw_by_step[step], "selected_for": reason} for step, reason in reasons.items()],
          "Observation metadata or deterministic frame selection differs")
    records = manifest["frames"]
    for record in records:
        check({key: record[key] for key in OBSERVATION_KEYS} == raw_by_step[record["sim_step"]],
              "Rendered frame metadata does not match the selected time")
    check(manifest["episode_inputs"] == {name: file_hash(episode / name) for name in SOURCE_NAMES},
          "Packet provenance includes an unapproved source or incorrect digest")
    check(manifest["trajectory_sha256"] == sha256(trajectory), "Trajectory provenance digest mismatch")
    verify_frames(directory, episode, records, selected)
    text_bytes = verify_request_parts(trajectory, records, parts)
    control_count, eligible_controls = verify_controls(trace, controls, reasons, text_bytes - len(trajectory))
    evidence_bytes = compact(parts)
    checks = {
        "source_observation_count": len(raw_frames), "observation_count": len(selected),
        "frame_count": len(records), "source_control_count": len(controls), "control_count": control_count,
        "eligible_control_count": eligible_controls, "event_count": len(events),
        "dispatch_count": sum(len(run["steps"]) for run in dispatch_runs), "text_bytes": text_bytes,
        "jpeg_bytes": sum(row["bytes"] for row in records), "max_paired_times": MAX_PAIRED_TIMES,
        "max_text_bytes": MAX_TEXT_BYTES, "max_jpeg_bytes_per_frame": MAX_JPEG_BYTES,
        "evidence_parts_bytes": len(evidence_bytes), "evidence_parts_sha256": sha256(evidence_bytes),
    }
    check(all(manifest.get(key) == value for key, value in checks.items()), "Crop manifest budget/accounting differs")
    return {
        "selected_times": len(selected),
        "images": len(records),
        "evidence_text_bytes": text_bytes,
        "control_rows": control_count, "eligible_control_rows": eligible_controls,
        "events": len(events), "actual_dispatches": checks["dispatch_count"],
        "jpeg_bytes": checks["jpeg_bytes"],
        "evidence_parts_bytes": checks["evidence_parts_bytes"],
        "evidence_parts_sha256": checks["evidence_parts_sha256"],
        "trajectory_sha256": sha256(trajectory),
        "paired_frame_sha256": sha256("".join(row["sha256"] for row in records).encode("ascii")),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--ffmpeg", help="Use this FFmpeg executable to build; default uses OpenCV")
    args = parser.parse_args()
    archive = args.archive.resolve()
    check(archive.is_relative_to(ROOT / "results/rsi"), "Archive must be inside workspace results/rsi")
    from rsi_abc_crop import cropped_trace

    checked = []
    for case, episode in archived_episodes(archive):
        with tempfile.TemporaryDirectory(prefix="crop_audit_", dir=archive / "preflight") as scratch:
            first, second = Path(scratch) / "first", Path(scratch) / "second"
            parts, manifest = cropped_trace(first, episode, ffmpeg=args.ffmpeg)
            replay_parts, replay_manifest = cropped_trace(second, episode, ffmpeg=args.ffmpeg)
            check(parts == replay_parts and manifest == replay_manifest,
                  f"Independent builds differ for {case}")
            checked.append({"case_id": case, **check_packet(first, episode, parts, manifest)})
    print(json.dumps({"archive": archive.name, "verified_cases": len(checked), "cases": checked}, indent=2))


if __name__ == "__main__":
    main()
