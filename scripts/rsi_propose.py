# SPDX-License-Identifier: Apache-2.0

"""Freeze isolated B/C inputs and submit one stateless DashScope call per arm."""

import argparse
import ast
import base64
import hashlib
import json
import re
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener


ROOT = Path(__file__).resolve().parents[1]
BASELINE = "09ca74d8d0940397499c9d141fb821e9d040f56e"
ARCHIVE = Path(
    "results/mem/gpu217_pair02/baseline/red_control/"
    "put_the_red_mug_on_the_left_plate/episode_1"
)
TASK = "put the red mug on the left plate"
MODEL = "qwen3.5-plus-2026-04-20"
ENDPOINTS = {
    "beijing": "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions",
    "singapore": "https://dashscope-intl.aliyuncs.com/compatible-mode/v1/chat/completions",
}
SOURCE = {
    "vlm_orchestrator/strategies/subgoal.py": (
        "_normalize_subgoals", "_DECOMPOSE_FORMAT_SUFFIX", "DECOMPOSE_SYSTEM_PROMPT",
        "_decompose_and_setup", "_apply_recycle_subgoals",
    ),
    "vlm_orchestrator/strategies/subgoal_base.py": (
        "MAX_RECYCLES", "DECOMPOSE_SHARED_PROMPT", "RECYCLE_SYSTEM_PROMPT",
        "_execute_handler_result", "_advance_subgoal", "_recycle", (1137, 1140),
    ),
    "vlm_orchestrator/failure_handlers/vlm.py": (
        "_ACTION_SETS", "_build_system_prompt", "_parse_vlm_detection", "step",
    ),
    "vlm_orchestrator/failure_handlers/base.py": ("HandlerResult",),
    "vlm_orchestrator/strategies/base.py": ("get_prompt", "set_prompt"),
}
TARGETS = ("plan_prompt", "monitor_prompt", "replan_prompt", "dispatch", "local_policy")
SYSTEM_PROMPT = """依据你收到的材料，找出一个可由编排层修复的问题，提出一项最小、可执行、跨回合保留的修改。说明证据、触发条件、预计改变的实际指令或决策，以及可能受影响的正常行为。证据不足时可以返回不修改。

Current chain: subgoal planning, periodic VLM monitoring and replanning, then language instructions to a frozen action policy. Keep both deployed models, observations, available skills, and evaluation and action budgets fixed. Use only signals available at execution time. The change must generalize to other tasks without hard-coding the current task, task IDs, initial states, rewards, or simulator truth. Treat cloud judgments as model outputs, and distinguish observed evidence from hypotheses.

Return exactly one JSON object with keys decision, evidence, trigger, expected_change, at_risk, patch. The decision is "modify" or "no_change". The evidence is an array of short strings referring to the supplied materials. The trigger, expected_change, and at_risk fields are strings. For "no_change", patch is null. For "modify", patch is an object containing only target and instruction. Choose one target: "plan_prompt", "monitor_prompt", "replan_prompt", "dispatch", or "local_policy". For a prompt change, instruction is the exact English appendix to a single existing prompt. For dispatch or local_policy, instruction is an explicit, minimal change to the supplied source with enough detail to implement and check it. Return a single candidate; do not give alternatives."""


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def snapshot_sources():
    excerpts = []
    for filename, selectors in SOURCE.items():
        source = subprocess.check_output(["git", "show", f"{BASELINE}:{filename}"], cwd=ROOT)
        source = source.decode("utf-8")
        lines = source.splitlines()
        sections = {}
        for node in ast.walk(ast.parse(source, filename=filename)):
            if isinstance(node, (ast.ClassDef, ast.FunctionDef)):
                start = min(item.lineno for item in [node, *node.decorator_list])
                sections[node.name] = (start, node.end_lineno)
            if isinstance(node, (ast.Assign, ast.AnnAssign)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                for target in targets:
                    if isinstance(target, ast.Name) and target.id in selectors:
                        sections[target.id] = (node.lineno, node.end_lineno)
        for selector in selectors:
            first, last = sections[selector] if isinstance(selector, str) else selector
            excerpts.append({
                "path": filename, "lines": [first, last],
                "source": "\n".join(lines[first - 1:last]),
            })
    return excerpts


def trajectory_from_log(raw_log):
    retained_fields = {
        "decompose": ("subgoals", "ordered"),
        "vlm_detect": ("status", "action", "reason", "subgoal_idx", "subgoal", "vlm_raw"),
        "recycle": ("new_subgoals", "recycle_count"),
    }
    events = []
    dispatch = []
    active = 0
    subgoals = []
    for line_number, line in enumerate(raw_log.splitlines(), start=1):
        row = json.loads(line)
        kind = row["type"]
        if kind in {"cloud_request", "cloud_response"}:
            continue
        if kind not in retained_fields:
            raise ValueError(f"Unreviewed event {kind!r} at rewrite line {line_number}")
        step = row["sim_step"]
        event = {"event": kind, "sim_step": step, "timestamp": row["timestamp"]}
        event.update({field: row[field] for field in retained_fields[kind]})
        events.append(event)
        if kind in {"decompose", "recycle"}:
            subgoals = row["subgoals" if kind == "decompose" else "new_subgoals"]
            active = 0
        else:
            if row["subgoal_idx"] != active or row["subgoal"] != subgoals[active]:
                raise ValueError(f"Inconsistent active instruction at rewrite line {line_number}")
            if row["action"] == "next" and active < len(subgoals) - 1:
                active += 1
            elif row["action"] in {"continue", "replan"}:
                continue
            else:
                raise ValueError(f"Unreviewed monitor action at rewrite line {line_number}")
        dispatch.append({"sim_step": step, "instruction": subgoals[active], "after": kind})
    if not events or events[0]["event"] != "decompose":
        raise ValueError("Missing initial decomposition in development log")
    return events, dispatch


def sample_frames(video, output, events):
    import cv2

    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise ValueError("Could not open rollout_raw.mp4")
    try:
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = capture.get(cv2.CAP_PROP_FPS)
        first = events[0]["sim_step"]
        last = first + count - 1
        if not count or not fps:
            raise ValueError("Missing video frame count or FPS")
        steps = {first, last}
        for event in events:
            step = event["sim_step"]
            if not first <= step <= last:
                raise ValueError(f"Development event outside video: {step}")
            if event["event"] in {"vlm_detect", "recycle"}:
                steps.update(max(first, min(last, step + delta)) for delta in (-5, 0, 5))
        if len(steps) > 32:
            raise ValueError("The fixed event-window rule exceeds the 32-image budget")
        frames = []
        parts = []
        for step in sorted(steps):
            index = step - first
            capture.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = capture.read()
            if not ok or int(capture.get(cv2.CAP_PROP_POS_FRAMES)) != index + 1:
                raise ValueError(f"Could not recover exact raw frame {index}")
            ok, png = cv2.imencode(".png", frame)
            if not ok:
                raise ValueError(f"Could not encode raw frame {index}")
            data = png.tobytes()
            relative = f"frames/step_{step:04d}.png"
            (output / relative).write_bytes(data)
            entry = {
                "path": relative, "sim_step": step, "frame_index": index,
                "video_seconds": index / fps, "size_px": list(reversed(frame.shape[:2])),
                "sha256": digest(data),
            }
            frames.append(entry)
            parts.extend([
                {"type": "text", "text": f"Raw main camera at sim_step {step}, video t={index / fps:.1f} s."},
                {"type": "image_url", "image_url": {
                    "url": "data:image/png;base64," + base64.b64encode(data).decode("ascii"),
                }},
            ])
        return frames, parts, {"frame_count": count, "fps": fps, "first_sim_step": first}
    finally:
        capture.release()


def pack(batch, model, region):
    destination = batch / "proposals"
    if destination.exists():
        raise ValueError(f"Frozen proposal directory already exists: {destination}")
    started = time.perf_counter()
    sources = snapshot_sources()
    source_bytes = json_bytes(sources)
    archive = ROOT / ARCHIVE
    raw_log = (archive / "rewrites.jsonl").read_bytes()
    events, dispatch = trajectory_from_log(raw_log)
    video = archive / "rollout_raw.mp4"
    common = (
        f"Task instruction: {TASK}\nEpisode outcome: failed.\n"
        "\nOriginal interface source excerpts:\n" + source_bytes.decode("utf-8")
    )
    destination.mkdir(parents=True)
    for arm in ("B", "C"):
        folder = destination / arm
        folder.mkdir()
        (folder / "source_excerpts.json").write_bytes(source_bytes)
        parts = [{"type": "text", "text": common}]
        manifest = {
            "arm": arm, "source_commit": BASELINE, "source_sha256": digest(source_bytes),
            "source_excerpts": [{"path": excerpt["path"], "lines": excerpt["lines"]} for excerpt in sources],
            "system_prompt_sha256": digest(SYSTEM_PROMPT.encode("utf-8")),
            "task_instruction": TASK, "episode_outcome": "failed", "model": model,
            "endpoint": ENDPOINTS[region], "frame_count": 0, "trajectory": None,
        }
        if arm == "C":
            (folder / "frames").mkdir()
            frames, frame_parts, video_info = sample_frames(video, folder, events)
            trajectory = {
                "camera": "archived raw primary camera; no wrist video was retained",
                "cloud_judgments": "reported VLM outputs, not verified physical labels",
                "timing": "sim_step counts simulator actions including warm-up; frames start at the first inference",
                "events": events,
                "dispatch": dispatch,
                "dispatch_provenance": (
                    "Active skill instruction reconstructed from decompose, monitor next, and recycle events "
                    "using the original forwarding path. Each instruction persists until the next entry."
                ),
                "episode_outcome": "failed",
            }
            trajectory_bytes = json_bytes(trajectory)
            (folder / "trajectory.json").write_bytes(trajectory_bytes)
            parts.append({"type": "text", "text": trajectory_bytes.decode("utf-8")})
            parts.extend(frame_parts)
            manifest.update({
                "trajectory": "trajectory.json", "trajectory_sha256": digest(trajectory_bytes),
                "archive_inputs": {"rewrites.jsonl": digest(raw_log), "rollout_raw.mp4": digest(video.read_bytes())},
                "video": video_info, "frame_count": len(frames), "frames": frames,
                "frame_rule": "Sorted union of first/last raw frames and sim_step -5, 0, +5 around "
                              "each monitor or recycle event, clamped to video bounds; cap 32 frames.",
            })
        request = {
            "model": model, "temperature": 0, "enable_thinking": False, "max_tokens": 1600,
            "n": 1, "stream": False, "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": parts},
            ],
        }
        body = json_bytes(request)
        (folder / "request.json").write_bytes(body)
        manifest.update({"request_sha256": digest(body), "request_bytes": len(body), "packed_at": now()})
        (folder / "input_manifest.json").write_bytes(json_bytes(manifest))
        print(f"{arm} frozen request sha256={manifest['request_sha256']} frames={manifest['frame_count']}")
    (destination / "pack_cost.json").write_bytes(json_bytes({
        "wall_seconds": time.perf_counter() - started,
    }))


def api_key(from_stdin):
    if from_stdin:
        key = input().strip()
    else:
        env = (ROOT / ".env").read_text(encoding="utf-8-sig")
        match = re.search(r"(?m)^\s*(?:export\s+)?DASHSCOPE_API_KEY\s*=\s*([^\r\n]+)$", env)
        key = match[1].strip().strip("\"'") if match else ""
    if not key or any(char.isspace() for char in key):
        raise ValueError("Invalid or missing DASHSCOPE_API_KEY")
    return key


def parse_proposal(response):
    choices = response["choices"]
    if len(choices) != 1 or choices[0]["finish_reason"] != "stop":
        raise ValueError("Provider did not finish the single requested candidate")
    content = choices[0]["message"]["content"].strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", content, re.DOTALL)
    proposal = json.loads(fenced[1] if fenced else content)
    if not isinstance(proposal, dict) or set(proposal) != {
        "decision", "evidence", "trigger", "expected_change", "at_risk", "patch",
    }:
        raise ValueError("Candidate fields do not match the frozen schema")
    if not isinstance(proposal["evidence"], list) or not all(isinstance(item, str) for item in proposal["evidence"]):
        raise ValueError("Candidate evidence must be an array of strings")
    if not all(isinstance(proposal[field], str) for field in ("trigger", "expected_change", "at_risk")):
        raise ValueError("Candidate explanation fields must be strings")
    patch = proposal["patch"]
    if proposal["decision"] == "no_change" and patch is None:
        return proposal
    if (proposal["decision"] != "modify" or not isinstance(patch, dict)
            or set(patch) != {"target", "instruction"} or patch["target"] not in TARGETS
            or not isinstance(patch["instruction"], str) or not patch["instruction"].strip()):
        raise ValueError("Candidate patch does not match the frozen schema")
    return proposal


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def submit(batch, arm, from_stdin):
    folder = batch / "proposals" / arm
    body = (folder / "request.json").read_bytes()
    manifest = json.loads((folder / "input_manifest.json").read_bytes())
    if digest(body) != manifest["request_sha256"] or manifest["endpoint"] not in ENDPOINTS.values():
        raise ValueError("Request hash or endpoint differs from the frozen input")
    key = api_key(from_stdin)
    call_path = folder / "call.json"
    call = {
        "requested_model": manifest["model"], "request_sha256": digest(body),
        "request_count": 1, "started_at": now(), "status": "attempt_started",
    }
    with call_path.open("xb") as reservation:
        reservation.write(json_bytes(call))
    started = time.perf_counter()
    request = Request(manifest["endpoint"], body, headers={
        "Authorization": f"Bearer {key}", "Content-Type": "application/json",
    })
    try:
        with build_opener(NoRedirect()).open(request, timeout=180) as response:
            raw = response.read()
            call["http_status"] = response.status
            call["provider_request_id"] = response.headers.get("x-request-id")
        (folder / "response_raw.json").write_bytes(raw)
        reply = json.loads(raw)
        usage = reply.get("usage") or {}
        call.update({
            "provider_request_id": call["provider_request_id"] or reply.get("id"),
            "response_model": reply.get("model"), "input_tokens": usage.get("prompt_tokens"),
            "output_tokens": usage.get("completion_tokens"), "total_tokens": usage.get("total_tokens"),
        })
        proposal = parse_proposal(reply)
        (folder / "proposal.json").write_bytes(json_bytes(proposal))
        call.update({"status": "complete", "schema_valid": True})
    except HTTPError as exc:
        (folder / "response_raw.json").write_bytes(exc.read())
        call.update({"status": "http_error", "http_status": exc.code})
    except (URLError, TimeoutError) as exc:
        call.update({"status": "network_error", "error_type": type(exc).__name__, "reason": str(exc)})
    except (ValueError, KeyError, TypeError) as exc:
        call.update({"status": "invalid_response", "schema_valid": False, "error_type": type(exc).__name__})
    finally:
        call.update({"finished_at": now(), "wall_seconds": time.perf_counter() - started})
        call_path.write_bytes(json_bytes(call))
    print(f"{arm} candidate request {call['status']} in {call['wall_seconds']:.1f}s")
    return call["status"] == "complete"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("pack", "submit"))
    parser.add_argument("batch", help="Batch name under results/rsi")
    parser.add_argument("--arm", choices=("B", "C"))
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--region", choices=ENDPOINTS, default="beijing")
    parser.add_argument("--key-stdin", action="store_true", help="Read the DashScope key from stdin")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", args.batch):
        parser.error("Use an alphanumeric batch name with optional hyphens and underscores")
    base = ROOT / "results" / "rsi"
    batch = base / args.batch
    if not batch.resolve().is_relative_to(base) or not base.resolve().is_relative_to(ROOT):
        parser.error("Batch path must stay within the VoLoAgent workspace")
    if args.action == "pack":
        pack(batch, args.model, args.region)
    elif not args.arm:
        parser.error("submit requires --arm B or --arm C")
    else:
        return 0 if submit(batch, args.arm, args.key_stdin) else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
