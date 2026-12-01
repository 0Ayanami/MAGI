# SPDX-License-Identifier: Apache-2.0

"""Run archived RSI decisions through the production subgoal strategy."""

import argparse
import json
import os
import re
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from urllib.error import HTTPError, URLError
from urllib.request import Request, build_opener

import cv2

from rsi_propose import ENDPOINTS, ROOT, NoRedirect, api_key, digest, json_bytes
from vlm_orchestrator.strategies.base import SessionState, StrategyContext
from vlm_orchestrator.strategies.rsi import RSIPolicy
from vlm_orchestrator.strategies.subgoal import SubgoalConfig, SubgoalStrategy
from vlm_orchestrator.vlm import PassthroughVLM


def read_json(path):
    return json.loads(path.read_bytes())


class ReplayCompletions:
    """Replace only the API transport, with archived or real per-call responses."""

    def __init__(self, folder, live_stage, endpoint, key):
        self.folder = folder
        self.live_stage = live_stage
        self.endpoint = endpoint
        self.key = key
        self.pending = deque()
        self.calls = []
        self.current_step = None

    def create(self, **request):
        stage, archived = self.pending.popleft()
        extra = request.pop("extra_body", {})
        body = json_bytes({**request, **extra})
        path = self.folder / f"{self.current_step:04d}_{stage}"
        path.mkdir()
        (path / "request.json").write_bytes(body)
        row = {
            "sim_step": self.current_step, "stage": stage, "request_sha256": digest(body),
            "request": f"{path.name}/request.json", "source": "archive_fixture",
            "requested_model": request["model"],
        }
        self.calls.append(row)
        if stage == self.live_stage:
            started = time.perf_counter()
            row["source"] = "dashscope"
            http_request = Request(self.endpoint, body, headers={
                "Authorization": f"Bearer {self.key}", "Content-Type": "application/json",
            })
            try:
                with build_opener(NoRedirect()).open(http_request, timeout=90) as http_reply:
                    raw = http_reply.read()
                    row["http_status"] = http_reply.status
                (path / "response_raw.json").write_bytes(raw)
                data = json.loads(raw)
                row.update({"response_model": data["model"], "provider_request_id": data.get("id"),
                            **(data.get("usage") or {})})
                message = data["choices"][0]["message"]["content"]
                finish_reason = data["choices"][0]["finish_reason"]
            except HTTPError as exc:
                (path / "response_raw.json").write_bytes(exc.read())
                row["http_status"] = exc.code
                row["error"] = type(exc).__name__
                raise
            except (URLError, TimeoutError, ValueError, KeyError, TypeError) as exc:
                row["error"] = type(exc).__name__
                raise
            finally:
                row["wall_seconds"] = time.perf_counter() - started
        else:
            message = archived
            finish_reason = "stop"
            (path / "response_fixture.txt").write_bytes(message.encode("utf-8"))
        row["finish_reason"] = finish_reason
        return SimpleNamespace(
            model=row.get("response_model"),
            usage=SimpleNamespace(**{k: row.get(k) for k in ("prompt_tokens", "completion_tokens", "total_tokens")}),
            choices=[SimpleNamespace(finish_reason=finish_reason, message=SimpleNamespace(content=message))],
        )


def replay_catalog(batch):
    proposal = batch / "proposals" / "C"
    manifest = read_json(proposal / "input_manifest.json")
    trajectory_path = proposal / "trajectory.json"
    if digest(trajectory_path.read_bytes()) != manifest["trajectory_sha256"]:
        raise ValueError("Archived decision sequence differs from the frozen input")
    source = read_json(trajectory_path)
    calls = {}
    for event in source["events"]:
        step = event["sim_step"]
        kind = event["event"]
        if kind == "decompose":
            entry = ("plan", json.dumps({"subgoals": event["subgoals"], "ordered": event["ordered"]}))
        elif kind == "vlm_detect":
            entry = ("monitor", event["vlm_raw"])
        else:
            entry = ("replan", json.dumps({"done": False, "subgoals": event["new_subgoals"]}))
        calls.setdefault(step, []).append(entry)
    image_manifest = {f["sim_step"]: f for f in manifest["frames"]}
    frames = {}
    for step in calls:
        frame = image_manifest[step]
        path = proposal / frame["path"]
        if digest(path.read_bytes()) != frame["sha256"]:
            raise ValueError(f"Archived frame {step} differs from the frozen input")
        frames[step] = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
    return manifest, calls, frames


def run_case(folder, arm, live_stage, configs, manifest, calls, frames, key):
    folder.mkdir()
    configuration = configs / f"{arm}.json"
    policy = RSIPolicy.load(str(configuration))
    ctx = StrategyContext(vlm=PassthroughVLM(), image_key="observation/image")
    strategy = SubgoalStrategy(
        ctx, SubgoalConfig(vlm_model=manifest["model"], rsi_policy=policy),
        failure_monitor="vlm", recovery_mode="replan", env_mode="libero",
    )
    completions = ReplayCompletions(folder, live_stage, manifest["endpoint"], key)
    strategy._client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    state = SessionState()
    dispatch = []
    first = min(calls)
    last_replan = next(step for step, entries in calls.items() if any(stage == "replan" for stage, _ in entries))
    final = {"plan": first, "replan": last_replan}.get(live_stage, max(calls))
    for step, expected_calls in calls.items():
        if step > final:
            break
        completions.current_step = state.episode_step = step
        state.infer_count = (step - first) // 5
        completions.pending.extend(expected_calls)
        obs = {"prompt": manifest["task_instruction"], "observation/image": frames[step]}
        obs, state = strategy.process(obs, state)
        if completions.pending:
            raise RuntimeError(f"Replay did not reach expected {arm} decision at sim_step {step}")
        dispatch.append({
            "sim_step": step, "prompt": ctx.get_prompt(obs), "subgoals": list(state.subgoals),
            "subgoal_idx": state.current_subgoal_idx, "flush_actions": state.flush_actions,
            "grasp_tool_active": state.grasp_tool_active, "place_tool_active": state.place_tool_active,
        })
        state.flush_actions = False
    result = {
        "arm": arm, "mode": live_stage or "archive_fixtures", "dispatch": dispatch,
        "config_sha256": digest(configuration.read_bytes()), "calls": completions.calls,
        "candidate_triggers": [row for row in state.log_entries if row["type"] == "rsi_candidate"],
    }
    (folder / "result.json").write_bytes(json_bytes(result))
    (folder / "timeline.jsonl").write_bytes(b"".join(
        (json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8") for row in state.log_entries
    ))
    return result


def compare(results, experiments):
    rows = []
    for control, arm, stage in experiments:
        lhs, rhs = results[control], results[arm]
        lhs_call = next(row for row in lhs["calls"] if row["stage"] == stage)
        rhs_call = next(row for row in rhs["calls"] if row["stage"] == stage)
        step = lhs_call["sim_step"]
        lhs_dispatch = next(row for row in lhs["dispatch"] if row["sim_step"] == step)
        rhs_dispatch = next(row for row in rhs["dispatch"] if row["sim_step"] == step)
        rows.append({
            "baseline": control, "candidate": arm, "stage": stage, "sim_step": step,
            "request_changed": lhs_call["request_sha256"] != rhs_call["request_sha256"],
            "subgoals_changed": lhs_dispatch["subgoals"] != rhs_dispatch["subgoals"],
            "dispatch_changed": lhs_dispatch["prompt"] != rhs_dispatch["prompt"],
            "baseline_subgoals": lhs_dispatch["subgoals"], "candidate_subgoals": rhs_dispatch["subgoals"],
            "baseline_dispatch": lhs_dispatch["prompt"], "candidate_dispatch": rhs_dispatch["prompt"],
            "response_source": rhs_call["source"],
            "call_ok": all(
                row.get("finish_reason") == "stop"
                and (row["source"] != "dashscope" or row.get("response_model") == row.get("requested_model"))
                for row in (lhs_call, rhs_call)
            ),
        })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch")
    parser.add_argument("mode", choices=("archived", "live"))
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", args.batch):
        parser.error("Use an alphanumeric batch name with optional hyphens and underscores")
    base = ROOT / "results" / "rsi"
    batch = (base / args.batch).resolve()
    if not batch.is_relative_to(base) or not batch.is_relative_to(ROOT):
        parser.error("Batch must resolve within the VoLoAgent workspace")
    manifest, calls, frames = replay_catalog(batch)
    if manifest["endpoint"] not in ENDPOINTS.values():
        parser.error("Use the frozen official DashScope endpoint")
    os.environ["VOLO_QWEN_NONTHINKING"] = "1"
    key = api_key(False) if args.mode == "live" else None
    root = batch / "offline" / args.mode
    root.mkdir(parents=True)
    if args.mode == "live":
        cases = {"A_plan": ("A", "plan"), "B_plan": ("B", "plan"), "A_replan": ("A", "replan"),
                 "C_replan": ("C", "replan"), "D_replan": ("D", "replan")}
        comparisons = (("A_plan", "B_plan", "plan"), ("A_replan", "C_replan", "replan"),
                       ("A_replan", "D_replan", "replan"))
    else:
        cases = {arm: (arm, None) for arm in "ABCD"}
        comparisons = (("A", "B", "plan"), ("A", "C", "replan"), ("A", "D", "replan"))
    with ThreadPoolExecutor(max_workers=len(cases)) as pool:
        pending = {
            name: pool.submit(run_case, root / name, arm, stage, batch / "configs", manifest, calls, frames, key)
            for name, (arm, stage) in cases.items()
        }
        results = {name: task.result() for name, task in pending.items()}
    rows = compare(results, comparisons)
    (root / "comparison.json").write_bytes(json_bytes(rows))
    print(json_bytes(rows).decode("utf-8"))
    return 0 if all(row["call_ok"] for row in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
