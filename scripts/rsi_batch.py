"""Register and audit a paired, single-iteration LIBERO RSI batch."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "rsi"
BASELINE = "09ca74d8d0940397499c9d141fb821e9d040f56e"
HISTORICAL = ROOT / "results" / "mem" / "gpu217_pair02"
DEVELOPMENT = (
    HISTORICAL / "baseline" / "red_control" / "put_the_red_mug_on_the_left_plate" / "episode_1"
)
CUP_CONTROL = (
    HISTORICAL / "baseline" / "white_plate" / "put_the_white_mug_on_the_plate" / "episode_1"
)
TASKS = {
    65: "LIVING_ROOM_SCENE5_put_the_red_mug_on_the_left_plate",
    68: "LIVING_ROOM_SCENE5_put_the_yellow_and_white_mug_on_the_right_plate",
    72: "LIVING_ROOM_SCENE6_put_the_white_mug_on_the_plate",
}
SCHEDULE = (
    ("red_development", 65, 0, 7, "ABCD"),
    ("red_new", 65, 1, 101, "BADC"),
    ("red_new", 65, 2, 102, "CDAB"),
    ("red_new", 65, 3, 103, "DCBA"),
    ("transfer", 68, 1, 201, "AC"),
    ("transfer", 68, 2, 202, "CA"),
    ("transfer", 68, 3, 203, "AC"),
    ("rollback", 72, 0, 7, "CA"),
)
PAIRED_KEYS = ("phase", "task_id", "initial_state_index")
METRICS = (
    "action_steps", "cloud_calls", "input_tokens", "output_tokens",
    "total_tokens", "episode_wall_s", "eval_wall_s", "attempt_wall_s",
)
DERIVED_FILES = {
    "episodes.csv", "attempts.csv", "pairwise.csv", "paired_summary.csv", "costs.csv",
    "proposal_costs.csv", "decisions.jsonl", "raw_log_index.json", "report.md",
}

PROTOCOL = """# VoLoAgent 单轮 RSI 实验协议

## 问题和干预

冻结云 VLM 和 π0.5。用一次既有失败诊断生成一个可持久化的编排层修改，检验重新执行后 LIBERO 环境是否独立判定成功。C − A 估计修改相对原样重试的差异，C − B 估计真实轨迹相对失败标志的差异。设计参考 [RoboFoundry v1](https://arxiv.org/abs/2609.32862v1)。

- A 使用原版 subgoal、VLM monitor 和 replan。
- B 与 C 使用相同冻结源码快照、任务指令、失败标志、模型、提示词、可修改范围及生成设置。C 额外接收固定规则截取的未标注相机帧、步号、实际派发、云判断与重规划。两组分别单轮无历史调用，各只生成一个候选，可选择不修改。
- D 在 VLM monitor 请求 replan 时传递本次原因，将它标为待结合当前观测核实的判断。
- 开发归档属于诊断证据。正式 A/B/C/D 回合重新执行。评测元数据、仿真真值和评分视频只用于独立核验，隔离于 B/C 的请求。若需要主持者转写候选，以原案和执行差异为审计依据。

## 冻结清单

使用 `plan.json` 中的试次 ID、顺序、任务、初态索引和配对种子。红杯初态 0 与历史失败相同，另登记初态 1、2、3。四种红杯组顺序各组均占据每个位置一次。

迁移选 LIBERO-90 任务 68，黄白杯放右盘。任务与红杯共享场景并需要根据颜色在竞争杯子中选目标及识别目标盘。改进器材料仅涉及任务 65。回退选任务 72，白杯放单盘。其初态 0、种子 7 已由旧原版在独立评测中确认成功。两个跨任务对照仅配对 A、C。

## 执行和计分

1. 先审核候选、确认部署差异，并离线重放归档关键决策，核对可观测触发条件及能否通过实际接口改变输出。
2. 运行红杯 16 个正式新回合。分开汇报开发初态和三个新初态。每次启动新策略和代理会话并重置环境。使用共同感知、动作预算、技能集合、云采样参数、环境评分器，以及同一初态内的可控配对种子。云 API 的服务端采样和路由仍可能变化。
3. C 在红杯中有可观测执行变化时运行预登记的迁移六回合、回退两回合。候选始终未进入执行时，记录缺少执行变化的原因以及剩余试次未运行的状态。
4. 成功以 LIBERO 环境结果为主。逐初态列出配对成功状态，分别记录仅 C、仅对照及同成同败。使用独立物理记录核对红杯是否被抓持、目标谓词是否最终成立，并同步列出候选触发和实际派发。VLM 对杯子身份的描述保留在云事件中。
5. 记录每回合动作步、云请求数、输入及输出 token、环境回合和完整尝试墙钟耗时。B、C 一次性诊断与提案合并成本由各自唯一 API 调用计量。基础设施中断各占一条尝试记录，重跑保留先前文件与原因。成功和任务失败分别聚合。旧归档从正式统计排除。
"""


def read_json(path: Path):
    with path.open(encoding="utf-8") as source:
        return json.load(source)


def write_json(path: Path, payload, *, mode: str = "w") -> None:
    with path.open(mode, encoding="utf-8", newline="\n") as output:
        json.dump(payload, output, ensure_ascii=False, indent=2)
        output.write("\n")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while block := source.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def file_record(path: Path, root: Path) -> dict:
    return {
        "path": path.relative_to(root).as_posix(),
        "bytes": path.stat().st_size,
        "sha256": sha256(path),
    }


def register(batch: Path) -> None:
    history = {}
    with (HISTORICAL / "episodes.csv").open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            if row["arm"] == "baseline":
                history[row["task"]] = row
    development = read_json(DEVELOPMENT / "eval_metadata.json")
    rollback = read_json(CUP_CONTROL / "eval_metadata.json")
    if (
        (development["task_id"], development["episode_idx"], development["success"]) != (65, 0, False)
        or history["red_control"]["initial_state"] != "0"
        or (rollback["task_id"], rollback["episode_idx"], rollback["success"]) != (72, 0, True)
        or history["white_plate"]["initial_state"] != "0"
    ):
        raise ValueError("Archived development or rollback evidence differs from the registration")
    trials = []
    for phase, task_id, initial_state_index, seed, arms in SCHEDULE:
        for arm in arms:
            trials.append({
                "trial": f"{len(trials) + 1:02d}-{phase}-i{initial_state_index}-{arm}",
                "phase": phase,
                "arm": arm,
                "suite": "libero_90",
                "task_id": task_id,
                "task_filter": TASKS[task_id],
                "initial_state_index": initial_state_index,
                "seed": seed,
            })
    plan = {
        "schema": 1,
        "batch": batch.name,
        "registered_at": datetime.now(timezone(timedelta(hours=8))).isoformat(),
        "baseline_commit": BASELINE,
        "development_archive": {
            "path": DEVELOPMENT.relative_to(ROOT).as_posix(),
            "initial_state_index": 0,
            "seed": 7,
            "evidence": [
                file_record(DEVELOPMENT / name, ROOT)
                for name in ("rollout_raw.mp4", "rewrites.jsonl", "eval_metadata.json")
            ],
        },
        "rollback_archive": {
            "initial_state_index": 0,
            "seed": 7,
            "success": True,
            "evidence": file_record(CUP_CONTROL / "eval_metadata.json", ROOT),
        },
        "historical_registration_sources": [
            file_record(HISTORICAL / "README.md", ROOT),
            file_record(HISTORICAL / "episodes.csv", ROOT),
            file_record(HISTORICAL / "repro" / "run-paired.sh", ROOT),
        ],
        "transfer_gate": "C changes actual execution on at least one new red-cup rollout",
        "trials": trials,
    }
    batch.mkdir(parents=True, exist_ok=True)
    write_json(batch / "plan.json", plan, mode="x")
    (batch / "protocol.md").write_text(PROTOCOL, encoding="utf-8", newline="\n")
    print(batch / "plan.json")


def write_csv(path: Path, fields: tuple, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def json_lines(path: Path, *, incomplete: bool) -> list[dict]:
    records = []
    if not path.is_file():
        return records
    with path.open(encoding="utf-8") as source:
        for line in source:
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                if not incomplete or line.endswith("\n"):
                    raise
    return records


def execution_intervals(executed_steps: list[dict]) -> list[dict]:
    intervals = []
    for row in executed_steps:
        step = row["step"]
        instruction = row.get("instruction")
        if intervals and intervals[-1]["instruction"] == instruction:
            intervals[-1]["last_step"] = step
        else:
            intervals.append({
                "type": "execution",
                "step": step,
                "last_step": step,
                "instruction": instruction,
            })
    return intervals


def sums_when_reported(rows: list[dict], key: str, expected: int):
    values = [row.get(key) for row in rows]
    return sum(values) if len(values) == expected and all(type(value) is int for value in values) else None


def pair_rows(episodes: list[dict]) -> list[dict]:
    groups = defaultdict(dict)
    for row in episodes:
        key = tuple(row[name] for name in PAIRED_KEYS)
        groups[key][row["arm"]] = row
    pairs = []
    for key, group in groups.items():
        candidate = group["C"]
        for arm in "ABD":
            if arm not in group:
                continue
            control = group[arm]
            c_success, other_success = candidate.get("success"), control.get("success")
            outcome = {
                (True, False): "C_only", (False, True): "control_only",
                (True, True): "both_success", (False, False): "both_failure",
            }.get((c_success, other_success), "incomplete")
            pairs.append({
                **dict(zip(PAIRED_KEYS, key)),
                "seed": candidate["seed"],
                "contrast": f"C-{arm}",
                "C_trial": candidate["trial"],
                "control_trial": control["trial"],
                "C_success": c_success,
                "control_success": other_success,
                "paired_difference": int(c_success) - int(other_success) if outcome != "incomplete" else None,
                "outcome": outcome,
            })
    return pairs


def outcome_costs(episodes: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for row in episodes:
        if row.get("status") == "complete":
            groups[(row["phase"], row["arm"], row["success"])].append(row)
    costs = []
    for (phase, arm, success), group in sorted(groups.items()):
        summary = {"phase": phase, "arm": arm, "success": success, "count": len(group)}
        for metric in METRICS:
            numbers = [row[metric] for row in group if row.get(metric) is not None]
            summary[f"{metric}_observed"] = len(numbers)
            summary[f"{metric}_mean"] = mean(numbers) if numbers else None
            summary[f"{metric}_total"] = sum(numbers) if numbers else None
        costs.append(summary)
    return costs


def paired_summary(pairs: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for row in pairs:
        groups[(row["phase"], row["contrast"])].append(row)
    summary = []
    for (phase, contrast), group in groups.items():
        complete = [row for row in group if row["outcome"] != "incomplete"]
        summary.append({
            "phase": phase,
            "contrast": contrast,
            "pairs_completed": len(complete),
            "pairs_registered": len(group),
            "C_successes": sum(row["C_success"] for row in complete),
            "control_successes": sum(row["control_success"] for row in complete),
            "C_only": sum(row["outcome"] == "C_only" for row in complete),
            "control_only": sum(row["outcome"] == "control_only" for row in complete),
            "both_success": sum(row["outcome"] == "both_success" for row in complete),
            "both_failure": sum(row["outcome"] == "both_failure" for row in complete),
            "success_rate_delta": mean(row["paired_difference"] for row in complete) if complete else None,
        })
    return summary


def check_paired_initial_states(episodes: list[dict]) -> None:
    states = defaultdict(set)
    indices = defaultdict(dict)
    for row in episodes:
        if row.get("status") != "complete":
            continue
        key = tuple(row[name] for name in PAIRED_KEYS)
        digest = row["initial_state_sha256"]
        states[key].add(digest)
        task_indices = indices[row["task_id"]]
        previous_index = task_indices.setdefault(digest, row["initial_state_index"])
        if previous_index != row["initial_state_index"]:
            raise ValueError(f"Task {row['task_id']} reused one initial state at different indices")
    if any(len(digests) != 1 for digests in states.values()):
        raise ValueError("Paired arms used different initial states")


def audit_attempt(batch: Path, trial: dict, attempt: Path) -> tuple[dict, list[dict]]:
    marker = attempt / "attempt.json"
    record = read_json(marker) if marker.is_file() else {"status": "in_progress"}
    status = record["status"]
    if status not in ("in_progress", "complete", "infrastructure_error"):
        raise ValueError(f"{attempt}: unknown attempt status {status}")
    paths = list(attempt.rglob("eval_metadata.json"))
    if len(paths) > 1 or (status == "complete" and not paths):
        raise ValueError(f"{attempt}: expected one evaluator metadata file, found {len(paths)}")
    metadata = read_json(paths[0]) if paths else {}
    if status == "complete":
        for field in ("task_id", "initial_state_index", "seed"):
            if metadata.get(field) != trial[field]:
                raise ValueError(f"{attempt}: evaluator {field} differs from the frozen plan")
        if not metadata.get("initial_state_sha256") or type(metadata["success"]) is not bool:
            raise ValueError(f"{attempt}: completed run lacks evaluable outcome or initial-state digest")
        if metadata.get("infrastructure_error"):
            raise ValueError(f"{attempt}: attempt completed despite an evaluator infrastructure error")
    episode_log = paths[0].parent / "rewrites.jsonl" if paths else None
    rewrite_paths = [episode_log] if episode_log and episode_log.is_file() else list(attempt.rglob("rewrites.jsonl"))
    if status == "complete" and not episode_log.is_file():
        raise ValueError(f"{attempt}: completed run lacks orchestrator event log")
    rewrites = [
        event
        for path in rewrite_paths
        for event in json_lines(path, incomplete=status != "complete")
    ]
    cloud_requests = [row for row in rewrites if row["type"] == "cloud_request"]
    cloud_responses = [row for row in rewrites if row["type"] == "cloud_response"]
    triggers = [row for row in rewrites if row["type"] == "rsi_candidate"]
    dispatches = [row for row in rewrites if row["type"] == "skill_dispatch"]
    execution = execution_intervals(metadata.get("executed_steps", []))
    physics = metadata.get("independent_physics", {})
    red_holds = [
        row for row in physics.get("held_intervals", [])
        if row["object"] == "red_coffee_mug_1"
    ]
    red_goal = next((
        row for row in physics.get("goals", [])
        if row.get("target_object") == "red_coffee_mug_1"
        and row.get("target_destination") == "plate_1"
        and row.get("predicate") == "on"
    ), {})
    timeline = [
        {**row, "step": row.get("sim_step")}
        for row in rewrites if row["type"] not in ("cloud_request", "cloud_response")
    ]
    timeline.extend(execution)
    timeline.extend(
        {"type": "physical_grasp", "step": row["first_step"], **row}
        for row in physics.get("held_intervals", [])
    )
    timeline.extend(
        {"type": "physical_goal", "step": row["first_satisfied_step"], **row}
        for row in physics.get("goals", [])
    )
    timeline.sort(key=lambda row: (row["step"] is None, row["step"] or 0))
    attempt_id = attempt.name
    timeline = [{"trial": trial["trial"], "attempt": attempt_id, **row} for row in timeline]

    reason = record.get("reason") or metadata.get("infrastructure_error")
    if status == "infrastructure_error" and not reason:
        raise ValueError(f"{attempt}: infrastructure failure lacks a reason")
    actual_after_trigger = []
    for trigger in triggers:
        step = trigger.get("sim_step")
        if step is None:
            continue
        before = next((row for row in reversed(execution) if row["step"] < step), None)
        after = next((row for row in execution if row["last_step"] >= step), None)
        actual_after_trigger.append({
            "trigger_step": step,
            "previous_instruction": before["instruction"] if before else None,
            "execution_step": max(step, after["step"]) if after else None,
            "instruction": after["instruction"] if after else None,
            "instruction_changed": before["instruction"] != after["instruction"] if before and after else None,
        })
    result = {
        **trial,
        "attempt": attempt_id,
        "status": status,
        "infrastructure_reason": reason,
        "rerun_reason": record.get("rerun_reason"),
        "success": metadata["success"] if status == "complete" else None,
        "initial_state_sha256": metadata.get("initial_state_sha256"),
        "action_steps": metadata.get("action_steps"),
        "episode_wall_s": metadata.get("duration_s"),
        "eval_wall_s": record.get("episode_wall_s"),
        "attempt_wall_s": record.get("wall_s"),
        "cloud_calls": len(cloud_requests) if rewrite_paths else None,
        "cloud_responses": len(cloud_responses) if rewrite_paths else None,
        "cloud_models": json.dumps(sorted({row["model"] for row in cloud_responses if row.get("model")})),
        "input_tokens": sums_when_reported(cloud_responses, "input_tokens", len(cloud_requests)) if rewrite_paths else None,
        "output_tokens": sums_when_reported(cloud_responses, "output_tokens", len(cloud_requests)) if rewrite_paths else None,
        "total_tokens": sums_when_reported(cloud_responses, "tokens", len(cloud_requests)) if rewrite_paths else None,
        "candidate_trigger_steps": json.dumps([row.get("sim_step") for row in triggers]),
        "candidate_request_changes": sum(row.get("request_changed") is True for row in triggers),
        "executed_instruction_at_or_after_trigger": json.dumps(actual_after_trigger, ensure_ascii=False),
        "proxy_skill_dispatches": len(dispatches),
        "executed_instruction_segments": len(execution),
        "red_grasped": bool(red_holds) if red_goal else None,
        "red_first_grasp_step": min((row["first_step"] for row in red_holds), default=None),
        "red_goal_first_satisfied_step": red_goal.get("first_satisfied_step"),
        "red_goal_final_satisfied": red_goal.get("final_satisfied"),
        "eval_metadata": paths[0].relative_to(batch).as_posix() if paths else None,
        "rewrites": episode_log.relative_to(batch).as_posix() if episode_log else None,
    }
    return result, timeline


def summarize(batch: Path) -> None:
    plan = read_json(batch / "plan.json")
    trials = plan["trials"]
    if len({trial["trial"] for trial in trials}) != len(trials):
        raise ValueError("The batch plan contains duplicate trial identifiers")
    attempts = []
    episodes = []
    timeline = []
    trial_root = batch / "trials"
    if trial_root.is_dir():
        unregistered = {
            path.name for path in trial_root.iterdir() if path.is_dir()
        }.difference(trial["trial"] for trial in trials)
        if unregistered:
            raise ValueError(f"Unregistered trial data: {sorted(unregistered)}")
    for trial in trials:
        trial_attempts = []
        for folder in sorted((trial_root / trial["trial"]).glob("attempt-*")):
            row, events = audit_attempt(batch, trial, folder)
            trial_attempts.append(row)
            timeline.extend(events)
        attempts.extend(trial_attempts)
        completed = [row for row in trial_attempts if row["status"] == "complete"]
        if len(completed) > 1:
            raise ValueError(f"{trial['trial']}: multiple completed attempts")
        if completed:
            final = completed[0]
        elif trial_attempts:
            final = trial_attempts[-1]
        else:
            final = {**trial, "status": "not_run"}
        episodes.append(final)
    check_paired_initial_states(episodes)

    fields = (
        "trial", "phase", "arm", "suite", "task_id", "initial_state_index", "seed",
        "attempt", "status", "success", "infrastructure_reason", "rerun_reason",
        "initial_state_sha256", *METRICS, "cloud_responses", "cloud_models", "candidate_trigger_steps",
        "candidate_request_changes", "executed_instruction_at_or_after_trigger",
        "proxy_skill_dispatches", "executed_instruction_segments", "red_grasped",
        "red_first_grasp_step", "red_goal_first_satisfied_step", "red_goal_final_satisfied",
        "eval_metadata", "rewrites",
    )
    write_csv(batch / "episodes.csv", fields, episodes)
    write_csv(batch / "attempts.csv", fields, attempts)
    pairs = pair_rows(episodes)
    write_csv(batch / "pairwise.csv", tuple(pairs[0]), pairs)
    summaries = paired_summary(pairs)
    write_csv(batch / "paired_summary.csv", tuple(summaries[0]), summaries)
    cost_fields = ("phase", "arm", "success", "count") + tuple(
        f"{metric}_{statistic}" for metric in METRICS for statistic in ("observed", "mean", "total")
    )
    write_csv(batch / "costs.csv", cost_fields, outcome_costs(episodes))
    proposal_costs = []
    for arm in "BC":
        call = batch / "proposals" / arm / "call.json"
        if call.is_file():
            proposal_costs.append({"arm": arm, **read_json(call)})
    write_csv(
        batch / "proposal_costs.csv",
        ("arm", "requested_model", "response_model", "request_count", "input_tokens",
         "output_tokens", "total_tokens", "wall_seconds", "http_status", "schema_valid"),
        proposal_costs,
    )
    with (batch / "decisions.jsonl").open("w", encoding="utf-8", newline="\n") as output:
        for row in timeline:
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
    write_json(batch / "raw_log_index.json", {"schema": 1, "files": index_files(batch)})
    print(f"{sum(row['status'] == 'complete' for row in episodes)}/{len(episodes)} completed")


def index_files(batch: Path) -> list[dict]:
    return [
        file_record(path, batch)
        for path in sorted(batch.rglob("*"), key=lambda item: item.relative_to(batch).as_posix())
        if path.is_file() and path.relative_to(batch).as_posix() not in DERIVED_FILES
    ]


def verify(batch: Path) -> None:
    registered = {row["path"]: row for row in read_json(batch / "raw_log_index.json")["files"]}
    current = {row["path"]: row for row in index_files(batch)}
    changed = [
        path for path in sorted(registered.keys() | current.keys())
        if registered.get(path) != current.get(path)
    ]
    if changed:
        raise ValueError(f"Raw index file set or SHA-256 changed: {changed}")
    print(f"{len(registered)} indexed files verified")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("register", "summarize", "verify"))
    parser.add_argument("batch", type=Path, help="A direct child of results/rsi/")
    args = parser.parse_args()
    batch = args.batch.resolve()
    if batch.parent != RESULTS:
        parser.error("batch must be a direct child of this workspace's results/rsi/")
    {"register": register, "summarize": summarize, "verify": verify}[args.command](batch)


if __name__ == "__main__":
    main()
