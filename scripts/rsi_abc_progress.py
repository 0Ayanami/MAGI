"""Recompute physical progress, dispatch and cost from a completed RSI batch."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from rsi_batch import RESULTS, execution_intervals, read_json, write_csv

ARMS = ("A", "B", "C")
STAGES = ("初始规划", "监控", "重规划", "未分类")
STAGE_EVENT = {"decompose": STAGES[0], "vlm_detect": STAGES[1], "rsi_replan_output": STAGES[2],
               "recycle": STAGES[2], "recycle_rejected": STAGES[2]}
MOVABLE_GOALS = {"in", "on", "on_top_of"}
ARTICULATION_GOALS = {"open", "close", "turnon", "turnoff"}
RAW_ACTION = re.compile(r'"action"\s*:\s*"([^"]+)"')
REQUEST_FIELDS = ("input_tokens", "output_tokens", "tokens")
SKILL = re.compile(r"\b(pick|grasp|grab|lift|place|put|release|open|close|push|pull|turn)\b", re.IGNORECASE)
CONJUNCTION = re.compile(r"\b(?:and|then)\s+(?:then\s+)?(?:pick|grasp|grab|lift|place|put|release|open|close|push|pull|turn)\b",
                         re.IGNORECASE)
SKILL_STAGE = {
    "pick": "抓取", "grasp": "抓取", "grab": "抓取", "lift": "抓取",
    "place": "放置", "put": "放置", "release": "放置",
    "open": "开启", "close": "关闭", "turn": "关节或开关操作", "push": "推拉", "pull": "推拉",
}
MILESTONES = ("first_target_grasp", "first_other_grasp", "first_placement", "first_articulation",
              "first_goal", "first_all_goals")
MILESTONE_LABELS = ("双指夹持目标", "双指夹持非目标", "放置谓词成立", "关节谓词成立",
                    "任一目标谓词成立", "全部目标谓词同时成立")
COHORT_LABELS = {"historical_failure": "历史失败", "historical_success": "历史成功"}


def csv_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def json_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source]


def only_sum(values: list):
    return sum(values) if all(value is not None for value in values) else None


def archive_path(batch: Path, path: str) -> Path:
    resolved = (batch / path).resolve()
    if batch not in resolved.parents:
        raise ValueError(f"Batch metadata references a file outside the batch: {path}")
    return resolved


def closed_calls(events: list[dict]) -> list[dict]:
    calls = []
    active = None
    for event in events:
        kind = event["type"]
        if kind == "cloud_request":
            active = {"step": event.get("sim_step"), "started": event.get("timestamp"), "stage": STAGES[-1]}
            calls.append(active)
        elif active is not None:
            if kind == "cloud_response":
                active.update({key: event.get(key) for key in REQUEST_FIELDS})
                active["cache_tokens"] = event.get("cached_tokens")
                active["duration_s"] = event["timestamp"] - active["started"]
            elif kind in STAGE_EVENT and event.get("sim_step") == active["step"]:
                active["stage"] = STAGE_EVENT[kind]
    return calls


def first_step(steps):
    return min((step for step in steps if step is not None), default=None)


def progress(meta: dict, steps: list[dict], controls: list[dict]) -> dict:
    physics = meta["independent_physics"]
    goals = physics["goals"]
    holds = physics["held_intervals"]
    objects = {goal["target_object"] for goal in goals if goal["predicate"] in MOVABLE_GOALS}
    settle = meta.get("settling_steps", 0)
    started = None
    if controls:
        started = controls[settle - 1]["observation_wall_time_s"] if settle else controls[0]["action_sent_wall_time_s"]
    observed = {row["sim_step"]: row["observation_wall_time_s"] for row in controls}
    target_holds = [hold for hold in holds if hold["object"] in objects]
    other_holds = [hold for hold in holds if hold["object"] not in objects]
    step_marks = {
        "first_target_grasp": first_step(hold["first_step"] for hold in target_holds),
        "first_other_grasp": first_step(hold["first_step"] for hold in other_holds),
        "first_placement": first_step(goal["first_satisfied_step"] for goal in goals
                                      if goal["predicate"] in MOVABLE_GOALS),
        "first_articulation": first_step(goal["first_satisfied_step"] for goal in goals
                                         if goal["predicate"] in ARTICULATION_GOALS),
        "first_goal": first_step(goal["first_satisfied_step"] for goal in goals),
        "first_all_goals": next((row["step"] for row in steps if goals and all(row["after"])), None),
    }
    latencies = {
        mark: observed[step] - started if started is not None and step in observed else None
        for mark, step in step_marks.items()
    }
    active_goals = steps[0]["satisfied"]
    trajectory = [{"step": steps[0]["step"], "state": active_goals, "time": "before_policy"}]
    for row in steps:
        if row["after"] != active_goals:
            active_goals = row["after"]
            trajectory.append({"step": row["step"], "state": active_goals, "time": "after_action"})
    return {
        "target_objects": sorted(objects), "target_grasp": bool(target_holds) if objects else None,
        "other_grasp": bool(other_holds), "placed": step_marks["first_placement"] is not None
        if objects else None,
        "goal_count": len(goals), "initial_goals": sum(steps[0]["satisfied"]),
        "max_goals": max(sum(state["state"]) for state in trajectory),
        "final_goals": sum(steps[-1]["after"]), "goal_transitions": trajectory,
        "goals": goals, "held_intervals": holds,
        **{f"{mark}_step": step for mark, step in step_marks.items()},
        **{f"{mark}_policy_actions": step - steps[0]["step"] + 1 if step is not None else None
           for mark, step in step_marks.items()},
        **{f"{mark}_seconds": value for mark, value in latencies.items()},
    }


def command_recovery(meta_path: Path) -> str | None:
    for parent in meta_path.parents:
        if parent.name.startswith("attempt-"):
            configuration = parent / "config.json"
            if configuration.is_file():
                proxy = read_json(configuration).get("commands", {}).get("proxy", [])
                if "--recovery-mode" in proxy:
                    return proxy[proxy.index("--recovery-mode") + 1]
            return None
    return None


def monitor(events: list[dict], steps: list[dict], target_objects: list[str], recovery: str | None) -> dict:
    counts = Counter()
    raw_actions = Counter()
    downgraded = Counter()
    facts = []
    before_step = {row["step"]: row for row in steps}
    indices = defaultdict(list)
    for index, goal in enumerate(steps[0]["goals"]):
        family = "place" if goal[0] in MOVABLE_GOALS else goal[0]
        indices[family].append(index)
    for event in events:
        if event["type"] != "vlm_detect":
            continue
        step = event.get("sim_step")
        response = RAW_ACTION.search(event.get("vlm_raw") or "")
        if response:
            action = response[1]
            raw_actions[action] += 1
            if event.get("action") == "continue" and action != "continue":
                downgraded[action] += 1
        if event.get("status") != "complete" or step not in before_step:
            continue
        start = re.match(r"\s*(pick|grasp|grab|lift|place|put|release|open|close)\b",
                         event.get("subgoal") or "", re.IGNORECASE)
        if not start or CONJUNCTION.search(event.get("subgoal") or ""):
            continue
        family = start[1].lower()
        state = before_step[step]
        if family in ("pick", "grasp", "grab", "lift"):
            previous = before_step.get(step - 1)
            if previous is None or len(target_objects) != 1 or "grasped_objects_after" not in previous:
                continue
            family = "grasp"
            supported = target_objects[0] in previous["grasped_objects_after"]
        else:
            family = "place" if family in ("place", "put", "release") else family
            if len(indices[family]) != 1:
                continue
            supported = bool(state["satisfied"][indices[family][0]])
        counts[f"{family}_checked"] += 1
        counts[f"{family}_false"] += not supported
        facts.append({"step": step, "subgoal": event.get("subgoal"), "action": event.get("action"),
                      "kind": family, "physically_supported": supported})
    allowed = {"continue", "next", "replan"} if recovery == "replan" else None
    return {
        "monitor_events": sum(event["type"] == "vlm_detect" for event in events),
        "monitor_raw_actions": dict(raw_actions), "monitor_actions_to_continue": dict(downgraded),
        "supported_monitor_requests": sum(n for action, n in raw_actions.items() if action in allowed)
        if allowed is not None else None,
        "unsupported_monitor_requests": sum(n for action, n in raw_actions.items() if action not in allowed)
        if allowed is not None else None,
        "checkable_monitor_completions": facts,
        **{f"{family}_{metric}": counts[f"{family}_{metric}"] for family in ("grasp", "place", "open", "close")
           for metric in ("checked", "false")},
    }


def stage_budget(intervals: list[dict]) -> dict:
    tally = Counter()
    for interval in intervals:
        text = interval["instruction"] or ""
        match = SKILL.search(text)
        category = SKILL_STAGE[match[1].lower()] if match else "其他指令"
        if CONJUNCTION.search(text):
            category = "复合指令"
        tally[category] += interval["last_step"] - interval["step"] + 1
    return dict(tally)


def episode(batch: Path, row: dict) -> tuple[dict, tuple | None]:
    path = archive_path(batch, row["eval_metadata"])
    meta = read_json(path)
    steps = meta["executed_steps"]
    events = json_rows(archive_path(batch, row["rewrites"]))
    control_path = path.with_name("executed_controls.jsonl")
    controls = json_rows(control_path) if control_path.is_file() else []
    count = meta["action_steps"]
    if (not steps or count != len(steps) or count != int(row["action_steps"])
            or str(meta["success"]) != row["success"]):
        raise ValueError(f"{row['trial']}: evaluator actions or outcome differ from the ledger")
    dispatch = [event for event in events if event["type"] == "skill_dispatch"]
    actual = {step["step"]: step["instruction"] for step in steps}
    if any(actual.get(event["sim_step"]) != event["instruction"] for event in dispatch):
        raise ValueError(f"{row['trial']}: proxy dispatch disagrees with the evaluator instruction")
    sequence = tuple((control["control_phase"], control["sim_step"], tuple(control["action"]))
                     for control in controls) if controls else None
    metric = progress(meta, steps, controls)
    intervals = execution_intervals(steps)
    calls = closed_calls(events)
    cloud_cost = {field: only_sum([call.get(field) for call in calls]) for field in REQUEST_FIELDS}
    for key in ("input_tokens", "output_tokens"):
        if row.get(key) and int(row[key]) != cloud_cost[key]:
            raise ValueError(f"{row['trial']}: cloud {key} disagrees with rewrites log")
    if row.get("cloud_calls") and int(row["cloud_calls"]) != len(calls):
        raise ValueError(f"{row['trial']}: cloud call count disagrees with rewrites log")
    triggers = [event for event in events if event["type"] == "rsi_candidate" and event.get("request_changed")]
    changes = sum(event["sim_step"] - 1 in actual and event["sim_step"] in actual
                  and actual[event["sim_step"] - 1] != actual[event["sim_step"]] for event in triggers)
    details = {
        **{key: row.get(key) for key in ("trial", "case_id", "suite", "task_id", "phase", "cohort",
                                       "round", "arm", "eval_metadata", "rewrites")},
        "success": meta["success"], "action_steps": count, "action_budget": meta.get("max_action_steps"),
        "settling_steps": meta.get("settling_steps"), "episode_wall_s": float(row["episode_wall_s"]),
        "attempt_wall_s": float(row["attempt_wall_s"]) if row.get("attempt_wall_s") else None,
        "cloud_calls": len(calls), **cloud_cost, "cloud_wall_s": only_sum([call.get("duration_s") for call in calls]),
        "cache_tokens": only_sum([call.get("cache_tokens") for call in calls]) if calls else None,
        "cloud_stages": {stage: [call for call in calls if call["stage"] == stage] for stage in STAGES},
        "dispatches": len(dispatch), "execution_segments": intervals, "policy_steps_by_instruction": stage_budget(intervals),
        "candidate_triggers": len(triggers), "trigger_dispatch_changes": changes,
        "action_sequence_sha256": hashlib.sha256(json.dumps(sequence).encode()).hexdigest() if sequence else None,
        **metric, **monitor(events, steps, metric["target_objects"], command_recovery(path)),
    }
    return details, sequence


def p50(values: list) -> str:
    recorded = [value for value in values if value is not None]
    return f"{median(recorded):,.2f}（{len(recorded)}/{len(values)}）" if recorded else "—"


def total(rows: list[dict], key: str) -> str:
    vals = [row[key] for row in rows if row.get(key) is not None]
    if not vals:
        return "—"
    amount = sum(vals)
    formatted = f"{amount:,}" if isinstance(amount, int) else f"{amount:,.2f}"
    return f"{formatted}（{len(vals)}/{len(rows)}）"


def yes(rows: list[dict], key: str) -> str:
    values = [row[key] for row in rows if row.get(key) is not None]
    return f"{sum(values)}/{len(values)}" if values else "—"


def cost_report(rows: list[dict], *, matched: bool) -> list[str]:
    out = [
        "## 每回合动作和运行成本",
        "",
        ("| 分层 | 组别 | 成败 | 回合数 | 动作预算 P50 | 实际策略步 P50 | 用满预算 | "
        "云调用总计（P50） | 输入 token 总计 | 输出 token 总计 | 环境秒 P50 | 完整尝试秒 P50 |"),
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    cohorts = [("全部", rows)]
    if matched:
        cohorts.extend((label, [row for row in rows if row["cohort"] == key]) for key, label in COHORT_LABELS.items())
    for label, scope in cohorts:
        for arm in ARMS:
            for success in (True, False):
                group = [row for row in scope if row["arm"] == arm and row["success"] is success]
                budgets = [row["action_budget"] for row in group]
                action = [row["action_steps"] for row in group]
                capped = f"{sum(a == b for a, b in zip(action, budgets))}/{len(group)}" if (
                    group and all(budget is not None for budget in budgets)
                ) else "—"
                out.append(f"| {label} | {arm} | {'成功' if success else '失败'} | {len(group)}"
                           f" | {p50(budgets)} | {p50(action)} | {capped}"
                           f" | {total(group, 'cloud_calls')} · {p50([r['cloud_calls'] for r in group])}"
                           f" | {total(group, 'input_tokens')} | {total(group, 'output_tokens')}"
                           f" | {p50([r['episode_wall_s'] for r in group])}"
                           f" | {p50([r['attempt_wall_s'] for r in group])} |")
    return out


def control_report(rows: list[dict], sequences: dict, matched: bool) -> list[str]:
    by_case = {row["case_id"]: row["cohort"] for row in rows}
    contrasts = (("B", "A"), ("C", "A"), ("C", "B")) if matched else (("B", "C"),)
    cohorts = [("", "全部"), *COHORT_LABELS.items()] if matched else [("", "全部")]
    lines = [
        "| 分层 | 同任务同轮比较 | 完整控制向量逐项相同 |", "|---|---|---:|",
    ]
    for key, label in cohorts:
        for left, right in contrasts:
            compared = [
                seq == sequences[(case, right, round_num)]
                for (case, arm, round_num), seq in sequences.items()
                if arm == left and (not key or by_case[case] == key)
                and seq is not None and sequences.get((case, right, round_num)) is not None
            ]
            lines.append(f"| {label} | {left}/{right} | {sum(compared)}/{len(compared)} |")
    return lines


def report(batch: Path, rows: list[dict], sequences: dict, improver: list[dict], *, matched: bool) -> str:
    by_arm = defaultdict(list)
    for row in rows:
        by_arm[row["arm"]].append(row)
    design = (
        "三组均执行每个固定任务的第 1 至 5 轮。第 1 轮各自使用原版，A 后续保持原版。"
        "等轮比较按同任务同轮匹配。"
        if matched else "A 首轮是共享失败来源，其轨迹和成本供描述性参考。同轮比较使用同任务的 B 和 C。"
    )
    out = [
        "# A/B/C 执行进展与成本复算",
        "",
        f"批次 `{batch.name}` 有 {len(rows)} 个计分回合。{design}",
        "",
        *cost_report(rows, matched=matched), "",
        ("括号内为观测回合数和该组总回合数。P50 由有记录的样本计算。"
        "环境回合秒来自独立评测，完整尝试秒包括启动和清理。"),
        "",
        "## 调用和部署",
        "",
        "| 组别 | 阶段 | 云请求数 | 输入 token | 输出 token | 云等待累计秒 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for arm in ARMS:
        for stage in STAGES:
            calls = [call for row in by_arm[arm] for call in row["cloud_stages"][stage]]
            out.append(f"| {arm} | {stage} | {len(calls)} | {total(calls, 'input_tokens')}"
                       f" | {total(calls, 'output_tokens')} | {total(calls, 'duration_s')} |")
        for kind in ("diagnosis", "candidate"):
            calls = [row for row in improver if row["arm"] == arm and row["kind"] == kind]
            if not calls:
                continue
            out.append(f"| {arm} | {'失败原因提取' if kind == 'diagnosis' else '改进候选'}"
                       f" | {total(calls, 'request_count')} | {total(calls, 'input_tokens')}"
                       f" | {total(calls, 'output_tokens')} | {total(calls, 'wall_seconds')} |")
    cache_logged = sum(row["cache_tokens"] is not None for row in rows)
    if cache_logged:
        out.append(f"\n有 {cache_logged}/{len(rows)} 个回合记录了云缓存 token，汇总只使用这些原始字段。")
    else:
        out.append("\n该批闭环云调用日志缺少缓存 token 字段，缓存量不可复算。")
    out.extend([
        "", "| 组别 | 实际技能派发 | 候选请求触发 | 触发当步文字改变 | 支持的监控动作请求 | 未支持的监控动作请求 |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for arm in ARMS:
        group = by_arm[arm]
        cells = [total(group, key) for key in ("dispatches", "candidate_triggers", "trigger_dispatch_changes",
                                               "supported_monitor_requests", "unsupported_monitor_requests")]
        out.append(f"| {arm} | " + " | ".join(cells) + " |")
    out.extend([
        "",
        *control_report(rows, sequences, matched),
        "",
        "控制向量包含原始日志记录的静置动作。触发当步文字差异包含正常阶段切换和措辞。",
        "",
        "| 组别 | 按实际派发指令归类的策略动作步 |",
        "|---|---|",
    ])
    for arm in ARMS:
        counts = Counter()
        for row in by_arm[arm]:
            counts.update(row["policy_steps_by_instruction"])
        body = " · ".join(f"{phase} {n:,}" for phase, n in counts.most_common()) or "—"
        out.append(f"| {arm} | {body} |")
    out.extend([
        "",
        "## 独立物理里程碑",
        "",
        "| 组别 | 目标夹持 | 非目标夹持 | 放置谓词曾成立 |",
        "|---|---:|---:|---:|",
    ])
    for arm in ARMS:
        group = by_arm[arm]
        out.append(f"| {arm} | {yes(group, 'target_grasp')} | {yes(group, 'other_grasp')} | {yes(group, 'placed')} |")
    out.extend([
        "",
        "| 组别 | 里程碑 | 达到时策略动作数 P50 | 墙钟秒 P50 |",
        "|---|---|---:|---:|",
    ])
    for arm in ARMS:
        group = by_arm[arm]
        for mark, label in zip(MILESTONES, MILESTONE_LABELS):
            out.append(f"| {arm} | {label} | {p50([r[f'{mark}_policy_actions'] for r in group])}"
                       f" | {p50([r[f'{mark}_seconds'] for r in group])} |")
    out.extend([
        "",
        ("夹持以双指接触记录定义，放置以独立环境谓词定义。记录从首个策略动作起所需的动作数，"
        "墙钟从最后一个静置动作返回起算。未达到的事件留空。"),
        "",
        ("| 组别 | 抓取未获目标状态支持 | 放置未获目标状态支持 | "
        "开启未获目标状态支持 | 关闭未获目标状态支持 |"),
        "|---|---:|---:|---:|---:|",
    ])
    for arm in ARMS:
        group = by_arm[arm]
        cells = [f"{sum(row[f'{kind}_false'] for row in group)}/{sum(row[f'{kind}_checked'] for row in group)}"
                 for kind in ("grasp", "place", "open", "close")]
        out.append(f"| {arm} | " + " | ".join(cells) + " |")
    out.extend([
        "",
        ("各格为未获独立状态支持的完成宣告数 / 可核对宣告数。只核对动作类型可映射至单一任务物体或谓词的宣告，"
        "比较依据为发出宣告时的动作前物理状态。复合指令保留于逐回合记录。"),
        "",
        "[逐回合评分](episodes.csv) · [云端调用账目](proposals.csv)",
        "",
    ])
    return "\n".join(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    parser.add_argument("--write-markdown", action="store_true")
    parser.add_argument("--write-csv", action="store_true")
    parser.add_argument("--stdout", action="store_true")
    args = parser.parse_args()
    batch = args.batch.resolve()
    if batch.parent != RESULTS or not (batch / "episodes.csv").is_file():
        parser.error("Use an existing batch directory directly under results/rsi with episodes.csv")
    rows = []
    sequences = {}
    for source in csv_rows(batch / "episodes.csv"):
        if source["status"] != "complete":
            continue
        row, sequence = episode(batch, source)
        rows.append(row)
        if row["case_id"] and row["round"]:
            sequences[(row["case_id"], row["arm"], row["round"])] = sequence
    provider = batch / "proposals.csv"
    calls = csv_rows(provider) if provider.is_file() else []
    for call in calls:
        for key in ("request_count", "input_tokens", "output_tokens", "wall_seconds"):
            value = call.get(key)
            call[key] = (float(value) if key == "wall_seconds" else int(value)) if value else None
    pool = batch / "pool.json"
    matched = pool.is_file() and read_json(pool).get("experiment") == "matched_abc"
    markdown = report(batch, rows, sequences, calls, matched=matched)
    if args.stdout or not (args.write_csv or args.write_markdown):
        print(markdown)
    if args.write_markdown:
        (batch / "progress.md").write_text(markdown, encoding="utf-8", newline="\n")
    if args.write_csv:
        data = [
            {key: json.dumps(value, ensure_ascii=False) if isinstance(value, (list, dict)) else value
             for key, value in row.items()}
            for row in rows
        ]
        fields = tuple(data[0]) if data else ("trial", "arm", "round", "success")
        write_csv(batch / "progress_episodes.csv", fields, data)


if __name__ == "__main__":
    main()
