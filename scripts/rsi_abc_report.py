"""Recompute the shared-A, text-B and trajectory-C LIBERO comparison."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from rsi_batch import (
    METRICS,
    RESULTS,
    audit_attempt,
    read_json,
    sha256,
    write_csv,
    write_json,
)
from rsi_iter_report import (
    CASE_FIELDS,
    check_admission,
    checked_episodes,
    costs_by_outcome,
    manifest,
)

TASK_NAMES = {
    (90, 65): "红杯放左盘",
    (90, 34): "黄白杯放到白杯前方",
    (90, 89): "右侧书放到柜架下",
    (90, 16): "前侧黑碗叠到中间黑碗上",
    (90, 8): "打开上层抽屉并放碗",
    (90, 23): "关下层抽屉并开上层",
    (90, 76): "黄白杯放到收纳架右侧",
    (90, 3): "后侧黄油入上层抽屉并关闭",
}
PAIR_LABELS = {
    "both_success": "同成", "both_failure": "同败", "B_only": "仅 B 成功",
    "C_only": "仅 C 成功", "incomplete": "未完成", "not_admitted": "尚未纳入",
}


def read_trials(batch: Path, cases: dict, limit: int) -> tuple[list[dict], list[dict]]:
    attempts, timeline = [], []
    for config_path in sorted((batch / "trials").glob("*/attempt-*/config.json")):
        attempt = config_path.parent
        config = read_json(config_path)
        row = config["trial"] | {"trial": attempt.parent.name}
        case = cases[row["case_id"]]
        round_num, arm, phase = row["round"], row["arm"], row["phase"]
        if (
            any(row[field] != case[field] for field in CASE_FIELDS)
            or row["trial"] != f"{case['case_id']}-r{round_num:02d}-{arm}"
            or not (
                (round_num, arm, phase) == (1, "A", "screen")
                or (2 <= round_num <= limit and arm in ("B", "C") and phase == "retry")
            )
        ):
            raise ValueError(f"{attempt}: case, phase or arm differs from the registration")
        attempt_row, events = audit_attempt(batch, row, attempt)
        attempt_row["gpu"] = config.get("gpu")
        attempts.append(attempt_row)
        timeline.extend(events)
    return attempts, timeline


def arm_result(rows: list[dict], limit: int) -> dict:
    ordered = sorted(rows, key=lambda row: row["round"])
    rounds = [row["round"] for row in ordered]
    if rounds != list(range(2, 2 + len(ordered))):
        raise ValueError("Scored retry rounds must be consecutive, starting at round 2")
    successful = [row["round"] for row in ordered if row["success"]]
    if successful and successful != rounds[-1:]:
        raise ValueError("Scored retries continued past their arm's first success")
    return {
        "runs": len(ordered),
        "first_success_round": successful[0] if successful else None,
        "status": "success" if successful else "exhausted" if limit in rounds else "pending",
        "success_by_round": [row["success"] for row in ordered],
    }


def pair_table(selected: list[dict], episodes: list[dict], limit: int) -> list[dict]:
    by_arm = defaultdict(list)
    valid_cases = {row["case_id"] for row in selected}
    for row in episodes:
        if row["phase"] == "retry":
            if row["case_id"] not in valid_cases:
                raise ValueError(f"Scored retry for unadmitted case {row['case_id']}")
            by_arm[(row["case_id"], row["arm"])].append(row)
    outcomes = {
        ("success", "success"): "both_success",
        ("success", "exhausted"): "B_only",
        ("exhausted", "success"): "C_only",
        ("exhausted", "exhausted"): "both_failure",
    }
    result = []
    for case in selected:
        case_id = case["case_id"]
        b = arm_result(by_arm[(case_id, "B")], limit)
        c = arm_result(by_arm[(case_id, "C")], limit)
        result.append({
            **{name: case[name] for name in CASE_FIELDS},
            "screen_trial": case["screen_trial"],
            **{f"B_{key}": value for key, value in b.items()},
            **{f"C_{key}": value for key, value in c.items()},
            "outcome": outcomes.get((b["status"], c["status"]), "incomplete"),
        })
    return result


def read_calls(batch: Path, cases: dict, limit: int) -> list[dict]:
    root = batch / "proposals"
    paths = [*root.glob("*/[BC]/r[0-9][0-9]/call.json"),
             *root.glob("*/[BC]/r[0-9][0-9]/diagnosis/call.json")]
    result = []
    for path in sorted(paths):
        diagnosis = path.parent.name == "diagnosis"
        round_dir = path.parent.parent if diagnosis else path.parent
        arm = round_dir.parent.name
        case_id = round_dir.parent.parent.name
        round_num = int(round_dir.name[1:])
        if case_id not in cases or not 2 <= round_num <= limit or (diagnosis and arm != "B"):
            raise ValueError(f"{path}: improver call lies outside the registered trial")
        call = read_json(path)
        request = path.with_name("request.json")
        if call.get("request_sha256") and sha256(request) != call["request_sha256"]:
            raise ValueError(f"{path}: improver request digest differs from the receipt")
        answer = path.with_name("reason.json" if diagnosis else "proposal.json")
        parsed = read_json(answer) if answer.is_file() else {}
        input_record = read_json(path.with_name("input_manifest.json"))
        evidence = input_record["evidence"]
        trace = evidence.get("full_trace", evidence)
        deployment_path = path.with_name("deployment.json")
        deployment = None
        if deployment_path.is_file():
            receipt = read_json(deployment_path)
            if (diagnosis or call["status"] != "invalid_response" or call.get("http_status") != 200
                    or receipt != {"status": "invalid_candidate_retained_policy",
                                   "request_sha256": call["request_sha256"],
                                   "response_sha256": call["response_sha256"]}):
                raise ValueError(f"{deployment_path}: retained policy receipt differs from the rejected candidate")
            deployment = receipt["status"]
        result.append({
            **call,
            "case_id": case_id, "arm": arm, "round": round_num,
            "kind": "diagnosis" if diagnosis else "candidate",
            "decision": parsed.get("decision"), "target": (parsed.get("patch") or {}).get("target"),
            "deployment": deployment,
            "evidence_kind": "full_trace" if diagnosis else evidence.get("kind"),
            "request_bytes": input_record["request_bytes"],
            "source_observations": trace.get("source_observation_count", trace.get("observation_count")),
            "retained_observations": trace.get("observation_count"),
            "evidence_frames": trace.get("frame_count", sum(v["frames"] for v in trace.get("videos", []))) or None,
            "evidence_text_bytes": trace.get("text_bytes"),
            "call_file": path.relative_to(batch).as_posix(),
            "parsed_file": answer.relative_to(batch).as_posix() if answer.is_file() else None,
        })
    return result


def physical_rows(batch: Path, episodes: list[dict]) -> dict:
    grouped = defaultdict(lambda: defaultdict(list))
    for row in episodes:
        if row["phase"] == "retry":
            meta = read_json(batch / row["eval_metadata"])
            grouped[row["case_id"]][row["arm"]].append(meta.get("independent_physics", {}))
    return grouped


def physical_text(groups: dict) -> str:
    records = [row for group in groups.values() for row in group]
    if not records:
        return "—"
    specifications = [
        (goal["predicate"], goal["target_object"], goal["target_destination"])
        for goal in records[0].get("goals", [])
    ]
    if not specifications:
        return "物理记录见逐轮日志"
    out = []
    target_objects = dict.fromkeys(item[1] for item in specifications if item[0] in ("in", "on"))
    for item in target_objects:
        parts = []
        for arm in ("B", "C"):
            rows = groups.get(arm, [])
            count = sum(any(h["object"] == item for h in r["held_intervals"]) for r in rows)
            parts.append(f"{arm} {count}/{len(rows)}" if rows else f"{arm} —")
        out.append(f"抓持 `{item}` " + "、".join(parts))
    for pred, item, destination in specifications:
        parts = []
        for arm in ("B", "C"):
            rows = groups.get(arm, [])
            ever = sum(any(
                (g["predicate"], g["target_object"], g["target_destination"]) == (pred, item, destination)
                and g["first_satisfied_step"] is not None for g in row["goals"]
            ) for row in rows)
            parts.append(f"{arm} {ever}/{len(rows)}" if rows else f"{arm} —")
        out.append(f"`{pred} {item}` 曾成立 " + "、".join(parts))
    return "。".join(out)


def sum_field(rows: list[dict], field: str):
    values = [row[field] for row in rows if row.get(field) is not None]
    return sum(values) if values else None


def metric_cell(rows: list[dict], calls: str, timing: str) -> str:
    if not rows:
        return "—"
    measures = [sum_field(rows, key) for key in (calls, "input_tokens", "output_tokens", timing)]
    n_calls, n_input, n_out = ("未观测" if x is None else f"{x:,}" for x in measures[:3])
    n_sec = "未观测" if measures[3] is None else f"{measures[3]:,.2f}"
    return f"{n_calls} 次，输入 {n_input}，输出 {n_out}，{n_sec} 秒"


def render_report(batch: Path, pool: dict, attempts: list[dict], episodes: list[dict],
                  tasks: list[dict], calls: list[dict], summary: dict) -> None:
    by_case = {row["case_id"]: row for row in tasks}
    evidence = physical_rows(batch, episodes)
    observed_screens = {row["case_id"]: row["success"] for row in episodes if row["phase"] == "screen"}
    pairs = summary["paired_outcomes"]
    done = len(tasks) == pool["eligible_count"] and pairs.get("incomplete", 0) == 0
    freeze_path = batch / "freeze.json"
    crop = freeze_path.is_file() and read_json(freeze_path).get("c_evidence") == "event_crop_v1"
    c_input = "按冻结规则裁剪后的真实观测和决策" if crop else "真实可观测轨迹"
    lines = [
        "# VoLoAgent 八任务 A/B/C 配对实验",
        "",
        (
            f"批次 `{batch.name}` 使用新跑的原版 A 作为共享第 1 轮。"
            f"B 的改进器只读取失败原因文本，C 的改进器读取{c_input}。"
            "B/C 各最多跑第 2 至第 5 轮，环境首次判定成功即停止该臂。"
        ),
        "",
        (
            f"已取得 {summary['screen_scored']} 个有效 A 首轮和 {summary['scored_retries']} 个有效改进重试。"
            f"当前纳入 {len(tasks)} 个任务。"
        ),
        "",
        "| 任务或指标 | A 共享首轮 | B 文本失败原因 | C 真实轨迹 | 配对及物理核验 |",
        "|---|---|---|---|---|",
    ]
    todo = tasks or pool["cases"][:pool["eligible_count"]]
    for case in todo:
        case_id = case["case_id"]
        row = by_case.get(case_id, {})
        suite = case["suite"].removeprefix("libero_")
        name = TASK_NAMES.get((int(suite), case["task_id"]), case["task_filter"])
        first = {True: "成功", False: "失败"}.get(observed_screens.get(case_id), "未计分")
        arms = []
        for arm in ("B", "C"):
            results = row.get(f"{arm}_success_by_round", [])
            rounds = "、".join(f"第 {i} 轮{'成功' if ok else '失败'}" for i, ok in enumerate(results, 2))
            arms.append(rounds or "未计分")
        paired = PAIR_LABELS[row.get("outcome", "not_admitted")]
        physics = physical_text(evidence.get(case_id, {}))
        if physics != "—":
            paired = f"{paired}。{physics}"
        lines.append(f"| LIBERO-{suite} {case['task_id']} · {name} | {first} | {arms[0]} | {arms[1]}"
                     f" | {paired} |")
    pair_detail = "尚无完整配对"
    if tasks:
        pair_detail = "，".join(
            f"{PAIR_LABELS[key]} {pairs.get(key, 0)}"
            for key in ("C_only", "B_only", "both_success", "both_failure", "incomplete")
        )
    if done:
        diff = (summary["C_successes"] - summary["B_successes"]) * 100 / len(tasks)
        pair_detail += f"。C − B 为 {diff:+.1f} 个百分点"
    scores = [
        f"{summary[f'{arm}_successes']}/{len(tasks)}" if done
        else f"已记录 {summary[f'{arm}_successes']} 项成功，配对仍未完成" if tasks else "—"
        for arm in ("B", "C")
    ]
    lines.append(f"| 四次预算内成功的任务数 | 纳入 {len(tasks)} 项 | {scores[0]} | {scores[1]} | {pair_detail} |")
    for title, selected in (
        ("独立评分回合", episodes),
        ("闭环运行成本", episodes),
        ("诊断调用成本", [row for row in calls if row["kind"] == "diagnosis"]),
        ("改进候选调用成本", [row for row in calls if row["kind"] == "candidate"]),
        ("基础设施中断", [row for row in attempts if row["status"] == "infrastructure_error"]),
    ):
        groups = [[row for row in selected if row["arm"] == arm] for arm in ("A", "B", "C")]
        if title == "独立评分回合":
            cells = [str(len(group)) for group in groups]
            explanation = f"首轮共 {summary['screen_scored']} 个有效回合，按登记顺序纳入有效失败"
        elif title == "基础设施中断":
            cells = [str(len(group)) for group in groups]
            explanation = "中断及其重跑保留单独记录"
        else:
            episode = title == "闭环运行成本"
            cells = [metric_cell(group, "cloud_calls" if episode else "request_count",
                                 "episode_wall_s" if episode else "wall_seconds") for group in groups]
            explanation = "环境回合累计秒" if episode else "云端 API 请求累计秒"
        lines.append(f"| {title} | {cells[0]} | {cells[1]} | {cells[2]} | {explanation} |")
    trigger_cells = []
    for arm in ("B", "C"):
        records = [row for row in episodes if row["phase"] == "retry" and row["arm"] == arm]
        active = [row for row in records if row["candidate_request_changes"]]
        events = sum(row["candidate_request_changes"] for row in active)
        changes = sum(
            action["instruction_changed"] is True for row in active
            for action in json.loads(row["executed_instruction_at_or_after_trigger"])
        )
        trigger_cells.append(f"{len(active)} 个回合，{events} 次触发，{changes} 次当步文字变化" if records else "—")
    lines.append(f"| 候选进入执行接口 | 原版 | {trigger_cells[0]} | {trigger_cells[1]}"
                 " | 文字变化包括正常阶段切换与措辞差异 |")
    retained = summary["retained_policy_after_invalid_candidate"]
    if any(retained.values()):
        lines.append(f"| 候选未通过校验，沿用原有配置 | — | {retained['B']} | {retained['C']}"
                     " | 保留原始回复和部署记录，环境回合仍独立计分 |")
    if calls:
        accepted = [sum(row["arm"] == arm and row["decision"] == "modify" for row in calls) for arm in "BC"]
        lines.append(f"| 校验通过的修改提案 | — | {accepted[0]} | {accepted[1]} | 按提案计数 |")
    cropped = [row for row in calls if row["evidence_kind"] == "event_crop_v1"]
    if cropped:
        pairs = median(row["retained_observations"] for row in cropped)
        full = median(row["source_observations"] for row in cropped)
        accounted = [row["input_tokens"] for row in cropped if row.get("input_tokens") is not None]
        tokens = f"输入中位 {median(accounted):,.0f} token" if accounted else "云端用量待收集"
        lines.append(f"| C 证据裁剪 | — | — | 中位保留 {pairs:g}/{full:g} 个双视角时点 | {tokens} |")
    links = [
        ("实验协议", "protocol.md"), ("任务登记", "pool.json"), ("冻结运行配置", "freeze.json"),
        ("纳入记录", "admission.json"), ("无效候选处理记录", "amendment.md"),
        ("逐轮结果", "episodes.csv"), ("API 用量", "proposals.csv"),
        ("操作阶段及开销", "progress.md"), ("阶段指标 CSV", "progress_episodes.csv"),
        ("裁剪离线核验", "preflight/crop_audit.json"),
        ("原始日志索引", "raw_log_index.json"), ("复现命令", "reproduce.md"),
        ("三端 Git 核验", "git_commits.json"),
    ]
    lines += ["", " · ".join(f"[{name}]({path})" for name, path in links if (batch / path).is_file()), ""]
    (batch / "report.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")


def summarize(batch: Path) -> dict:
    plan = read_json(batch / "pool.json")
    cases = {row["case_id"]: row for row in plan["cases"]}
    if len(cases) != len(plan["cases"]) or len({(r["suite"], r["task_id"]) for r in cases.values()}) != len(cases):
        raise ValueError("The preregistered pool repeats a case or LIBERO task")
    preflight = batch / "preflight" / "screen_tasks.json"
    hashes = (
        {r["case_id"]: r["initial_state_0_sha256"] for r in read_json(preflight)["records"]}
        if preflight.is_file() else {}
    )
    attempts, timeline = read_trials(batch, cases, plan["max_round"])
    episodes = checked_episodes(attempts, plan["max_round"], hashes)
    admission = batch / "admission.json"
    cohort = read_json(admission) if admission.is_file() else None
    if cohort:
        check_admission(batch, cohort, cases, episodes, plan["eligible_count"])
    tasks = pair_table(cohort["selected"] if cohort else [], episodes, plan["max_round"])
    calls = read_calls(batch, cases, plan["max_round"])
    fields = (
        "trial", "phase", "round", "arm", *CASE_FIELDS, "gpu", "attempt", "status", "success",
        "infrastructure_reason", "rerun_reason", "initial_state_sha256", *METRICS, "cloud_responses",
        "candidate_trigger_steps", "candidate_request_changes", "executed_instruction_at_or_after_trigger",
        "proxy_skill_dispatches", "executed_instruction_segments", "eval_metadata", "rewrites",
    )
    write_csv(batch / "episodes.csv", fields, episodes)
    write_csv(batch / "attempts.csv", fields, attempts)
    arm_fields = ("runs", "first_success_round", "status", "success_by_round")
    task_fields = (*CASE_FIELDS, "screen_trial", *(f"{arm}_{name}" for arm in "BC" for name in arm_fields), "outcome")
    task_rows = [
        row | {f"{arm}_success_by_round": json.dumps(row[f"{arm}_success_by_round"]) for arm in "BC"}
        for row in tasks
    ]
    write_csv(batch / "tasks.csv", task_fields, task_rows)
    write_csv(batch / "proposals.csv", (
        "case_id", "arm", "round", "kind", "status", "decision", "target", "deployment", "requested_model",
        "response_model", "request_count", "input_tokens", "output_tokens", "total_tokens", "wall_seconds",
        "evidence_kind", "request_bytes", "source_observations", "retained_observations", "evidence_frames", "evidence_text_bytes",
        "call_file", "parsed_file",
    ), calls)
    cost_fields = tuple(field for metric in METRICS for field in (metric, f"{metric}_observed"))
    write_csv(batch / "costs.csv", ("phase", "arm", "status", "success", "count", *cost_fields), costs_by_outcome(attempts))
    with (batch / "decisions.jsonl").open("w", encoding="utf-8", newline="\n") as output:
        for row in timeline:
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
    screen = [row for row in episodes if row["phase"] == "screen"]
    summary = {
        "registered_cases": len(cases),
        "screen_scored": len(screen),
        "screen_failures": sum(not row["success"] for row in screen),
        "screen_successes": sum(row["success"] for row in screen),
        "admitted_cases": len(tasks),
        "paired_outcomes": dict(Counter(row["outcome"] for row in tasks)),
        **{f"{arm}_successes": sum(row[f"{arm}_status"] == "success" for row in tasks) for arm in "BC"},
        "cumulative_first_success_by_round": {
            arm: [sum(0 < (row[f"{arm}_first_success_round"] or 0) <= i for row in tasks)
                  for i in range(2, plan["max_round"] + 1)]
            for arm in "BC"
        },
        "scored_retries": sum(row["phase"] == "retry" for row in episodes),
        "infrastructure_attempts": sum(row["status"] == "infrastructure_error" for row in attempts),
        "provider_call_statuses": dict(Counter(row["status"] for row in calls)),
        "retained_policy_after_invalid_candidate": {
            arm: sum(row["arm"] == arm and row["deployment"] == "invalid_candidate_retained_policy" for row in calls)
            for arm in "BC"
        },
    }
    write_json(batch / "summary.json", summary)
    write_json(batch / "raw_log_index.json", {"schema": 1, "files": manifest(batch)})
    render_report(batch, plan, attempts, episodes, tasks, calls, summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("summarize", "verify"))
    parser.add_argument("batch", type=Path)
    args = parser.parse_args()
    batch = args.batch.resolve()
    if batch.parent != RESULTS:
        parser.error("batch must be a direct child of this workspace's results/rsi/")
    if args.command == "summarize":
        print(json.dumps(summarize(batch), ensure_ascii=False))
    else:
        stored = read_json(batch / "raw_log_index.json")["files"]
        if manifest(batch) != stored:
            raise ValueError("Raw index file set or SHA-256 differs")
        print(f"{len(stored)} indexed files verified")


if __name__ == "__main__":
    main()
