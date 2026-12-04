"""Audit a fixed five-round A/B/C campaign and recompute matched results."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from itertools import pairwise
from pathlib import Path
from statistics import median

from rsi_abc_report import read_calls
from rsi_batch import (
    METRICS,
    RESULTS,
    audit_attempt,
    file_record,
    read_json,
    sha256,
    write_csv,
    write_json,
)
from rsi_iter_report import ARTIFACTS, CASE_FIELDS, checked_episodes

ARMS = ("A", "B", "C")
CONTRASTS = (("B", "A"), ("C", "A"), ("C", "B"))
COHORTS = ("historical_failure", "historical_success")
COHORT_NAMES = {"all": "全部", "historical_failure": "历史失败", "historical_success": "历史成功"}
DERIVED_FILES = ARTIFACTS | {"pairs.csv", "progress.md", "progress_episodes.csv", "candidate_unavailable.csv"}


def registered_pool(batch: Path) -> tuple[dict, dict]:
    plan = read_json(batch / "pool.json")
    cases = {row["case_id"]: row for row in plan["cases"]}
    distinct = {(row["suite"], row["task_id"]) for row in cases.values()}
    counts = Counter(row["cohort"] for row in cases.values())
    if (plan["experiment"] != "matched_abc" or plan["max_round"] != 5
            or len(distinct) != len(cases) or len(cases) != len(plan["cases"])
            or counts != {"historical_failure": 8, "historical_success": 5}):
        raise ValueError("Expected 13 distinct registered tasks, eight prior failures and five prior successes")
    preflight = batch / "preflight" / "screen_tasks.json"
    if preflight.is_file():
        records = {row["case_id"]: row for row in read_json(preflight)["records"]}
        if records.keys() != cases.keys() or any(
            record["initial_state_sha256"] != cases[case]["expected_initial_state_sha256"]
            or record["initial_state_index"] != cases[case]["initial_state_index"]
            or record["task_name"] != cases[case]["task_filter"]
            for case, record in records.items()
        ):
            raise ValueError("The initial-state preflight differs from the registered tasks")
    return plan, cases


def read_attempts(batch: Path, cases: dict, rounds: int) -> tuple[list[dict], list[dict]]:
    attempts, timeline = [], []
    for file in sorted((batch / "trials").glob("*/attempt-*/config.json")):
        config = read_json(file)
        row = config["trial"] | {"trial": file.parents[1].name}
        case = cases[row["case_id"]]
        arm, round_num = row["arm"], row["round"]
        if (any(case[key] != row[key] for key in CASE_FIELDS)
                or row["trial"] != f"{case['case_id']}-r{round_num:02d}-{arm}"
                or row["phase"] != "retry" or arm not in ARMS or not 1 <= round_num <= rounds):
            raise ValueError(f"{file}: attempt differs from the fixed registration")
        if (arm == "A" or round_num == 1) and config.get("policy") not in (
            {"target": None}, {"prompts": {}},
        ):
            raise ValueError(f"{file}: required stock policy is absent")
        if arm in ("B", "C") and round_num > 1:
            policy_path = batch / "policies" / case["case_id"] / arm / f"r{round_num:02d}.json"
            if config["policy"] != read_json(policy_path):
                raise ValueError(f"{file}: actual policy differs from the archived round policy")
        result, events = audit_attempt(batch, row, file.parent)
        result.update({"cohort": case["cohort"], "gpu": config.get("gpu")})
        if result["status"] == "complete":
            meta = read_json(batch / result["eval_metadata"])
            if meta.get("max_action_steps") != case["max_action_steps"]:
                raise ValueError(f"{file}: actual budget differs from registration")
        attempts.append(result)
        timeline.extend(events)
    return attempts, timeline


def verify_predecessors(batch: Path, cases: dict, calls: list[dict], scored: dict, rounds: int) -> list[dict]:
    unavailable = []
    parents = {}
    for path in sorted((batch / "proposals").glob("*/[BC]/r[0-9][0-9]/lineage.json")):
        directory = path.parent
        lineage = read_json(directory / "lineage.json")
        case, arm, current = directory.parent.parent.name, directory.parent.name, int(directory.name[1:])
        parent = scored.get((case, "A" if current == 2 else arm, current - 1))
        if (
            case not in cases or not 2 <= current <= rounds or parent is None
            or (lineage["arm"], lineage["round"]) != (arm, current)
            or lineage["predecessor"] != parent["eval_metadata"]
            or sha256(batch / parent["eval_metadata"]) != lineage["predecessor_sha256"]
        ):
            raise ValueError(f"{directory}: the archived proposal does not reference the required scored predecessor")
        parents[case, arm, current] = parent
        marker = directory / "candidate_unavailable.json"
        if marker.is_file():
            if (directory / "deployment.json").exists() or (directory / "proposal.json").exists():
                raise ValueError(f"{directory}: unavailable candidate has a conflicting receipt")
            previous_policy = batch / "configs" / "stock.json" if current == 2 else (
                batch / "policies" / case / arm / f"r{current - 1:02d}.json"
            )
            actual_policy = batch / "policies" / case / arm / f"r{current:02d}.json"
            if actual_policy.is_file() and read_json(actual_policy) != read_json(previous_policy):
                raise ValueError(f"{directory}: unavailable candidate changed the previous policy")
            unavailable.append({"case_id": case, "arm": arm, "round": current, "source_success": parent["success"],
                                "scored": (case, arm, current) in scored, "status": read_json(marker)["status"],
                                "receipt": marker.relative_to(batch).as_posix()})
    for call in calls:
        case, arm, current = call["case_id"], call["arm"], call["round"]
        if (case, arm, current) not in parents:
            raise ValueError(f"{call['call_file']}: missing verified lineage")
        call["source_success"] = parents[case, arm, current]["success"]
        after = scored.get((case, arm, current))
        call["result_success"] = after["success"] if after else None
    for case, arm, current in scored:
        if arm in ("B", "C") and current > 1 and (case, arm, current) not in parents:
            raise ValueError(f"{case} {arm} round {current}: missing verified lineage")
    return unavailable


def at(scored: dict, case: str, arm: str, round_num: int):
    row = scored.get((case, arm, round_num))
    return row["success"] if row else None


def pair_rows(cases: dict, scored: dict, rounds: int) -> list[dict]:
    rows = []
    for case, registered in cases.items():
        for round_num in range(1, rounds + 1):
            for left, right in CONTRASTS:
                lhs, rhs = (at(scored, case, arm, round_num) for arm in (left, right))
                outcome = {
                    (True, True): "both_success", (False, False): "both_failure",
                    (True, False): f"{left}_only", (False, True): f"{right}_only",
                }.get((lhs, rhs), "incomplete")
                rows.append({"case_id": case, "cohort": registered["cohort"], "round": round_num,
                             "comparison": f"{left}-{right}", "left_success": lhs, "right_success": rhs,
                             "outcome": outcome})
    return rows


def task_rows(cases: dict, scored: dict, rounds: int) -> list[dict]:
    rows = []
    for case, info in cases.items():
        item = {**{key: info[key] for key in CASE_FIELDS}, "cohort": info["cohort"]}
        for arm in ARMS:
            outcomes = [at(scored, case, arm, n) for n in range(1, rounds + 1)]
            first_success = next((n for n, ok in enumerate(outcomes, 1) if ok is True), None)
            if first_success and None in outcomes[:first_success - 1]:
                first_success = None
            item.update({
                f"{arm}_scored": sum(ok is not None for ok in outcomes),
                f"{arm}_successes": sum(ok is True for ok in outcomes),
                f"{arm}_first_success_round": first_success,
                f"{arm}_rounds": json.dumps(outcomes),
            })
        rows.append(item)
    return rows


def verify_case_results(batch: Path, cases: dict, scored: dict, rounds: int) -> None:
    for file in (batch / "case_results").glob("*.json"):
        case = file.stem
        receipt = read_json(file)
        expected = {arm: [at(scored, case, arm, n) for n in range(1, rounds + 1)] for arm in ARMS}
        if (receipt["case_id"] != case or receipt["cohort"] != cases[case]["cohort"]
                or any(None in arm for arm in expected.values()) or receipt["success_by_round"] != expected):
            raise ValueError(f"{file}: case completion differs from independent episode receipts")


def natural_retry(case_ids: list[str], scored: dict, rounds: int) -> dict:
    eligible = [case for case in case_ids if at(scored, case, "A", 1) is False]
    at_risk = set(eligible)
    cumulative, milestones = 0, []
    for round_num in range(2, rounds + 1):
        available = {case: at(scored, case, "A", round_num) for case in at_risk}
        successes = {case for case, ok in available.items() if ok is True}
        observed = sum(ok is not None for ok in available.values())
        cumulative += len(successes)
        milestones.append({"round": round_num, "at_risk": len(available), "observed": observed,
                           "new_successes": len(successes), "cumulative_successes": cumulative})
        at_risk = {case for case, ok in available.items() if ok is False}
    return {"A1_failures": len(eligible), "rounds": milestones}


def cohort_statistics(case_ids: list[str], scored: dict, rounds: int) -> dict:
    result = {}
    for arm in ARMS:
        histories = {case: [at(scored, case, arm, n) for n in range(1, rounds + 1)] for case in case_ids}
        baseline_successes = [history for history in histories.values() if history[0] is True]
        transitions = [(a, b) for history in histories.values() for a, b in pairwise(history)
                       if a is True]
        result[arm] = {
            "success_by_round": [sum(history[n] is True for history in histories.values()) for n in range(rounds)],
            "scored_by_round": [sum(history[n] is not None for history in histories.values()) for n in range(rounds)],
            "cumulative_successes": [sum(any(history[:n]) for history in histories.values())
                                       for n in range(1, rounds + 1)],
            "round1_successes": len(baseline_successes),
            "round1_success_with_all_retries_scored": sum(None not in history for history in baseline_successes),
            "round1_success_preserved_all_retries": sum(all(history) for history in baseline_successes),
            "adjacent_retention_observed": sum(after is not None for _, after in transitions),
            "adjacent_retention_successes": sum(after is True for _, after in transitions),
        }
    result["A_natural_retry"] = natural_retry(case_ids, scored, rounds)
    return result


def cost_rows(attempts: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for row in attempts:
        stage = "round1" if row["round"] == 1 else "round2_5"
        groups[(row["cohort"], row["arm"], stage, row["status"], row["success"])].append(row)
    result = []
    for key, rows in sorted(groups.items()):
        metrics = {}
        for field in METRICS:
            values = [row[field] for row in rows if row.get(field) is not None]
            metrics.update({f"{field}_total": sum(values) if values else None,
                            f"{field}_p50": median(values) if values else None, f"{field}_observed": len(values)})
        result.append(dict(zip(("cohort", "arm", "stage", "status", "success"), key)) | {"count": len(rows)} | metrics)
    return result


def proposal_totals(calls: list[dict], unavailable: list[dict]) -> dict:
    totals = {}
    for arm in ("B", "C"):
        by_source = {}
        for success, label in ((True, "success"), (False, "failure")):
            stages = {}
            for kind in ("diagnosis", "candidate"):
                selected = [row for row in calls if (row["arm"], row["kind"], row["source_success"])
                            == (arm, kind, success)]
                metrics = {}
                for field in ("request_count", "input_tokens", "output_tokens", "total_tokens", "wall_seconds"):
                    values = [row[field] for row in selected if row.get(field) is not None]
                    metrics[field] = sum(values) if values else None
                    metrics[f"{field}_observed"] = len(values)
                stages[kind] = {
                    "receipts": len(selected), "statuses": Counter(row["status"] for row in selected),
                    "decisions": Counter(row["decision"] for row in selected if row["decision"]),
                    "targets": Counter(row["target"] for row in selected if row["target"]),
                    "retained_invalid": sum(row["deployment"] is not None for row in selected), **metrics,
                }
            by_source[label] = {**stages, "retained_unavailable": sum(
                (row["arm"], row["source_success"]) == (arm, success) for row in unavailable
            )}
        totals[arm] = by_source
    return totals


def files_index(batch: Path) -> list[dict]:
    return [
        file_record(path, batch)
        for path in sorted(batch.rglob("*"), key=lambda item: item.relative_to(batch).as_posix())
        if path.is_file() and path.relative_to(batch).as_posix() not in DERIVED_FILES
    ]


def render(batch: Path, summary: dict, tasks: list[dict], pairs: list[dict]) -> str:
    fields = ("historical_failure", "historical_success", "all")
    lines = [
        "# VoLoAgent 固定任务 A/B/C 五轮配对",
        "",
        (f"批次 `{batch.name}` 已核验 {summary['scored']}/{summary['expected']} 个独立计分回合。"
        f"基础设施中断 {summary['infrastructure_attempts']} 次，单列于尝试记录。"
        "各组第 1 轮使用原版，A 后续保持原版，B/C 第 2 轮从同一 A 首轮出发。"),
        "",
        "| 历史分层 | 套件与任务 | A 第 1–5 轮 | B 第 1–5 轮 | C 第 1–5 轮 |",
        "|---|---|---|---|---|",
    ]
    labels = {True: "成", False: "败", None: "未计分"}
    for row in tasks:
        outcomes = [" / ".join(labels[ok] for ok in json.loads(row[f"{arm}_rounds"])) for arm in ARMS]
        lines.append(f"| {COHORT_NAMES[row['cohort']]} | {row['suite']} {row['task_id']} | {' | '.join(outcomes)} |")
    lines.extend([
        "",
        "## 同任务同轮配对",
        "",
        "| 分层 | 比较 | 轮次 | 计分配对 | 仅前者成功 | 仅后者成功 | 同成 | 同败 | 成功率差百分点 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for cohort in fields:
        for left, right in CONTRASTS:
            contrast = f"{left}-{right}"
            for round_num in range(1, 6):
                rows = [row for row in pairs if row["comparison"] == contrast and row["round"] == round_num
                        and (cohort == "all" or row["cohort"] == cohort)]
                counts = Counter(row["outcome"] for row in rows)
                completed = len(rows) - counts["incomplete"]
                left_wins, right_wins = counts[f"{left}_only"], counts[f"{right}_only"]
                delta = f"{100 * (left_wins - right_wins) / completed:+.1f}" if completed else "—"
                lines.append(f"| {COHORT_NAMES[cohort]} | {contrast} | {round_num} | {completed}/{len(rows)}"
                             f" | {left_wins} | {right_wins} | {counts['both_success']} | {counts['both_failure']} | {delta} |")
    lines += [
        "", "## 自然重试和成功保留", "",
        "| 分层 | 组别 | 各轮成功 / 已计分 | 累计至少一次成功 | 首轮成功且后四轮全成 / 后四轮已评分 | 相邻轮保留成功 |",
        "|---|---|---|---|---:|---:|",
    ]
    for cohort in fields:
        stats = summary["cohorts"][cohort]
        for arm in ARMS:
            a = stats[arm]
            per_round = " · ".join(f"{s}/{n}" for s, n in zip(a["success_by_round"], a["scored_by_round"]))
            cumulative = " · ".join(map(str, a["cumulative_successes"]))
            complete = a["round1_success_with_all_retries_scored"]
            lines.append(f"| {COHORT_NAMES[cohort]} | {arm} | {per_round} | {cumulative}"
                         f" | {a['round1_success_preserved_all_retries']}/{complete}"
                         f" | {a['adjacent_retention_successes']}/{a['adjacent_retention_observed']} |")
    lines += [
        "",
        "| 分层 | A 重试轮 | 风险集 | 已观察 | 新成功 | 累计成功 / A 首轮失败 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for cohort in fields:
        retry = summary["cohorts"][cohort]["A_natural_retry"]
        for row in retry["rounds"]:
            lines.append(f"| {COHORT_NAMES[cohort]} | {row['round']} | {row['at_risk']} | {row['observed']}"
                         f" | {row['new_successes']} | {row['cumulative_successes']}/{retry['A1_failures']} |")
    lines += [
        "",
        ("自然重试风险集从 A 首轮失败的任务开始，首次成功后退出风险集。正式实验继续执行各轮。"
        "缺失回合按删失处理。相邻轮保留成功以前一轮实测成功为条件。"
        "同一任务重复进入多个轮次，配对差值为描述性结果。"),
        "", "## 改进器成本和部署状态", "",
        "| 组别 | 证据回合 | 诊断调用 | 提案调用 | 输入 / 输出 token | 修改 / 无修改 | 无效候选保留 | 无候选保留 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for arm, source_rows in summary["proposal_totals"].items():
        for source, data in source_rows.items():
            diagnosis, candidate = data["diagnosis"], data["candidate"]
            tokens = []
            for field in ("input_tokens", "output_tokens"):
                reported = [stage[field] for stage in (diagnosis, candidate) if stage[field] is not None]
                tokens.append(str(sum(reported)) if reported else "—")
            outcome = "成功" if source == "success" else "失败"
            lines.append(f"| {arm} | {outcome} | {diagnosis['receipts']} | {candidate['receipts']}"
                         f" | {' / '.join(tokens)} | {candidate['decisions']['modify']} / {candidate['decisions']['no_change']}"
                         f" | {candidate['retained_invalid']} | {data['retained_unavailable']} |")
    lines += [
        "",
        "计费字段按服务回执汇总。分成败的执行成本、各组诊断与提案开销，以及每次保留策略的凭据见下表链接。",
        "",
        ("[逐任务](tasks.csv) · [逐轮](episodes.csv) · [同轮配对](pairs.csv) · [分成败成本](costs.csv)"
        " · [候选和诊断用量](proposals.csv) · [无候选保留记录](candidate_unavailable.csv)"
        " · [全部尝试](attempts.csv) · [原始日志索引](raw_log_index.json)"),
        "",
    ]
    return "\n".join(lines)


def summarize(batch: Path) -> None:
    plan, cases = registered_pool(batch)
    rounds = plan["max_round"]
    attempts, timeline = read_attempts(batch, cases, rounds)
    expected_states = {case: info["expected_initial_state_sha256"] for case, info in cases.items()}
    episodes = checked_episodes(attempts, rounds, expected_states)
    scored = {(row["case_id"], row["arm"], row["round"]): row for row in episodes}
    verify_case_results(batch, cases, scored, rounds)
    calls = read_calls(batch, cases, rounds)
    unavailable = verify_predecessors(batch, cases, calls, scored, rounds)
    tasks = task_rows(cases, scored, rounds)
    pairs = pair_rows(cases, scored, rounds)
    costs = cost_rows(attempts)
    fields = (
        "trial", "round", "arm", "phase", "cohort", *CASE_FIELDS, "gpu", "attempt", "status", "success",
        "infrastructure_reason", "rerun_reason", "initial_state_sha256", *METRICS, "cloud_responses",
        "candidate_trigger_steps", "candidate_request_changes", "executed_instruction_at_or_after_trigger",
        "proxy_skill_dispatches", "executed_instruction_segments", "eval_metadata", "rewrites",
    )
    write_csv(batch / "episodes.csv", fields, episodes)
    write_csv(batch / "attempts.csv", fields, attempts)
    write_csv(batch / "tasks.csv", tuple(tasks[0]), tasks)
    write_csv(batch / "pairs.csv", tuple(pairs[0]), pairs)
    cost_fields = tuple(f"{m}_{stat}" for m in METRICS for stat in ("total", "p50", "observed"))
    write_csv(batch / "costs.csv", ("cohort", "arm", "stage", "status", "success", "count", *cost_fields), costs)
    write_csv(batch / "proposals.csv", (
        "case_id", "round", "arm", "kind", "status", "decision", "target", "deployment",
        "source_success", "result_success", "evidence_kind", "request_count", "input_tokens", "output_tokens",
        "total_tokens", "wall_seconds", "request_bytes", "source_observations", "retained_observations",
        "evidence_frames", "evidence_text_bytes", "call_file", "parsed_file",
    ), calls)
    write_csv(batch / "candidate_unavailable.csv", (
        "case_id", "arm", "round", "source_success", "scored", "status", "receipt",
    ), unavailable)
    with (batch / "decisions.jsonl").open("w", encoding="utf-8", newline="\n") as output:
        for row in timeline:
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = {
        "expected": len(cases) * len(ARMS) * rounds,
        "scored": len(scored),
        "infrastructure_attempts": sum(row["status"] == "infrastructure_error" for row in attempts),
        "proposal_totals": proposal_totals(calls, unavailable),
        "cohorts": {
            cohort: cohort_statistics([case for case, row in cases.items()
                                       if cohort == "all" or row["cohort"] == cohort], scored, rounds)
            for cohort in ("all", *COHORTS)
        },
    }
    write_json(batch / "summary.json", summary)
    (batch / "report.md").write_text(render(batch, summary, tasks, pairs), encoding="utf-8", newline="\n")
    write_json(batch / "raw_log_index.json", {"schema": 1, "files": files_index(batch)})
    print(f"{len(scored)}/{summary['expected']} scored")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("summarize", "verify"))
    parser.add_argument("batch", type=Path)
    args = parser.parse_args()
    batch = args.batch.resolve()
    if batch.parent != RESULTS or not (batch / "pool.json").is_file():
        parser.error("Use an existing batch directory directly under results/rsi with pool.json")
    if args.command == "summarize":
        summarize(batch)
    else:
        records = read_json(batch / "raw_log_index.json")["files"]
        if records != files_index(batch):
            raise ValueError("Raw index file set or SHA-256 differs")
        print(f"{len(records)} indexed files verified")


if __name__ == "__main__":
    main()
