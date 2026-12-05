# SPDX-License-Identifier: Apache-2.0

"""Regressions for a frozen evaluator identity and case-local patch acceptance."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.rsi_skill_ab_prompt import (
    compact_evidence,
    propose_case_prompt,
    reachable_stages,
)
from vlm_orchestrator.strategies.base import SessionState
from vlm_orchestrator.strategies.rsi import (
    RSIPolicy,
    collect_prompt_applications,
    prompt_digest,
)


def test_exact_selector_distinguishes_prefix_collision():
    pytest.importorskip("torch")
    from examples.libero.libero_eval_client import resolve_exact_task

    prefix = "KITCHEN_SCENE10_close_the_top_drawer_of_the_cabinet"
    tasks = [SimpleNamespace(name=prefix), SimpleNamespace(name=prefix + "_and_put_the_black_bowl_on_top_of_it")]
    suite = SimpleNamespace(n_tasks=len(tasks), get_task=tasks.__getitem__)
    assert len([task for task in tasks if prefix in task.name]) == 2
    assert resolve_exact_task(suite, 0, prefix) == 0
    with pytest.raises(ValueError, match="name mismatch"):
        resolve_exact_task(suite, 1, prefix)
    with pytest.raises(ValueError, match="outside"):
        resolve_exact_task(suite, -1, prefix)


def test_rsi_appendix_counts_only_linked_completed_requests():
    policy = RSIPolicy(prompts=(("plan_prompt", "Verify that the drawer is open before placing."),))
    state = SessionState(trace_episode_id="episode")
    prompt = policy.apply_prompt("plan_prompt", "Original planning system prompt", state)
    call = {"vlm_call_id": 6, "system_prompt_sha256": prompt_digest(prompt)}
    state.log({"type": "cloud_request", **call})
    assert collect_prompt_applications(state.log_entries, policy) == []
    state.log({"type": "cloud_response", **call})
    applications = collect_prompt_applications(state.log_entries, policy)
    assert len(applications) == 1
    assert applications[0]["target"] == "plan_prompt"
    assert applications[0]["vlm_call_id"] == 6
    with pytest.raises(ValueError, match="differs from the frozen policy"):
        collect_prompt_applications(state.log_entries, RSIPolicy())


def test_compact_evidence_preserves_order_and_caps_camera_pairs():
    steps = [10, 15, 20, 25, 30, 35]
    frames = [{"sim_step": step, "view": view} for step in steps for view in ("primary", "wrist")]
    trace = {
        "events": [{"event": "decompose", "sim_step": 14}, {"event": "vlm_detect", "sim_step": 29}],
        "dispatch_runs": [{"instruction": "open the drawer", "steps": [10, 15]}],
        "controls": {"rows": [[step, [0.1] * 7] for step in steps]},
    }
    parts = [{"type": "text", "text": json.dumps(trace)}]
    for index in range(len(frames)):
        parts.extend([{"type": "text", "text": str(index)}, {"type": "image_url", "index": index}])
    compact, selected_steps = compact_evidence(parts, frames)
    assert selected_steps == [10, 15, 30, 35]
    assert [part["index"] for part in compact if "index" in part] == [0, 1, 2, 3, 8, 9, 10, 11]
    assert [row["step"] for row in json.loads(compact[0]["text"])["selected_controls"]] == selected_steps


@pytest.mark.parametrize(
    ("first_status", "repaired_stage", "expected_status", "count"),
    [
        ("invalid_response", "plan_prompt", "complete", 2),
        ("invalid_response", "monitor_prompt", "invalid_response", 2),
        ("http_error", "plan_prompt", "http_error", 1),
        ("no_change", "plan_prompt", "complete", 1),
    ],
)
def test_prompt_repair_is_bounded_and_keeps_observed_stage(tmp_path, monkeypatch, first_status, repaired_stage, expected_status, count):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import rsi_abc_crop
    import rsi_abc_propose
    import rsi_iter_propose

    model = "fixture-model"
    endpoint = "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"
    episode = tmp_path / "episode"
    episode.mkdir()
    (episode / "rewrites.jsonl").write_text('{"type":"decompose"}\n', encoding="utf-8")
    monkeypatch.setattr(rsi_iter_propose, "workspace_path", Path)
    def crop(directory, *_args, **_kwargs):
        (directory / "trace_manifest.json").write_text('{"frames":[{"sim_step":10}]}', encoding="utf-8")
        return [
            {"type": "text", "text": '{"events":[],"dispatch_runs":[],"controls":{"rows":[]}}'},
            {"type": "text", "text": "Initial frame"}, {"type": "image_url", "image_url": {"url": "fixture"}},
        ], {"evidence_sha256": "a" * 64}

    monkeypatch.setattr(rsi_abc_crop, "cropped_trace", crop)
    calls = []

    def submit(folder, *, key, proposal_parser):
        assert key == "sample-key"
        calls.append(folder)
        repair = folder.name == "format_repair"
        status = "complete" if repair or first_status == "no_change" else first_status
        instruction = "If the drawer is closed, establish access before moving the object." if repair else "x" * 851
        candidate = {
            "decision": "no_change" if first_status == "no_change" else "modify",
            "evidence": "The first placement was planned before access was established.",
            "target": None if first_status == "no_change" else (repaired_stage if repair else "plan_prompt"),
            "instruction": None if first_status == "no_change" else instruction,
        }
        response = {
            "model": model,
            "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(candidate)}}],
        }
        raw = json.dumps(response).encode()
        (folder / "response_raw.json").write_bytes(raw)
        return {
            "status": status, "output": proposal_parser(response) if status == "complete" else None,
            "usage": {"http_status": 200 if status != "http_error" else 429, "request_count": 1,
                      "response_model": model, "response_sha256": hashlib.sha256(raw).hexdigest()},
        }

    monkeypatch.setattr(rsi_abc_propose, "submit_abc", submit)
    result = propose_case_prompt(
        tmp_path / "proposal", episode, task="put the object in the drawer", current_policy={"prompts": {}},
        patch_history=[], model=model, endpoint=endpoint, key="sample-key", ffmpeg="/ffmpeg",
    )
    assert result["status"] == expected_status
    assert len(calls) == len(result["usages"]) == count
    assert result["validation"]["stages_observed"] == ["plan_prompt"]
    assert reachable_stages([{"type": "skill_started"}]) == ()
    if count == 2:
        repair_request = json.loads((calls[1] / "request.json").read_bytes())
        assert repair_request["response_format"] == {"type": "json_object"}
        assert "plan_prompt" in repair_request["messages"][1]["content"][0]["text"]
