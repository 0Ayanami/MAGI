"""Frozen, episode-independent orchestration edits for the LIBERO RSI experiment."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class RSIPolicy:
    target: str | None = None
    instruction: str = ""
    prompts: tuple[tuple[str, str], ...] = ()

    @classmethod
    def load(cls, path: str) -> "RSIPolicy":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data == {"target": None}:
            return cls()
        if data == {"target": "monitor_reason"}:
            return cls(target="monitor_reason")
        if isinstance(data, dict) and set(data) == {"prompts"} and isinstance(data["prompts"], dict):
            return cls(prompts=tuple(cls.validate_prompt(target, text) for target, text in data["prompts"].items()))
        if not isinstance(data, dict) or set(data) != {"target", "instruction"}:
            raise ValueError("RSI policy must name one edit")
        target, instruction = cls.validate_prompt(data["target"], data["instruction"])
        return cls(target, instruction)

    @staticmethod
    def validate_prompt(target, instruction) -> tuple[str, str]:
        if target not in ("plan_prompt", "monitor_prompt", "replan_prompt"):
            raise ValueError(f"Unsupported RSI edit target: {target!r}")
        if not isinstance(instruction, str) or not instruction.strip() or len(instruction) > 4000:
            raise ValueError("RSI prompt instructions must contain 1–4000 characters")
        return target, instruction.strip()

    def apply_prompt(self, target: str, prompt: str, state) -> str:
        instruction = self.appendices.get(target)
        if not instruction:
            return prompt
        applied = f"{prompt}\n\n{instruction}"
        evidence = {}
        if getattr(state, "trace_episode_id", None) is not None:
            evidence = {"appendix_sha256": prompt_digest(instruction), "system_prompt_sha256": prompt_digest(applied)}
        self.log_trigger(state, target, **evidence)
        return applied

    @property
    def appendices(self) -> dict[str, str]:
        prompts = dict(self.prompts)
        if self.target is not None and self.instruction:
            prompts[self.target] = self.instruction
        return prompts

    @staticmethod
    def log_trigger(state, target: str, **evidence) -> None:
        state.log({"type": "rsi_candidate", "target": target,
                   "trigger": target, "request_changed": True, **evidence})


def prompt_digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def collect_prompt_applications(events: list[dict], policy: RSIPolicy) -> list[dict]:
    """Confirm that a configured appendix reached a completed cloud request."""
    expected = {target: prompt_digest(text) for target, text in policy.appendices.items()}
    pending = {}
    sent = {}
    applied = []
    for event in events:
        kind = event["type"]
        prompt_hash = event.get("system_prompt_sha256")
        if not prompt_hash:
            continue
        key = (event["trace_request_id"], prompt_hash)
        if kind == "rsi_candidate":
            target = event["target"]
            appendix = event.get("appendix_sha256")
            if target not in expected or appendix != expected[target]:
                raise ValueError("Linked RSI appendix differs from the frozen policy")
            pending[key] = {"target": target, "appendix_sha256": appendix}
        elif kind == "cloud_request" and key in pending:
            sent[event["vlm_call_id"]] = key, pending.pop(key)
        elif kind == "cloud_response":
            call_id = event["vlm_call_id"]
            request = sent.pop(call_id, None)
            if request is not None:
                if request[0] != key:
                    raise ValueError("RSI prompt receipt differs from its linked cloud request")
                applied.append(request[1] | {
                    "system_prompt_sha256": prompt_hash, "vlm_call_id": call_id, "trace_request_id": key[0],
                })
    return applied
