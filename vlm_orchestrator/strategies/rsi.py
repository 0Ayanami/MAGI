"""Frozen, episode-independent orchestration edits for the LIBERO RSI experiment."""

from dataclasses import dataclass
import json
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
        instruction = self.instruction if self.target == target else dict(self.prompts).get(target)
        if not instruction:
            return prompt
        self.log_trigger(state, target)
        return f"{prompt}\n\n{instruction}"

    @staticmethod
    def log_trigger(state, target: str) -> None:
        state.log({"type": "rsi_candidate", "target": target,
                   "trigger": target, "request_changed": True})
