"""Frozen, episode-independent orchestration edits for the LIBERO RSI experiment."""

from dataclasses import dataclass
import json
from pathlib import Path


@dataclass(frozen=True)
class RSIPolicy:
    target: str | None = None
    instruction: str = ""

    @classmethod
    def load(cls, path: str) -> "RSIPolicy":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data == {"target": None}:
            return cls()
        if data == {"target": "monitor_reason"}:
            return cls(target="monitor_reason")
        if not isinstance(data, dict) or set(data) != {"target", "instruction"}:
            raise ValueError("RSI policy must name one edit")
        target = data["target"]
        instruction = data["instruction"]
        if target not in ("plan_prompt", "monitor_prompt", "replan_prompt"):
            raise ValueError(f"Unsupported RSI edit target: {target!r}")
        if not isinstance(instruction, str) or not instruction.strip() or len(instruction) > 4000:
            raise ValueError("RSI prompt instructions must contain 1–4000 characters")
        return cls(target, instruction.strip())

    def apply_prompt(self, target: str, prompt: str, state) -> str:
        if self.target != target:
            return prompt
        self.log_trigger(state, target)
        return f"{prompt}\n\n{self.instruction}"

    @staticmethod
    def log_trigger(state, target: str) -> None:
        state.log({"type": "rsi_candidate", "target": target,
                   "trigger": target, "request_changed": True})
