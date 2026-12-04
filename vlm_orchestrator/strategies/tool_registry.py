# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Versioned contracts for the native tool-chain executors."""

from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

ERROR_CODES = (
    "INVALID_ARGUMENTS",
    "UNSUPPORTED_BACKEND",
    "PRECONDITION_FAILED",
    "START_FAILED",
    "EXECUTION_FAILED",
    "OUTCOME_UNKNOWN",
)


class ToolContractError(ValueError):
    def __init__(self, code: str, detail: str):
        super().__init__(detail)
        self.code = code


@dataclass(frozen=True)
class ToolSpec:
    name: str
    required_argument: str
    backends: tuple[str, ...]
    stack_default: bool
    accepts_held_object_hint: bool = False
    version: int = 1

    @property
    def tool_id(self) -> str:
        return f"{self.name}@{self.version}"

    @property
    def input_schema(self) -> dict:
        properties = {
            self.required_argument: {"type": "string", "pattern": r"\S"},
            "stack": {"type": "boolean", "default": self.stack_default},
        }
        if self.accepts_held_object_hint:
            properties["held_object_hint"] = {"type": "string", "default": ""}
        return {
            "type": "object",
            "required": [self.required_argument],
            "properties": properties,
        }

    @property
    def output_schema(self) -> dict:
        return {
            "type": "object",
            "required": ["phase", "native_error"],
            "properties": {
                "phase": {"type": ["string", "null"]},
                "native_error": {"type": ["string", "null"]},
            },
        }

    @property
    def preconditions(self) -> dict:
        return {"backends": self.backends, "exclusive_motion": True}

    @property
    def error_codes(self) -> tuple[str, ...]:
        return ERROR_CODES

    def prepare(self, args: dict[str, Any], *, backend: str, active_motion: bool) -> dict:
        if backend not in self.backends:
            raise ToolContractError("UNSUPPORTED_BACKEND", f"{self.tool_id} does not support {backend}")
        if active_motion:
            raise ToolContractError("PRECONDITION_FAILED", "Another motion tool is active")
        if not isinstance(args, dict):
            raise ToolContractError("INVALID_ARGUMENTS", "Expected an argument object")

        target = args.get(self.required_argument)
        if not isinstance(target, str) or not target.strip():
            raise ToolContractError("INVALID_ARGUMENTS", f"{self.required_argument} must be a non-empty string")

        stack = args.get("stack", self.stack_default)
        if not isinstance(stack, bool):
            raise ToolContractError("INVALID_ARGUMENTS", "stack must be a boolean")

        prepared = {self.required_argument: target.strip(), "stack": stack}
        if self.accepts_held_object_hint:
            hint = args.get("held_object_hint", "")
            if not isinstance(hint, str):
                raise ToolContractError("INVALID_ARGUMENTS", "held_object_hint must be a string")
            prepared["held_object_hint"] = hint.strip()
        return prepared


@dataclass
class ToolCall:
    spec: ToolSpec
    call_id: int
    args: dict
    started: float


TOOL_REGISTRY = MappingProxyType({
    "grasp": ToolSpec("grasp", "target", ("robolab", "libero"), stack_default=True),
    "place": ToolSpec("place", "destination", ("robolab",), stack_default=False, accepts_held_object_hint=True),
})
