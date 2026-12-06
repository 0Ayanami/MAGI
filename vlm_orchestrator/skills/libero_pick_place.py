# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""An explicitly selected tabletop skill for LIBERO's Panda and π0.5."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_NOUN = r"[a-z][a-z0-9]*(?: [a-z0-9]+)*"
_INSTRUCTION = re.compile(r"put the (.+) on the (.+)")
_LIFT_MIN_M = 0.025
_EMPTY_WIDTH_M = 0.008
_OPEN_WIDTH_M = 0.074
_WIDTH_CHANGE_MAX_M = 0.005


def parse_pick_place_instruction(prompt: str) -> tuple[str, str] | None:
    match = _INSTRUCTION.fullmatch(prompt.strip().casefold().removesuffix("."))
    return (match[1], match[2]) if match is not None else None


@dataclass(frozen=True)
class PickPlaceSkill:
    targets: tuple[str, ...]
    destinations: tuple[str, ...]
    grasp_steps: int
    place_steps: int
    retry_empty_grasp: bool

    skill_id = "libero_pick_place@1"

    @classmethod
    def load(cls, path: str | Path) -> PickPlaceSkill:
        return cls.from_manifest(json.loads(Path(path).read_bytes()))

    @classmethod
    def from_manifest(cls, data: object) -> PickPlaceSkill:
        fields = {"skill_id", "targets", "destinations", "grasp_steps", "place_steps", "retry_empty_grasp"}
        if not isinstance(data, dict) or set(data) != fields or data["skill_id"] != cls.skill_id:
            raise ValueError(f"Expected a {cls.skill_id} manifest")
        for name in ("targets", "destinations"):
            values = data[name]
            if (
                not isinstance(values, list) or not values
                or any(not isinstance(value, str) or not re.fullmatch(_NOUN, value) for value in values)
            ):
                raise ValueError(f"{name} must contain supported noun phrases")
        for name in ("grasp_steps", "place_steps"):
            if type(data[name]) is not int or data[name] <= 0:
                raise ValueError(f"{name} must be a positive simulation-step budget")
        if type(data["retry_empty_grasp"]) is not bool:
            raise ValueError("retry_empty_grasp must be a boolean")
        return cls(
            tuple(data["targets"]), tuple(data["destinations"]), data["grasp_steps"],
            data["place_steps"], data["retry_empty_grasp"],
        )

    def bind(self, prompt: str, obs: dict, sim_step: int) -> PickPlaceRun | None:
        binding = parse_pick_place_instruction(prompt)
        if binding is None:
            return None
        target, destination = binding
        if target not in self.targets or destination not in self.destinations:
            return None
        observed = read_gripper(obs)
        if observed is None:
            return None
        return PickPlaceRun(target, destination, sim_step, sim_step, observed[0])


def read_gripper(obs: dict) -> tuple[float, float] | None:
    """Return end-effector height and total measured Panda jaw opening."""
    try:
        state = np.asarray(obs.get("observation/state"), dtype=float)
    except (TypeError, ValueError):
        return None
    if state.shape != (8,) or not np.isfinite(state).all():
        return None
    # The Panda fingers slide on opposite axes in the LIBERO wire state.
    width = float(state[6] - state[7])
    if not -0.005 <= width <= 0.09:
        return None
    return float(state[2]), max(0.0, width)


@dataclass
class PickPlaceRun:
    target: str
    destination: str
    phase_started: int
    last_step: int
    low_z_m: float
    phase: str = "grasp"
    held_width_m: float | None = None
    retry_used: bool = False
    grasp_identity_rejected: bool = False

    def observe(
        self, skill: PickPlaceSkill, obs: dict, step: int, *, accept_grasp: Callable[[], str] | None = None,
    ) -> tuple[str, dict] | None:
        if step <= self.last_step:
            return None
        self.last_step = step
        observed = read_gripper(obs)
        if observed is None:
            return "fallback", {"reason": "observation_unavailable"}
        z, width = observed
        elapsed = step - self.phase_started
        evidence = {"jaw_width_m": width}
        if self.phase == "place":
            if width >= _OPEN_WIDTH_M:
                return "fallback", {"reason": "release_unconfirmed", **evidence}
            if elapsed >= skill.place_steps:
                return "fallback", {"reason": "place_timeout", **evidence}
            return None

        self.low_z_m = min(self.low_z_m, z)
        lift = z - self.low_z_m
        evidence["lift_m"] = lift
        if width >= _OPEN_WIDTH_M:
            self.grasp_identity_rejected = False
        contact_width = _EMPTY_WIDTH_M < width < _OPEN_WIDTH_M and lift >= _LIFT_MIN_M
        if (
            contact_width and self.held_width_m is not None
            and abs(width - self.held_width_m) <= _WIDTH_CHANGE_MAX_M
        ):
            if accept_grasp is not None:
                verdict = "fail" if self.grasp_identity_rejected else accept_grasp()
                self.grasp_identity_rejected = verdict == "fail"
                if verdict != "pass":
                    if elapsed >= skill.grasp_steps:
                        return "fallback", {"reason": "grasp_identity_unconfirmed", **evidence}
                    return None
            self.phase = "place"
            self.phase_started = step
            return "transition", {"reason": "stable_contact_width_and_lift", **evidence}
        self.held_width_m = width if contact_width else None
        if elapsed < skill.grasp_steps:
            return None
        if skill.retry_empty_grasp and not self.retry_used and width <= _EMPTY_WIDTH_M:
            self.retry_used = True
            self.phase_started = step
            self.low_z_m = z
            self.held_width_m = None
            return "retry", {"reason": "empty_grasp", **evidence}
        return "fallback", {"reason": "grasp_unconfirmed", **evidence}
