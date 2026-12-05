# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded visual and textual evidence for a native skill-recovery call."""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

MAX_MATCHES = 3
MAX_IMAGE_EDGE = 320


@dataclass(frozen=True)
class SkillRecoveryContext:
    step: int
    entry_id: str | None
    target: str
    destination: str
    phase: str
    reason: str
    matches: tuple[str, ...]
    jaw_width_m: float | None = None
    lift_m: float | None = None

    def describe(self) -> str:
        text = (
            f"Skill fallback at step {self.step}: {self.phase}, {self.reason}.\n"
            f"Bound target: {self.target[:100]}. Destination: {self.destination[:100]}.\n"
        )
        measurements = []
        if self.jaw_width_m is not None:
            measurements.append(f"jaw opening {self.jaw_width_m:.3f} m")
        if self.lift_m is not None:
            measurements.append(f"lift {self.lift_m:.3f} m")
        if measurements:
            text += "Local measurements at fallback: " + ", ".join(measurements) + ".\n"
        if self.matches:
            text += "Matching skills: " + ", ".join(match[:100] for match in self.matches[:MAX_MATCHES]) + ".\n"
        return text + "Assess the current scene using the current views. The local measurements do not confirm placement."


@dataclass(frozen=True)
class RecoveryView:
    label: str
    source_height: int
    source_width: int
    image: np.ndarray = field(repr=False)

    def trace(self) -> dict:
        return {
            "label": self.label,
            "source_size": [self.source_width, self.source_height],
            "source_roi": [0, 0, self.source_width, self.source_height],
            "sent_size": [self.image.shape[1], self.image.shape[0]],
        }


def prepare_view(image: np.ndarray, label: str) -> RecoveryView | None:
    if image.ndim != 3 or image.shape[2] != 3 or image.size == 0 or image.dtype != np.uint8:
        return None
    height, width = image.shape[:2]
    edge = max(height, width)
    if edge > MAX_IMAGE_EDGE:
        scale = MAX_IMAGE_EDGE / edge
        image = cv2.resize(
            image, (max(1, round(width * scale)), max(1, round(height * scale))),
            interpolation=cv2.INTER_AREA,
        )
    return RecoveryView(label, height, width, image)
