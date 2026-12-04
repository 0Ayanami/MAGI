# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Frozen catalog and deterministic selection for explicit skill bindings."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from .libero_pick_place import (
    PickPlaceRun,
    PickPlaceSkill,
    parse_pick_place_instruction,
)


@dataclass(frozen=True)
class SkillEntry:
    id: str
    skill: PickPlaceSkill
    manifest_sha256: str
    bindings: tuple[tuple[str, str], ...]

    @property
    def score(self) -> int:
        # Exact approved binding is worth 80; narrow target/destination
        # scopes each add 10. This is a ranking rule, not a probability.
        targets, destinations = zip(*self.bindings, strict=True)
        return 80 + 10 * (len(set(targets)) == 1) + 10 * (len(set(destinations)) == 1)


@dataclass(frozen=True)
class RetrievalDecision:
    reason: str
    candidates: tuple[dict, ...]
    score: int | None = None
    margin: int | None = None
    entry: SkillEntry | None = None
    run: PickPlaceRun | None = None


@dataclass(frozen=True)
class SkillCatalog:
    entries: tuple[SkillEntry, ...]
    min_score: int
    min_margin: int
    sha256: str

    @classmethod
    def load(cls, path: str | Path) -> SkillCatalog:
        source = Path(path)
        raw = source.read_bytes()
        data = json.loads(raw)
        expected = {"schema_version", "min_score", "min_margin", "entries"}
        if (
            not isinstance(data, dict) or set(data) != expected
            or type(data["schema_version"]) is not int or data["schema_version"] != 1
        ):
            raise ValueError("Expected a version 1 skill catalog")
        for field, lower in (("min_score", 0), ("min_margin", 1)):
            value = data[field]
            if type(value) is not int or not lower <= value <= 100:
                raise ValueError(f"{field} must be an integer in [{lower}, 100]")
        if not isinstance(data["entries"], list) or not data["entries"]:
            raise ValueError("Expected at least one catalog entry")

        entries = []
        seen_ids = set()
        loaded_manifests: dict[Path, tuple[PickPlaceSkill, str]] = {}
        for item in data["entries"]:
            if not isinstance(item, dict) or set(item) != {"id", "manifest", "bindings"}:
                raise ValueError("Catalog entries require id, manifest and bindings")
            entry_id = item["id"]
            manifest = item["manifest"]
            if not isinstance(entry_id, str) or not entry_id.strip() or entry_id in seen_ids:
                raise ValueError("Catalog entry IDs must be non-empty and unique")
            if not isinstance(manifest, str) or not manifest.strip():
                raise ValueError(f"{entry_id}: manifest path is required")
            manifest_path = (source.parent / manifest).resolve()
            if manifest_path not in loaded_manifests:
                contents = manifest_path.read_bytes()
                loaded_manifests[manifest_path] = (
                    PickPlaceSkill.from_manifest(json.loads(contents)),
                    hashlib.sha256(contents).hexdigest(),
                )
            skill, digest = loaded_manifests[manifest_path]
            pairs = item["bindings"]
            if not isinstance(pairs, list) or not pairs:
                raise ValueError(f"{entry_id}: at least one approved binding is required")
            bindings = []
            for pair in pairs:
                if not isinstance(pair, dict) or set(pair) != {"target", "destination"}:
                    raise ValueError(f"{entry_id}: bindings require a target and destination")
                target, destination = pair["target"], pair["destination"]
                if target not in skill.targets or destination not in skill.destinations:
                    raise ValueError(f"{entry_id}: binding outside its manifest scope")
                if (target, destination) in bindings:
                    raise ValueError(f"{entry_id}: duplicate binding")
                bindings.append((target, destination))
            entries.append(SkillEntry(entry_id, skill, digest, tuple(bindings)))
            seen_ids.add(entry_id)
        return cls(tuple(entries), data["min_score"], data["min_margin"], hashlib.sha256(raw).hexdigest())

    def retrieve(
        self, prompt: str, obs: dict, sim_step: int, *, backend: str, image_available: bool,
    ) -> RetrievalDecision:
        binding = parse_pick_place_instruction(prompt)
        eligible: list[tuple[SkillEntry, PickPlaceRun]] = []
        candidates = []
        for entry in sorted(self.entries, key=lambda item: item.id):
            run = None
            if backend != "libero":
                reason = "unsupported_backend"
            elif binding not in entry.bindings:
                reason = "out_of_scope"
            else:
                run = entry.skill.bind(prompt, obs, sim_step) if image_available else None
                reason = "eligible" if run is not None else "missing_observation"
            candidates.append({
                "entry_id": entry.id,
                "skill_id": entry.skill.skill_id,
                "manifest_sha256": entry.manifest_sha256,
                "reason": reason,
                "score": entry.score if run is not None else None,
            })
            if run is not None:
                eligible.append((entry, run))

        audited = tuple(candidates)
        if not eligible:
            if backend != "libero":
                reason = "unsupported_backend"
            elif any(candidate["reason"] == "missing_observation" for candidate in candidates):
                reason = "missing_observation"
            else:
                reason = "no_match"
            return RetrievalDecision(reason, audited)
        eligible.sort(key=lambda item: (-item[0].score, item[0].id))
        entry, run = eligible[0]
        score = entry.score
        margin = score - eligible[1][0].score if len(eligible) > 1 else None
        if score < self.min_score:
            return RetrievalDecision("below_threshold", audited, score, margin)
        if margin is not None and margin < self.min_margin:
            return RetrievalDecision("ambiguous", audited, score, margin)
        return RetrievalDecision("selected", audited, score, margin, entry, run)
