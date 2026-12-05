# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Immutable skill catalogs with explicit, compare-and-swap publication."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

from .catalog import SkillCatalog

_DIGEST = re.compile(r"[a-f0-9]{64}")
_MANIFEST = re.compile(r"manifests/([a-f0-9]{64})\.json")


def _json_bytes(value: dict) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _checked_id(value: str) -> str:
    if not isinstance(value, str) or _DIGEST.fullmatch(value) is None:
        raise ValueError("Expected a SHA-256 identifier")
    return value


@contextmanager
def _writer_lock(store: Path):
    store.mkdir(parents=True, exist_ok=True)
    with (store / ".writer.lock").open("a+b") as lock:
        if os.name == "nt":
            import msvcrt

            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
            try:
                yield
            finally:
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(lock, fcntl.LOCK_EX)
            yield


def _replace_json(path: Path, data: dict) -> None:
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".write-", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(_json_bytes(data))
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            stream.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        # Readers can briefly hold active.json open without delete sharing on
        # Windows. The already-complete temporary file remains safe to retry.
        for attempt in range(10):
            try:
                temporary.replace(path)
                break
            except PermissionError:
                if os.name != "nt" or attempt == 9:
                    raise
                time.sleep(0.01)
    finally:
        temporary.unlink(missing_ok=True)


def _read_pointer(store: Path) -> dict:
    path = store / "active.json"
    if path.is_symlink():
        raise ValueError("Active snapshot pointer must not use a symlink")
    pointer = json.loads(path.read_bytes())
    if (
        not isinstance(pointer, dict)
        or set(pointer) != {"schema_version", "active_snapshot_id", "history"}
        or type(pointer["schema_version"]) is not int
        or pointer["schema_version"] != 1
        or not isinstance(pointer["history"], list)
    ):
        raise ValueError("Invalid active snapshot pointer")
    _checked_id(pointer["active_snapshot_id"])
    for snapshot_id in pointer["history"]:
        _checked_id(snapshot_id)
    return pointer


def _manifest_names(data: dict) -> set[str]:
    try:
        names = {entry["manifest"] for entry in data["entries"]}
    except (KeyError, TypeError) as error:
        raise ValueError("Invalid stored catalog manifest references") from error
    for name in names:
        if not isinstance(name, str) or _MANIFEST.fullmatch(name) is None:
            raise ValueError("Stored manifests must use content-addressed relative paths")
    return names


def _freeze_catalog(source: Path) -> tuple[dict, dict[str, bytes]]:
    catalog = SkillCatalog.load(source)
    raw = source.read_bytes()
    if _sha256(raw) != catalog.sha256:
        raise ValueError("Source catalog changed while initializing releases")
    data = json.loads(raw)
    manifests = {}
    for item, entry in zip(data["entries"], catalog.entries, strict=True):
        contents = (source.parent / item["manifest"]).read_bytes()
        if _sha256(contents) != entry.manifest_sha256:
            raise ValueError(f"Source manifest changed: {entry.id}")
        name = f"manifests/{entry.manifest_sha256}.json"
        item["manifest"] = name
        manifests[name] = contents
    return data, manifests


def _verify_snapshot(directory: Path, snapshot_id: str) -> tuple[dict, dict[str, bytes]]:
    if directory.is_symlink() or (directory / "manifests").is_symlink():
        raise ValueError("Snapshot paths must not use symlinks")
    catalog_path = directory / "catalog.json"
    if catalog_path.is_symlink():
        raise ValueError("Stored catalogs must not use symlinks")
    raw = catalog_path.read_bytes()
    if _sha256(raw) != snapshot_id:
        raise ValueError("Snapshot catalog digest mismatch")
    data = json.loads(raw)
    manifests = {}
    for name in sorted(_manifest_names(data)):
        manifest_path = directory / name
        if manifest_path.is_symlink():
            raise ValueError("Stored manifests must not use symlinks")
        contents = manifest_path.read_bytes()
        if _sha256(contents) != Path(name).stem:
            raise ValueError(f"Snapshot manifest digest mismatch: {name}")
        manifests[name] = contents
    catalog = SkillCatalog.load(catalog_path)
    if catalog.sha256 != snapshot_id or any(
        entry.manifest_sha256 != Path(item["manifest"]).stem
        for entry, item in zip(catalog.entries, data["entries"], strict=True)
    ):
        raise ValueError("Snapshot changed while loading")
    return data, manifests


def _snapshot_seal(snapshot_id: str) -> dict:
    return {"schema_version": 1, "snapshot_id": snapshot_id}


def _load_release(store: Path, snapshot_id: str) -> tuple[dict, dict[str, bytes]]:
    directory = store / "releases" / _checked_id(snapshot_id)
    seal = directory / "seal.json"
    if directory.is_symlink() or seal.is_symlink() or json.loads(seal.read_bytes()) != _snapshot_seal(snapshot_id):
        raise ValueError("Invalid release seal")
    return _verify_snapshot(directory, snapshot_id)


def _write_snapshot(
    directory: Path, data: dict, manifests: dict[str, bytes], metadata: dict[str, dict],
) -> str:
    raw = _json_bytes(data)
    snapshot_id = _sha256(raw)
    directory.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=directory.parent, prefix=".snapshot-") as scratch:
        temporary = Path(scratch)
        (temporary / "catalog.json").write_bytes(raw)
        (temporary / "manifests").mkdir()
        for name in _manifest_names(data):
            (temporary / name).write_bytes(manifests[name])
        for name, value in metadata.items():
            (temporary / name).write_bytes(_json_bytes(value))
        _verify_snapshot(temporary, snapshot_id)
        temporary.rename(directory)
    return snapshot_id


def _install_release(store: Path, snapshot_id: str, data: dict, manifests: dict[str, bytes]) -> None:
    directory = store / "releases" / snapshot_id
    if directory.exists():
        _load_release(store, snapshot_id)
        return
    _write_snapshot(directory, data, manifests, {"seal.json": _snapshot_seal(snapshot_id)})


def initialize(store: Path, catalog: Path) -> dict:
    """Install and pin the baseline once, retaining a self-contained catalog."""
    data, manifests = _freeze_catalog(catalog)
    snapshot_id = _sha256(_json_bytes(data))
    with _writer_lock(store):
        if (store / "active.json").exists():
            pointer = _read_pointer(store)
            if pointer["active_snapshot_id"] != snapshot_id:
                raise ValueError("Release store already has a different active snapshot")
            _load_release(store, snapshot_id)
            return pointer
        _install_release(store, snapshot_id, data, manifests)
        pointer = {"schema_version": 1, "active_snapshot_id": snapshot_id, "history": []}
        _replace_json(store / "active.json", pointer)
        return pointer


def _merge_candidate(data: dict, candidate: dict) -> tuple[str, str, bytes]:
    raw = _json_bytes(candidate["manifest"])
    manifest_name = f"manifests/{_sha256(raw)}.json"
    entry_id = f"candidate-{_checked_id(candidate['candidate_id'])}"
    new_bindings = candidate["bindings"]
    entries = []
    for entry in data["entries"]:
        retained = [binding for binding in entry["bindings"] if binding not in new_bindings]
        if retained:
            if entry["id"] == entry_id:
                raise ValueError("Candidate entry ID conflicts with an existing entry")
            entries.append(entry | {"bindings": retained})
    entries.append({"id": entry_id, "manifest": manifest_name, "bindings": new_bindings})
    data["entries"] = entries
    return entry_id, manifest_name, raw


def stage_candidate(store: Path, candidate: dict, plan: dict) -> Path:
    """Freeze one validated candidate and plan against the active release."""
    if candidate.get("status") != "candidate":
        raise ValueError("Only a compiled candidate can be staged")
    with _writer_lock(store):
        parent_id = _read_pointer(store)["active_snapshot_id"]
        data, manifests = _load_release(store, parent_id)
        entry_id, manifest_name, manifest_data = _merge_candidate(data, candidate)
        manifests[manifest_name] = manifest_data
        snapshot_id = _sha256(_json_bytes(data))
        if snapshot_id == parent_id:
            raise ValueError("Candidate leaves the active snapshot unchanged")
        freeze = {
            "schema_version": 1,
            "parent_id": parent_id,
            "candidate_id": candidate["candidate_id"],
            "candidate_entry_id": entry_id,
            "candidate_sha256": _sha256(_json_bytes(candidate)),
            "snapshot_id": snapshot_id,
            "baseline_catalog_sha256": parent_id,
            "candidate_catalog_sha256": snapshot_id,
            "plan": plan,
        }
        stage_id = _sha256(_json_bytes(freeze))
        directory = store / "staging" / stage_id
        if directory.exists():
            read_stage(store, stage_id)
        else:
            _write_snapshot(directory, data, manifests, {
                "freeze.json": freeze | {"stage_id": stage_id},
                "candidate.json": candidate,
            })
        return directory


def read_stage(store: Path, stage_id: str) -> dict:
    """Read a stage only after verifying its freeze, candidate and assets."""
    directory = store / "staging" / _checked_id(stage_id)
    freeze_path = directory / "freeze.json"
    candidate_path = directory / "candidate.json"
    if directory.is_symlink() or freeze_path.is_symlink() or candidate_path.is_symlink():
        raise ValueError("Stage paths must not use symlinks")
    freeze = json.loads(freeze_path.read_bytes())
    if not isinstance(freeze, dict) or freeze.pop("stage_id", None) != stage_id or _sha256(_json_bytes(freeze)) != stage_id:
        raise ValueError("Frozen stage digest mismatch")
    snapshot_id = _checked_id(freeze["snapshot_id"])
    if _sha256(candidate_path.read_bytes()) != freeze["candidate_sha256"]:
        raise ValueError("Frozen candidate digest mismatch")
    _verify_snapshot(directory, snapshot_id)
    return freeze | {"stage_id": stage_id}


def snapshot_catalog(store: Path, snapshot_id: str) -> Path:
    """Resolve one published snapshot after verifying its assets."""
    _load_release(store, snapshot_id)
    return store / "releases" / snapshot_id / "catalog.json"


def active_catalog(store: Path) -> Path:
    """Resolve once at launch and pass this path to the existing catalog loader."""
    return snapshot_catalog(store, _read_pointer(store)["active_snapshot_id"])


def _activate_staged(store: Path, stage_id: str, report: dict) -> dict:
    """Commit the evaluator's pass receipt if the stage still has the active parent."""
    with _writer_lock(store):
        freeze = read_stage(store, stage_id)
        keys = ("stage_id", "parent_id", "candidate_id", "snapshot_id")
        if report.get("verdict") != "pass" or any(report.get(key) != freeze[key] for key in keys):
            raise ValueError("Activation requires a matching pass report")
        pointer = _read_pointer(store)
        parent_id = freeze["parent_id"]
        if pointer["active_snapshot_id"] != parent_id:
            raise ValueError("Stage parent is no longer the active snapshot")
        _load_release(store, parent_id)
        snapshot_id = freeze["snapshot_id"]
        data, manifests = _verify_snapshot(store / "staging" / stage_id, snapshot_id)
        receipt = store / "receipts" / f"{stage_id}.json"
        receipt.parent.mkdir(exist_ok=True)
        if receipt.exists() and receipt.read_bytes() != _json_bytes(report):
            raise ValueError("An existing pass receipt differs from the supplied report")
        _install_release(store, snapshot_id, data, manifests)
        if not receipt.exists():
            _replace_json(receipt, report)
        updated = pointer | {"active_snapshot_id": snapshot_id, "history": pointer["history"] + [parent_id]}
        _replace_json(store / "active.json", updated)
        return updated


def rollback(store: Path) -> dict:
    """Return to the previous release without modifying either snapshot."""
    with _writer_lock(store):
        pointer = _read_pointer(store)
        if not pointer["history"]:
            raise ValueError("No previous release to restore")
        previous = pointer["history"][-1]
        _load_release(store, previous)
        updated = pointer | {"active_snapshot_id": previous, "history": pointer["history"][:-1]}
        receipts = store / "rollbacks"
        receipts.mkdir(exist_ok=True)
        receipt = receipts / f"{uuid.uuid4().hex}.json"
        _replace_json(receipt, {
            "schema_version": 1,
            "from_snapshot_id": pointer["active_snapshot_id"],
            "to_snapshot_id": previous,
            "requested_at_ns": time.time_ns(),
        })
        try:
            _replace_json(store / "active.json", updated)
        except Exception:
            receipt.unlink(missing_ok=True)
            raise
        return updated
