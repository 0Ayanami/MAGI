"""Fetch the public pi05_libero checkpoint and verify each GCS object."""

import base64
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import shutil
import tempfile
from urllib.parse import quote

import google_crc32c


ROOT = Path(os.environ.get("VOLO_CHECKPOINT_ROOT", Path(__file__).resolve().parents[1] / "data/mem/checkpoints"))
PREFIX = "checkpoints/pi05_libero/"
BUCKET = "https://storage.googleapis.com"
WORKERS = int(os.environ.get("VOLO_CHECKPOINT_WORKERS", "8"))
MIN_FREE_BYTES = int(os.environ.get("VOLO_CHECKPOINT_MIN_FREE_BYTES", "0"))


def check_space(required=0):
    if MIN_FREE_BYTES and shutil.disk_usage(ROOT).free < MIN_FREE_BYTES + required:
        raise RuntimeError(f"Checkpoint download paused to reserve {MIN_FREE_BYTES} filesystem bytes")


def fetch_range(job):
    url, offset, end, chunk = job
    check_space((end - offset + 1) * WORKERS)
    headers = subprocess.check_output(["curl", "-fsSL", "--retry", "3", "--connect-timeout", "20",
                                       "--max-time", "240", "--range", f"{offset}-{end}",
                                       "-D", "-", "-o", str(chunk), url]).decode()
    if (f"bytes {offset}-{end}/" not in headers.lower() or chunk.stat().st_size != end-offset+1):
        raise RuntimeError(f"Invalid range response at {offset}")
    return chunk


def download(item):
    key = item["name"]
    if not key.startswith(PREFIX) or key.endswith("/"):
        return
    target = ROOT / "pi05_libero" / key.removeprefix(PREFIX)
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    size = int(item["size"])
    if not target.exists() and (not partial.exists() or partial.stat().st_size != size):
        url = f"{BUCKET}/openpi-assets/{quote(key)}?generation={item['generation']}"
        offset = partial.stat().st_size if partial.exists() else 0
        if size < 8 << 20:
            subprocess.run(["curl", "-fsSL", "--retry", "3", url, "-o", str(partial)], check=True)
        else:
            block = 16 << 20
            with tempfile.TemporaryDirectory(dir=target.parent) as scratch:
                jobs = ((range_url(item, start), start, min(start+block, size)-1, Path(scratch)/str(start))
                        for start in range(offset, size, block))
                with ThreadPoolExecutor(max_workers=WORKERS) as pool, partial.open("ab") as dest:
                    for chunk in pool.map(fetch_range, jobs):
                        with chunk.open("rb") as src:
                            shutil.copyfileobj(src, dest)
                        chunk.unlink()
    source = target if target.exists() else partial
    checksum = hashlib.md5() if "md5Hash" in item else google_crc32c.Checksum()
    with source.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            checksum.update(block)
    digest = base64.b64encode(checksum.digest()).decode()
    if digest != item.get("md5Hash", item["crc32c"]) or source.stat().st_size != size:
        raise ValueError(f"Checkpoint integrity failure: {source}")
    if source == partial:
        partial.replace(target)
    print(f"Verified {key} ({size} bytes)", flush=True)


def range_url(item, offset):
    if WORKERS <= 8:
        endpoint = f"{BUCKET}/openpi-assets/{quote(item['name'])}"
        return f"{endpoint}?generation={item['generation']}&offset={offset}"
    endpoints = (
        f"https://openpi-assets.storage.googleapis.com/{quote(item['name'])}?generation={item['generation']}",
        item["mediaLink"],
    )
    return endpoints[(offset >> 24) % len(endpoints)] + f"&offset={offset}"


if __name__ == "__main__":
    url = f"{BUCKET}/storage/v1/b/openpi-assets/o?prefix={quote(PREFIX)}"
    listing = json.loads(subprocess.check_output(["curl", "-fsSL", "--retry", "3", url]))
    if listing.get("nextPageToken"):
        raise RuntimeError("Incomplete checkpoint listing")
    ROOT.mkdir(parents=True, exist_ok=True)
    remaining = 0
    for item in listing["items"]:
        target = ROOT / item["name"].removeprefix("checkpoints/")
        existing = target if target.exists() else target.with_name(target.name + ".part")
        remaining += int(item["size"]) - (existing.stat().st_size if existing.exists() else 0)
    check_space(remaining + (32 << 20))
    for item in listing["items"]:
        download(item)
    (ROOT / "manifest.json").write_text(json.dumps(listing["items"], indent=2))
