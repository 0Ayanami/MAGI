"""Fetch the public pi05_libero checkpoint and verify each GCS object."""

import base64
import hashlib
import json
import os
import shutil
import signal
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path
from urllib.parse import quote

import google_crc32c

ROOT = Path(os.environ.get("VOLO_CHECKPOINT_ROOT", Path(__file__).resolve().parents[1] / "data/mem/checkpoints"))
PREFIX = "checkpoints/pi05_libero/"
BUCKET = "https://storage.googleapis.com"
WORKERS = int(os.environ.get("VOLO_CHECKPOINT_WORKERS", "8"))
MIN_FREE_BYTES = int(os.environ.get("VOLO_CHECKPOINT_MIN_FREE_BYTES", "0"))
SOURCE = os.environ.get("VOLO_CHECKPOINT_SOURCE", "gcs")
MIRROR_ENDPOINTS = (
    "https://hf-mirror.com/ryanhoangt/pi05_libero/resolve/d67f3402666f323311f357b8f6dd4383415e12af",
    "https://hf-mirror.com/bf-jeon/pi05_libero/resolve/e1bc28051fadb6d86b9ea9a3125fc819337391f3",
)
BLOCK_SIZE = (2 if SOURCE == "mirror" else 16) << 20


def check_space(required=0):
    if MIN_FREE_BYTES and shutil.disk_usage(ROOT).free < MIN_FREE_BYTES + required:
        raise RuntimeError(f"Checkpoint download paused to reserve {MIN_FREE_BYTES} filesystem bytes")


def fetch_range(job):
    urls, offset, end, size, chunk = job
    retry = ["--retry", "3", "--connect-timeout", "20", "--max-time", "240"]
    if SOURCE == "mirror":
        retry = ["--connect-timeout", "5", "--max-time", "30"]
    error = None
    for url in urls:
        try:
            headers = subprocess.check_output([
                "curl", "-fsSL", *retry, "--range", f"{offset}-{end}",
                "-D", "-", "-o", str(chunk), url,
            ]).decode()
            expected_range = f"content-range: bytes {offset}-{end}/{size}"
            if (
                expected_range not in {line.strip().lower() for line in headers.splitlines()}
                or chunk.stat().st_size != end - offset + 1
            ):
                raise ValueError("Invalid HTTP Content-Range or byte count")
        except (OSError, ValueError, subprocess.CalledProcessError) as exc:
            error = exc
        else:
            return chunk
    raise RuntimeError(f"Could not read checkpoint bytes {offset}-{end}") from error


def append_ranges(item, partial, offset, size):
    with tempfile.TemporaryDirectory(dir=partial.parent) as scratch:
        jobs = (
            (range_urls(item, start), start, min(start + BLOCK_SIZE, size) - 1, size, Path(scratch) / str(start))
            for start in range(offset, size, BLOCK_SIZE)
        )
        with ThreadPoolExecutor(max_workers=WORKERS) as pool, partial.open("ab") as dest:
            while window := list(islice(jobs, WORKERS)):
                # A chunk is briefly present in both the scratch area and the partial file.
                check_space(sum(job[2] - job[1] + 1 for job in window) + BLOCK_SIZE)
                for chunk in pool.map(fetch_range, window):
                    with chunk.open("rb") as source:
                        shutil.copyfileobj(source, dest)
                    chunk.unlink()
                dest.flush()
                completed = dest.tell()
                if completed // (128 << 20) != offset // (128 << 20):
                    print(f"Downloaded {item['name']} {completed}/{size} bytes", flush=True)
                offset = completed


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
            subprocess.run([
                "curl", "-fsSL", "--retry", "3", "--connect-timeout", "10", "--max-time", "40",
                url, "-o", str(partial),
            ], check=True)
        else:
            append_ranges(item, partial, offset, size)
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


def range_urls(item, offset):
    if WORKERS <= 8:
        endpoint = f"{BUCKET}/openpi-assets/{quote(item['name'])}"
        gcs = f"{endpoint}?generation={item['generation']}"
    else:
        endpoints = (
            f"https://openpi-assets.storage.googleapis.com/{quote(item['name'])}?generation={item['generation']}",
            item["mediaLink"],
        )
        gcs = endpoints[(offset >> 24) % len(endpoints)]
    gcs += f"&offset={offset}"
    if SOURCE == "gcs":
        return (gcs,)
    suffix = quote(item["name"].removeprefix(PREFIX))
    preferred = (offset // BLOCK_SIZE) % len(MIRROR_ENDPOINTS)
    mirror_urls = tuple(
        f"{endpoint}/{suffix}" for endpoint in MIRROR_ENDPOINTS[preferred:] + MIRROR_ENDPOINTS[:preferred]
    )
    return (*mirror_urls, gcs)


def main():
    if not 1 <= WORKERS <= 16 or MIN_FREE_BYTES < 0 or SOURCE not in ("gcs", "mirror"):
        raise ValueError("Specify 1–16 checkpoint workers, a nonnegative disk reserve, and source gcs or mirror")
    url = f"{BUCKET}/storage/v1/b/openpi-assets/o?prefix={quote(PREFIX)}"
    listing = json.loads(subprocess.check_output(["curl", "-fsSL", "--retry", "3", url]))
    if listing.get("nextPageToken"):
        raise RuntimeError("Incomplete checkpoint listing")
    ROOT.mkdir(parents=True, exist_ok=True)
    remaining = 0
    for item in listing["items"]:
        target = ROOT / item["name"].removeprefix("checkpoints/")
        existing = target if target.exists() else target.with_name(target.name + ".part")
        remaining += max(0, int(item["size"]) - (existing.stat().st_size if existing.exists() else 0))
    check_space(remaining + BLOCK_SIZE)
    for item in listing["items"]:
        download(item)
    temporary = ROOT / "manifest.json.part"
    temporary.write_text(json.dumps(listing["items"], indent=2))
    temporary.replace(ROOT / "manifest.json")


def interrupt(_signum, _frame):
    raise KeyboardInterrupt


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, interrupt)
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit("Checkpoint download interrupted. Verified files and partial prefix retained.")
