# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Register and detach the formal LIBERO A/B campaign over SSH."""

from __future__ import annotations

import argparse
import re
import shlex
import subprocess
from pathlib import Path, PurePosixPath

from scripts.rsi_launch import DETACHED_BOOTSTRAP


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch")
    parser.add_argument("--host", required=True)
    parser.add_argument("--project", required=True)
    parser.add_argument("--runtime", required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--ffmpeg", required=True)
    parser.add_argument("--gpus", nargs="+", type=int, required=True)
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    parser.add_argument("--retry")
    parser.add_argument("--prepare", action="store_true", help="Freeze the remote campaign without starting it")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.batch) or any(
        not PurePosixPath(value).is_absolute() for value in (args.project, args.runtime, args.source, args.ffmpeg)
    ):
        parser.error("Use a safe batch name and absolute remote paths")
    runtime = str(PurePosixPath(args.runtime) / "libero-env/bin/python")
    command = [runtime, "-B", "-m", "scripts.rsi_skill_ab_run", args.batch, "--runtime", args.runtime,
               "--source", args.source, "--ffmpeg", args.ffmpeg, "--gpus", *map(str, args.gpus)]
    ssh = ["ssh", "-T", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
           "-o", "ServerAliveInterval=30", "--", args.host]
    directory = f"cd {shlex.quote(args.project)} && exec "
    subprocess.run([*ssh, directory + shlex.join([*command, "--prepare"])], check=True)
    if args.prepare:
        return
    if args.retry:
        command.extend(("--retry", args.retry))
    contents = args.env_file.read_text(encoding="utf-8-sig")
    matches = re.findall(r"(?m)^\s*(?:export\s+)?DASHSCOPE_API_KEY\s*=\s*(.+)$", contents)
    key = matches[0].strip().strip("\"'") if len(matches) == 1 else ""
    if not 0 < len(key) < 4096 or any(character.isspace() for character in key):
        parser.error("Expected one valid DASHSCOPE_API_KEY in the env file")
    detached = ["python3", "-I", "-c", DETACHED_BOOTSTRAP, args.batch, *command]
    subprocess.run([*ssh, directory + shlex.join(detached)], input=(key + "\n").encode(), check=True)


if __name__ == "__main__":
    main()
