"""Run a frozen RSI phase on the configured SSH host with credential on stdin."""

import argparse
from pathlib import Path
import re
import shlex
import subprocess


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("red", "cross", "screen", "iterate", "abc-screen", "abc-iterate", "abc-matched"))
    parser.add_argument("batch")
    parser.add_argument("--host", required=True)
    parser.add_argument("--project", required=True)
    devices = parser.add_mutually_exclusive_group(required=True)
    devices.add_argument("--gpu", type=int)
    devices.add_argument("--gpus", type=int, nargs="+")
    parser.add_argument("--runtime", default="data/rsi/runtime")
    parser.add_argument("--checkpoint")
    parser.add_argument("--model", default="qwen3.5-plus-2026-04-20")
    parser.add_argument("--base-url", default="https://dashscope.aliyuncs.com/compatible-mode/v1")
    parser.add_argument("--retry", help="Explicit reason to retry any interrupted trials")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    env = (root / ".env").read_text(encoding="utf-8-sig")
    match = re.search(r"(?m)^\s*(?:export\s+)?DASHSCOPE_API_KEY\s*=\s*(.+)$", env)
    key = match[1].strip().strip("\"'") if match else ""
    if not key or any(char.isspace() for char in key):
        parser.error("Missing or invalid DASHSCOPE_API_KEY in workspace .env")
    phase = "iterate" if args.phase == "abc-matched" else args.phase.removeprefix("abc-")
    iterative = phase in ("screen", "iterate")
    if (not re.fullmatch(r"[A-Za-z0-9_-]+", args.batch)
            or any(gpu < 0 for gpu in (args.gpus or [args.gpu]))):
        parser.error("Use a valid batch name and nonnegative GPU indices")
    if (iterative and args.gpus is None) or (not iterative and args.gpu is None):
        parser.error("Use --gpus for iterative campaigns and --gpu for single-round batches")
    if iterative:
        interpreter = f"{args.runtime.rstrip('/')}/libero-env/bin/python"
        script = {"abc-matched": "scripts/rsi_matched_run.py", "abc-screen": "scripts/rsi_abc_run.py",
                  "abc-iterate": "scripts/rsi_abc_run.py"}.get(args.phase, "scripts/rsi_iter_run.py")
        options = [interpreter, "-B", script, phase, args.batch,
                   "--gpus", *map(str, args.gpus)]
    else:
        options = ["python3", "-B", "scripts/rsi_run.py", args.phase, args.batch,
                   "--gpu", str(args.gpu)]
    options += ["--runtime", args.runtime, "--model", args.model, "--base-url", args.base_url]
    if args.checkpoint:
        options += ["--checkpoint", args.checkpoint]
    if args.retry:
        options += ["--retry", args.retry]
    command = f"cd {shlex.quote(args.project)} && exec {shlex.join(options)}"
    subprocess.run(["ssh", "-T", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
                    "-o", "ServerAliveInterval=30", args.host, command],
                   input=(key + "\n").encode(), check=True)


if __name__ == "__main__":
    main()
