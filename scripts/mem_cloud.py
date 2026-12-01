"""Run the original VoLoAgent experiment on MAGI using an SSH stdin credential."""

import argparse
from pathlib import Path
import re
import subprocess

parser = argparse.ArgumentParser()
parser.add_argument("operation", choices=["proxy", "probe", "eval"])
parser.add_argument("arm", choices=["baseline"])
parser.add_argument("batch", type=str)
parser.add_argument("--region", choices=["beijing", "singapore"], default="beijing")
parser.add_argument("--suite", choices=["standard", "smoke", "full"], default="standard")
parser.add_argument("--gpu", type=int, help="Physical GPU index for an eval")
args = parser.parse_args()
if not re.fullmatch("[A-Za-z0-9_-]+", args.batch):
    parser.error("Use an alphanumeric batch ID with optional hyphens and underscores")
if args.operation == "eval" and (args.gpu is None or args.gpu < 0):
    parser.error("eval requires a nonnegative --gpu index on MAGI")
env = (Path(__file__).resolve().parents[1] / ".env").read_text(encoding="utf-8-sig")
match = re.search(r"(?m)^\s*(?:export\s+)?DASHSCOPE_API_KEY\s*=\s*(.+)$", env)
if not match:
    parser.error("DASHSCOPE_API_KEY missing in workspace .env")
key = match[1].strip().strip("\"'")
if not key or any(ch.isspace() for ch in key):
    parser.error("Invalid credential format")
host = "dashscope.aliyuncs.com" if args.region == "beijing" else "dashscope-intl.aliyuncs.com"
if args.operation == "eval":
    script = f"scripts/mem_sequence_eval.sh {args.suite} {args.batch} {args.gpu}"
else:
    script = f"scripts/mem_libero.sh {args.operation} baseline {args.batch}"
cmd = ("cd ~/MAGI && source .venv/bin/activate && "
       f"DASHSCOPE_BASE_URL=https://{host}/compatible-mode/v1 bash {script}")
subprocess.run(["ssh", "-T", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
                "-o", "ServerAliveInterval=30", "wanquan@222.20.97.217", cmd],
               input=(key + "\n").encode(), check=True)
