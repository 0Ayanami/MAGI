"""Validate installed assets and task registration without constructing a simulator."""

import json
import os
from pathlib import Path

import mujoco
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from openpi_client import websocket_client_policy


stage = Path(os.environ["LIBERO_CONFIG_PATH"]).parent
print("MuJoCo", mujoco.__version__, OffScreenRenderEnv.__name__, websocket_client_policy.__name__)
suites = {}
manifest = Path(__file__).with_name("libero_baseline_tasks.tsv")
for row in manifest.read_text(encoding="utf-8").splitlines():
    _, suite, index, task = row.split("\t")
    if suite not in suites:
        suites[suite] = benchmark.get_benchmark_dict()[suite]()
    tasks = suites[suite]
    idx = int(index)
    spec = tasks.get_task(idx)
    assert spec.name == task
    assert (Path(get_libero_path("bddl_files")) / spec.problem_folder / spec.bddl_file).is_file()
    initial = tasks.get_task_init_states(idx)
    assert len(initial) and len(initial[0])
    print(suite, idx, task, initial[0].shape)
assert (stage / "cache/openpi/big_vision/paligemma_tokenizer.model").stat().st_size > 0
manifest = json.loads((stage / "checkpoints/manifest.json").read_text())
assert manifest
for item in manifest:
    assert (stage / item["name"]).stat().st_size == int(item["size"])
print("Verified checkpoint manifest", len(manifest), "objects")
