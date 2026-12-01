# 原版 VoLoAgent 的 LIBERO 实验

服务器为 `wanquan@222.20.97.217`，工作根目录为 `/home/wanquan/MAGI`。原版决策链来自 Release `b4e623079ca8498a16bcd5016920d71f76c44d30`，沿用 `--mode subgoal --failure-monitor vlm --recovery-mode replan`。运行脚本保留 DashScope 兼容参数和独立评测统计。模型与缓存位于 `data/mem`，结果位于 `results/mem`。已有环境如果链接到 `/run/user/1112/MAGI`，应在该缓存可用时运行。

## 离线配置与检查

在根目录执行下列命令。LIBERO 使用 Python 3.11.15 和 CPU PyTorch。代理与仿真客户端共用此环境。OpenPI 使用自己的锁定环境。下载软件包和资产需要网络，预检只读取本地文件。

`.217` 上 `data/mem` 有几个链接指向 `/run/user/1112/MAGI`。临时目录被清空后，在运行下面的安装步骤前先恢复目录，并把失效的两个虚拟环境移入同一工作区内的备份目录。以下操作只处理指向这台服务器专用缓存的链接和解释器已失效的环境。

```bash
cd ~/MAGI
stage="$PWD/data/mem"
for name in tmp cache src checkpoints libero-mem; do
  if [[ -L "$stage/$name" && ! -e "$stage/$name" ]]; then
    target=$(readlink "$stage/$name")
    [[ "$target" == /run/user/1112/MAGI/* ]] || exit 1
    mkdir -p "$target"
  fi
done
backup="$stage/recovery-$(date +%Y%m%d-%H%M%S)"
for name in libero-env openpi-env; do
  if [[ -d "$stage/$name" && ! -x "$stage/$name/bin/python" ]]; then
    mkdir -p "$backup"
    mv -T -- "$stage/$name" "$backup/$name" || exit 1
  fi
done
```

```bash
cd ~/MAGI
source .venv/bin/activate
export PATH="$PATH:$HOME/.local/bin"
stage="$PWD/data/mem"
mkdir -p "$stage"/{tmp,cache,src,config,datasets,logs}
export TMPDIR="$stage/tmp" UV_CACHE_DIR="$stage/cache/uv" XDG_CACHE_HOME="$stage/cache"
export UV_PYTHON_INSTALL_DIR="$stage/cache/uv-python"
export LIBERO_CONFIG_PATH="$stage/config"
librev=f78abd68ee283de9f9be3c8f7e2a9ad60246e95c
openrev=215abfb217dbac7d5f1273282331b9b1866c0479
curl -fLsS "https://codeload.github.com/Lifelong-Robot-Learning/LIBERO/tar.gz/$librev" -o "$stage/tmp/libero.tgz"
echo "0b0daa3659070f929d6032534d193b36b68acd7239b5a33bfc5472ba621ec18e  $stage/tmp/libero.tgz" | sha256sum -c
tar xzf "$stage/tmp/libero.tgz" -C "$stage/src"
lib="$stage/src/LIBERO-$librev"
base="$lib/libero/libero"
printf 'benchmark_root: %s\nbddl_files: %s/bddl_files\ninit_states: %s/init_files\nassets: %s/assets\ndatasets: %s/datasets\n' "$base" "$base" "$base" "$base" "$stage" > "$LIBERO_CONFIG_PATH/config.yaml"
git init "$stage/src/openpi"
git -C "$stage/src/openpi" fetch --depth 1 git@github.com:Physical-Intelligence/openpi.git "$openrev"
git -C "$stage/src/openpi" checkout --detach FETCH_HEAD
export UV_PROJECT_ENVIRONMENT="$stage/openpi-env" GIT_LFS_SKIP_SMUDGE=1
uv sync --directory "$stage/src/openpi" --python 3.11.15 --frozen --no-dev
uv venv --allow-existing --python 3.11.15 "$stage/libero-env"
py="$stage/libero-env/bin/python"
uv pip install --python "$py" \
  'torch @ https://download.pytorch.org/whl/cpu/torch-2.5.1%2Bcpu-cp311-cp311-linux_x86_64.whl' \
  'torchvision @ https://download.pytorch.org/whl/cpu/torchvision-0.20.1%2Bcpu-cp311-cp311-linux_x86_64.whl' \
  'numpy<2' h5py==3.16.0 matplotlib==3.10.7 robosuite==1.4.1 mujoco==3.3.7 bddl easydict gym==0.26.2 'imageio[ffmpeg]' tyro \
  transformers==4.49.0 pytest google-crc32c pyarrow==18.1.0 -e . -e "$lib" -e "$stage/src/openpi/packages/openpi-client"
"$py" scripts/mem_checkpoint.py
mkdir -p "$stage/cache/openpi/big_vision"
curl -fLsS https://storage.googleapis.com/big_vision/paligemma_tokenizer.model -o "$stage/cache/openpi/big_vision/paligemma_tokenizer.model"
bash scripts/mem_libero.sh preflight
"$py" -m pytest -q tests/test_subgoal.py tests/test_libero.py tests/test_libero_benchmarks.py
```

## LIBERO-Mem 环境

历史批次固定上游 LIBERO-Mem 提交 `0eee0defa4024e51511b6e15a79f30e9620209de`。源码放在 `data/mem/libero-mem`，其 `thirdparty/robosuite` 由运行脚本加入 Python 路径。单独配置 `data/mem/libero-mem-config/config.yaml`，沿用上面的五个键，将 `base` 指向 `data/mem/libero-mem/libero/libero` 的绝对路径。

T1 至 T6 的 BDDL 场景初始化段相同，历史批次复用源码 `scripts/__init_data` 中 T1 的官方初态池。将该文件链接到 `libero/libero/init_files/libero_mem/<任务名>.pruned_init`，每个文件名对应各自 BDDL。先核对其 `(:regions` 到 `(:goal` 的场景初始化段一致。各任务仍由各自的顺序目标和完整序列终止规则计分。

## 闭环运行命令

执行实验时，启动器从本地 `.env` 读取 `DASHSCOPE_API_KEY`，经 SSH stdin 注入服务器代理。北京是配置默认值，新加坡凭据使用 `--region singapore`。图像探针会实际调用快照模型 `qwen3.5-plus-2026-04-20`。

```powershell
.venv\Scripts\python.exe scripts/mem_cloud.py probe baseline probe
.venv\Scripts\python.exe scripts/mem_cloud.py eval baseline libero_baseline_01 --suite standard --gpu 5
.venv\Scripts\python.exe scripts/mem_cloud.py eval baseline libero_mem_smoke_01 --suite smoke --gpu 5
.venv\Scripts\python.exe scripts/mem_cloud.py eval baseline libero_mem_full_01 --suite full --gpu 5
```

选择服务器上可用的物理 GPU 序号。每回合独立启动 π0.5 服务和代理，使用 `pi05_libero` checkpoint、种子 7、40 步监控间隔、9999 步子目标超时及 5 步动作块。输出位于 `results/mem/<批次>/baseline/`。新实验及中断回合的重试使用新批次名，原目录留作排查。

| 配置 | 任务与初态 | 默认 XLA 显存比例 | 批次统计 |
|---|---|---:|---|
| `standard` | `scripts/libero_baseline_tasks.tsv` 的 5 个标准任务，初态 0 | 0.70 | `score.json` |
| `smoke` | LIBERO-Mem T1、T3，初态 0 | 0.36 | `episodes.csv`、`summary.json` |
| `full` | LIBERO-Mem T1–T6，初态 1、2、3 | 0.36 | `episodes.csv`、`summary.json` |

也可以在三个终端分开启动标准 LIBERO 的单杯与双杯诊断。

```bash
# 服务器终端 1
cd ~/MAGI
source .venv/bin/activate
bash scripts/mem_libero.sh policy
```

```powershell
# 本地终端 2
.venv\Scripts\python.exe scripts/mem_cloud.py proxy baseline pair01
```

```bash
# 服务器终端 3
bash scripts/mem_libero.sh eval baseline pair01
data/mem/libero-env/bin/python scripts/mem_score.py results/mem/pair01/baseline
```

## 计分与历史结果

评分数据只在客户端记录。标准 LIBERO 的放稳定义为连续三个仿真步满足对应 On 谓词、脱离抓握、物体相对盘的位置变化在 5 mm 内。评分以带下一对象指令的实际执行动作为交接，输出分子和分母。没有可识别交接时比率为 JSON null。终止前未确认的放稳事件计入漏确认，确认延迟以仿真步计。LIBERO-Mem 保存真实步号、初态哈希、执行指令与顺序子目标完成率。

各批次均记录云调用、token、评测耗时及成功和失败回合。历史对照归档保存在 `results/mem`，复现其中的旧实验时使用归档记录的提交。
