#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
root=$(pwd -P)
stage=$(realpath -m "${1:-data/rsi/runtime}")
case "$stage/" in "$root/"*) ;; *) echo "Runtime must be inside $root" >&2; exit 2;; esac
mode=${2:-env}
mkdir -p "$stage"/{tmp,cache,src,config,pythons,checkpoints}
export TMPDIR="$stage/tmp" XDG_CACHE_HOME="$stage/cache"
export UV_CACHE_DIR="$stage/cache/uv" UV_PYTHON_INSTALL_DIR="$stage/pythons"
export UV_LINK_MODE=hardlink UV_NO_PROGRESS=1 UV_PYTHON_DOWNLOADS=automatic
export UV_PROJECT_ENVIRONMENT="$stage/openpi-env" GIT_LFS_SKIP_SMUDGE=1
uv=${UV_BIN:-$HOME/.local/bin/uv}
librev=f78abd68ee283de9f9be3c8f7e2a9ad60246e95c
openrev=215abfb217dbac7d5f1273282331b9b1866c0479
lib="$stage/src/LIBERO-$librev"

case "$mode" in
    env)
        "$uv" python install 3.11.15
        if [[ ! -d "$lib/libero" ]]; then
            curl -fLsS --retry 3 "https://codeload.github.com/Lifelong-Robot-Learning/LIBERO/tar.gz/$librev" -o "$stage/tmp/libero.tgz"
            echo "0b0daa3659070f929d6032534d193b36b68acd7239b5a33bfc5472ba621ec18e  $stage/tmp/libero.tgz" | sha256sum -c
            tar xzf "$stage/tmp/libero.tgz" -C "$stage/src"
            rm "$stage/tmp/libero.tgz"
        fi
        base="$lib/libero/libero"
        printf 'benchmark_root: %s\nbddl_files: %s/bddl_files\ninit_states: %s/init_files\nassets: %s/assets\ndatasets: %s/datasets\n' "$base" "$base" "$base" "$base" "$stage" > "$stage/config/config.yaml"
        if [[ ! -d "$stage/src/openpi/.git" ]]; then
            git init "$stage/src/openpi"
        fi
        if [[ "$(git -C "$stage/src/openpi" rev-parse HEAD 2>/dev/null || true)" != "$openrev" ]]; then
            git -C "$stage/src/openpi" fetch --depth 1 git@github.com:Physical-Intelligence/openpi.git "$openrev"
            git -C "$stage/src/openpi" checkout --detach FETCH_HEAD
        fi
        "$uv" sync --directory "$stage/src/openpi" --python 3.11.15 --frozen --no-dev &
        openpi_setup=$!
        "$uv" venv --allow-existing --python 3.11.15 "$stage/libero-env"
        "$uv" pip install --python "$stage/libero-env/bin/python" \
            'torch @ https://download.pytorch.org/whl/cpu/torch-2.5.1%2Bcpu-cp311-cp311-linux_x86_64.whl' \
            'torchvision @ https://download.pytorch.org/whl/cpu/torchvision-0.20.1%2Bcpu-cp311-cp311-linux_x86_64.whl' \
            'numpy<2' h5py==3.16.0 matplotlib==3.10.7 robosuite==1.4.1 mujoco==3.3.7 bddl easydict gym==0.26.2 'imageio[ffmpeg]' tyro \
            transformers==4.49.0 pytest pyarrow==18.1.0 -e . -e "$lib" -e "$stage/src/openpi/packages/openpi-client"
        wait "$openpi_setup"
        if [[ "${RSI_CPU_TORCH:-0}" == 1 ]]; then
            # This JAX checkpoint uses CPU PyTorch only for imports.
            "$uv" pip install --no-deps --index-url https://download.pytorch.org/whl/cpu \
                --python "$stage/openpi-env/bin/python" 'torch==2.7.1+cpu' 'torchvision==0.22.1+cpu'
            "$uv" pip uninstall --python "$stage/openpi-env/bin/python" triton nvidia-cusparselt-cu12
            "$uv" cache clean torch torchvision triton nvidia-cusparselt-cu12
        fi
        ;;
    assets)
        export VOLO_CHECKPOINT_ROOT="$stage/checkpoints"
        "$stage/openpi-env/bin/python" -c 'import google_crc32c' ||
            "$uv" pip install --python "$stage/openpi-env/bin/python" google-crc32c
        "$stage/openpi-env/bin/python" "$root/scripts/mem_checkpoint.py"
        mkdir -p "$stage/cache/openpi/big_vision"
        curl -fLsS --retry 3 https://storage.googleapis.com/big_vision/paligemma_tokenizer.model \
            -o "$stage/cache/openpi/big_vision/paligemma_tokenizer.model"
        ;;
    *) echo "Expected env or assets" >&2; exit 2 ;;
esac
