#!/usr/bin/env bash
set -euo pipefail
WORKSPACE="${WORKSPACE:-$HOME/llm-workspace}"
source "$WORKSPACE/.venv/bin/activate"
cd "$WORKSPACE/vllm"
export CUDA_HOME=/usr/local/cuda-12.8
export PATH="$CUDA_HOME/bin:$PATH"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
# Detect actual GPU capability: do not assume that home and office GPUs match.
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-$(python -c 'import torch; print("%d.%d" % torch.cuda.get_device_capability(0))')}"
export MAX_JOBS="${MAX_JOBS:-3}"
export NVCC_THREADS="${NVCC_THREADS:-1}"
# vLLM 0.10.2 documentation recommends this for pip's randomized build path.
# Debug paths may refer to an earlier build directory when cached objects are reused.
export CCACHE_NOHASHDIR=true
unset VLLM_USE_PRECOMPILED VLLM_PRECOMPILED_WHEEL_LOCATION
command -v ccache >/dev/null
ccache --max-size="${CCACHE_MAXSIZE:-10G}"
ccache -s
nvcc --version
free -h
printf 'GPU arch=%s, MAX_JOBS=%s, NVCC_THREADS=%s\n' "$TORCH_CUDA_ARCH_LIST" "$MAX_JOBS" "$NVCC_THREADS"
mkdir -p "$WORKSPACE/logs"
LOG="$WORKSPACE/logs/vllm-build-$(date +%Y%m%d-%H%M%S).log"
# No dependency updates during native compilation. pipefail preserves build failure.
if ! python -m pip install -v --no-build-isolation --no-deps -e . 2>&1 | tee "$LOG"; then
  echo "Build failed. See $LOG; check dmesg and ccache -s." >&2
  exit 1
fi
ccache -s
cd "$WORKSPACE"
python - <<'PY'
from pathlib import Path
import vllm, vllm._C
root = (Path.cwd() / 'vllm').resolve()
print('vLLM:', vllm.__version__, vllm.__file__)
print('Native:', vllm._C.__file__)
assert Path(vllm.__file__).resolve().is_relative_to(root)
assert Path(vllm._C.__file__).resolve().is_relative_to(root)
PY
python -m pip check
python -m pip freeze > "$WORKSPACE/requirements-source.txt"
echo "Build and import verification passed. Run test_vllm.py for GPU inference. Log: $LOG"
