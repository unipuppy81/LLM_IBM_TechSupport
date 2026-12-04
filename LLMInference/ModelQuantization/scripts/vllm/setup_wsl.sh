#!/usr/bin/env bash
set -euo pipefail
# Ubuntu 22.04 / WSL2. Windows NVIDIA driver and WSL must already work.
WORKSPACE="${WORKSPACE:-$HOME/llm-workspace}"
VLLM_TAG=v0.10.2
VLLM_COMMIT=01efc7ef781391e744ed08c3292817a773d654e6
source /etc/os-release
if [[ "$ID" != ubuntu || "$VERSION_ID" != 22.04 ]] || ! grep -qi microsoft /proc/sys/kernel/osrelease; then
  echo 'This script targets Ubuntu 22.04 on WSL2.' >&2; exit 1
fi
if ! nvidia-smi; then
  echo 'Check the Windows NVIDIA driver and WSL GPU access first.' >&2; exit 1
fi
mkdir -p "$WORKSPACE"
sudo apt-get update
sudo apt-get install -y software-properties-common
sudo add-apt-repository -y universe
sudo apt-get update
sudo apt-get install -y build-essential git python3-pip python3-dev python3-venv cmake ninja-build wget curl ca-certificates ccache
if [[ ! -x /usr/local/cuda-12.8/bin/nvcc ]]; then
  keyring_dir=$(mktemp -d)
  trap 'rm -rf "$keyring_dir"' EXIT
  wget -O "$keyring_dir/cuda-keyring.deb" https://developer.download.nvidia.com/compute/cuda/repos/wsl-ubuntu/x86_64/cuda-keyring_1.1-1_all.deb
  sudo dpkg -i "$keyring_dir/cuda-keyring.deb"
  sudo apt-get update
  # Do not install cuda-drivers or the cuda meta-package under WSL.
  sudo apt-get install -y cuda-toolkit-12-8
fi
export CUDA_HOME=/usr/local/cuda-12.8
export PATH="$CUDA_HOME/bin:$PATH"
nvcc --version
ccache --max-size="${CCACHE_MAXSIZE:-10G}"
if [[ ! -d "$WORKSPACE/vllm/.git" ]]; then
  git clone --branch "$VLLM_TAG" --depth 1 https://github.com/vllm-project/vllm.git "$WORKSPACE/vllm"
fi
if [[ $(git -C "$WORKSPACE/vllm" rev-parse HEAD) != "$VLLM_COMMIT" ]]; then
  echo 'Existing source is not the expected v0.10.2 commit; not changing it.' >&2; exit 1
fi
if [[ ! -x "$WORKSPACE/.venv/bin/python" ]]; then
  python3 -m venv "$WORKSPACE/.venv"
fi
source "$WORKSPACE/.venv/bin/activate"
python -m pip install --upgrade pip
# Preserve a successfully built editable installation when setup is rerun.
if python -m pip show vllm 2>/dev/null | grep -q '^Editable project location:'; then
  echo 'Editable vLLM already installed; skipping wheel installation.'
else
  python -m pip install --index-url https://download.pytorch.org/whl/cu128 'torch==2.8.0+cu128'
  python -m pip install --extra-index-url https://download.pytorch.org/whl/cu128 'vllm==0.10.2' 'torch==2.8.0+cu128' 'transformers==4.57.3'
fi
python -m pip install -r "$WORKSPACE/vllm/requirements/build.txt" 'torch==2.8.0+cu128' 'transformers==4.57.3' --extra-index-url https://download.pytorch.org/whl/cu128
python -m pip check
python - <<'PY'
import torch, transformers
assert torch.__version__ == '2.8.0+cu128', torch.__version__
assert transformers.__version__ == '4.57.3', transformers.__version__
assert torch.cuda.is_available(), 'CUDA unavailable'
print(torch.__version__, transformers.__version__)
for i in range(torch.cuda.device_count()):
    print(i, torch.cuda.get_device_name(i), torch.cuda.get_device_capability(i))
PY
python -m pip freeze > "$WORKSPACE/requirements-baseline.txt"
echo "Setup complete. Workspace: $WORKSPACE. Run test_vllm.py before source build."
