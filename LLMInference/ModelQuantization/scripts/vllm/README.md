# vLLM 개발 환경 재현 (WSL2)

## 기준 환경 및 상태 (2026-12-04)

- Ubuntu 22.04 / WSL2, Python 3.10, CUDA Toolkit 12.8, PyTorch 2.8.0+cu128, Transformers 4.57.3, vLLM 0.10.2.
- 공식 소스 태그 v0.10.2, 커밋 `01efc7ef781391e744ed08c3292817a773d654e6`.
- 회사 GPU: RTX 3080 Ti (SM 8.6, VRAM 12GB). 집 GPU는 자동 감지한다.
- 패키지 설치 및 Qwen 1.5B 추론은 성공. 전체 C++/CUDA 소스 빌드는 진행 중이며 완료 여부는 미검증.
- 최초 MAX_JOBS=1은 느려 중단. MAX_JOBS=6은 220/469 작업 처리 후 Flash Attention 3 컴파일 중 OOM 종료(실패 3건 포함). WSL RAM 약 15GiB, swap 4GiB. MAX_JOBS=3 재시도 중.
- 기존 ccache 적중률 0% 관측. pip의 임시 빌드 디렉터리 문제에 대응해 새 스크립트에는 공식 문서의 CCACHE_NOHASHDIR=true를 적용했다. 이전 옵션으로 만든 캐시의 재사용을 보장하지 않는다.

## 집 PC에서 실행

Windows PowerShell에서 WSL이 없을 때만 `wsl --install -d Ubuntu-22.04` 실행. 재부팅 및 Ubuntu 계정 설정이 필요할 수 있다. Windows NVIDIA 드라이버는 별도로 설치/업데이트하고 WSL 내부에서 `nvidia-smi`가 작동하는지 확인한다. Linux NVIDIA 드라이버는 설치하지 않는다.

Ubuntu에서 이 저장소의 `InferenceEngine/scripts/vllm` 디렉터리로 이동한 뒤 다음 명령을 실행한다. Windows 경로가 `/mnt/c/...`여도 실제 빌드 소스는 Linux 홈에 Clone한다. `bash`로 실행하므로 실행 권한을 별도로 부여할 필요는 없다.

```bash
bash setup_wsl.sh
source ~/llm-workspace/.venv/bin/activate
python test_vllm.py
MAX_JOBS=3 bash build_vllm.sh
python test_vllm.py
```

`WORKSPACE`를 지정하면 스크립트 기본 경로를 변경할 수 있다. 이 경우 가상환경 활성화 경로도 맞춰야 한다. `MAX_JOBS`, `NVCC_THREADS`, `CCACHE_MAXSIZE`, `CUDA_VISIBLE_DEVICES`, `TORCH_CUDA_ARCH_LIST`를 환경변수로 덮어쓸 수 있다. 3개 병렬 빌드의 안정성은 아직 검증되지 않았다. 기존 회사 환경에 setup을 다시 실행할 필요는 없다.

별도 Ubuntu 터미널에서 모니터링:

```bash
watch -n 1 free -h
# 위 watch를 종료하고 다른 명령을 실행할 때는 Ctrl+C
ccache -s
sudo dmesg -T | grep -iE 'oom|out of memory|killed process' | tail -20
```

OOM이 확인되고 빌드가 종료되었을 때는 `MAX_JOBS=2 bash build_vllm.sh`로 재시도. 캐시를 삭제하지 않는다. 첫 빌드와 재시도는 pip의 임시 경로를 사용하므로 캐시 적중을 보장할 수 없다. 최초 성공 이후에는 공식 Incremental Compilation Workflow(CMake)를 구성해 고정 빌드 디렉터리에서 수정된 커널만 빌드하는 것이 목표다.

## Git 관리

이 디렉터리의 스크립트와 문서만 관리한다. vLLM 외부 저장소, `.venv`, `.deps`, 모델, `.so`, 빌드 디렉터리, ccache를 커밋하지 않는다. 회사의 실제 `requirements-baseline.txt`가 있으면 별도로 복사해 보관할 수 있다. setup이 생성하는 freeze는 설치 시점의 결과이므로 회사의 기존 freeze와 완전히 같다는 보장은 없다. 의존성 전체 잠금 파일은 실제 회사 freeze를 확인한 후 확정한다.

## 검증 범위

스크립트는 Bash 구문 및 Python 구문을 검증했다. 실제 WSL 설치/GPU 추론/전체 소스 빌드는 이 스크립트로 통합 실행하지 않았다. 설치 시 네트워크, 디스크 여유 및 관리자 권한이 필요하다. 현재 빌드 중인 회사 PC에서 실행하지 않는다.

## 참고

- https://docs.vllm.ai/en/v0.10.2/getting_started/installation/gpu.html
- https://github.com/vllm-project/vllm/blob/v0.10.2/requirements/build.txt
- https://docs.nvidia.com/cuda/archive/12.8.2/wsl-user-guide/index.html
