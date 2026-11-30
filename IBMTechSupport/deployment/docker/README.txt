Stage 7-3 — Docker local development (Windows PowerShell)
========================================================
Extract the ZIP at the LLM_IBM_TechSupport repository root.
Do not overwrite existing agent/Serving/UI code. Stop the old local Uvicorn
server (Ctrl+C in its terminal) before starting Docker to free port/GPU.
Corporate PC: confirm permission for Docker Desktop/WSL2, image/package downloads
and local data mounting. Do not publish the image or expose the service externally.

1. Prerequisites (run at repository root, existing .venv activated)
   docker version
   docker compose version
   wsl -l -v
   nvidia-smi
   Docker Desktop must be running in Linux container / WSL2 mode, with a compatible
   NVIDIA Windows driver. Do not install/enable components without approval.

2. Prepare source and dependency versions from the working Python 3.12 venv
   cd .\IBMTechSupport\deployment\docker
   python -m unittest test_prepare_docker -v
   python .\prepare_docker.py
   $env:AGENT_HF_CACHE = (python -c "from huggingface_hub.constants import HF_HUB_CACHE; print(HF_HUB_CACHE)").Trim()
   Test-Path $env:AGENT_HF_CACHE
   Test-Path ..\..\models
   Test-Path ..\..\data
   All 3 Test-Path results should be True. If assets are elsewhere, set
   $env:AGENT_MODELS_DIR / $env:AGENT_DATA_DIR to their actual host directory paths.
   The mount targets retain the existing Python project layout; config paths
   inside v3.yaml and retrieval scripts must be portable Linux-relative paths.
   The staging folder contains only selected source/config files, but inspect
   source/config contents for embedded credentials or restricted data before build.
   requirements.lock.txt pins selected runtime distributions; it is not a full
   cross-platform lock. .env.build and build_context/ are generated, ignored in Git.
   After source/config changes, rerun prepare_docker.py and rebuild.

3. Validate configuration and build (same directory/terminal)
   Remove-Item Env:AGENT_MAX_WAITING, Env:AGENT_QUEUE_TIMEOUT, Env:AGENT_CALL_TIMEOUT, Env:AGENT_QUESTION_TIMEOUT, Env:AGENT_STARTUP_TIMEOUT -ErrorAction SilentlyContinue
   docker compose --env-file .env.build config --quiet
   docker compose --env-file .env.build build
   Build downloads the Python base image and public OS/Python dependencies.
   Model/data/cache contents are not used as build context or copied into the image.
   CUDA wheel index is derived from torch.version.cuda; its Linux wheel availability
   is not guaranteed. If wheel resolution fails, record the error and verify the
   official stable PyTorch version/index before changing dependencies.

4. GPU/asset preflight
   docker compose --env-file .env.build run --rm --no-deps agent python /opt/deployment/preflight.py
   Expected: cuda_available=true, GPU name, passed=true.
   The preflight executes a small CUDA kernel and checks existing file/cache paths.
   It does not load all model weights or prove that inference succeeds.
   HF cache snapshots must include readable weights, tokenizer/config files and
   their symlink targets/blobs. Mount the whole hub directory, not snapshots alone.
   Offline mode is enforced at the Hugging Face library level; it is not a firewall.

5. Start the container (same terminal)
   docker compose --env-file .env.build up --no-build
   Wait for Application startup complete. Host access is 127.0.0.1:8000 only by
   configuration; the container listens on 0.0.0.0 internally. No authentication/TLS.
   Use a current Docker version and avoid tunnels/port-forwarding/shared access.

6. Separate terminal at repository root: actual requests
   Invoke-RestMethod http://127.0.0.1:8000/health
   Invoke-RestMethod -Uri http://127.0.0.1:8000/ask -Method Post -ContentType 'application/json' -Body '{"question":"Does StoredIQ support TLS 1.2?"}'
   python .\IBMTechSupport\scripts\agent\check_streaming.py
   Browser: http://127.0.0.1:8000/chat
   Confirm ready, worker_alive=True, optimize_reads=False, correct source and
   verified final answer, then send test question in UI.
   If needed, run check_concurrent.py --concurrency 4 in the same separate terminal.

7. Stop (when idle)
   Ctrl+C in Compose terminal, then:
   docker compose --env-file .env.build down
   docker compose --env-file .env.build ps
   No asset volumes are deleted; models/data/cache are read-only bind mounts.
   Do not run docker system prune or publish the image as part of this step.

References:
https://docs.docker.com/desktop/features/gpu/
https://docs.docker.com/compose/how-tos/gpu-support/
https://pytorch.org/get-started/locally/

Status: 5/5 preparation tests and static YAML checks passed in authoring environment.
Docker executable, NVIDIA GPU, full repository configs and model/index files were
not available there. Actual build, CUDA and container API/UI behavior remain unverified.
