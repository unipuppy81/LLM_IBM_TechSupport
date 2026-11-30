Stage 7-5 - Local deployment automation (Windows / PowerShell 5.1+)
==================================================================

Prerequisites on EACH PC:
- Working project checkout and .venv/Scripts/python.exe (Python 3.12, CUDA torch).
- Docker Desktop running in Linux/WSL2 mode and NVIDIA GPU driver.
- Existing models, RAG data/indexes and complete Hugging Face cache.
- Stage 7-4 files, including compose.yaml, Dockerfile, prepare_docker.py and preflight.py.
- Only one checkout/service using Compose project 'docker' on a given Docker daemon.
- Only use data/model transfers permitted by company policy.

Extract the ZIP at the repository root. This adds files only; no prior Python,
Compose or Windows path test fix is overwritten. The local override applies
only when using these new scripts, not when running the original Compose manually.

From repository root (Windows PowerShell):
  cd .\IBMTechSupport\deployment\docker
  python -m unittest test_local_deploy -v
  .\status.ps1

If the previous Stage 7-4 service is still running:
  .\stop.ps1
Then:
  .\start.ps1

Open http://127.0.0.1:8000/chat after startup succeeds.
Ask: Does StoredIQ support TLS 1.2?
  .\status.ps1
  .\logs.ps1 -Tail 20
  .\restart.ps1
  .\stop.ps1
  .\status.ps1
  .\logs.ps1 -Tail 20

start/restart regenerates source staging and dependency pins from the local
project venv, validates resolved Compose config, builds (using Docker layer
cache), runs the existing offline GPU/asset preflight, starts the service in
background and waits for both Docker healthy and API ready. Default readiness
wait: 360 seconds after starting the container; use -Timeout 600 if needed.
Build/download time is not included in this timeout. Docker must already run.
A failure before up stops the procedure; readiness failure leaves the container
for diagnosis. Stop retains the stopped container, image and named log volume.
Restart explicitly stops the service before preparing the new build; downtime
is expected. A failed restart may leave service stopped; no automatic rollback.
Logs default to JSONL, including when stopped (read-only volume reader with
no network and no image pull). Use .\logs.ps1 -Console for Docker console logs.
Only the current JSONL file is tailed, not rotated backups.

Machine-local configuration (optional, in the current PowerShell session):
  $env:AGENT_MODELS_DIR = 'D:\LLMAssets\models'
  $env:AGENT_DATA_DIR = 'D:\LLMAssets\data'
  $env:AGENT_HF_CACHE = 'D:\HF\hub'
  $env:AGENT_HOST_PORT = '8001'
Unset an override to use defaults, e.g. Remove-Item Env:AGENT_HOST_PORT.
Defaults: IBMTechSupport/models, IBMTechSupport/data, HF_HUB_CACHE obtained
from the project's venv, and port 8000. Relative overrides resolve from
IBMTechSupport. Cache and assets must already exist; no model downloads occur.
Status derives the actual published port from the running container.
No env override is required if the standard directory layout is used.

Safety and operational behavior:
- Localhost IPv4 port only, existing read-only asset mounts, offline HF mode,
  baseline optimize_reads=0, one agent container and original log volume.
- Restart policy on-failure:3 (at most three retries after nonzero exit).
  Does NOT restart simply because health becomes unhealthy and does NOT
  automatically start the service after Docker Desktop/Windows restarts.
- Stop does not remove containers or volumes. Never run down -v to retain logs.
- Do not use simultaneous start/stop/restart commands or multiple checkouts
  sharing the same Compose project on one Docker daemon.
- On a different PC, use its local Docker Desktop context; do not use remote
  Docker hosts. The scripts are for local administration, not remote deployment.
- Image tags are mutable; local dependency pins are regenerated from each venv.
  For exact reproducibility across PCs, align venv package versions, base-image
  digests, transitive package locks and model/data snapshots separately.
- Commit scripts/config/docs to Git. Do not commit generated build_context,
  .env.build, model weights, company data, caches or logs. Review generated
  requirements.lock.txt before committing; it reflects the current venv.
- No internet publication, service registration, credentials or external access
  configuration is added. The build can download public dependency packages.

Test status at creation:
13 Python unit tests passed using mocks/fixtures in Linux development sandbox.
PowerShell wrappers, actual Windows Docker Compose JSON, GPU preflight,
restart behavior, and company/home portability require execution on target PCs.
