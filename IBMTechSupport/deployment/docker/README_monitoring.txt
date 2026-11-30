Stage 7-4 - Local Serving Observability
========================================

Files to add or replace (extract at repository root):
  IBMTechSupport/scripts/agent/monitoring.py (new)
  IBMTechSupport/scripts/agent/test_monitoring.py (new)
  IBMTechSupport/scripts/agent/serve_agent.py (replace Stage 6-5 baseline)
  IBMTechSupport/deployment/docker/Dockerfile (replace)
  IBMTechSupport/deployment/docker/compose.yaml (replace)
  IBMTechSupport/deployment/docker/README_monitoring.txt (new)
Keep your Windows as_posix() fix in test_prepare_docker.py; this package does not overwrite it.
Agent/RAG inference code and UI are unchanged.

PowerShell, starting in repository root with original venv active:
  $env:PYTHONPATH = (Resolve-Path .\IBMTechSupport\scripts).Path
  python -m unittest agent.test_monitoring agent.test_serve_agent agent.test_chat_ui agent.test_serving_optimization -v
  cd .\IBMTechSupport\deployment\docker
  python .\prepare_docker.py
  $env:AGENT_HF_CACHE = (python -c "from huggingface_hub.constants import HF_HUB_CACHE; print(HF_HUB_CACHE)").Trim()
  docker compose --env-file .env.build config --quiet
  docker compose --env-file .env.build build
  docker compose --env-file .env.build up -d --no-build
  docker compose --env-file .env.build ps
  Invoke-RestMethod http://127.0.0.1:8000/health
  Invoke-RestMethod http://127.0.0.1:8000/metrics | ConvertTo-Json -Depth 8
  # Browser: http://127.0.0.1:8000/chat, ask Does StoredIQ support TLS 1.2?
  # Or direct POST, independently of browser:
  Invoke-RestMethod -Uri http://127.0.0.1:8000/ask -Method Post -ContentType 'application/json' -Body '{"question":"Does StoredIQ support TLS 1.2?"}'
  Invoke-RestMethod http://127.0.0.1:8000/metrics | ConvertTo-Json -Depth 8
  docker compose --env-file .env.build exec -T agent cat /var/log/ibm-agent/agent.jsonl
  docker compose --env-file .env.build down

Expected checks (not yet verified on user's Docker):
  ready, optimize_reads false, logs open, log_errors_total 0.
  requests_total grows once per completed question (including SSE), not health polling.
  Request log and response share request_id for admitted requests and route-level rejections.
  GPU telemetry may report unavailable or null on WSL2, depending on NVIDIA utility support.
  Log file persists across `down` and subsequent `up`; never use `down -v` to keep it.
  Original image ibm-techsupport-agent:stage7 remains; new tag :stage7-monitoring.
  Both versions use port 8000; do not run both simultaneously.
  For non-Docker, set AGENT_LOG_DIR to an existing or creatable directory and run the
  usual single-worker serve_chat command. Without AGENT_LOG_DIR monitoring is disabled.

Definitions / limitations:
  /metrics is JSON, not Prometheus exposition. It is only exposed on localhost under Compose.
  requests_total counts terminal results from /ask and /ask/stream, including input validation,
  admissions rejected before execution and normal refusals; excludes in-flight requests,
  health/metrics/UI, and raw HTTP failures outside these routes. It is not answer accuracy.
  status_counts uses logical terminal status for SSE, not the stream's initial HTTP 200.
  validation errors have no original request ID and no measured latency; generated ID is log-only.
  normal_termination_pct includes answered and normal model refusals, over all terminal requests.
  server_error_pct is logical status >=500 / terminal requests. 4xx counted separately.
  Latency P50/P95 use nearest rank over last 1000 measured terminal requests (including
  route-level rejections). Nonexecuted requests may have 0 queue/execution times.
  Request timings exclude response delivery and telemetry write itself.
  requests_per_second_since_start includes startup and idle time, not load-test throughput.
  Metrics counters/latency reset on server restart; JSONL persists in Compose named volume.
  5 MiB rotation + 3 backups (approx. 20 MiB maximum total); GPU samples every 5s plus sample time.
  The Docker console log also uses bounded local-driver storage.
  GPU metrics are whole-device values; unsupported nvidia-smi fields are null, not zero.
  GPU collection runs off the event loop without creating a CUDA context in API process.
  JSONL does not log questions, answers, prompts, evidence or full exception messages.
  Existing application/console logs are separate; do not assume all existing logs are sanitized.
  File logging is synchronous small-record I/O on the API event loop, not benchmarked.
  If log writes fail, inference remains available and log_errors_total increases.
  No remote monitoring, auth, alerting, or long-term dashboard added; local-only deployment.

Verification performed in development sandbox (no CUDA): 41 tests passed:
  6 new monitoring tests and 35 existing serving/UI/optimization tests using fake backend.
  Actual GPU sampling, named-volume persistence, Docker rebuild, performance overhead and
  long-duration monitoring are pending user environment verification.
