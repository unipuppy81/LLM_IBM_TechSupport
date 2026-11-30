FROM python:3.12-slim
ARG AGENT_TORCH_VERSION
ARG AGENT_TORCH_INDEX
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app/IBMTechSupport/scripts HF_HOME=/tmp/huggingface \
    HF_HUB_CACHE=/assets/hf-hub HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY requirements.lock.txt /tmp/requirements.lock.txt
RUN python -m pip install --no-cache-dir --index-url "$AGENT_TORCH_INDEX" "torch==$AGENT_TORCH_VERSION" \
    && python -m pip install --no-cache-dir -r /tmp/requirements.lock.txt \
    && python -m pip check \
    && python -c "import torch; assert torch.version.cuda, 'CUDA-enabled torch required'; print(torch.__version__, torch.version.cuda)"
WORKDIR /app/IBMTechSupport
COPY build_context/scripts/ ./scripts/
COPY build_context/configs/ ./configs/
COPY preflight.py /opt/deployment/preflight.py
RUN groupadd -g 10001 agent && useradd -m -u 10001 -g 10001 agent \
    && mkdir -p /app/IBMTechSupport/models /app/IBMTechSupport/data /assets/hf-hub /var/log/ibm-agent \
    && chown -R agent:agent /app/IBMTechSupport /assets /var/log/ibm-agent
USER agent
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "agent.serve_chat:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
