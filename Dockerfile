# Build with: docker build -t sixeyes-9b51-webapp .
# Uses a CUDA devel image so nvcc is present for SixEyes_9B5.1.py's inline CUDA C++ extension.
FROM runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PORT=8000 \
    HOST=0.0.0.0 \
    USE_WORKSPACE_VENV=0 \
    USE_HUB_KERNELS=0 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

WORKDIR /app

# Install web + Hugging Face + Transformers (>=5.2 for Qwen3.5) dependencies
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r /app/requirements.txt && \
    (pip install --no-cache-dir flash-linear-attention || true) && \
    (pip install --no-cache-dir --no-build-isolation causal-conv1d || true)

COPY . /app
RUN chmod +x /app/scripts/start_runpod.sh /app/scripts/hash_password.py

EXPOSE 8000

CMD ["/app/scripts/start_runpod.sh"]
