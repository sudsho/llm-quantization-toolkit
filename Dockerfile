# CUDA 12.1 + PyTorch 2.5 + transformers 4.50 + vLLM 0.6.6
FROM nvidia/cuda:12.1.1-cudnn8-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HUB_DISABLE_TELEMETRY=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.11 python3-pip python3.11-venv python3.11-dev \
        git curl ca-certificates build-essential \
    && rm -rf /var/lib/apt/lists/*

RUN ln -sf /usr/bin/python3.11 /usr/local/bin/python && \
    ln -sf /usr/bin/python3.11 /usr/local/bin/python3 && \
    python -m pip install --upgrade pip wheel setuptools

WORKDIR /workspace

COPY requirements.txt ./
RUN pip install --extra-index-url https://download.pytorch.org/whl/cu121 \
        torch==2.5.1 && \
    pip install -r requirements.txt

COPY pyproject.toml Makefile ./
COPY src/ src/
COPY configs/ configs/
COPY scripts/ scripts/
COPY tests/ tests/

RUN python -m py_compile src/*.py src/quantize/*.py src/serve/*.py

ENV PYTHONPATH=/workspace
CMD ["bash"]
