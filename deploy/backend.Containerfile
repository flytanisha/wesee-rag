# Backend image: FastAPI + Docling (PDF parsing) + sentence-transformers, CPU only, works offline.
# Build from the repo root (scripts/package.sh does this):
#   podman build --platform linux/amd64 -f deploy/backend.Containerfile -t wesee-rag-backend:<version> .
#
# Not inside the image: .env / credentials, the embedding model (mounted from the site's disk at
# /models/embedding), documents (mounted at /app/documents).

FROM docker.io/library/python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/opt/hf \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    DO_NOT_TRACK=1 \
    EMBED_MODEL_ID=/models/embedding \
    EMBED_DEVICE=cpu \
    OMP_NUM_THREADS=4

WORKDIR /app

# Python packages pinned by uv.lock (requirements.txt), installed exactly as listed (--no-deps):
#  - pip would otherwise re-add RapidOCR (Chinese-origin PaddleOCR models), which uv.lock excludes;
#  - CPU-only PyTorch: the NVIDIA/CUDA packages are dropped, torch / torchvision come from the CPU index.
COPY requirements.txt /tmp/requirements.txt
RUN grep -vE '^(nvidia-|cuda-|triton)' /tmp/requirements.txt > /tmp/req-cpu.txt \
 && pip install --no-deps \
                --index-url https://download.pytorch.org/whl/cpu \
                --extra-index-url https://pypi.org/simple \
                -r /tmp/req-cpu.txt \
 && if pip show rapidocr >/dev/null 2>&1; then echo "rapidocr must not be installed" >&2; exit 1; fi \
 && python -c "import torch, cv2, docling; print('torch', torch.__version__)" \
 && rm -f /tmp/requirements.txt /tmp/req-cpu.txt

# Docling layout + table-structure models (IBM, from the local Hugging Face cache; staged by package.sh)
COPY deploy/.build/hf /opt/hf

COPY app/ app/
COPY scripts/ scripts/

# Non-root; group 0 + group-writable so it also runs under OpenShift's random UID.
# Only /app's writable folders are changed: re-permissioning /opt/hf would store the models twice.
RUN mkdir -p data/cache reports logs documents /models/embedding \
 && useradd -u 1001 -g 0 -M -d /app wesee \
 && chgrp -R 0 data reports logs documents && chmod -R g=u data reports logs documents \
 && chmod -R a+rX /app

USER 1001
EXPOSE 8000
CMD ["uvicorn", "app.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
