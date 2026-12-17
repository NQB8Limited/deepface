# Presence Biometric Sidecar — FastAPI contract shim over serengil/deepface.
# Serves only the /v1/liveness-and-* endpoints behind X-Biometric-Secret auth;
# the upstream stock API surface (analyze/verify/represent) is not exposed.
FROM python:3.11-slim
LABEL org.opencontainers.image.source=https://github.com/NQB8Limited/deepface

# System libs required by opencv-python-headless / deepface.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /srv/deepface

# Model weights cache — mount a volume at DEEPFACE_HOME so the
# MiniFASNet/ArcFace/retinaface weights don't re-download per container.
ENV DEEPFACE_HOME=/opt/deepface
RUN mkdir -p /opt/deepface

COPY requirements.lock ./
# MiniFASNet anti-spoofing requires torch, an optional deepface extra that is
# not in the locked tree. CPU-only wheel from the PyTorch index keeps the image
# free of multi-GB CUDA dependencies. Pinned pre-2.6 because torch 2.6 flipped
# torch.load to weights_only=True, breaking legacy MiniFASNet checkpoints.
RUN pip install --no-cache-dir torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir -r requirements.lock

# Fail the build if any native wheel was compiled against an incompatible
# NumPy C-API — the production crash was a silent segfault at import time.
RUN python -c "import numpy, cv2, pandas, tensorflow, deepface, retinaface, torch; print('native import smoke OK')"

COPY app ./app
COPY tests ./tests

RUN python -c "import app.main; print('app import smoke OK')"

ENV PORT=8001
EXPOSE 8001

CMD uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8001} --workers 1
