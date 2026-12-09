# umbra web UI as a public demo (Hugging Face Docker Space, CPU Basic: 2 vCPU, 16 GB).
# Build context: the folder made by deploy/hf-space/stage.py.

# --- build the one dependency without a Linux wheel on PyPI (ttvfast, a small C library)
FROM python:3.12-slim AS wheels
RUN apt-get update && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*
RUN pip wheel --no-cache-dir --no-deps --wheel-dir /wheels "ttvfast==0.3.0"

# --- runtime
FROM python:3.12-slim
ARG UMBRA_VERSION=0.2.0
ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    MPLBACKEND=Agg \
    UMBRA_DEMO=1

# CPU-only PyTorch (~200 MB instead of several GB of CUDA libraries), as in pyproject.toml.
RUN pip install --index-url https://download.pytorch.org/whl/cpu "torch==2.15.0"
COPY --from=wheels /wheels /tmp/wheels
RUN pip install /tmp/wheels/ttvfast-*.whl
# umbra itself: a wheel staged with `stage.py --wheel` if present, else the PyPI release.
COPY wheels/ /tmp/umbra-wheels/
RUN set -e; whl=$(ls /tmp/umbra-wheels/*.whl 2>/dev/null | head -n 1); \
    if [ -n "$whl" ]; then spec="$whl"; else spec="umbra-ttv==${UMBRA_VERSION}"; fi; \
    pip install "${spec}[ml,ui,fast]" && rm -rf /tmp/umbra-wheels /tmp/wheels

# Spaces run the container as uid 1000.
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH
WORKDIR $HOME/app
# configs/, examples/data/, models/, demo/examples/ and the archive cache (data/raw/cache)
COPY --chown=user . $HOME/app

EXPOSE 7860
CMD ["umbra", "ui", "--headless", "--address", "0.0.0.0", "--port", "7860"]
