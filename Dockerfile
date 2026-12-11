# syntax=docker/dockerfile:1
# CPU serving image for the fake-news classifier (see docs/decisions/001 and 003).
#
#   docker build -t fakenews-api .                      # bakes outputs/merged/v3 (from poe merge)
#   docker build --build-arg MODEL_FROM=hub --build-arg HF_MODEL_REPO=<user>/<repo> \
#     --build-arg HF_MODEL_REVISION=<commit> -t fakenews-api .  # downloads it from the HF Hub
#   docker run --rm -p 8000:8000 fakenews-api
#   uv run poe smoke-api                                # checks a running server end to end
#
# The model is baked in either way, so one image tag = one code + model pair. MODEL_FROM=local
# (default) needs the merged model folder; MODEL_FROM=hub needs only Docker, once the weights
# are published to a Hugging Face model repo (not done yet).
#
# The image holds only the inference stack: CPU torch + transformers + FastAPI, pinned by
# uv.lock. No CUDA, peft, bitsandbytes, MLflow or scikit-learn.

ARG PYTHON_VERSION=3.12
ARG MODEL_FROM=local

# ---------------------------------------------------------------- model: from the Hub or a folder
FROM python:${PYTHON_VERSION}-slim-bookworm AS model-hub
ARG HF_MODEL_REPO
# Pinned to a commit of the model repo, so a rebuild can never pick up different weights.
ARG HF_MODEL_REVISION
RUN test -n "${HF_MODEL_REPO}" && test -n "${HF_MODEL_REVISION}" \
    || { echo "MODEL_FROM=hub needs HF_MODEL_REPO and HF_MODEL_REVISION" >&2; exit 1; }
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install huggingface_hub==2.6.0 \
    && python -c "from huggingface_hub import snapshot_download; snapshot_download('${HF_MODEL_REPO}', revision='${HF_MODEL_REVISION}', local_dir='/model', allow_patterns=['*.json', '*.safetensors', '*.jinja'])" \
    && rm -rf /model/.cache

FROM scratch AS model-local
ARG MODEL_DIR=outputs/merged/v3
COPY ${MODEL_DIR} /model

FROM model-${MODEL_FROM} AS model

# ---------------------------------------------------------------- build: virtualenv
FROM python:${PYTHON_VERSION}-slim-bookworm AS build
COPY --from=ghcr.io/astral-sh/uv:0.13 /uv /bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/opt/venv

WORKDIR /src

# Dependencies first: this layer is reused until pyproject.toml or uv.lock change.
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    uv sync --locked --no-default-groups --group serve --no-install-project

# Then the package itself, installed as a regular (non-editable) wheel.
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-default-groups --group serve --no-editable

# ---------------------------------------------------------------- runtime
FROM python:${PYTHON_VERSION}-slim-bookworm AS runtime

# Security fixes Debian has published since the base image was built (CI scans with Trivy and
# fails on any fixable HIGH or CRITICAL vulnerability).
RUN apt-get update \
    && apt-get upgrade -y --no-install-recommends \
    && rm -rf /var/lib/apt/lists/*

RUN useradd --create-home --uid 1000 app \
    && install -d -o app -g app /home/app/data   # prediction log (FAKENEWS_PREDICTION_DB), off by default
WORKDIR /home/app

# The model (2 GB for v3; 3 GB for v4) changes less often than the code, so its layer comes first.
COPY --from=model --chown=app:app /model /model
COPY --from=build --chown=app:app /opt/venv /opt/venv

ENV PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    FAKENEWS_MODEL_SOURCE=/model \
    FAKENEWS_DEVICE=cpu \
    FAKENEWS_TORCH_THREADS=2 \
    PORT=8000

USER app
EXPOSE 8000

# Loading 3 GB of weights takes ~10-30 s; don't count failures during that window.
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/health', timeout=4)"

# exec: uvicorn becomes PID 1 and receives SIGTERM directly for a clean shutdown.
# (sh -c so $PORT expands; hosts such as Hugging Face Spaces set their own port.)
CMD ["sh", "-c", "exec uvicorn fakenews.api.app:create_app --factory --host 0.0.0.0 --port \"$PORT\""]
