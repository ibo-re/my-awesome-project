# syntax=docker/dockerfile:1.4
# ↑ Enable BuildKit features for cache mounts

# Build stage - Use Python 3.11 to match distroless
FROM python:3.11-slim-bookworm AS build
WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc g++ git && rm -rf /var/lib/apt/lists/*

COPY backend/requirements.cpu.txt .

# Use cache mount for pip - dramatically speeds up rebuilds
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --upgrade pip setuptools wheel

# CPU-only torch with cache mount (~800MB cached!)
# Using PyTorch 2.5.1 to satisfy transformers>=4.40.0 requirement
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --prefer-binary \
    torch==2.5.1+cpu torchvision==0.20.1+cpu \
    --index-url https://download.pytorch.org/whl/cpu

# Install other dependencies with cache mount
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --prefer-binary -r requirements.cpu.txt

# ─────────────────────── FINAL STAGE (pure distroless) ───────────────────────
# Production (no shell): 
#FROM gcr.io/distroless/python3-debian12:nonroot
# Debug (has busybox shell): gcr.io/distroless/python3-debian12:debug
FROM gcr.io/distroless/python3-debian12:debug

WORKDIR /app

# 1. Python packages (cached - rarely changes)
# Note: Distroless uses dist-packages (Debian convention), but we install to site-packages
# So we copy site-packages → dist-packages to match what distroless Python expects
COPY --from=build /usr/local/lib/python3.11/site-packages /usr/local/lib/python3.11/dist-packages
COPY --from=build /usr/local/bin /usr/local/bin

# 2. Runtime C libraries (cached - rarely changes)
COPY --from=build /usr/lib/x86_64-linux-gnu/libpq.so*           /usr/lib/x86_64-linux-gnu/
COPY --from=build /usr/lib/x86_64-linux-gnu/libgssapi_krb5.so*  /usr/lib/x86_64-linux-gnu/
COPY --from=build /usr/lib/x86_64-linux-gnu/libkrb5.so*         /usr/lib/x86_64-linux-gnu/
COPY --from=build /usr/lib/x86_64-linux-gnu/libk5crypto.so*     /usr/lib/x86_64-linux-gnu/
COPY --from=build /usr/lib/x86_64-linux-gnu/libcom_err.so*      /usr/lib/x86_64-linux-gnu/
COPY --from=build /usr/lib/x86_64-linux-gnu/libkrb5support.so*  /usr/lib/x86_64-linux-gnu/

# 3. Application code - selective copy
COPY backend/ /app/backend/
COPY agents/ /app/agents/
COPY database/ /app/database/
COPY preprocessing/ /app/preprocessing/
COPY models/ /app/models/

ENV PYTHONPATH=/app PYTHONUNBUFFERED=1
WORKDIR /app/backend
EXPOSE 8000

# Use Python entrypoint (distroless Python is at /usr/bin/python3.11)
CMD ["/usr/bin/python3.11", "/app/backend/entrypoint.py"]