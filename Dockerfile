# =============================================================================
# Stage 1: Build frontend
# =============================================================================
FROM node:20-slim AS frontend

WORKDIR /app/frontend
COPY frontend/package*.json ./
RUN npm ci
COPY frontend/ .
RUN npm run build

# =============================================================================
# Stage 2: Python runtime
# =============================================================================
FROM python:3.11-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Copy source and install
COPY pyproject.toml .
COPY vltk ./vltk

# Copy built frontend into the package
COPY --from=frontend /app/frontend/dist ./vltk/api/static

RUN pip install --no-cache-dir -e ".[api]"

# Create non-root user and ensure config dir is writable
RUN useradd --create-home --shell /bin/bash vltk \
    && mkdir -p /home/vltk/.vltk \
    && chown -R vltk:vltk /home/vltk/.vltk

USER vltk

ENV VLTK_ALLOWED_PATHS="/data,/home,/tmp"

EXPOSE 8000
CMD ["uvicorn", "vltk.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
