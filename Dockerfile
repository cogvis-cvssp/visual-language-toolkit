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
COPY sltk ./sltk

# Copy built frontend into the package
COPY --from=frontend /app/sltk/api/static ./sltk/api/static

RUN pip install --no-cache-dir -e ".[api]"

# Create non-root user and ensure config dir is writable
RUN useradd --create-home --shell /bin/bash sltk \
    && mkdir -p /home/sltk/.sltk \
    && chown -R sltk:sltk /home/sltk/.sltk

USER sltk

ENV SLTK_ALLOWED_PATHS="/data,/home,/tmp"

EXPOSE 8000
CMD ["uvicorn", "sltk.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
