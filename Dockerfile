# VLTK API Dockerfile
FROM python:3.11-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Copy project files
COPY pyproject.toml .
COPY vltk ./vltk

# Install Python dependencies
RUN pip install --no-cache-dir -e ".[api]"

# Create non-root user for security
RUN useradd --create-home --shell /bin/bash vltk
USER vltk

# Run API server
EXPOSE 8000
CMD ["uvicorn", "vltk.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
