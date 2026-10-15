# =============================================================================
# SLTK command-line toolkit image
# =============================================================================
FROM python:3.11-slim

WORKDIR /app

# Install system dependencies (ffmpeg for video I/O, libgl for OpenCV, and a C
# compiler for Triton: recent torch builds a small C helper the first time a Triton
# kernel runs, e.g. in NLF inference, and fails without gcc)
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    gcc \
    libc6-dev \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Copy source and install the package
COPY pyproject.toml .
COPY sltk ./sltk

# Install with extras so the advertised CLI commands (extract/pipeline/segment/
# nms/spot) actually run: torch (wilor/nlf), mediapipe (teaser), and
# opencv-python (vis) live only in optional extras. The vis extra also
# justifies the libgl1/libglib2.0-0 apt deps installed above for OpenCV.
RUN pip install --no-cache-dir -e ".[wilor,nlf,teaser,vis]"

# Create non-root user and ensure config dir is writable
RUN useradd --create-home --shell /bin/bash sltk \
    && mkdir -p /home/sltk/.sltk \
    && chown -R sltk:sltk /home/sltk/.sltk

USER sltk

ENTRYPOINT ["sltk"]
CMD ["--help"]
