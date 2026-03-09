# Installation

This guide covers how to install SLTK and its dependencies.

## Requirements

- Python 3.9 or higher
- pip or conda package manager

## Basic Installation

### From PyPI (Recommended)

```bash
pip install sltk
```

### From Source

```bash
git clone https://github.com/YOUR-ORG/sltk.git  # TODO: Update when published
cd sltk
pip install -e .
```

## Installation Options

SLTK supports optional dependencies for different use cases:

### Core Only (Minimal)

```bash
pip install sltk
```

This installs:

- Dataset loaders
- ELAN file support
- Basic analysis tools

### With Pose Extraction

```bash
pip install sltk[extraction]
```

Adds:

- MediaPipe for 2D pose estimation
- WiLoR for 3D hand reconstruction
- NLF for full-body SMPL-X

### With ML Tools

```bash
pip install sltk[ml]
```

Adds:

- PyTorch support
- Training utilities
- Evaluation metrics

### Full Installation

```bash
pip install sltk[all]
```

Installs all optional dependencies.

### Development Installation

```bash
pip install sltk[dev]
```

Adds:

- pytest for testing
- black, ruff for linting
- mkdocs for documentation

## GPU Support

For GPU-accelerated pose extraction:

### CUDA (NVIDIA)

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install sltk[extraction]
```

### ROCm (AMD)

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/rocm5.4.2
pip install sltk[extraction]
```

## Verify Installation

```python
import sltk

# Check version
print(f"SLTK version: {sltk.__version__}")

# Check available modules
from sltk.data.datasets import list_datasets
print(f"Available datasets: {list_datasets()}")

# Test extraction (if installed)
try:
    from sltk.extraction import MediaPipeExtractor
    print("MediaPipe extraction: Available")
except ImportError:
    print("MediaPipe extraction: Not installed")
```

**Expected output:**
```
SLTK version: 0.1.0
Available datasets: ['wlasl', 'asl_citizen', 'how2sign', 'bslcp', 'bobsl', 'phoenix', 'csl_daily', 'ytsl', 'asldict']
MediaPipe extraction: Available
```

## Troubleshooting

### MediaPipe Installation Issues

On some systems, MediaPipe may require additional dependencies:

```bash
# Ubuntu/Debian
sudo apt-get install libgl1-mesa-glx

# macOS
brew install opencv
```

### WiLoR Model Downloads

WiLoR models are downloaded automatically on first use. If you're behind a firewall:

```python
from sltk.extraction import WiLoRExtractor

# Set custom model path
extractor = WiLoRExtractor(model_path="/path/to/models")
```

### Memory Issues with Large Videos

For processing large videos:

```python
from sltk.extraction import MediaPipeExtractor

# Process in batches
extractor = MediaPipeExtractor(batch_size=32)
```

## Next Steps

- [Quick Start Guide](quickstart.md) - Load your first dataset
- [Configuration](configuration.md) - Configure SLTK settings
