# Installation

This guide covers how to install SLTK and its dependencies.

## Requirements

- Python 3.10 or higher
- pip package manager

## Basic Installation

### From PyPI

```bash
pip install signlangtk
```

### From Source

```bash
git clone https://github.com/ed-fish/Sign-Language-Toolkit.git
cd Sign-Language-Toolkit
pip install -e .
```

## Installation Options

SLTK supports optional dependencies for different use cases:

### Core Only (Minimal)

```bash
pip install signlangtk
```

This installs:

- Dataset loaders
- ELAN file support (read/write)
- Basic analysis tools
- CLI (`sltk` command)

### With Web Interface

```bash
pip install "signlangtk[api]"
```

Adds: FastAPI, uvicorn, pydantic, rate limiting.

### With Hand Extraction (WiLoR)

```bash
pip install "signlangtk[wilor]"
```

Adds: PyTorch, MANO hand model dependencies. Requires CUDA GPU.

### With Body Extraction (NLF)

```bash
pip install "signlangtk[nlf]"
```

Adds: PyTorch, SMPL-X body model.

### With Face Extraction (TEASER)

```bash
pip install "signlangtk[teaser]"
```

Adds: PyTorch, FLAME face model, YOLOv8 face detector.

### With Analysis Tools

```bash
pip install "signlangtk[analysis]"
```

Adds: scikit-learn, UMAP, HDBSCAN, albumentations.

### Full Installation

```bash
pip install "signlangtk[all]"
```

Installs everything except `rtmpose` and `smplfx` (which require mmcv, installed separately via `mim install mmcv mmdet`).

### Development Installation

```bash
pip install "signlangtk[dev]"
```

Adds: pytest, black, ruff, mypy.

## GPU Support

For GPU-accelerated pose extraction:

### CUDA (NVIDIA)

```bash
# Install PyTorch with CUDA first
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# Then install SLTK with extraction support
pip install "signlangtk[wilor,nlf,teaser]"
```

### ROCm (AMD)

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/rocm5.4.2
pip install "signlangtk[wilor,nlf,teaser]"
```

## Verify Installation

```python
import sltk

# Check version
print(f"SLTK version: {sltk.__version__}")

# Check available datasets
from sltk.data.datasets import list_datasets
print(f"Available datasets: {list_datasets()}")

# Test extraction (if installed)
try:
    from sltk.extraction.wilor import WiLoRExtractor
    print("WiLoR extraction: Available")
except ImportError:
    print("WiLoR extraction: Not installed (pip install signlangtk[wilor])")
```

## Model Weights

All model weights are **automatically downloaded** from HuggingFace Hub on first use and cached at `~/.cache/sltk/weights/`. No manual download needed.

Override the cache location with:
```bash
export SLTK_WEIGHTS_DIR=/path/to/weights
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

WiLoR models are downloaded automatically on first use. If you're behind a firewall, set an explicit path:

```python
from sltk.extraction.wilor import WiLoRExtractor, WiLoRConfig

config = WiLoRConfig(checkpoint_path="/path/to/wilor_final.ckpt")
with WiLoRExtractor(config) as ext:
    ext.load_model()
```

### Memory Issues with Large Videos

For processing large videos, reduce the batch size:

```python
from sltk.extraction.wilor import WiLoRExtractor, WiLoRConfig

config = WiLoRConfig(img_batch_size=32)  # default is 128
with WiLoRExtractor(config) as ext:
    ext.load_model()
    result = ext.extract_from_video("large_video.mp4")
```

## Next Steps

- [Quick Start Guide](quickstart.md) — Load your first dataset and extract poses
- [Configuration](configuration.md) — Configure SLTK settings
- [End-to-End Pipeline](../tutorials/full_pipeline.md) — Video to multi-tier ELAN
