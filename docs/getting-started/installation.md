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

Adds: PyTorch, FLAME face model, MediaPipe face detection, timm.

### With Evaluation Metrics

```bash
# Lightweight text metrics (sacrebleu, rouge-score) — no model downloads
pip install "signlangtk[metrics]"

# Neural metrics (BLEURT, BERTScore) — requires model downloads
pip install "signlangtk[metrics-neural]"

# Video quality metrics (SSIM, PSNR, FID)
pip install "signlangtk[metrics-video]"
```

Pose production metrics (MPJPE, PA-MPJPE, PCK, etc.) use only numpy/scipy and need no extra install.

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

### Verify GPU Setup

If you plan to use GPU-accelerated extractors (WiLoR, NLF, TEASER, RTMPose):

```python
import torch
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"GPU: {torch.cuda.get_device_name(0)}")
print(f"VRAM: {torch.cuda.get_device_properties(0).total_mem / 1e9:.1f} GB")
```

!!! warning "Minimum VRAM"
    | Extractor | Min VRAM | Default batch size |
    |-----------|----------|--------------------|
    | WiLoR | ~4 GB | `img_batch_size=128` |
    | NLF | ~3 GB | `img_batch_size=64` |
    | TEASER | ~2 GB | `img_batch_size=32` |
    | RTMPose | ~2 GB | `img_batch_size=32` |

    If you get CUDA out-of-memory errors, reduce `img_batch_size` in the
    extractor's config (e.g., `WiLoRConfig(img_batch_size=32)`).

## Model Weights

Model weights are downloaded from [HuggingFace Hub](https://huggingface.co/fiskenai/vltk) on first use and cached at `~/.cache/sltk/weights/`. SLTK will **prompt for confirmation** before downloading, showing the model size and cache location.

| Model | Approx. Size | Cache Path |
|-------|-------------|------------|
| WiLoR (hands) | ~2.5 GB | `~/.cache/sltk/weights/wilor/` |
| NLF (body) | ~540 MB | `~/.cache/sltk/weights/nlf/` |
| SignRep (embedding) | ~350 MB | `~/.cache/sltk/weights/signrep/` |
| Segmenter | ~180 MB | `~/.cache/sltk/weights/segmentor/` |

!!! tip "Offline / Air-gapped machines"
    Download weights once on a connected machine with `SLTK_AUTO_DOWNLOAD=1`,
    then copy `~/.cache/sltk/weights/` to the target machine.  Or point
    `SLTK_WEIGHTS_DIR` to a shared network location.

To skip the confirmation prompt (e.g., in scripts or CI):
```bash
export SLTK_AUTO_DOWNLOAD=1
```

Override the cache location:
```bash
export SLTK_WEIGHTS_DIR=/path/to/weights
```

Or point to individual model weights directly:
```bash
export SLTK_WILOR_CHECKPOINT=/path/to/wilor_final.ckpt
export SLTK_NLF_MODEL=/path/to/nlf_model.torchscript
export SLTK_SIGNREP_CHECKPOINT=/path/to/signrep.pt
export SLTK_SEGMENTOR_V2_CHECKPOINT=/path/to/segmentor.ckpt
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

WiLoR models (~2.5 GB) are downloaded with user confirmation on first use. If you're behind a firewall or prefer to manage weights manually:

```bash
# Option 1: Set env var to skip the download prompt
export SLTK_WILOR_CHECKPOINT=/path/to/wilor_final.ckpt

# Option 2: Set in Python
```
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
