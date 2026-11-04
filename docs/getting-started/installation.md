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
- CLI (`sltk` command)

### With Hand Extraction (WiLoR)

```bash
pip install "signlangtk[wilor]"
```

Adds: PyTorch, MANO hand model dependencies. Runs on CPU, CUDA or MPS (a GPU is much faster).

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

### With Index Detection (IPN)

```bash
pip install "signlangtk[indexing]"
```

Adds: PyTorch (**>= 2.9**), safetensors. Classifies sign segments as index
(pointing) or lexical. Also needs NLF body and WiLoR hand poses, so install
`[nlf]` and `[wilor]` too if you extract them yourself. See the
[Index Detection tutorial](../tutorials/indexing.md).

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

### With Embedding Model Support

```bash
pip install "signlangtk[analysis]"
```

Adds: scikit-learn, albumentations (required by the SignRep embedding model).

### With SignMatch Dictionary Matching

```bash
pip install "signlangtk[signmatch]"
```

Adds: torch, timm, albumentations and OpenCV for
[SignMatch](../tutorials/signmatch.md).

### Full Installation

```bash
pip install "signlangtk[all]"
```

Installs everything except `rtmpose` and `smplfx` (which require mmcv, installed separately via `mim install mmcv mmdet`). Note that the `rtmpose` backend is currently experimental and not registered — see the [Extraction API](../api/extraction.md#rtmpose-extractor).

### Development Installation

```bash
pip install "signlangtk[dev]"
```

Adds: pytest, black, ruff, mypy.

## Platform-Specific Setup

### Linux (with NVIDIA GPU)

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install "signlangtk[all]"
```

Extraction commands auto-detect the GPU — no `--device` flag needed.

### macOS (Intel or Apple Silicon)

```bash
pip install "signlangtk[all]"
```

PyTorch installs CPU-only on macOS by default. Extraction backends (WiLoR, NLF, TEASER) will run on CPU, which is slower but functional.

Apple Silicon MPS acceleration is experimental. To try it:

```bash
export SLTK_ENABLE_MPS=1
```

### Windows

```bash
pip install "signlangtk[all]"
```

If `sltk` is not recognized after install, the Scripts directory isn't on your PATH.
You can always use `python -m sltk` instead:

```powershell
python -m sltk --help
python -m sltk pipeline video.mp4
```

For a smaller download (CPU-only PyTorch, no CUDA):

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install "signlangtk[all]"
```

If you have an NVIDIA GPU, install the CUDA version of PyTorch first:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install "signlangtk[all]"
```

### ROCm (AMD GPU, Linux only)

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/rocm5.4.2
pip install "signlangtk[all]"
```

### External Dependencies

**ffmpeg** is required for video overlay generation and H.264 re-encoding:

- **macOS**: `brew install ffmpeg`
- **Windows**: `winget install ffmpeg` or download from [ffmpeg.org](https://ffmpeg.org/download.html)
- **Linux**: `apt install ffmpeg` (Debian/Ubuntu) or equivalent

SLTK will skip overlay encoding gracefully if ffmpeg is not found.

## GPU Support

### Device Auto-Detection

SLTK auto-detects the best available device:

1. **CUDA** (NVIDIA GPU) — used when available
2. **MPS** (Apple Silicon) — used only if `SLTK_ENABLE_MPS=1` is set
3. **CPU** — fallback on all platforms

You can override the device for any command:

```bash
sltk extract wilor video.mp4 --device cpu       # Force CPU
sltk extract wilor video.mp4 --device cuda:1     # Specific GPU
sltk pipeline video.mp4 --device cpu             # Full pipeline on CPU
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

If you plan to use the GPU-accelerated extractors (WiLoR, NLF, TEASER):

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

    If you get CUDA out-of-memory errors, reduce `img_batch_size` in the
    extractor's config (e.g., `WiLoRConfig(img_batch_size=32)`).

## Model Weights

Model weights are downloaded from [HuggingFace Hub](https://huggingface.co/cogvis-cvssp/vltk) on first use and cached at `~/.cache/sltk/weights/`. SLTK will **prompt for confirmation** before downloading, showing the model size and cache location.

| Model | Approx. Size | Cache Path |
|-------|-------------|------------|
| WiLoR (hands) | ~2.5 GB | `~/.cache/sltk/weights/wilor/` |
| NLF (body) | ~540 MB | `~/.cache/sltk/weights/nlf/` |
| SignRep (embedding) | ~350 MB | `~/.cache/sltk/weights/signrep/` |
| SignMatch (dictionary matching) | ~250 MB | `~/.cache/sltk/weights/signmatch/` |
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
export SLTK_SIGNMATCH_CHECKPOINT=/path/to/signmatch_rgb_v1.pt
export SLTK_SEGMENTOR_V2_CHECKPOINT=/path/to/segmentor.ckpt
```

### MANO and SMPL-X Models (License-Gated)

The MANO hand model and SMPL-X body model have their own license terms and **cannot be auto-downloaded**. You must register on their respective websites and download the files manually.

#### MANO (required for WiLoR hand extraction)

1. Register and download from **[mano.is.tue.mpg.de](https://mano.is.tue.mpg.de)**
2. Obtain: `MANO_LEFT.pkl`, `MANO_RIGHT.pkl`, `mano_mean_params.npz`
3. Either drop the files in the default location (no env var needed):

```
~/.cache/sltk/weights/wilor/mano_data/
├── MANO_LEFT.pkl
├── MANO_RIGHT.pkl
└── mano_mean_params.npz
```

Or point to a custom directory:

```bash
export SLTK_MANO_DIR=/path/to/mano_data/
```

#### SMPL-X (required for NLF body extraction)

1. Register and download from **[smpl-x.is.tue.mpg.de](https://smpl-x.is.tue.mpg.de)**
2. Obtain: `SMPLX_NEUTRAL.npz`
3. Either place it in the default location (no env var needed):

```
~/.cache/sltk/weights/nlf/SMPLX_NEUTRAL.npz
```

Or set the path to a custom location:

```bash
export SLTK_SMPLX_MODEL=/path/to/SMPLX_NEUTRAL.npz
# or equivalently:
export SLTK_NLF_SMPLX=/path/to/SMPLX_NEUTRAL.npz
```

#### FLAME (required for TEASER face extraction)

1. Register and download from **[flame.is.tue.mpg.de](https://flame.is.tue.mpg.de)**
2. Obtain the FLAME 2020 model archive. Extract into a directory that contains:

```
<flame_assets_dir>/
├── FLAME2020/
│   └── generic_model.pkl     # FLAME 2020 generic model
├── landmark_embedding.npy    # 68-point landmark embedding
├── mediapipe_landmark_embedding.npz
├── l_eyelid.npy              # left eyelid blend shapes
└── r_eyelid.npy              # right eyelid blend shapes
```

3. Either place the directory at the default cache path:

```
~/.cache/sltk/weights/teaser/flame_assets/
```

Or point to a custom location:

```bash
export SLTK_FLAME_ASSETS_DIR=/path/to/flame_assets/
```

If the FLAME files cannot be found, TEASER extraction will raise `FileNotFoundError` with the expected path.

---

### EHM Whole-Body Mesh (SMPL-X + MANO + FLAME asset directories)

The EHM module (`EHMExtractor`, `get_ehm_keypoints`, EHM mesh rendering in NB07)
fuses body, hand, and face models into a single seamless mesh.  It requires **all
three** model asset directories, each containing multiple files.

#### SMPL-X assets directory (`SLTK_SMPLX_ASSETS_DIR`)

This is a single directory holding SMPL-X *and* FLAME model files co-located
(required by the EHM SMPLX class):

```
<smplx_assets_dir>/
├── SMPLX_NEUTRAL_2020.npz       # SMPL-X neutral model (2020 release)
├── flame_generic_model.pkl      # FLAME generic model (for head substitution)
├── SMPL-X__FLAME_vertex_ids.npy # SMPL-X → FLAME vertex correspondence
├── MANO_SMPLX_vertex_ids.pkl    # SMPL-X → MANO vertex correspondence
├── smplx_extra_joints.yaml      # extra joint definitions
├── SMPLX_to_J14.pkl             # J14 joint regressor (optional)
├── mediapipe_landmark_embedding.npz
├── 203_landmark_embeding.npz    # optional
├── flame_l_eyelid.npy           # optional
├── flame_r_eyelid.npy           # optional
└── selected_lowerhead.npy       # optional
```

These files come from the **SMPL-X** download page at
[smpl-x.is.tue.mpg.de](https://smpl-x.is.tue.mpg.de) (the `SMPL-X Models`
archive) and supplementary FLAME files from [flame.is.tue.mpg.de](https://flame.is.tue.mpg.de).

Default cache location (no env var needed if files are present):

```
~/.cache/sltk/weights/nlf/
```

Or point to a custom directory:

```bash
export SLTK_SMPLX_ASSETS_DIR=/path/to/smplx_assets/
```

#### FLAME assets directory (`SLTK_FLAME_ASSETS_DIR`)

```
<flame_assets_dir>/
├── FLAME2020/
│   └── generic_model.pkl
├── landmark_embedding.npy
├── mediapipe_landmark_embedding.npz
├── l_eyelid.npy
├── r_eyelid.npy
├── 203_landmark_embeding.npz   # optional
└── selected_lowerhead.npy      # optional
```

Default cache location:

```
~/.cache/sltk/weights/teaser/flame_assets/
```

Or:

```bash
export SLTK_FLAME_ASSETS_DIR=/path/to/flame_assets/
# Falls back to SLTK_SMPLX_ASSETS_DIR when unset (use if files are co-located)
```

#### MANO assets directory (`SLTK_MANO_DIR`)

Same as the WiLoR MANO setup above — reused automatically by EHM.

#### Verify EHM asset resolution

```python
from sltk.extraction.weights import get_weight_path

print("smplx_assets_dir:", get_weight_path("smplx_assets_dir"))
print("flame_assets_dir:", get_weight_path("flame_assets_dir"))
print("mano_dir        :", get_weight_path("wilor_mano_dir"))
```

All three should print a path (not `None`) before using `get_ehm_keypoints` or
any EHM visualization function.

If the files cannot be found in any of these locations, SLTK will print instructions pointing to the download pages.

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
