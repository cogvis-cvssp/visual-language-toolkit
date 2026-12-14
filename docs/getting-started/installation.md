# Installation

This guide covers how to install VLT and its dependencies.

## Requirements

- Python 3.10 or higher
- pip package manager

## Basic Installation

### From PyPI

```bash
pip install visual-language-toolkit
```

### From Source

```bash
git clone https://github.com/cogvis-cvssp/visual-language-toolkit.git
cd visual-language-toolkit
pip install -e .
```

## Installation Options

VLT supports optional dependencies for different use cases:

### Core Only (Minimal)

```bash
pip install visual-language-toolkit
```

This installs:

- Dataset loaders
- ELAN file support (read/write)
- CLI (`vlt` command)

### With Hand Extraction (WiLoR)

```bash
pip install "visual-language-toolkit[wilor]"
```

Adds: PyTorch, MANO hand model dependencies. Runs on CPU, CUDA or MPS (a GPU is much faster).

### With Body Extraction (NLF)

```bash
pip install "visual-language-toolkit[nlf]"
```

Adds: PyTorch, SMPL-X body model.

### With Face Extraction (TEASER)

```bash
pip install "visual-language-toolkit[teaser]"
```

Adds: PyTorch, FLAME face model, MediaPipe face detection, timm.

### With Index Detection (IPN)

```bash
pip install "visual-language-toolkit[indexing]"
```

Adds: PyTorch (**>= 2.9**), safetensors. Classifies sign segments as index
(pointing) or lexical. Also needs NLF body and WiLoR hand poses, so install
`[nlf]` and `[wilor]` too if you extract them yourself. See the
[Index Detection tutorial](../tutorials/indexing.md).

### With Evaluation Metrics

```bash
# Lightweight text metrics (sacrebleu, rouge-score) — no model downloads
pip install "visual-language-toolkit[metrics]"

# Neural metrics (BLEURT, BERTScore) — requires model downloads
pip install "visual-language-toolkit[metrics-neural]"

# Video quality metrics (SSIM, PSNR, FID)
pip install "visual-language-toolkit[metrics-video]"
```

Pose production metrics (MPJPE, PA-MPJPE, PCK, etc.) use only numpy/scipy and need no extra install.

### With Embedding Model Support

```bash
pip install "visual-language-toolkit[analysis]"
```

Adds: albumentations (required by the SignRep embedding model).

### With SignMatch Dictionary Matching

```bash
pip install "visual-language-toolkit[signmatch]"
```

Adds: torch, timm, albumentations and OpenCV for
[SignMatch](../tutorials/signmatch.md).

### Full Installation

```bash
pip install "visual-language-toolkit[all]"
```

Installs everything except `smplfx`, which is installed separately with
`pip install "visual-language-toolkit[smplfx]"` for [`vlt smplfx`](../api/cli.md#smplfx).

### RTMPose

```bash
pip install "visual-language-toolkit[rtmpose]"
```

`vlt extract rtmpose` runs the bundled ONNX models on the GPU (no mmpose/mmcv needed). The
extra installs `onnxruntime-gpu` (plain `onnxruntime` on macOS, which has no GPU build). Do
not also install the CPU-only `onnxruntime` package: the two share one module, and the CPU
one hides the CUDA provider so inference silently runs on CPU. Check that the GPU is visible with:

```bash
python -c "import onnxruntime as ort; print(ort.get_available_providers())"
```

The list should include `CUDAExecutionProvider`. If it does not, the CUDA/cuDNN libraries
that `onnxruntime-gpu` was built against were not found; `pip install "onnxruntime-gpu[cuda,cudnn]"`
pulls in matching ones. RTMPose is experimental and is not in the extractor registry;
see the [Extraction API](../api/extraction.md#rtmpose-extractor).

### Development Installation

```bash
pip install "visual-language-toolkit[dev]"
```

Adds: pytest, black, ruff, mypy.

## Platform-Specific Setup

### Linux (with NVIDIA GPU)

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install "visual-language-toolkit[all]"
```

Extraction commands auto-detect the GPU — no `--device` flag needed.

### macOS (Intel or Apple Silicon)

```bash
pip install "visual-language-toolkit[all]"
```

PyTorch installs CPU-only on macOS by default. Extraction backends (WiLoR, NLF, TEASER) will run on CPU, which is slower but functional.

Apple Silicon MPS acceleration is experimental. To try it:

```bash
export VLT_ENABLE_MPS=1
```

### Windows

```bash
pip install "visual-language-toolkit[all]"
```

If `vlt` is not recognized after install, the Scripts directory isn't on your PATH.
You can always use `python -m vlt` instead:

```powershell
python -m vlt --help
python -m vlt pipeline video.mp4
```

For a smaller download (CPU-only PyTorch, no CUDA):

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install "visual-language-toolkit[all]"
```

If you have an NVIDIA GPU, install the CUDA version of PyTorch first:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install "visual-language-toolkit[all]"
```

### ROCm (AMD GPU, Linux only)

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/rocm5.4.2
pip install "visual-language-toolkit[all]"
```

### External Dependencies

**ffmpeg** is required for video overlay generation and H.264 re-encoding:

- **macOS**: `brew install ffmpeg`
- **Windows**: `winget install ffmpeg` or download from [ffmpeg.org](https://ffmpeg.org/download.html)
- **Linux**: `apt install ffmpeg` (Debian/Ubuntu) or equivalent

VLT will skip overlay encoding gracefully if ffmpeg is not found.

## GPU Support

### Device Auto-Detection

VLT auto-detects the best available device:

1. **CUDA** (NVIDIA GPU) — used when available
2. **MPS** (Apple Silicon) — used only if `VLT_ENABLE_MPS=1` is set
3. **CPU** — fallback on all platforms

You can override the device for any command:

```bash
vlt extract wilor video.mp4 --device cpu       # Force CPU
vlt extract wilor video.mp4 --device cuda:1     # Specific GPU
vlt pipeline video.mp4 --device cpu             # Full pipeline on CPU
```

## Verify Installation

```python
import vlt

# Check version
print(f"VLT version: {vlt.__version__}")

# Check available datasets
from vlt.data.datasets import list_datasets
print(f"Available datasets: {list_datasets()}")

# Test extraction (if installed)
try:
    from vlt.extraction.wilor import WiLoRExtractor
    print("WiLoR extraction: Available")
except ImportError:
    print('WiLoR extraction: Not installed (pip install "visual-language-toolkit[wilor]")')
```

### Verify GPU Setup

If you plan to use the GPU-accelerated extractors (WiLoR, NLF, TEASER):

```python
import torch
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"GPU: {torch.cuda.get_device_name(0)}")
print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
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

Model weights are downloaded from [HuggingFace Hub](https://huggingface.co/cogvis-cvssp/vltk) on first use and cached at `~/.cache/vlt/weights/`. VLT will **prompt for confirmation** before downloading, showing the model size and cache location.

| Model | Approx. Size | Cache Path | Env Override |
|-------|-------------|------------|--------------|
| WiLoR (hands) | ~2.5 GB | `~/.cache/vlt/weights/wilor/` | `VLT_WILOR_CHECKPOINT` |
| NLF (body) | ~540 MB | `~/.cache/vlt/weights/nlf/` | `VLT_NLF_MODEL` |
| TEASER (face) | ~520 MB | `~/.cache/vlt/weights/teaser/` | `VLT_TEASER_CHECKPOINT` |
| SignRep (embedding) | ~350 MB | `~/.cache/vlt/weights/signrep/` | `VLT_SIGNREP_CHECKPOINT` |
| SignMatch (dictionary matching) | ~250 MB | `~/.cache/vlt/weights/signmatch/` | `VLT_SIGNMATCH_CHECKPOINT` |
| Segmenter | ~180 MB | `~/.cache/vlt/weights/segmenter/` | `VLT_SEGMENTER_CHECKPOINT` |
| IPN (index detection) | ~60 MB | `~/.cache/vlt/weights/ipn/` | `VLT_IPN_DIR` |
| SignSeek (sign retrieval) | ~40 MB | `~/.cache/vlt/weights/signseek/` | `VLT_SIGNSEEK_DIR` |

!!! tip "Offline / Air-gapped machines"
    Download weights once on a connected machine with `VLT_AUTO_DOWNLOAD=1`,
    then copy `~/.cache/vlt/weights/` to the target machine.  Or point
    `VLT_WEIGHTS_DIR` to a shared network location.

To skip the confirmation prompt (e.g., in scripts or CI):
```bash
export VLT_AUTO_DOWNLOAD=1
```

Override the cache location:
```bash
export VLT_WEIGHTS_DIR=/path/to/weights
```

Or point to individual model weights directly:
```bash
export VLT_WILOR_CHECKPOINT=/path/to/wilor_final.ckpt
export VLT_NLF_MODEL=/path/to/nlf_model.torchscript
export VLT_TEASER_CHECKPOINT=/path/to/Teaser.pt
export VLT_SIGNREP_CHECKPOINT=/path/to/signrep.pt
export VLT_SIGNMATCH_CHECKPOINT=/path/to/signmatch_rgb_v1.pt
export VLT_SEGMENTER_CHECKPOINT=/path/to/segmentor_v2.ckpt
```

### License-Gated Body Models (MANO, SMPL-X, FLAME)

The MANO hand model, SMPL-X body model and FLAME face model have their own
non-commercial licenses and are **not** on HuggingFace Hub. Register on each
site first:

| Model | Register at | Needed for |
|-------|-------------|------------|
| MANO | [mano.is.tue.mpg.de](https://mano.is.tue.mpg.de) | WiLoR hand extraction, EHM |
| SMPL-X | [smpl-x.is.tue.mpg.de](https://smpl-x.is.tue.mpg.de) | NLF body extraction, SMPLFX, EHM |
| FLAME | [flame.is.tue.mpg.de](https://flame.is.tue.mpg.de) | TEASER face extraction, SMPLFX, EHM |

Then let `vlt download-weights` log in with your account and place the files:

```bash
vlt download-weights mano smplx flame   # asks for each portal's login in turn
vlt download-weights --list             # check what is configured
```

See the [CLI reference](../api/cli.md#download-weights) for the options
(`-u/-p` or `VLT_MPI_USERNAME`/`VLT_MPI_PASSWORD`, `--archive` to use a zip you
already downloaded). `smplx` also fetches the SMPL-X ↔ MANO/FLAME correspondence
files and `smplx_vert_segmentation.json`; `flame` also fetches the FLAME masks,
eyelid blendshapes and landmark embeddings.

All three land under `body_models/` in the weights cache:

```
~/.cache/vlt/weights/body_models/
├── mano/       # MANO_LEFT.pkl, MANO_RIGHT.pkl
│               #   (+ mano_mean_params.npz, selected_hand_ver.npy, auto-downloaded with WiLoR)
├── smplx/      # SMPLX_NEUTRAL.npz, SMPLX_NEUTRAL.pkl (+ SMPLX_to_J14.pkl, auto-downloaded with NLF)
├── flame/      # generic_model.pkl (also copied to FLAME_NEUTRAL.pkl), FLAME_masks.pkl,
│               #   l_eyelid.npy, r_eyelid.npy, landmark_embedding.npy, ...
└── shared/     # MANO_SMPLX_vertex_ids.pkl, SMPL-X__FLAME_vertex_ids.npy,
                #   smplx_vert_segmentation.json, mediapipe_landmark_embedding.npz
```

To download by hand instead, put the files at the paths above, or point the
environment variables at your own copies:

| Variable | Points to |
|----------|-----------|
| `VLT_MANO_DIR` | Directory holding `MANO_LEFT.pkl` and `MANO_RIGHT.pkl` |
| `VLT_SMPLX_MODEL` (or `VLT_NLF_SMPLX` for NLF only) | `SMPLX_NEUTRAL.npz` |
| `VLT_FLAME_ASSETS_DIR` | FLAME directory (as `body_models/flame/`) |
| `VLT_SMPLX_ASSETS_DIR` | SMPL-X directory used by EHM (as `body_models/smplx/`) |
| `VLT_SHARED_ASSETS_DIR` | Correspondence/shared directory (as `body_models/shared/`) |
| `VLT_SMPLFX_MODEL` | Directory whose `smplx/` sub-folder holds `SMPLX_NEUTRAL.npz` (SMPLFX only) |

!!! note "Caches from older VLT versions"
    Older releases kept these files under `wilor/mano_data/`, `nlf/`,
    `teaser/flame_assets/` and `smplfx/smplx/`. Those paths are still found, so
    an existing cache keeps working without re-downloading.

If a required file cannot be found, VLT prints the expected path and the
download page.

#### Verify EHM asset resolution

The EHM whole-body mesh (`EHMExtractor`, `get_ehm_keypoints`, EHM mesh rendering in
NB07) needs all three models. Check that every directory resolves:

```python
from vlt.extraction.weights import get_weight_path

print("smplx_assets_dir :", get_weight_path("smplx_assets_dir"))
print("flame_assets_dir :", get_weight_path("flame_assets_dir"))
print("shared_assets_dir:", get_weight_path("shared_assets_dir"))
print("mano_dir         :", get_weight_path("wilor_mano_dir"))
```

All four should print a path (not `None`) before using `get_ehm_keypoints` or
any EHM visualization function.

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
export VLT_WILOR_CHECKPOINT=/path/to/wilor_final.ckpt

# Option 2: Set in Python
```
```python
from vlt.extraction.wilor import WiLoRExtractor, WiLoRConfig

config = WiLoRConfig(checkpoint_path="/path/to/wilor_final.ckpt")
with WiLoRExtractor(config) as ext:
    ext.load_model()
```

### Memory Issues with Large Videos

For processing large videos, reduce the batch size:

```python
from vlt.extraction.wilor import WiLoRExtractor, WiLoRConfig

config = WiLoRConfig(img_batch_size=32)  # default is 128
with WiLoRExtractor(config) as ext:
    ext.load_model()
    result = ext.extract_from_video("large_video.mp4")
```

## Next Steps

- [Quick Start Guide](quickstart.md) — Load your first dataset and extract poses
- [Configuration](configuration.md) — Configure VLT settings
- [End-to-End Pipeline](../tutorials/full_pipeline.md) — Video to multi-tier ELAN
