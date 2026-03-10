# Configuration

SLTK is configured through environment variables and per-extractor config objects.

## Environment Variables

### Model Weights

Weights are downloaded from HuggingFace Hub on first use. SLTK prompts for confirmation before downloading, showing the model size and cache location. Override with explicit paths or skip the prompt:

```bash
# Skip the download confirmation prompt (for scripts/CI)
export SLTK_AUTO_DOWNLOAD=1

# Override weight cache location (default: ~/.cache/sltk/weights/)
export SLTK_WEIGHTS_DIR="/path/to/weights"

# Per-model overrides (bypass download entirely)
export SLTK_WILOR_CHECKPOINT="/path/to/wilor_final.ckpt"
export SLTK_NLF_MODEL="/path/to/nlf_model.torchscript"
export SLTK_SIGNREP_CHECKPOINT="/path/to/signrep.pt"
export SLTK_SEGMENTOR_V2_CHECKPOINT="/path/to/segmentor.ckpt"
```

### Dataset Paths

```bash
# Feature and dataset roots
export SLTK_FEATURE_ROOT="/path/to/features"
export SLTK_DATASET_ROOT="/path/to/datasets"
export SLTK_ANNOTATION_ROOT="/path/to/annotations"
export SLTK_VIDEO_ROOT="/path/to/videos"

# Research infrastructure paths
export SLTK_RESEARCH_DATA_ROOT="/vol/research"
export SLTK_FEATURE_POOL_ROOT="/vol/research/SignFeaturePool"
export SLTK_DATASETS_ROOT="/vol/research/datasets"
```

### API Server

```bash
# CORS origins allowed by the API
export SLTK_CORS_ORIGINS="http://localhost:5173,http://localhost:3000"

# Filesystem paths the API is allowed to access
export SLTK_ALLOWED_PATHS="/vol/research,/home,/data"
```

## Extractor Configuration

Each extractor has its own config dataclass. Pass it when constructing the extractor:

### WiLoR (Hands)

```python
from sltk.extraction.wilor import WiLoRExtractor, WiLoRConfig

config = WiLoRConfig(
    device="cuda:0",
    checkpoint_path=None,         # auto-resolved if None
    img_batch_size=128,           # frames per GPU batch
    det_batch_size=256,           # detections per batch
    rescale_factor=2.0,           # upscale for better detection
    detection_confidence=0.3,
    use_compile=False,            # opt-in torch.compile (slow first run)
    use_amp=True,                 # mixed precision
    use_gpu_decode=True,          # decode video on GPU
)

with WiLoRExtractor(config) as ext:
    ext.load_model()
    result = ext.extract_from_video("video.mp4", "output.h5")
```

### NLF (Full Body)

```python
from sltk.extraction.nlf import NLFExtractor, NLFConfig

config = NLFConfig(
    device="cuda:0",
    img_batch_size=64,
    detection_confidence=0.05,
    num_betas=10,
    fov=60.0,
    use_amp=True,
)
```

### TEASER (Face)

```python
from sltk.extraction.teaser import TeaserExtractor, TeaserConfig

config = TeaserConfig(
    device="cuda:0",
    input_image_size=224,
    crop_scale=1.4,
    img_batch_size=32,
    use_amp=True,
)
```

### MediaPipe (Lightweight)

```python
from sltk.extraction.mediapipe import MediaPipeExtractor, MediaPipeConfig

config = MediaPipeConfig(
    enable_body=True,
    enable_hands=True,
    enable_face=False,
    model_complexity=2,       # 0=lite, 1=full, 2=heavy
    use_video_mode=True,      # temporal tracking
)
```

## Dataset Configuration

```python
from sltk.data.datasets import BSLCPDataset, WLASLDataset

# BSLCP with pre-extracted features
dataset = BSLCPDataset(
    root="/path/to/bslcp",
    feature_root="/path/to/features",
    load_poses=True,
    pose_format="wilor",
)

# WLASL with vocabulary subset
dataset = WLASLDataset(
    root="/path/to/wlasl",
    split="train",
    num_classes=100,  # 100, 300, 1000, 2000
)
```

## API Server

### Development

```bash
# Start both backend + frontend
bash scripts/run_dev.sh

# Or backend only
uvicorn sltk.api.main:app --port 8000 --reload
```

### Production

```bash
# Build frontend and serve from FastAPI
cd frontend && npm ci && npm run build && cd ..
sltk serve --host 0.0.0.0 --port 8000
```

## NMS Thresholds

Override NMS detection thresholds:

```python
from sltk.nms.runner import detect_nms

blinks, nms_events, quality = detect_nms(
    "video_teaser.h5",
    detectors={"all"},
    no_adaptive=True,     # disable per-video adaptive thresholds
    thresholds={
        "nod_amplitude": 0.015,
        "shake_amplitude": 0.025,
        "mouth_threshold": 0.04,
    },
)
```

See `sltk.nms.constants.THRESHOLD_DEFAULTS` for all available threshold keys.

## Next Steps

- [Quick Start](quickstart.md) — Begin using SLTK
- [End-to-End Pipeline](../tutorials/full_pipeline.md) — Video to multi-tier ELAN
- [Extraction Tutorial](../tutorials/extraction.md) — Detailed extractor configuration
