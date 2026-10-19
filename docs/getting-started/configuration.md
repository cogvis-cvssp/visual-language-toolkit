# Configuration

VLT is configured through environment variables and per-extractor config objects.

## Environment Variables

### Model Weights

Weights are downloaded from HuggingFace Hub on first use. VLT prompts for confirmation before downloading, showing the model size and cache location. Override with explicit paths or skip the prompt:

```bash
# Skip the download confirmation prompt (for scripts/CI)
export VLT_AUTO_DOWNLOAD=1

# Override weight cache location (default: ~/.cache/vlt/weights/)
export VLT_WEIGHTS_DIR="/path/to/weights"

# Per-model overrides (bypass download entirely)
export VLT_WILOR_CHECKPOINT="/path/to/wilor_final.ckpt"
export VLT_NLF_MODEL="/path/to/nlf_model.torchscript"
export VLT_SIGNREP_CHECKPOINT="/path/to/signrep.pt"
export VLT_SIGNMATCH_CHECKPOINT="/path/to/signmatch_rgb_v1.pt"
export VLT_SEGMENTOR_CHECKPOINT="/path/to/segmentor.ckpt"
export VLT_IPN_DIR="/path/to/ipn"   # index detection: folder with ipn-b/ and ipn-m/
export VLT_SIGNSEEK_DIR="/path/to/signseek-agcn-rtm"   # sign retrieval: config.json + model.safetensors
```

### Dataset Paths

```bash
# Feature and dataset roots
export VLT_FEATURE_ROOT="/path/to/features"
export VLT_DATASET_ROOT="/path/to/datasets"
export VLT_ANNOTATION_ROOT="/path/to/annotations"   # locally generated; not distributed (see below)
export VLT_VIDEO_ROOT="/path/to/videos"

# Research infrastructure paths
export VLT_RESEARCH_DATA_ROOT="/data"
export VLT_FEATURE_POOL_ROOT="/data/SignFeaturePool"
export VLT_DATASETS_ROOT="/data/datasets"
```

The unified annotation corpus is not distributed with the repository or the pip
wheel: parts of it are derived from licence-restricted data (e.g. BSLCP, whose
licence does not allow redistribution by third parties). Generate it locally from
datasets you are licensed to use with `scripts/convert_all_annotations.py`, and
point `VLT_ANNOTATION_ROOT` at the output.

## Extractor Configuration

Each extractor has its own config dataclass. Pass it when constructing the extractor:

!!! tip "Leave `device` unset for the default"
    `device` defaults to `"auto"`: CUDA if available, otherwise MPS (only if
    `VLT_ENABLE_MPS=1` is set, see [Installation](installation.md#device-auto-detection)),
    otherwise CPU. The `device="auto"` lines below only spell this out; omit
    them to get the same behaviour. Set `device` explicitly (`"cpu"`, `"cuda:1"`,
    `"mps"`) only to override the choice. An explicit `device` always wins over
    `VLT_ENABLE_MPS`.

### WiLoR (Hands)

```python
from vlt.extraction.wilor import WiLoRExtractor, WiLoRConfig

config = WiLoRConfig(
    device="auto",            # default; or "cpu", "cuda:0", "mps"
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
from vlt.extraction.nlf import NLFExtractor, NLFConfig

config = NLFConfig(
    device="auto",            # default; or "cpu", "cuda:0", "mps"
    img_batch_size=64,
    detection_confidence=0.05,
    num_betas=10,
    fov=60.0,
    use_amp=True,
)
```

### TEASER (Face)

```python
from vlt.extraction.teaser import TeaserExtractor, TeaserConfig

config = TeaserConfig(
    device="auto",            # default; or "cpu", "cuda:0", "mps"
    input_image_size=224,
    crop_scale=1.4,
    img_batch_size=32,
    use_amp=True,
)
```

### MediaPipe (Lightweight)

```python
from vlt.extraction.mediapipe import MediaPipeExtractor, MediaPipeConfig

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
from vlt.data.datasets import BSLCPDataset, WLASLDataset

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

## NMS Thresholds

Override NMS detection thresholds:

```python
from vlt.nms import get_nms_detector, NMSConfig

det = get_nms_detector("teaser", config=NMSConfig(
    detectors={"all"},
    no_adaptive=True,     # disable per-video adaptive thresholds
    thresholds={
        "nod_amplitude": 0.015,
        "shake_amplitude": 0.025,
        "mouth_threshold": 0.04,
    },
))
blinks, nms_events, quality = det.detect("video_teaser.h5")
```

See `vlt.nms.constants.THRESHOLD_DEFAULTS` for all available threshold keys.

## Index Detection

Choose the model with `language`, and optionally override the device,
decision threshold or weights folder:

```python
from vlt.indexing import get_index_detector, IndexDetectorConfig

det = get_index_detector(config=IndexDetectorConfig(
    language="dgs",        # "bsl" (B model) or "dgs" (M model)
    device="cuda:0",       # "auto" (default) picks CUDA when available
    threshold=0.7,         # default: value stored with the weights (0.5)
    weights_dir=None,      # explicit config.json + model.safetensors folder
))
```

When `weights_dir` is `None`, VLT resolves the weights from `VLT_IPN_DIR`,
then the VLT weights cache (downloading on first use). See the
[Index Detection tutorial](../tutorials/indexing.md#weights).

## Next Steps

- [Quick Start](quickstart.md) — Begin using VLT
- [End-to-End Pipeline](../tutorials/full_pipeline.md) — Video to multi-tier ELAN
- [Extraction Tutorial](../tutorials/extraction.md) — Detailed extractor configuration
- [Index Detection Tutorial](../tutorials/indexing.md) — Index vs lexical sign classification
