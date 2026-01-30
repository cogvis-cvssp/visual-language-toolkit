# Configuration

VLTK can be configured through environment variables, configuration files, or programmatically.

## Environment Variables

### Dataset Paths

```bash
# Default dataset roots
export VLTK_DATA_ROOT="/path/to/datasets"
export VLTK_FEATURE_ROOT="/path/to/features"

# Dataset-specific paths
export VLTK_BSLCP_ROOT="/vol/research/datasets/multiview/BSLCP"
export VLTK_BOBSL_ROOT="/vol/research/datasets/mixedmode/BOBSL"
export VLTK_WLASL_ROOT="/path/to/wlasl"
```

### Model Paths

```bash
# Pre-trained model locations
export VLTK_MODEL_ROOT="/path/to/models"
export VLTK_WILOR_CHECKPOINT="/path/to/wilor/checkpoint.pth"
```

### API Configuration

```bash
# REST API settings
export VLTK_API_HOST="0.0.0.0"
export VLTK_API_PORT="8000"
export VLTK_API_WORKERS="4"
```

## Configuration File

Create a `vltk.yaml` file in your project directory or `~/.config/vltk/`:

```yaml
# vltk.yaml

# Dataset paths
datasets:
  root: /path/to/datasets
  bslcp:
    root: /vol/research/datasets/multiview/BSLCP
    features: /vol/research/SignFeaturePool/features2/BSLCP2
  bobsl:
    root: /vol/research/datasets/mixedmode/BOBSL/bobsl-v1-release
  wlasl:
    root: /path/to/wlasl
    num_classes: 2000  # Default subset

# Feature extraction
extraction:
  default_format: mediapipe
  batch_size: 32
  device: cuda  # or 'cpu', 'mps'

  mediapipe:
    model_complexity: 2
    min_detection_confidence: 0.5

  wilor:
    checkpoint: /path/to/wilor/checkpoint.pth

# Processing
processing:
  default_fps: 25.0
  normalize_poses: true
  interpolate_missing: true

# Caching
cache:
  enabled: true
  directory: ~/.cache/vltk
  max_size_gb: 10

# Logging
logging:
  level: INFO
  file: ~/.local/share/vltk/vltk.log
```

## Programmatic Configuration

```python
from vltk.config import VLTKConfig

# Load configuration
config = VLTKConfig.load()

# Or create custom configuration
config = VLTKConfig(
    data_root="/path/to/datasets",
    feature_root="/path/to/features",
    cache_enabled=True,
)

# Access settings
print(config.data_root)
print(config.datasets.bslcp.root)

# Modify at runtime
config.extraction.batch_size = 64
```

## Dataset-Specific Configuration

### BSLCP

```python
from vltk.data.datasets import BSLCPDataset

dataset = BSLCPDataset(
    root="/path/to/bslcp",
    feature_root="/path/to/features",

    # Pose options
    load_poses=True,
    pose_format="wilor",  # 'mediapipe', 'smplx', 'wilor'
    fps=25.0,

    # Annotation options
    tier_filter=["RH-IDgloss", "LH-IDgloss"],  # Specific ELAN tiers
    include_non_manual=True,
)
```

### BOBSL

```python
from vltk.data.datasets import BOBSLDataset

dataset = BOBSLDataset(
    root="/path/to/bobsl",
    split="train",  # 'train', 'val', 'test'

    # Annotation type
    annotation_type="mouthings",  # 'mouthings', 'subtitles'

    # Filtering
    min_confidence=0.5,  # For mouthings
    episode_filter=["e01", "e02"],  # Specific episodes
)
```

### WLASL

```python
from vltk.data.datasets import WLASLDataset

dataset = WLASLDataset(
    root="/path/to/wlasl",
    split="train",

    # Vocabulary size
    num_classes=100,  # 100, 300, 1000, 2000

    # Annotation file
    annotation_file="WLASL_v0.3.json",
)
```

## API Server Configuration

### Basic Server

```bash
# Start with defaults
uvicorn vltk.api.main:app --port 8000

# Custom host and port
uvicorn vltk.api.main:app --host 0.0.0.0 --port 8080

# With auto-reload for development
uvicorn vltk.api.main:app --reload --port 8000
```

### Production Configuration

```bash
# Using uvicorn with multiple workers
uvicorn vltk.api.main:app \
    --host 0.0.0.0 \
    --port 8000 \
    --workers 4 \
    --log-level info
```

### Docker Configuration

```dockerfile
FROM python:3.11-slim

WORKDIR /app
COPY . .
RUN pip install vltk[all]

# Mount data volumes
VOLUME ["/data/datasets", "/data/features"]

ENV VLTK_DATA_ROOT=/data/datasets
ENV VLTK_FEATURE_ROOT=/data/features

EXPOSE 8000
CMD ["vltk", "serve", "--host", "0.0.0.0", "--port", "8000"]
```

## Logging Configuration

```python
import logging
from vltk.config import configure_logging

# Basic logging
configure_logging(level=logging.INFO)

# Verbose logging
configure_logging(
    level=logging.DEBUG,
    log_file="vltk.log",
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
```

## Performance Tuning

### Memory Management

```python
from vltk.data.datasets import BSLCPDataset

# Lazy loading (default)
dataset = BSLCPDataset(root="/path/to/data")

# Preload all samples (uses more memory)
dataset = BSLCPDataset(
    root="/path/to/data",
    preload=True,
)
```

### GPU Acceleration

```python
from vltk.extraction import WiLoRExtractor
import torch

# Automatic device selection
extractor = WiLoRExtractor()

# Force specific device
extractor = WiLoRExtractor(device="cuda:0")

# Multiple GPUs
extractor = WiLoRExtractor(
    device="cuda",
    data_parallel=True,
)
```

### Batch Processing

```python
from vltk.extraction import MediaPipeExtractor

# Larger batches for faster processing (needs more memory)
extractor = MediaPipeExtractor(batch_size=64)

# Smaller batches for limited memory
extractor = MediaPipeExtractor(batch_size=8)
```

## Next Steps

- [Quick Start](quickstart.md) - Begin using VLTK
- [Dataset Overview](../datasets/overview.md) - Learn about dataset options
- [API Reference](../api/overview.md) - Full configuration API
