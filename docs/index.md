# VLTK

**Visual Language Toolkit** - A Python library for sign language video processing and analysis.

## Overview

VLTK provides a unified interface for working with sign language datasets, extracting pose features, and performing linguistic analysis. It supports 10+ datasets across multiple sign languages with consistent APIs.

## Installation

```bash
pip install vltk
```

For development:

```bash
git clone https://github.com/YOUR-ORG/vltk.git  # TODO: Update when published
cd vltk
pip install -e ".[dev]"
```

See the [Installation Guide](getting-started/installation.md) for detailed instructions including GPU setup.

## Quick Example

```python
from vltk.data.datasets import WLASLDataset
from vltk.extraction import MediaPipeExtractor
from vltk.analysis import build_concordance

# Load a dataset
dataset = WLASLDataset(root="/path/to/wlasl", split="train")
sample = dataset[0]
print(f"Sign: {sample.glosses[0]}, Video: {sample.video_path}")

# Extract pose features
extractor = MediaPipeExtractor()
poses = extractor.extract(sample.video_path)
poses.save("poses.h5")

# Analyze annotations
segments = {s.id: list(s.segments) for s in dataset}
concordance = build_concordance(segments, "HELLO", context_window=3)
```

## Features

### Dataset Loading

Unified interface for sign language datasets:

```python
from vltk.data.datasets import get_dataset, list_datasets

# Available datasets
print(list_datasets())
# ['wlasl', 'asl_citizen', 'how2sign', 'bslcp', 'bobsl', 'phoenix2014t', ...]

# Load any dataset
dataset = get_dataset("bslcp", root="/path/to/data", split="train")
```

**Supported Datasets:**

| Dataset | Language | Type | Size |
|---------|----------|------|------|
| WLASL | ASL | Isolated | 2000 classes |
| ASL-Citizen | ASL | Isolated | Community-sourced |
| How2Sign | ASL | Continuous | 35K sentences |
| BSLCP | BSL | Continuous | Multi-view corpus |
| BOBSL | BSL | Continuous | BBC archive |
| Phoenix-2014T | DGS | Continuous | Weather broadcasts |
| CSL-Daily | CSL | Continuous | Daily conversations |

### Pose Extraction

Extract 2D and 3D pose features from video:

```python
from vltk.extraction import MediaPipeExtractor, WiLoRExtractor

# 2D landmarks (face, hands, body)
mp = MediaPipeExtractor()
poses_2d = mp.extract("video.mp4")

# 3D hand reconstruction (MANO format)
wilor = WiLoRExtractor()
poses_3d = wilor.extract("video.mp4")
```

### Linguistic Analysis

Tools for corpus analysis:

```python
from vltk.analysis import (
    build_concordance,
    analyze_cooccurrence,
    extract_ngrams,
    lexical_statistics,
)

# Concordance (KWIC)
concordance = build_concordance(segments, "TARGET", context_window=3)

# Co-occurrence analysis
collocates = analyze_cooccurrence(segments, "TARGET", window_size=2)

# N-gram extraction
bigrams = extract_ngrams(segments, n=2, min_frequency=5)

# Vocabulary statistics
stats = lexical_statistics(segments)
print(f"TTR: {stats.type_token_ratio:.3f}")
```

### REST API

HTTP API for programmatic access:

```bash
# Start server
uvicorn vltk.api.main:app --port 8000

# Query endpoints
curl -X POST http://localhost:8000/api/linguistic/concordance \
  -H "Content-Type: application/json" \
  -d '{"gloss": "HELLO", "context_window": 3}'
```

### Web Interface

Interactive frontend for visualization and analysis:

```bash
cd frontend
npm install
npm run dev
```

See the [Frontend Guide](getting-started/frontend.md) for setup instructions.

## Documentation

- **Getting Started**
    - [Installation](getting-started/installation.md)
    - [Quick Start](getting-started/quickstart.md)
    - [Configuration](getting-started/configuration.md)
    - [Frontend Setup](getting-started/frontend.md)

- **API Reference**
    - [Overview](api/overview.md)
    - [Datasets](datasets/overview.md)

## License

MIT License.

## Citation

```bibtex
@software{vltk2025,
  title = {VLTK: Visual Language Toolkit},
  year = {2025},
  url = {https://github.com/YOUR-ORG/vltk}  % TODO: Update when published
}
```
