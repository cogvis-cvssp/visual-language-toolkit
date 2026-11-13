# Gloss Spotting and Similarity Search

This tutorial covers using SignRep to extract visual features from sign language videos, match detected segments to a dictionary of known signs (gloss spotting), and search for similar signs across datasets.

## How Spotting Works

```
Video → 16-frame sliding windows → SignRep ViT → 768-dim features (L2-normalized)
                                                        │
Detected segments ─────────────────────────────────────►│
                                                        │
Dictionary (.npz files, one per gloss) ────────────────►│
                                                        │
                                              cosine similarity
                                                        │
                                              ranked gloss matches
```

## Prerequisites

```bash
pip install "visual-language-toolkit[all]==1.0.0b1"
```

You need:
1. WiLoR H5 files for segmentation
2. A dictionary of sign features (folder of `.npz` files) for spotting

## Quick Start: Spot Glosses in a Video

```python
from vlt.embedding import get_spotter
from vlt.segmentation import get_segmenter
from vlt.segmentation.postprocess import extract_segments

# 1. Segment the video
seg = get_segmenter("transformer")
features = seg.load_features("video_wilor.h5")
labels = seg.predict(features)
segments = extract_segments(labels)

# 2. Spot glosses
spotter = get_spotter("signrep")            # cached; loads the embedder once
continuous = spotter.extract_continuous("video.mp4", stride=4)
dictionary = spotter.load_dictionary(["/data/dictionaries/bsldict/signrep/"])

result = spotter.spot(
    features=continuous,
    segments=[
        {"segment_id": i, "start_frame": s, "end_frame": e}
        for i, (s, e) in enumerate(segments)
    ],
    dictionary=dictionary,
    top_k=10,
)

# 3. Print results — each SegmentMatch has .start_ms, .end_ms, .top_glosses
for seg in result.segments:
    print(f"\nSegment {seg.start_ms}ms - {seg.end_ms}ms:")
    for gl in seg.top_glosses[:3]:
        print(f"  {gl['rank']}. {gl['gloss']} ({gl['similarity']:.3f})")
```

## Building a Dictionary

Before spotting, you need a dictionary. Extract one feature per isolated sign video:

```python
from vlt.embedding import get_spotter
from pathlib import Path

spotter = get_spotter("signrep")
dict_dir = Path("data/dictionary/")
dict_dir.mkdir(parents=True, exist_ok=True)

for video_path in Path("data/isolated_signs/").glob("*.mp4"):
    gloss = video_path.stem.upper()
    result = spotter.extract_dictionary(str(video_path), method="middle")
    result.save_npz(str(dict_dir / f"{gloss}.npz"))
    print(f"{gloss}: feature shape {result.feature.shape}")
```

Each `.npz` file contains a `best_latent` key with a 768-dim feature vector.

### Dictionary Extraction Methods

| Method | Description |
|--------|-------------|
| `"middle"` | Feature from the middle window of the video |
| `"max"` | Window with highest activation probability |
| `"mean"` | Mean of all window features |

## The SignRep Pipeline in Detail

### Continuous Feature Extraction

Extract dense features across an entire video using sliding windows:

```python
spotter = get_spotter("signrep")

continuous = spotter.extract_continuous(
    "video.mp4",
    stride=4,            # hop between windows (frames)
)

print(f"Features: {continuous.features.shape}")         # (num_windows, 768)
print(f"Active probs: {continuous.active_probs.shape}")  # (num_windows,)
print(f"Frame indices: {continuous.frame_indices.shape}")
print(f"FPS: {continuous.fps}")
print(f"Total frames: {continuous.total_frames}")
```

### Dictionary Feature Extraction

Extract a single representative feature for an isolated sign:

```python
result = spotter.extract_dictionary(
    "isolated_sign.mp4",
    method="middle",
    stride=1,
)

print(f"Feature: {result.feature.shape}")           # (768,)
print(f"All features: {result.all_features.shape}") # (N_windows, 768)
print(f"Pooling: {result.pooling_method}")
print(f"Source: {result.source_path}")

result.save_npz("dictionary/HELLO.npz")
```

### Spotting

Match segments to dictionary entries:

```python
result = spotter.spot(
    features=continuous,
    segments=[
        {"segment_id": 0, "start_frame": 12, "end_frame": 45},
        {"segment_id": 1, "start_frame": 50, "end_frame": 82},
    ],
    dictionary=dictionary,
    top_k=10,
    segment_pooling="max",  # or "mean", "softmax_weighted"
)
```

Each `result.segments` entry is a `SegmentMatch` with:
- `.segment_id`, `.video_id`, `.start_frame`, `.end_frame`
- `.start_ms`, `.end_ms` (milliseconds)
- `.top_glosses` — list of dicts with `"gloss"`, `"similarity"`, `"rank"` keys

### One-Shot Spotting

Combine continuous extraction + segment loading + spotting in one call:

```python
result = spotter.spot_from_video(
    video_path="video.mp4",
    segments_json="video_segments.json",
    dictionary_dirs=["/data/dictionaries/bsldict/signrep/"],
    top_k=20,
    stride=4,
)
```

The same one-shot flow is available from the CLI, with `--spotter` /
`--embedder` selecting the backends (both default to `signrep`):

```bash
vlt spot video.mp4 --segments video_segments.json \
    --dictionary /data/dictionaries/bsldict/signrep/ -o video_spotted.eaf \
    --spotter signrep --embedder signrep
```

## Saving Spotted Results as ELAN

```python
# Built-in ELAN export
result.save_eaf("video_spotted.eaf", media_path="video.mp4")
```

This creates tiers `Rank-1` through `Rank-N` and `Score-1` through `Score-N`.

### Custom ELAN Output

For more control, build the ELAN file manually:

```python
from vlt.io.elan_roundtrip import ElanDocument

doc = ElanDocument.new(video_path="video.mp4")

# Top-3 gloss tiers
for rank in range(1, 4):
    doc.add_tier(f"Gloss-Rank{rank}")
    doc.add_tier(f"Score-Rank{rank}")

for seg in result.segments:
    start = seg.start_ms / 1000
    end = seg.end_ms / 1000
    for gl in seg.top_glosses[:3]:
        rank = gl["rank"]
        doc.add_segment(f"Gloss-Rank{rank}", start, end, gl["gloss"])
        doc.add_segment(f"Score-Rank{rank}", start, end, f"{gl['similarity']:.3f}")

doc.save("video_spotted_custom.eaf")
```

## Video Embedding

For similarity search rather than spotting:

```python
from vlt.embedding import get_embedder

embedder = get_embedder("signrep")          # cached; loads the model once

# Single video → 768-dim embedding
embedding = embedder.embed_video("video.mp4")
print(f"Embedding: {embedding.shape}")  # (768,)

# Multiple videos
embeddings = {p: embedder.embed_video(p) for p in ["v1.mp4", "v2.mp4"]}
```

## Similarity Search

```python
from vlt.embedding.similarity import SimilaritySearch

search = SimilaritySearch(embedder)
matches = search.find_similar(
    "query_video.mp4",
    datasets=["wlasl", "bslcp"],
    top_k=10,
)

for match in matches:
    print(f"{match.video_path}: {match.similarity_score:.3f}")
```

## SignRep Configuration

`get_embedder` forwards keyword arguments to the backend's `SignRepConfig`, so
tune the embedder by name:

```python
from vlt.embedding import get_embedder

embedder = get_embedder(
    "signrep",
    device="cuda",
    segment_length=16,    # frames per window
    stride=2,             # window overlap
    batch_size=8,
    num_workers=4,
    amp=True,             # mixed precision
)
```

The model checkpoint (~350 MB) is downloaded from HuggingFace Hub on first use (with confirmation prompt). Override with `VLT_SIGNREP_CHECKPOINT` or `get_embedder("signrep", checkpoint_path="my.ckpt")`, or set `VLT_AUTO_DOWNLOAD=1` to skip the prompt.

## Next Steps

- [Full pipeline](full_pipeline.md) — combine spotting with segmentation and NMS
- [Segmentation](segmentation.md) — produce the segment boundaries for spotting
- [ELAN tutorial](elan.md) — work with the output ELAN files
