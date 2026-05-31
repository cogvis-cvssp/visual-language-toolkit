# Runners & the Model Lifecycle

Most of SLTK's heavy lifting is done by **runners** — objects (or functions)
that load a model once and then process many inputs. They all follow the same
shape, so once you understand one you understand the rest:

> **load the model once → run inference many times → release resources.**

This page explains the four runner-style entry points and how they cache the
expensive model load:

| Subsystem | Entry point | Loads | Produces |
|-----------|-------------|-------|----------|
| [Extraction](#extractors) | `WiLoRExtractor`, `TeaserExtractor`, … (a `PoseExtractor`) | a pose/mesh model | H5 + [`ExtractionResult`](data-types.md#extractionresult-and-extractionconfig) |
| [Segmentation](#the-segmentation-runner) | `get_runner()` → `InferenceRunner` | a Transformer checkpoint | per-frame BIO labels |
| [Non-manual signals](#the-nms-runner) | `detect_nms(...)` | nothing (pure numpy) | blink + NMS events |
| [Embedding / spotting](#the-embedding-pipeline) | `get_pipeline()` → `SignRepPipeline` | a SignRep checkpoint | embeddings / gloss matches |

Why this pattern matters: model weights are large and slow to load (seconds,
gigabytes of VRAM). A runner amortises that cost across every frame, clip, or
file you feed it — so **never** construct a fresh extractor/runner per video in
a loop; build it once and reuse it.

---

## Extractors

An extractor is a runner with an explicit lifecycle. Every backend subclasses
`sltk.extraction.base.PoseExtractor` and shares the same four-step contract:

```python
from sltk.extraction import WiLoRExtractor, WiLoRConfig

cfg = WiLoRConfig(device="auto")           # 1. configure
with WiLoRExtractor(cfg) as ext:           # 2. context manager -> auto cleanup
    ext.load_model()                       # 3. load weights (once)
    result = ext.extract_from_video(       # 4. run inference (many times)
        "clip.mp4", "clip_wilor.h5",
    )
    # ext is still loaded here — call extract_from_video again for more clips
    if result.success:
        print(result.num_detections, "detections")
```

Key behaviours of the lifecycle:

- **Lazy import.** `from sltk.extraction import WiLoRExtractor` does *not* import
  torch — the heavy import is deferred to `load_model()` (and the module is only
  resolved when you reference the class). `import sltk` stays cheap.
- **Auto-load.** `extract_from_video` / `extract_from_frames` call
  `load_model()` for you if you haven't. The explicit call above just makes the
  cost visible.
- **Write-on-path.** Passing `output_path` writes the canonical detection H5;
  passing `None` returns results in memory only.
- **Failures don't raise** — they land in `result.errors`. Check
  `result.success`. See
  [`ExtractionResult`](data-types.md#extractionresult-and-extractionconfig).
- **Cleanup.** The `with` block (or `ext.close()`) releases the model and frees
  VRAM.

### Many videos: `process_batch`

For a directory of clips, reuse one loaded extractor and let it skip work that
already exists:

```python
with WiLoRExtractor() as ext:
    results = ext.process_batch(
        ["a.mp4", "b.mp4", "c.mp4"],
        output_dir="poses/",
        skip_existing=True,        # don't re-extract a.mp4 if poses/a.h5 exists
    )   # -> {video_path: ExtractionResult}
```

### Reading it back

Whatever backend produced the H5, read it with the one canonical call —
`load_detections` — and you get a
[`DetectionSequence`](data-types.md#detectionsequence-and-detection):

```python
from sltk.io import load_detections
det = load_detections("clip_wilor.h5")
```

See the [Extraction tutorial](../tutorials/extraction.md) and
[Extraction API](../api/extraction.md) for per-backend config.

---

## The segmentation runner

Sign segmentation is a textbook runner: load a Transformer checkpoint once,
then predict BIO labels (`0=OUT`, `1=IN`, `2=BEGIN`) for any number of feature
sequences. The class is `sltk.segmentation.runner.InferenceRunner`, but you
rarely construct it directly — `get_runner()` returns a **process-wide cached**
instance keyed on `(checkpoint_path, device)`:

```python
from sltk.segmentation import get_runner, segment_h5, segment_features
from sltk.segmentation.h5_loader import h5_to_features

runner = get_runner()                       # builds + caches on first call
runner = get_runner()                       # same object, no reload
labels = runner.predict(h5_to_features("hands.h5"))   # (T,) BIO tensor
```

The caching is thread-safe (double-checked locking) and **per key** — asking
for a different checkpoint or device builds a fresh runner instead of silently
reusing the first:

```python
get_runner(checkpoint_path="experiment.ckpt", device="cuda:1")   # separate cache entry
```

The checkpoint is resolved (when `checkpoint_path` is `None`) from
`SLTK_SEGMENTOR_CHECKPOINT` or the bundled weights directory. Two convenience
wrappers sit on top of the cached runner:

```python
from sltk.segmentation import OutputFormat

# One-shot file -> file (handles a single .h5 or a directory of them)
segment_h5("hands.h5", "out.eaf", output_format=OutputFormat.ELAN,
           fps=25.0, media_path="clip.mp4")

# Pre-loaded features -> labels
segment_features(features, include_begin=True)
```

Turn the labels into time segments with `extract_segments`:

```python
from sltk.segmentation.postprocess import extract_segments
spans = extract_segments(labels)   # [(start_frame, end_frame), ...]
```

!!! note "Swapping the model"
    `InferenceRunner` hard-codes the `Transformer_Encoder` architecture, so a
    *new* checkpoint of the same architecture needs **no code** — just point
    `checkpoint_path` (or `SLTK_SEGMENTOR_CHECKPOINT`) at it. A *different*
    architecture follows the BIO-tensor contract instead; see
    [Extending SLTK › New segmenter](../extending.md#new-segmenter).

See the [Segmentation tutorial](../tutorials/segmentation.md).

---

## The NMS runner

Non-manual-signal detection is a **functional** runner — there's no model to
load, so the entry point is a single function, `detect_nms`, that reads a TEASER
H5, runs the requested detectors, and returns events:

```python
from sltk.nms.runner import detect_nms, export_results

blinks, nms_events, quality = detect_nms(
    "clip_teaser.h5",
    detectors={"all"},     # or a subset: {"blink", "nod", "mouth", "gaze"}
)

# Optional second step: serialise to ELAN / CSV / JSON
paths = export_results(
    blinks, nms_events, "clip_teaser.h5",
    output_dir="nms_out/", formats=["elan", "csv"],
    media_path="clip.mp4",
)
```

`detect_nms` reads the true `fps` from the H5, computes validity masks and
(optionally) adaptive thresholds, then dispatches to each registered detector.
The `detectors` set selects which signals run (`{"all"}` expands to
`ALL_DETECTORS`: nod, shake, tilt, mouth, eyebrow, gaze, squint, lips — plus
`blink`). Thresholds fall back **user override → adaptive → default**
(`THRESHOLD_DEFAULTS` in `sltk/nms/constants.py`).

Gaze additionally needs NLF eye pose; point `smpl_path`/`smpl_root` at the NLF
H5 or it is skipped. See the [Non-Manual Signals tutorial](../tutorials/nms.md)
and, to add your own detector, [Extending SLTK › New NMS detector](../extending.md#new-nms-detector).

---

## The embedding pipeline

Gloss spotting uses the same load-once pattern. `get_pipeline()` returns a
cached `SignRepPipeline` (loads the SignRep checkpoint once); the similarity
layer is duck-typed so any embedder with `embed_video` / `is_loaded` /
`embedding_dim` plugs in:

```python
from sltk.embedding import get_pipeline
from sltk.embedding.similarity import SimilaritySearch, EmbeddingStore

pipe = get_pipeline()                         # cached SignRep model
search = SimilaritySearch(pipe, store=EmbeddingStore("index.h5"))
search.index_video("hello.mp4", gloss="HELLO")
search.find_similar("query.mp4", top_k=5)
```

The reference backend (`SignRepEmbedder`) is checkpoint-swappable via
`SignRepPipeline(checkpoint=...)` or `SLTK_SIGNREP_CHECKPOINT`. See the
[Gloss Spotting tutorial](../tutorials/similarity.md) and
[Extending SLTK › New spotter / embedding backend](../extending.md#new-spotter-embedding-backend).

---

## Putting the runners together

The `sltk pipeline` CLI command is the orchestrator that chains these runners —
extract (WiLoR + TEASER) → segment → spot → detect NMS → assemble ELAN — so you
rarely wire them by hand:

```bash
sltk pipeline video.mp4 -o output/      # one command, all runners
```

The [End-to-End Pipeline tutorial](../tutorials/full_pipeline.md) shows the same
flow in Python, runner by runner.
