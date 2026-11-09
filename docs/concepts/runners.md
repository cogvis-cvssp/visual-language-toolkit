# Runners & the Model Lifecycle

Most of SLTK's heavy lifting is done by **runners** — objects that load a model
once and then process many inputs. Every heavy subsystem now follows the **same
shape**, so once you understand one you understand the rest:

> an **ABC base class** + a **`Config` dataclass** + a **lazy by-name registry**
> + a **cached `get_*()` accessor** that loads the model once and reuses it.

This is the pose-extraction pattern, applied uniformly across the codebase. The
lifecycle is always the same:

> **load the model once → run inference many times → release resources.**

| Subsystem | Base class | Config | Accessor | Produces |
|-----------|-----------|--------|----------|----------|
| [Extraction](#extractors) | `PoseExtractor` | `WiLoRConfig`, … | class / `get_extractor` | H5 + [`ExtractionResult`](data-types.md#extractionresult-and-extractionconfig) |
| [Segmentation](#segmentation) | `BaseSegmenter` | `SegmenterConfig` | `get_segmenter` | per-frame BIO labels |
| [Non-manual signals](#non-manual-signals) | `BaseNMSDetector` | `NMSConfig` | `get_nms_detector` | blink + NMS events |
| [Index detection](#index-detection) | `BaseIndexDetector` | `IndexDetectorConfig` | `get_index_detector` | index / lexical per segment |
| [Embedding](#embedding) | `BaseVideoEmbedder` | `SignRepConfig` | `get_embedder` | embeddings |
| [Spotting](#embedding) | `BaseSpotter` | `SpotterConfig` | `get_spotter` | gloss matches |

Every accessor shares the same guarantees:

- **Lazy registry.** Backends are registered by name as *strings* (module +
  class names). `import sltk` and `list_*()` never pull torch — the heavy import
  happens only when you call the accessor.
- **Cached, load-once.** The first call builds the config (resolving device +
  checkpoint), loads the model, and caches the instance keyed on
  `(name, checkpoint/config, device)`. Repeated calls return the same loaded
  object. Caching is thread-safe (double-checked locking).
- **By-name + swappable.** `get_segmenter("transformer")`,
  `get_nms_detector("teaser")`, `get_embedder("signrep")` resolve a registered
  backend; pass a `config=` to swap a checkpoint or tune behaviour, and a
  *different* backend name selects a different implementation entirely.

Why this matters: model weights are large and slow to load (seconds, gigabytes
of VRAM). The cached accessor amortises that cost across every frame, clip, or
file — so **never** rebuild a runner per video in a loop; let the accessor hand
you the cached one.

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

You can also resolve an extractor by name through the registry, exactly like the
other subsystems:

```python
from sltk.extraction import get_extractor
ext = get_extractor("wilor")               # cached, loaded once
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

## Segmentation

Sign segmentation is a textbook runner: load a Transformer checkpoint once, then
predict BIO labels (`0=OUT`, `1=IN`, `2=BEGIN`) for any number of feature
sequences. The base class is `sltk.segmentation.base.BaseSegmenter`; the default
backend is `"transformer"` (`TransformerSegmenter`). You rarely construct it
directly — `get_segmenter()` returns a **process-wide cached** instance keyed on
`(name, checkpoint_path, device)`:

```python
from sltk.segmentation import get_segmenter

seg = get_segmenter("transformer")          # builds + loads + caches on first call
seg = get_segmenter("transformer")          # same object, no reload
labels = seg.predict(seg.load_features("hands.h5"))   # (T,) BIO tensor
```

The caching is thread-safe (double-checked locking) and **per key** — asking for
a different checkpoint or device builds a fresh segmenter instead of silently
reusing the first:

```python
from sltk.segmentation import TransformerSegmenterConfig

seg = get_segmenter("transformer", config=TransformerSegmenterConfig(
    checkpoint_path="experiment.ckpt", device="cuda:1",
))   # separate cache entry
```

The checkpoint is resolved (when `checkpoint_path` is `None`) by the config's
`__post_init__` from `SLTK_SEGMENTOR_CHECKPOINT` or the bundled weights
directory. The segmenter runs on a single `.h5` file (or a directory of them)
and pairs with `save_predictions` for file output:

```python
from sltk.segmentation import save_predictions, OutputFormat

# One-shot file -> file (handles a single .h5 or a directory of them)
preds = seg.run_h5("hands.h5")              # {video_name: (T,) BIO tensor}
save_predictions(preds, "out.eaf", OutputFormat.ELAN, fps=25.0, media_path="clip.mp4")

# Pre-loaded features -> labels
labels = seg.predict(features, include_begin=True)
```

Turn the labels into time segments with `extract_segments`:

```python
from sltk.segmentation.postprocess import extract_segments
spans = extract_segments(labels)   # [(start_frame, end_frame), ...]
```

!!! note "Swapping the model"
    The `"transformer"` backend wraps the `Transformer_Encoder` architecture, so
    a *new* checkpoint of the same architecture needs **no code** — just point
    `TransformerSegmenterConfig(checkpoint_path=...)` (or
    `SLTK_SEGMENTOR_CHECKPOINT`) at it. A *different* architecture is a new
    backend: subclass `BaseSegmenter` and `register_segmenter(...)`; see
    [Extending SLTK › New segmenter](../extending.md#new-segmenter).

See the [Segmentation tutorial](../tutorials/segmentation.md).

---

## Non-manual signals

Non-manual-signal detection follows the same shape, even though the `"teaser"`
backend holds no heavy torch model (it's numpy/scipy). The base class is
`sltk.nms.base.BaseNMSDetector` and the config is `NMSConfig`;
`get_nms_detector()` returns a cached detector:

```python
from sltk.nms import get_nms_detector, NMSConfig

det = get_nms_detector("teaser", config=NMSConfig(
    detectors={"all"},     # or a subset: {"blink", "nod", "mouth", "gaze"}
))
result = det.detect("clip_teaser.h5")
blinks, nms_events, quality = result        # DetectionResult is tuple-unpackable

# Optional second step: serialise to ELAN / CSV / JSON
paths = det.export(
    result, "clip_teaser.h5",
    output_dir="nms_out/", formats=["elan", "csv"],
    media_path="clip.mp4",
)
```

`detect()` reads the true `fps` from the H5, computes validity masks and
(optionally) adaptive thresholds, then dispatches to each registered *signal*
detector. The `NMSConfig.detectors` set selects which signals run (`{"all"}`
expands to `ALL_DETECTORS`: nod, shake, tilt, mouth, eyebrow, gaze, squint,
lips — plus `blink`). Thresholds fall back **user override → adaptive → default**
(`THRESHOLD_DEFAULTS` in `sltk/nms/constants.py`).

Gaze additionally needs NLF eye pose; point `NMSConfig(smpl_path=...)` /
`smpl_root` at the NLF H5 or it is skipped.

!!! note "Two registries"
    `get_nms_detector` selects the detector *backend* (which model/pipeline);
    today only `"teaser"`. The per-*signal* detectors (blink, nod, mouth, …) have
    their own `@register_detector` registry in `sltk.nms.detectors.registry`,
    which the `teaser` backend uses internally — a separate, lower level.

See the [Non-Manual Signals tutorial](../tutorials/nms.md) and, to add your own,
[Extending SLTK › New NMS detector](../extending.md#new-nms-detector).

---

## Index detection

Index detection classifies each sign segment as *index* (pointing) or
*lexical* from NLF body + WiLoR hand keypoints. The config is
`IndexDetectorConfig`, and `get_index_detector()` returns a cached detector
keyed on `(name, language, weights_dir, device, threshold)`. The only built-in
backend is `"ipn"` (the Index Proposal Network), with one released model per
sign language:

```python
from sltk.indexing import get_index_detector

det = get_index_detector(language="bsl")      # builds + loads + caches on first call
det = get_index_detector(language="bsl")      # same object, no reload
det_dgs = get_index_detector(language="dgs")  # different model, separate cache entry

preds = det.predict_segments("clip_nlf.h5", "clip_wilor.h5", [(10, 34), (40, 58)])
```

`sltk.indexing` itself is torch-free to import. Torch (>= 2.9) is loaded only
when the detector module is first used. `reset_index_detectors()` clears the
cache.

!!! note "Duck-typed contract"
    `BaseIndexDetector` documents the contract a backend must satisfy
    (`from_pretrained`, `predict`, `predict_batch`, `predict_proba`,
    `predict_proba_batch`, `preprocess`, `trained_on`, `threshold`). The `ipn`
    backend's `IndexDetector` satisfies it by duck typing rather than
    subclassing, so its public API stays identical to the original `ipn`
    package.

See the [Index Detection tutorial](../tutorials/indexing.md) and, to add your
own, [Extending SLTK › New index-detection backend](../extending.md#new-index-detection-backend).

---

## Embedding

Gloss spotting splits into two registry-driven backends that compose: an
**embedder** (`BaseVideoEmbedder`) turns video into vectors, and a **spotter**
(`BaseSpotter`) matches segments against a dictionary using an embedder.
`get_embedder()` and `get_spotter()` are the cached accessors; the reference
backend is `"signrep"` for both:

```python
from sltk.embedding import get_embedder, get_spotter
from sltk.embedding.similarity import SimilaritySearch, EmbeddingStore

embedder = get_embedder("signrep")            # cached SignRep model (768-dim)
search = SimilaritySearch(embedder, store=EmbeddingStore("index.h5"))
search.index_video("hello.mp4", gloss="HELLO")
search.find_similar("query.mp4", top_k=5)

spotter = get_spotter("signrep")              # wires in a cached embedder
result = spotter.spot_from_video("clip.mp4", "segments.json", ["dict/"])
```

The reference embedder is checkpoint-swappable via config kwargs on
`get_embedder("signrep", checkpoint=...)` or `SLTK_SIGNREP_CHECKPOINT`. The
spotter's `embedder=` argument lets you swap the embedding backend independently
of the matching logic. See the
[Gloss Spotting tutorial](../tutorials/similarity.md) and
[Extending SLTK › New spotter / embedding backend](../extending.md#new-spotter-embedding-backend).

`"signmatch"` is a second backend pair. Its embedder owns how a dictionary clip
becomes one vector (a learned head rather than pooled windows), so
`get_spotter("signmatch")` picks the matching embedder by default. Most code
uses its high-level `SignMatcher` instead; see
[Matching Dictionary Signs with SignMatch](../tutorials/signmatch.md).

---

## Putting the runners together

The `sltk pipeline` CLI command is the orchestrator that chains these runners —
extract (WiLoR + TEASER) → segment → spot → detect NMS → assemble ELAN — so you
rarely wire them by hand:

```bash
sltk pipeline video.mp4 -o output/      # one command, all runners
```

Index detection is not part of `sltk pipeline` yet. Run `sltk index` on the
pipeline's NLF + WiLoR H5 files and segments afterwards (see the
[Index Detection tutorial](../tutorials/indexing.md)).

The [End-to-End Pipeline tutorial](../tutorials/full_pipeline.md) shows the same
flow in Python, runner by runner.
