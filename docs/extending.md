# Extending VLT

VLT is built around a small set of extension points so you can add a new
extraction backend, dataset, metric, pose format, NMS detector, or annotation
converter without touching unrelated code. Each recipe below lists the exact
files to touch, the base class / registry / decorator to use, and a link to the
canonical existing example to copy from.

For the bigger picture (subsystem map, dependency direction, data contracts,
H5 schemas) read the [Architecture](architecture.md) page.

!!! note "How registration works"
    VLT has **four flavours of extension point** — match the recipe to the flavour:

    | Flavour | Mechanism | Points |
    |---------|-----------|--------|
    | Decorator registry | `@register_*(...)` records into a module dict; found by `list_*()` / `get_*()` | pose format, annotation converter, metric, per-signal NMS detector |
    | Lazy-string registry | `register_*(name, module=…, class=…, config_class=…)` — a **function** call with string import-coordinates (lazy, no torch import), resolved through a cached `get_*()` accessor | extractor, segmenter, embedder, spotter, NMS detector backend, index detector |
    | Base class + dict | subclass an ABC, then add a `DATASETS` entry | dataset loader |
    | Dispatch convention | produce the right output contract; reuse the shared downstream layer | visualization drawer, CLI subcommand |

    Every heavy backend now shares the **same shape** — an ABC base class + a
    `Config` dataclass + a lazy by-name registry + a cached `get_*()` accessor
    (`register_extractor`/`get_extractor`, `register_segmenter`/`get_segmenter`,
    `register_embedder`/`get_embedder`, `register_spotter`/`get_spotter`,
    `register_nms_detector`/`get_nms_detector`,
    `register_index_detector`/`get_index_detector`). The `@register_*` decorators
    (`@register_format`, `@register_converter`, `@register_metric`,
    `@register_detector`) are live too. For a runnable, CPU-only walkthrough of
    every recipe below (including a worked new segmenter and new spotter), see
    **`notebooks/10_extending_vlt.ipynb`**.

All public functions and classes follow the **Google docstring style** with
`Args:` / `Returns:` / `Raises:` sections (see [CONTRIBUTING.md](contributing.md)).

---

## New extractor backend

Add a pose-extraction backend (a new model that turns video into a
`PoseSequence` + H5 file).

**Files to touch**

1. `vlt/extraction/<name>_deps/` — vendor the upstream model code here (excluded
   from linting; see [CONTRIBUTING.md](contributing.md)).
2. `vlt/extraction/<name>.py` — the thin VLT wrapper: a config dataclass plus a
   `PoseExtractor` subclass.
3. `vlt/extraction/registry.py` — add a `register_extractor(...)` call (see below)
   so `get_extractor()` / `list_extractors()` can resolve your backend lazily.
4. `vlt/extraction/__init__.py` — add the lazy `__getattr__` branch and the
   `__all__` entries so the class imports without pulling torch at package import.
5. `vlt/cli/_helpers.py` — add the backend name to `EXTRACTOR_BACKENDS` if it
   should be accessible from the `vlt extract` CLI (the `extract` command in
   `vlt/cli/commands/extract.py` reads its choices from there).

**Base class / registry**

Subclass `vlt.extraction.base.PoseExtractor` (an `ABC`). The subclass contract:

- Implement the abstract members: `name` (property), `output_format` (property),
  `load_model()`, `extract_from_video()`, `extract_from_frames()`.
- `extract_from_video()` must auto-call `load_model()` if not yet loaded, write
  an H5 to `output_path` when it is not `None` (and write nothing when `None`),
  and capture failures in `ExtractionResult.errors` rather than raising.
- Support the context-manager protocol for cleanup (`PoseExtractor` already
  provides `close()` / `__del__`).
- Take a config dataclass that extends `vlt.extraction.base.ExtractionConfig`.

Return an `vlt.extraction.base.ExtractionResult` (`poses`, `metadata`,
`num_frames`, `num_detections`, `fps`, `errors`). Use the base helpers
`decode_video_frames` / `read_video_frames` / `get_video_info` to read video and
`self.save_results(...)` (or `vlt.io.h5.save_poses_h5`) to write H5.

```python
# vlt/extraction/mymodel.py
from dataclasses import dataclass
from vlt.extraction.base import ExtractionConfig, ExtractionResult, PoseExtractor

@dataclass
class MyModelConfig(ExtractionConfig):
    crop_scale: float = 1.4

class MyModelExtractor(PoseExtractor):
    @property
    def name(self) -> str:
        return "mymodel"

    @property
    def output_format(self) -> str:
        return "mymodel"  # the data.formats id this writes

    def load_model(self, **kwargs) -> None:
        from vlt.extraction.mymodel_deps import build_model  # lazy heavy import
        self._model = build_model(self.config.device)
        self._initialized = True

    def extract_from_video(self, video_path, output_path=None) -> ExtractionResult:
        ...

    def extract_from_frames(self, frames, fps=25.0) -> ExtractionResult:
        ...
```

Then register it in `vlt/extraction/registry.py`. **`register_extractor` is a
function call, not a class decorator** — it takes *string* import-coordinates so
the registry can list/resolve backends without importing torch:

```python
# vlt/extraction/registry.py (next to the existing register_extractor(...) calls)
register_extractor(
    "mymodel",
    module="vlt.extraction.mymodel",
    extractor_class="MyModelExtractor",
    config_class="MyModelConfig",
)
```

`get_extractor("mymodel")` now returns `(MyModelExtractor, MyModelConfig)` and the
name appears in `list_extractors()`.

If you add a new on-disk format, also register it under
[New pose format](#new-pose-format).

**Canonical example:** `vlt/extraction/teaser.py` (FLAME face) — a self-contained
wrapper with a config dataclass, `_save_*_results`, and `_to_pose_sequence`.
`vlt/extraction/mediapipe.py` is the simplest (CPU-only) reference.

---

## New dataset loader

Add a loader for a sign-language dataset that yields `Sample` objects.

**Files to touch**

1. `vlt/data/datasets/<name>.py` — the `BaseDataset` subclass.
2. `vlt/data/datasets/__init__.py` — import it, add it to the `DATASETS` registry
   dict (and `LANGUAGE_DATASETS` for the relevant sign language), and add it to
   `__all__`.

**Base class / registry**

Subclass `vlt.data.datasets.base.BaseDataset` (an `ABC`). Set the class
attributes `NAME`, `TASKS`, `LANGUAGES`, `CITATION`, and implement the two
abstract methods:

- `_load_index() -> list[str]` — build the list of sample IDs for the current split.
- `_load_sample(sample_id: str) -> Sample` — load one `Sample`.

`BaseDataset` provides `__len__`, `__getitem__`, `__iter__`, `get_by_id`,
`summary`, pose loading (`_load_poses_for_sample`), and unified-annotation
support (`_load_unified_index` / `_load_from_unified`) for free.

Registration is a dict entry (the dataset "registry" is the `DATASETS` map used
by `get_dataset()` / `list_datasets()`):

```python
# vlt/data/datasets/__init__.py
from vlt.data.datasets.mydataset import MyDataset
DATASETS = {
    ...,
    "mydataset": MyDataset,
}
LANGUAGE_DATASETS = {
    "asl": [..., "mydataset"],
}
```

**Canonical example:** `vlt/data/datasets/wlasl.py` (isolated-sign loader) and
`vlt/data/datasets/bslcp.py` (continuous, ELAN-backed). Both subclass
`BaseDataset` and are wired into `DATASETS`.

---

## New metric

Add an evaluation metric for translation, production (pose/video), or
segmentation.

**Files to touch**

1. `vlt/metrics/{translation,production,segmentation}.py` — add the metric
   function to the appropriate module.
2. `vlt/metrics/registry.py` — add scale metadata to `METRIC_INFO` (`scale`,
   `higher_is_better`) so cheat-sheets and `get_metric_info()` can interpret it.
3. The module's `__all__` and the aggregate `__all__` in
   `vlt/metrics/__init__.py`.
4. The relevant high-level wrapper so the metric is selectable by key (see the
   important caveat below).
5. `vlt/cli/commands/evaluate.py` — add the key to the `evaluate` subcommand's
   accepted metric names if it should be CLI-selectable.

**Pattern**

Metrics are plain functions, not classes. Decorate translation/production metrics
with the live `@register_metric(name, kind)` decorator (`kind` is
**`"translation"` or `"production"` only**). Match the conventions of the module:

- Translation metrics take `(predictions: list[str], references: list[str], ...)`
  and return a float (see `bleu_score`, `chrf_score`).
- Production pose metrics take numpy arrays of shape `(T, N, C)` (single frames
  `(N, C)` also accepted), NaN-mask invalid joints, and return a float (see
  `mpjpe`, `pa_mpjpe`).
- Segmentation metrics take `SegmentList` predictions/references (see
  `boundary_f1`, `segment_iou`).

```python
# vlt/metrics/translation.py
from vlt.metrics.registry import register_metric

@register_metric("mynew", "translation")   # kind: "translation" | "production"
def mynew_score(predictions: list[str], references: list[str]) -> float:
    """One-line summary.

    Args:
        predictions: Hypothesis strings.
        references: Reference strings.

    Returns:
        Score in [0, 1]; higher is better.
    """
    ...
```

`@register_metric` makes the metric available through the **registry layer**
(`get_metric("mynew", "translation")`, `list_metrics("translation")`).

!!! warning "The registry layer is not the wrapper"
    `@register_metric` alone does **not** make a metric selectable through the
    high-level `translation_metrics(metrics=["mynew"])` wrapper. That wrapper
    validates and dispatches against a *hard-coded* tuple,
    `_TRANSLATION_DISPATCH_ORDER` in `vlt/metrics/translation.py` — so you must
    also add `"mynew"` to that tuple. `production_metrics` works the same way.
    **Segmentation metrics are not registry-backed at all** — there is no
    `@register_metric` for them; wire a new one through the `segmentation_metrics`
    wrapper and `__all__` only.

**Canonical example:** `vlt/metrics/translation.py:chrf_score`
(`@register_metric("chrf", "translation")`, listed in `_TRANSLATION_DISPATCH_ORDER`,
and exported from `__all__`). `vlt/metrics/production.py:mpjpe` is the canonical
pose-metric example.

---

## New pose format

Add support for a new on-disk pose format (a new way to load/save a
`PoseSequence`).

**Files to touch**

- `vlt/data/formats.py` — add a format handler class decorated with
  `@register_format`. This is the canonical, already-working registry.

**Decorator**

Use `vlt.data.formats.register_format(name, **info)`. Decorate a class exposing
static `load(path, fps, **kwargs) -> PoseSequence` and/or
`save(poses, path, **kwargs)` methods. The decorator registers `load` into
`_FORMAT_LOADERS`, `save` into `_FORMAT_SAVERS`, and `**info` (e.g.
`num_keypoints`, `keypoint_type`, `description`) into `_FORMAT_INFO` (surfaced by
`list_formats()`).

```python
# vlt/data/formats.py
@register_format("myformat", num_keypoints=21, keypoint_type="hand",
                 description="My custom hand format")
class MyFormat:
    @staticmethod
    def load(path, fps, **kwargs) -> PoseSequence:
        ...
        return PoseSequence(data=data, fps=fps, format="myformat", ...)

    @staticmethod
    def save(poses, path, **kwargs):
        ...
```

Once registered, `load_poses(path, format="myformat", fps=...)`,
`PoseSequence.load(...)`, and `save_poses(...)` route to your handler
automatically. If your format shares a keypoint layout with an existing family,
add it to the `_FAMILY` map in `convert_poses` so relabelling conversions work.

**Canonical example:** `vlt/data/formats.py:WiLoRFormat` (the sparse-to-dense H5
densification reference), with `SMPLXFormat` and `MediaPipeFormat` alongside it.

---

## New NMS detector

Add a non-manual-signal detector (a new behaviour detected from TEASER/NLF face
data, emitted as `NMSEvent`s on its own ELAN tier).

!!! info "Two NMS registries — pick the level"
    Most additions are a new **per-signal** detector (blink, nod, mouth, …) that
    plugs into the existing `"teaser"` backend — that's the recipe below, using
    the `@register_detector` decorator registry in
    `vlt/nms/detectors/registry.py`. A whole new detection **backend** (a
    different model/pipeline that produces events) is the higher level: subclass
    `vlt.nms.base.BaseNMSDetector` + an `NMSConfig`, then
    `register_nms_detector("name", module=…, detector_class=…, config_class=…)`
    in `vlt/nms/registry.py`, and resolve via `get_nms_detector("name")` —
    exactly the extractor/segmenter shape.

**Files to touch (new per-signal detector)**

1. `vlt/nms/detectors/<name>.py` — the `detect_<name>(...)` function that returns
   `list[NMSEvent]` (or add to an existing module, e.g. `head.py`, `mouth.py`,
   `eyes.py`).
2. `vlt/nms/detectors/registry.py` — wrap it in a `run(ctx, events)` callable and
   register that with `@register_detector(name, requires=(...))`.
3. `vlt/nms/constants.py` — add the detector name to the `ALL_DETECTORS` set, and
   any tunable defaults to `THRESHOLD_DEFAULTS`.
4. `vlt/nms/detectors/__init__.py` — re-export the new `detect_<name>` function.
5. `vlt/nms/detectors/pipeline.py` — only if the detector needs a *new signal*:
   add it to the `ctx` dict built in `detect_all_nms`. And `vlt/nms/teaser_detector.py`
   only if that signal must be loaded from the H5 (gaze, e.g., loads NLF eye pose).

**Pattern**

Each per-signal detector is a `detect_<name>(...)` function returning
`list[NMSEvent]` (`vlt.nms.models.NMSEvent`) tagged with its ELAN `tier`/`label`.
It is wired into the pipeline through the **declarative registry**
(`vlt/nms/detectors/registry.py`): `@register_detector(name, requires=(...))`
appends a `DetectorSpec(name, requires, run)` to `DETECTOR_REGISTRY`. The
orchestrator `detect_all_nms` iterates that registry, **skips specs whose
`requires` context signals are `None` or were not requested**, and invokes each
`run(ctx, events)` — which reads what it needs from `ctx` and appends events. The
`"teaser"` backend (`get_nms_detector("teaser").detect(...)`) drives this,
selecting detectors via `NMSConfig.detectors` (`{"all"}` expands to
`ALL_DETECTORS`).

```python
# vlt/nms/detectors/mysignal.py
from ..models import NMSEvent

def detect_mysignal(signal, successful_frames, valid, segments, *,
                    tier="MY-SIGNAL", threshold=0.05, idx_to_frame=None,
                    fps=25) -> list[NMSEvent]:
    """Detect MY-SIGNAL events. Returns a list of NMSEvent on the MY-SIGNAL tier."""
    ...
```

```python
# vlt/nms/detectors/registry.py
@register_detector("mysignal", requires=("expression",))
def _run_mysignal(ctx: dict, events: list) -> None:
    events.extend(detect_mysignal(
        ctx["expression"], ctx["successful_frames"], ctx["valid"], ctx["segments"],
        threshold=ctx["lip_threshold"], idx_to_frame=ctx["idx_to_frame"], fps=ctx["fps"],
    ))
```

**Canonical example:** `vlt/nms/detectors/registry.py:_run_mouth`
(`@register_detector("mouth", requires=("expression",))`) calling
`detect_mouth_open` / `detect_lip_activity` from `mouth.py`, with the name listed
in `ALL_DETECTORS` (`vlt/nms/constants.py`).

---

## New annotation converter

Add a converter from a raw third-party annotation format to VLT's unified
annotation JSON.

**Files to touch**

- `vlt/io/converters.py` — add a converter function decorated with
  `@register_converter`. This is the canonical, already-working registry.
- `vlt/io/__init__.py` — add the function to `__all__` if it should be importable
  from `vlt.io`.

**Decorator**

Use `vlt.io.converters.register_converter(name)`. The decorated function reads
the raw format, builds `Segment` / `SegmentList` / `Sample` objects, and writes
the unified annotation with `write_unified_annotation`. Registration makes the
converter discoverable via `get_converter(name)` / `list_converters()`.

```python
# vlt/io/converters.py
@register_converter("myformat")
def convert_myformat(input_path, output_path, dataset, **kwargs):
    """Convert MyFormat annotations to VLT unified format.

    Returns:
        Path to the written unified annotation JSON.
    """
    ...
    sample = Sample(id=..., segments=SegmentList([...]), dataset=dataset)
    return write_unified_annotation(sample, output_path, source_format="myformat")
```

**Canonical example:** `vlt/io/converters.py:convert_elan` (ELAN `.eaf` →
unified) and `convert_wlasl_json`, both registered with `@register_converter` and
exported from `vlt/io/__init__.py`.

---

## New segmenter

Add a sign-boundary detector (turns per-frame features into per-frame BIO
labels). Segmenters use the same registry shape as extractors: a `BaseSegmenter`
ABC + a `SegmenterConfig`, registered lazily by name and resolved through the
cached `get_segmenter(name, config=...)` accessor.

**(A) Same architecture, new weights — no code.** The `"transformer"` backend
wraps the `Transformer_Encoder` architecture loaded from a Lightning `.ckpt`. For
a new checkpoint of the *same* architecture, just point its config at it (the
gloss-head size is auto-derived from the checkpoint):

```python
from vlt.segmentation import get_segmenter, TransformerSegmenterConfig
seg = get_segmenter("transformer",
                    config=TransformerSegmenterConfig(checkpoint_path="my.ckpt"))
seg.run_h5("hands.h5")                       # cached per (name, full config)
# or: export VLT_SEGMENTOR_CHECKPOINT=/path/to/my.ckpt   (used when checkpoint_path is None)
```

**(B) A brand-new boundary model — a new backend.** Subclass
`vlt.segmentation.base.BaseSegmenter` + a `SegmenterConfig` subclass, then
register it. The base provides `load_features`, `run_h5`, and the
context-manager lifecycle; you implement the four abstract members. `predict`
must return a 1-D per-frame **BIO** label tensor (`0=OUT, 1=IN, 2=BEGIN`); the
model-agnostic downstream layer (`postprocess.py` / `output.py`) gives you
JSON/ELAN/PT export for free.

```python
# vlt/segmentation/mysegmenter.py
from dataclasses import dataclass
import torch
from vlt.segmentation.base import BaseSegmenter, InputSpec, SegmenterConfig
from vlt.segmentation.postprocess import label_fixes

@dataclass
class MySegmenterConfig(SegmenterConfig):
    crop_scale: float = 1.0

class MySegmenter(BaseSegmenter):
    @property
    def name(self) -> str:
        return "mysegmenter"

    @property
    def input_spec(self) -> InputSpec:                  # the feature contract
        return InputSpec(feature_dim=192, source_format="wilor", fps=50.0)

    def load_model(self, **kwargs) -> None:
        self._model = ...                               # lazy heavy import here
        self._initialized = True

    def predict(self, features: torch.Tensor, include_begin=None) -> torch.Tensor:
        if not self._initialized:
            self.load_model()
        labels = ...                                    # your model: 0=OUT, 1=IN
        return label_fixes(labels)                      # inserts BEGIN(2) tags
```

Then register it lazily (string coordinates, no torch import at registration):

```python
# vlt/segmentation/registry.py (next to the existing register_segmenter(...) call)
register_segmenter(
    "mysegmenter",
    module="vlt.segmentation.mysegmenter",
    segmenter_class="MySegmenter",
    config_class="MySegmenterConfig",
)
```

`get_segmenter("mysegmenter")` now returns a cached, loaded instance and the name
appears in `list_segmenters()`. The default 192-dim feature contract
(`source_format="wilor"`) is loaded by `BaseSegmenter.load_features` (per hand:
`global_orient` 6D + 15 joints × 6D = 96; two hands = 192). If your model needs
different inputs, set a different `input_spec.source_format` and override
`load_features` to produce `(T, D)`.

**Files to touch:** `vlt/segmentation/<name>.py` (your `BaseSegmenter` subclass +
config), `vlt/segmentation/registry.py` (the `register_segmenter(...)` call);
reuse `postprocess.py` + `output.py` unchanged; `vlt/cli/commands/segment.py` /
`--segmenter` choices if CLI-exposed.

**Canonical example:** `vlt/segmentation/transformer_segmenter.py`
(`TransformerSegmenter` / `TransformerSegmenterConfig`, registered in
`registry.py`) and the shared contract in `postprocess.extract_segments` /
`output.save_predictions`. **Hands-on:** `notebooks/10_extending_vlt.ipynb` §1.

---

## New index-detection backend

Add a model that classifies a sign segment (body + hand 3D keypoints) as
*index* (pointing) or *lexical*. Index detectors use the same registry shape
as the other backends: a `BaseIndexDetector` contract (documented, not
subclassed by `ipn` — see below) + an `IndexDetectorConfig`, registered lazily
by name and resolved through the cached `get_index_detector(name, language=...)`
accessor. The default (and only built-in) backend is `"ipn"` (`IndexDetector`,
the Index Proposal Network).

**Files to touch:** `vlt/indexing/<name>.py` (your detector + config), plus a
`register_index_detector(...)` call in `vlt/indexing/registry.py`.

```python
# vlt/indexing/registry.py (next to the existing register_index_detector(...) call)
register_index_detector(
    "mymodel",
    module="vlt.indexing.mymodel",
    detector_class="MyIndexDetector",
    config_class="MyIndexDetectorConfig",
)
```

`get_index_detector("mymodel", language="bsl")` then resolves the backend,
builds its config, and calls `MyIndexDetector.from_pretrained(weights_path,
device=..., threshold=...)`, caching the loaded instance.

**Canonical example:** `vlt/indexing/detector.py` (`IndexDetector`, ported
from the standalone `ipn` package with only imports and formatting changed,
plus the VLT-specific `predict_segments` — it satisfies
`BaseIndexDetector`'s contract (`predict` / `predict_batch` / `predict_proba` /
`predict_proba_batch` / `preprocess` / `trained_on` / `threshold`) by duck
typing rather than subclassing, so its public API stays identical to the
original package) and `vlt/indexing/base.py` (`IndexDetectorConfig`,
`resolve_index_weights_dir`).

---

## New spotter / embedding backend

Add a gloss-spotting / video-embedding model, a new pooling strategy, or a new
similarity index. Embedders and spotters are two parallel registries that
compose: an **embedder** turns video into vectors, a **spotter** matches segments
against a dictionary using an embedder. Both use the registry shape — a base
class + a config + a lazy registry + a cached `get_*()` accessor.

**(A) A new embedder backend.** Subclass
`vlt.embedding.base.BaseVideoEmbedder` + a config, then register it. The
embedder owns the heavy model and exposes both the duck-typed contract
`SimilaritySearch` needs (`embed_video` / `embed_frames` / `is_loaded` /
`embedding_dim`) and the windowed contract a spotter consumes (`embed_windows` /
`embed_segment_crops`).

An embedder of **pose clips** rather than video subclasses
`vlt.embedding.base.BasePoseEmbedder` instead (torch-free base; implement `load`,
`is_loaded`, `embedding_dim`, `device` and `embed_poses`; `embed_batch`, `embed_h5` and
the `embed_video` alias that `SimilaritySearch` calls come with it). Register it the same
way; the reference is `"signseek"` (`SignSeekEmbedder`, see the
[SignSeek API reference](api/signseek.md)). A spotter needs a `BaseVideoEmbedder`:
`get_spotter` rejects a pose embedder with a `TypeError`.

```python
# vlt/embedding/myembedder.py
from dataclasses import dataclass
from vlt.embedding.base import BaseVideoEmbedder

@dataclass
class MyEmbedderConfig:
    device: str = "auto"

class MyEmbedder(BaseVideoEmbedder):
    @property
    def embedding_dim(self) -> int: return 768
    def load(self) -> None: ...
    def is_loaded(self) -> bool: ...
    def embed_video(self, video_path, aggregation="mean", return_all_segments=False): ...
    # ...plus embed_frames / embed_windows / embed_segment_crops / device / segment_length
```

```python
# vlt/embedding/registry.py
register_embedder(
    "myembedder",
    module="vlt.embedding.myembedder",
    embedder_class="MyEmbedder",
    config_class="MyEmbedderConfig",
)
```

`get_embedder("myembedder")` returns a cached, loaded instance.
`SimilaritySearch(get_embedder("myembedder"))` then indexes/searches with it; the
index is `EmbeddingStore` (HDF5 cosine store) and the kernel is
`compute_cosine_similarity` / `compute_cosine_distance_matrix` — swap either
independently.

**(B) A new spotter backend.** Subclass `vlt.embedding.base.BaseSpotter` (it
consumes a `BaseVideoEmbedder`) and `register_spotter(...)`; resolve via
`get_spotter("myspotter", embedder="signrep")`. The reference backend is
`"signrep"` for both embedder and spotter; the reference embedder is
checkpoint-swappable via `get_embedder("signrep", checkpoint=...)` or
`VLT_SIGNREP_CHECKPOINT`.

```python
# vlt/embedding/registry.py
register_spotter("myspotter", module="vlt.embedding.myspotter", spotter_class="MySpotter")
```

**(C) A new pooling strategy — append to a dict.** Two registries in
`vlt/embedding/spotting_core.py` (re-exported from `vlt.embedding`):
`POOLING_METHODS` pools a dictionary clip's windows into one vector
(`(features, active_probs=None, **kw) -> vector`, consumed by
`extract_dictionary`); `SEGMENT_POOLING` pools a query segment's per-window
similarities (`(sims) -> per-entry scores`, consumed when matching). Define a
function and insert it.

```python
from vlt.embedding import POOLING_METHODS, SEGMENT_POOLING
POOLING_METHODS["my_pool"] = lambda features, active_probs=None, **kw: features.mean(0)
SEGMENT_POOLING["my_seg"] = lambda sims: sims.median(dim=0).values
```

**Files to touch:** a new embedder/spotter class under `vlt/embedding/` +
`vlt/embedding/registry.py` (`register_embedder` / `register_spotter`);
`vlt/embedding/spotting_core.py` for new pooling; `vlt/embedding/__init__.py`
`__all__`/`__getattr__` if public.

`get_spotter(name)` uses the embedder registered under the same name (or
`signrep` when there is none) unless `embedder=` says otherwise, so register both under one name when they belong
together. Give the embedder a `name` class attribute: saved dictionaries record
it, and loading another model's dictionary raises an error. `SignRepSpotter`
reads the window length and vector size from its embedder, so a new model can
often reuse it and override only `extract_dictionary`, as `SignMatchSpotter`
does.

**Canonical example:** `vlt/embedding/pipeline.py:SignRepVideoEmbedder` /
`SignRepSpotter` (reference backends, registered in `registry.py`);
`vlt/embedding/signmatch/` (a second backend with its own dictionary head),
`vlt/embedding/similarity.py:SimilaritySearch` (consumes any
`BaseVideoEmbedder`), and the `pool_*` / `segment_pool_*` functions. **Hands-on:**
`notebooks/10_extending_vlt.ipynb` §2.

---

## New visualization drawer

Add a 2D skeleton overlay for a new pose format.

There is no registry — `vlt/visualization/frames/overlay.py:_draw_detections`
dispatches on `viz_type` (wilor / nlf / teaser / mediapipe / rtmpose) to a
`draw_<fmt>(frame, ...)` in `vlt/visualization/skeleton.py`, which draws using a
module-level `<FMT>_CONNECTIONS` edge list.

**Files to touch:**

1. `vlt/visualization/skeleton.py` — add `draw_<fmt>(frame, kpts, ...)` and a
   `<FMT>_CONNECTIONS` edge list; export `draw_<fmt>` in
   `vlt/visualization/__init__.py` `__all__`.
2. `vlt/visualization/frames/overlay.py` — add an `elif viz_type == "<fmt>":`
   branch in `_draw_detections` and a `_get_<fmt>_frame` per-frame extractor.
3. `vlt/visualization/frames/_common.py:parse_viz_spec` — only if a new spec
   keyword is needed.

**Canonical example:** `vlt/visualization/skeleton.py:draw_wilor_hands` (+
`HAND_CONNECTIONS`) wired in `overlay.py:_draw_detections` under `viz_type == "wilor"`.

---

## New CLI subcommand

Add a `vlt <command>`.

Commands are defined per-topic in `vlt/cli/commands/*.py` and attached to the
Click group with `main.add_command(...)` in `vlt/cli/main.py`. There is **no
auto-discovery** — you import and add it.

```python
# vlt/cli/commands/hello.py
import click

@click.command()
@click.argument("name")
def hello(name):
    """Say hello."""
    click.echo(f"Hello {name}")

# vlt/cli/commands/__init__.py  -> export `hello`
# vlt/cli/main.py
from vlt.cli.commands.hello import hello
main.add_command(hello)
```

**Files to touch:** `vlt/cli/commands/<topic>.py`,
`vlt/cli/commands/__init__.py`, `vlt/cli/main.py`. The entry point is
`vlt = "vlt.cli.main:main"` in `pyproject.toml`.

**Canonical example:** `vlt/cli/commands/segment.py` (the `segment` and `spot`
commands), wired in `vlt/cli/main.py`.

---

## Checklist before opening a PR

- [ ] Use the right seam: a `@register_*` decorator, a lazy-string registry
      (`register_extractor` / `register_segmenter` / `register_embedder` /
      `register_spotter` / `register_nms_detector` / `register_index_detector`),
      or a base-class + dict (`BaseDataset`) — so the new thing is discoverable
      through its `get_*()`.
- [ ] Google-style docstrings with `Args` / `Returns` / `Raises` on public API.
- [ ] Add it to the relevant `__all__` (and `DATASETS` / `EXTRACTOR_BACKENDS` /
      `ALL_DETECTORS` / `_TRANSLATION_DISPATCH_ORDER` / `METRIC_INFO` as applicable).
- [ ] A targeted test next to the existing examples (see `tests/`).
- [ ] `black vlt/ && ruff check vlt/ && mypy vlt/` pass (vendored `*_deps` are
      excluded).
- [ ] For a runnable walkthrough of any recipe, mirror
      `notebooks/10_extending_vlt.ipynb`.
