# Extending SLTK

SLTK is built around a small set of extension points so you can add a new
extraction backend, dataset, metric, pose format, NMS detector, or annotation
converter without touching unrelated code. Each recipe below lists the exact
files to touch, the base class / registry / decorator to use, and a link to the
canonical existing example to copy from.

For the bigger picture (subsystem map, dependency direction, data contracts,
H5 schemas) read the [Architecture](architecture.md) page.

!!! note "How registration works"
    SLTK has **five flavours of extension point** — match the recipe to the flavour:

    | Flavour | Mechanism | Points |
    |---------|-----------|--------|
    | Decorator registry | `@register_*(...)` records into a module dict; found by `list_*()` / `get_*()` | pose format, annotation converter, metric, NMS detector |
    | Function registry | `register_extractor(name, module=…, extractor_class=…, config_class=…)` — a **function** call with string import-coordinates (lazy, no torch import), *not* a decorator | extractor backend |
    | Base class + dict | subclass an ABC, then add a `DATASETS` entry | dataset loader |
    | Duck-typed contract | implement methods/attributes; pass the object in (no registration) | spotter / embedding backend |
    | Convention only | produce the right output contract; reuse the shared downstream layer (no registry yet) | segmenter |

    All four `@register_*` decorators (`@register_format`, `@register_converter`,
    `@register_metric`, `@register_detector`) **and** `register_extractor(...)`
    are live today. For a runnable, CPU-only walkthrough of every recipe below
    (including a worked new segmenter and new spotter), see
    **`notebooks/10_extending_sltk.ipynb`**.

All public functions and classes follow the **Google docstring style** with
`Args:` / `Returns:` / `Raises:` sections (see [CONTRIBUTING.md](contributing.md)).

---

## New extractor backend

Add a pose-extraction backend (a new model that turns video into a
`PoseSequence` + H5 file).

**Files to touch**

1. `sltk/extraction/<name>_deps/` — vendor the upstream model code here (excluded
   from linting; see [CONTRIBUTING.md](contributing.md)).
2. `sltk/extraction/<name>.py` — the thin SLTK wrapper: a config dataclass plus a
   `PoseExtractor` subclass.
3. `sltk/extraction/registry.py` — add a `register_extractor(...)` call (see below)
   so `get_extractor()` / `list_extractors()` can resolve your backend lazily.
4. `sltk/extraction/__init__.py` — add the lazy `__getattr__` branch and the
   `__all__` entries so the class imports without pulling torch at package import.
5. `sltk/cli/_helpers.py` — add the backend name to `EXTRACTOR_BACKENDS` if it
   should be accessible from the `sltk extract` CLI (the `extract` command in
   `sltk/cli/commands/extract.py` reads its choices from there).

**Base class / registry**

Subclass `sltk.extraction.base.PoseExtractor` (an `ABC`). The subclass contract:

- Implement the abstract members: `name` (property), `output_format` (property),
  `load_model()`, `extract_from_video()`, `extract_from_frames()`.
- `extract_from_video()` must auto-call `load_model()` if not yet loaded, write
  an H5 to `output_path` when it is not `None` (and write nothing when `None`),
  and capture failures in `ExtractionResult.errors` rather than raising.
- Support the context-manager protocol for cleanup (`PoseExtractor` already
  provides `close()` / `__del__`).
- Take a config dataclass that extends `sltk.extraction.base.ExtractionConfig`.

Return an `sltk.extraction.base.ExtractionResult` (`poses`, `metadata`,
`num_frames`, `num_detections`, `fps`, `errors`). Use the base helpers
`decode_video_frames` / `read_video_frames` / `get_video_info` to read video and
`self.save_results(...)` (or `sltk.io.h5.save_poses_h5`) to write H5.

```python
# sltk/extraction/mymodel.py
from dataclasses import dataclass
from sltk.extraction.base import ExtractionConfig, ExtractionResult, PoseExtractor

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
        from sltk.extraction.mymodel_deps import build_model  # lazy heavy import
        self._model = build_model(self.config.device)
        self._initialized = True

    def extract_from_video(self, video_path, output_path=None) -> ExtractionResult:
        ...

    def extract_from_frames(self, frames, fps=25.0) -> ExtractionResult:
        ...
```

Then register it in `sltk/extraction/registry.py`. **`register_extractor` is a
function call, not a class decorator** — it takes *string* import-coordinates so
the registry can list/resolve backends without importing torch:

```python
# sltk/extraction/registry.py (next to the existing register_extractor(...) calls)
register_extractor(
    "mymodel",
    module="sltk.extraction.mymodel",
    extractor_class="MyModelExtractor",
    config_class="MyModelConfig",
)
```

`get_extractor("mymodel")` now returns `(MyModelExtractor, MyModelConfig)` and the
name appears in `list_extractors()`.

If you add a new on-disk format, also register it under
[New pose format](#new-pose-format).

**Canonical example:** `sltk/extraction/teaser.py` (FLAME face) — a self-contained
wrapper with a config dataclass, `_save_*_results`, and `_to_pose_sequence`.
`sltk/extraction/mediapipe.py` is the simplest (CPU-only) reference.

---

## New dataset loader

Add a loader for a sign-language dataset that yields `Sample` objects.

**Files to touch**

1. `sltk/data/datasets/<name>.py` — the `BaseDataset` subclass.
2. `sltk/data/datasets/__init__.py` — import it, add it to the `DATASETS` registry
   dict (and `LANGUAGE_DATASETS` for the relevant sign language), and add it to
   `__all__`.

**Base class / registry**

Subclass `sltk.data.datasets.base.BaseDataset` (an `ABC`). Set the class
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
# sltk/data/datasets/__init__.py
from sltk.data.datasets.mydataset import MyDataset
DATASETS = {
    ...,
    "mydataset": MyDataset,
}
LANGUAGE_DATASETS = {
    "asl": [..., "mydataset"],
}
```

**Canonical example:** `sltk/data/datasets/wlasl.py` (isolated-sign loader) and
`sltk/data/datasets/bslcp.py` (continuous, ELAN-backed). Both subclass
`BaseDataset` and are wired into `DATASETS`.

---

## New metric

Add an evaluation metric for translation, production (pose/video), or
segmentation.

**Files to touch**

1. `sltk/metrics/{translation,production,segmentation}.py` — add the metric
   function to the appropriate module.
2. `sltk/metrics/registry.py` — add scale metadata to `METRIC_INFO` (`scale`,
   `higher_is_better`) so cheat-sheets and `get_metric_info()` can interpret it.
3. The module's `__all__` and the aggregate `__all__` in
   `sltk/metrics/__init__.py`.
4. The relevant high-level wrapper so the metric is selectable by key (see the
   important caveat below).
5. `sltk/cli/commands/evaluate.py` — add the key to the `evaluate` subcommand's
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
# sltk/metrics/translation.py
from sltk.metrics.registry import register_metric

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
    `_TRANSLATION_DISPATCH_ORDER` in `sltk/metrics/translation.py` — so you must
    also add `"mynew"` to that tuple. `production_metrics` works the same way.
    **Segmentation metrics are not registry-backed at all** — there is no
    `@register_metric` for them; wire a new one through the `segmentation_metrics`
    wrapper and `__all__` only.

**Canonical example:** `sltk/metrics/translation.py:chrf_score`
(`@register_metric("chrf", "translation")`, listed in `_TRANSLATION_DISPATCH_ORDER`,
and exported from `__all__`). `sltk/metrics/production.py:mpjpe` is the canonical
pose-metric example.

---

## New pose format

Add support for a new on-disk pose format (a new way to load/save a
`PoseSequence`).

**Files to touch**

- `sltk/data/formats.py` — add a format handler class decorated with
  `@register_format`. This is the canonical, already-working registry.

**Decorator**

Use `sltk.data.formats.register_format(name, **info)`. Decorate a class exposing
static `load(path, fps, **kwargs) -> PoseSequence` and/or
`save(poses, path, **kwargs)` methods. The decorator registers `load` into
`_FORMAT_LOADERS`, `save` into `_FORMAT_SAVERS`, and `**info` (e.g.
`num_keypoints`, `keypoint_type`, `description`) into `_FORMAT_INFO` (surfaced by
`list_formats()`).

```python
# sltk/data/formats.py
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

**Canonical example:** `sltk/data/formats.py:WiLoRFormat` (the sparse-to-dense H5
densification reference), with `SMPLXFormat` and `MediaPipeFormat` alongside it.

---

## New NMS detector

Add a non-manual-signal detector (a new behaviour detected from TEASER/NLF face
data, emitted as `NMSEvent`s on its own ELAN tier).

**Files to touch**

1. `sltk/nms/detectors/<name>.py` — the `detect_<name>(...)` function that returns
   `list[NMSEvent]` (or add to an existing module, e.g. `head.py`, `mouth.py`,
   `eyes.py`).
2. `sltk/nms/detectors/registry.py` — wrap it in a `run(ctx, events)` callable and
   register that with `@register_detector(name, requires=(...))`.
3. `sltk/nms/constants.py` — add the detector name to the `ALL_DETECTORS` set, and
   any tunable defaults to `THRESHOLD_DEFAULTS`.
4. `sltk/nms/detectors/__init__.py` — re-export the new `detect_<name>` function.
5. `sltk/nms/detectors/pipeline.py` — only if the detector needs a *new signal*:
   add it to the `ctx` dict built in `detect_all_nms`. And `sltk/nms/runner.py`
   only if that signal must be loaded from the H5 (gaze, e.g., loads NLF eye pose).

**Pattern**

There is no detector class. Each detector is a `detect_<name>(...)` function
returning `list[NMSEvent]` (`sltk.nms.models.NMSEvent`) tagged with its ELAN
`tier`/`label`. It is wired into the pipeline through the **declarative registry**
(`sltk/nms/detectors/registry.py`): `@register_detector(name, requires=(...))`
appends a `DetectorSpec(name, requires, run)` to `DETECTOR_REGISTRY`. The
orchestrator `detect_all_nms` iterates that registry, **skips specs whose
`requires` context signals are `None` or were not requested**, and invokes each
`run(ctx, events)` — which reads what it needs from `ctx` and appends events. The
public entry point is `sltk.nms.runner.detect_nms`, which selects detectors via
the `detectors` set (`{"all"}` expands to `ALL_DETECTORS`).

```python
# sltk/nms/detectors/mysignal.py
from ..models import NMSEvent

def detect_mysignal(signal, successful_frames, valid, segments, *,
                    tier="MY-SIGNAL", threshold=0.05, idx_to_frame=None,
                    fps=25) -> list[NMSEvent]:
    """Detect MY-SIGNAL events. Returns a list of NMSEvent on the MY-SIGNAL tier."""
    ...
```

```python
# sltk/nms/detectors/registry.py
@register_detector("mysignal", requires=("expression",))
def _run_mysignal(ctx: dict, events: list) -> None:
    events.extend(detect_mysignal(
        ctx["expression"], ctx["successful_frames"], ctx["valid"], ctx["segments"],
        threshold=ctx["lip_threshold"], idx_to_frame=ctx["idx_to_frame"], fps=ctx["fps"],
    ))
```

**Canonical example:** `sltk/nms/detectors/registry.py:_run_mouth`
(`@register_detector("mouth", requires=("expression",))`) calling
`detect_mouth_open` / `detect_lip_activity` from `mouth.py`, with the name listed
in `ALL_DETECTORS` (`sltk/nms/constants.py`).

---

## New annotation converter

Add a converter from a raw third-party annotation format to SLTK's unified
annotation JSON.

**Files to touch**

- `sltk/io/converters.py` — add a converter function decorated with
  `@register_converter`. This is the canonical, already-working registry.
- `sltk/io/__init__.py` — add the function to `__all__` if it should be importable
  from `sltk.io`.

**Decorator**

Use `sltk.io.converters.register_converter(name)`. The decorated function reads
the raw format, builds `Segment` / `SegmentList` / `Sample` objects, and writes
the unified annotation with `write_unified_annotation`. Registration makes the
converter discoverable via `get_converter(name)` / `list_converters()`.

```python
# sltk/io/converters.py
@register_converter("myformat")
def convert_myformat(input_path, output_path, dataset, **kwargs):
    """Convert MyFormat annotations to SLTK unified format.

    Returns:
        Path to the written unified annotation JSON.
    """
    ...
    sample = Sample(id=..., segments=SegmentList([...]), dataset=dataset)
    return write_unified_annotation(sample, output_path, source_format="myformat")
```

**Canonical example:** `sltk/io/converters.py:convert_elan` (ELAN `.eaf` →
unified) and `convert_wlasl_json`, both registered with `@register_converter` and
exported from `sltk/io/__init__.py`.

---

## New segmenter

Add a sign-boundary detector (turns per-frame features into segments).

!!! info "There is no segmenter base class or registry"
    `sltk.segmentation.runner.InferenceRunner` hard-codes the `Transformer_Encoder`
    architecture loaded from a Lightning `.ckpt`. So extension means one of two
    things — most users want (A); contributing (B)'s registry is welcome.

**(A) Same architecture, new weights — no code.** Train/obtain a checkpoint with
the same `Transformer_Encoder` config and point SLTK at it. The gloss-head size is
auto-derived from the checkpoint.

```python
from sltk.segmentation import get_runner, segment_h5
get_runner(checkpoint_path="my.ckpt")            # cached per (path, device)
segment_h5("hands.h5", "out.eaf", checkpoint_path="my.ckpt")
# or: export SLTK_SEGMENTOR_CHECKPOINT=/path/to/my.ckpt   (used when checkpoint_path is None)
```

**(B) A brand-new boundary model.** There is no plug-in point, so the contract is
the *output*, not a base class: produce a 1-D per-frame **BIO** label tensor
(`0=OUT, 1=IN, 2=BEGIN`), then reuse the **model-agnostic downstream layer** to get
JSON/ELAN/PT export for free:

```python
import torch
from sltk.segmentation.h5_loader import h5_to_features        # WiLoR -> (T, 192) features
from sltk.segmentation.postprocess import label_fixes, extract_segments
from sltk.segmentation.output import save_predictions, OutputFormat

class MySegmenter:
    def predict(self, features: torch.Tensor) -> torch.Tensor:  # -> (T,) BIO labels
        labels = ...                       # your model: 0=OUT, 1=IN
        return label_fixes(labels)         # inserts BEGIN(2) tags, like InferenceRunner

bio = MySegmenter().predict(h5_to_features("hands.h5"))
save_predictions({"clip": bio}, "out.eaf", OutputFormat.ELAN, fps=25.0, media_path="clip.mp4")
```

The 192-dim feature contract is `h5_loader.h5_to_features` (per hand:
`global_orient` 6D + 15 joints × 6D = 96; two hands = 192). If your model needs
different inputs, supply your own loader producing `(T, D)`.

**Files to touch:** `sltk/segmentation/runner.py` (your runner/class) + export from
`sltk/segmentation/__init__.py`; reuse `postprocess.py` + `output.py` unchanged;
`sltk/cli/commands/segment.py` if CLI-exposed.

**Canonical example:** `sltk/segmentation/runner.py:InferenceRunner.predict` (BIO
inference) and the shared contract in `postprocess.extract_segments` /
`output.save_predictions`. **Hands-on:** `notebooks/10_extending_sltk.ipynb` §1.

---

## New spotter / embedding backend

Add a gloss-spotting / video-embedding model, a new pooling strategy, or a new
similarity index.

**(A) A new embedding backend — duck-typed, no registration.**
`sltk.embedding.similarity.SimilaritySearch(embedder)` accepts *any* object
exposing three members; it never imports the concrete backend:

```python
class MyEmbedder:
    embedding_dim = 768
    def is_loaded(self) -> bool: ...
    def embed_video(self, video_path) -> np.ndarray: ...   # the embedding vector

from sltk.embedding.similarity import SimilaritySearch, EmbeddingStore
search = SimilaritySearch(MyEmbedder(), store=EmbeddingStore("index.h5"))
search.index_video("clip.mp4", gloss="HELLO"); search.find_similar("query.mp4", top_k=5)
```

The reference backend is `SignRepEmbedder` (`signrep.py`); checkpoint-swap the
existing model with `SignRepPipeline(checkpoint=...)` or
`SLTK_SIGNREP_CHECKPOINT`. The index is `EmbeddingStore` (HDF5 cosine store) and
the kernel is `compute_cosine_similarity` / `compute_cosine_distance_matrix` —
swap either independently.

**(B) A new pooling strategy — append to a dict.** Two registries in
`sltk/embedding/pipeline.py`: `POOLING_METHODS` pools a dictionary clip's windows
into one vector (`(features, active_probs=None, **kw) -> vector`, consumed by
`SignRepPipeline.extract_dictionary`); `SEGMENT_POOLING` pools a query segment's
per-window similarities (`(sims) -> per-entry scores`, consumed by
`_match_segments`). Define a function and insert it.

```python
from sltk.embedding.pipeline import POOLING_METHODS, SEGMENT_POOLING
POOLING_METHODS["my_pool"] = lambda features, active_probs=None, **kw: features.mean(0)
SEGMENT_POOLING["my_seg"] = lambda sims: sims.median(dim=0).values
```

**Files to touch:** `sltk/embedding/pipeline.py` (`POOLING_METHODS`/`SEGMENT_POOLING`);
a new embedder class + `sltk/embedding/__init__.py` `__all__`/`__getattr__` if public.

**Canonical example:** `sltk/embedding/similarity.py:SimilaritySearch.__init__`
(duck typing), `SignRepEmbedder` (reference backend), and the
`pool_*` / `segment_pool_*` functions in `pipeline.py`. **Hands-on:**
`notebooks/10_extending_sltk.ipynb` §2.

---

## New visualization drawer

Add a 2D skeleton overlay for a new pose format.

There is no registry — `sltk/visualization/frames/overlay.py:_draw_detections`
dispatches on `viz_type` (wilor / nlf / teaser / mediapipe / rtmpose) to a
`draw_<fmt>(frame, ...)` in `sltk/visualization/skeleton.py`, which draws using a
module-level `<FMT>_CONNECTIONS` edge list.

**Files to touch:**

1. `sltk/visualization/skeleton.py` — add `draw_<fmt>(frame, kpts, ...)` and a
   `<FMT>_CONNECTIONS` edge list; export `draw_<fmt>` in
   `sltk/visualization/__init__.py` `__all__`.
2. `sltk/visualization/frames/overlay.py` — add an `elif viz_type == "<fmt>":`
   branch in `_draw_detections` and a `_get_<fmt>_frame` per-frame extractor.
3. `sltk/visualization/frames/_common.py:parse_viz_spec` — only if a new spec
   keyword is needed.

**Canonical example:** `sltk/visualization/skeleton.py:draw_wilor_hands` (+
`HAND_CONNECTIONS`) wired in `overlay.py:_draw_detections` under `viz_type == "wilor"`.

---

## New CLI subcommand

Add a `sltk <command>`.

Commands are defined per-topic in `sltk/cli/commands/*.py` and attached to the
Click group with `main.add_command(...)` in `sltk/cli/main.py`. There is **no
auto-discovery** — you import and add it.

```python
# sltk/cli/commands/hello.py
import click

@click.command()
@click.argument("name")
def hello(name):
    """Say hello."""
    click.echo(f"Hello {name}")

# sltk/cli/commands/__init__.py  -> export `hello`
# sltk/cli/main.py
from sltk.cli.commands.hello import hello
main.add_command(hello)
```

**Files to touch:** `sltk/cli/commands/<topic>.py`,
`sltk/cli/commands/__init__.py`, `sltk/cli/main.py`. The entry point is
`sltk = "sltk.cli.main:main"` in `pyproject.toml`.

**Canonical example:** `sltk/cli/commands/segment.py` (the `segment` and `spot`
commands), wired in `sltk/cli/main.py`.

---

## Checklist before opening a PR

- [ ] Use the right seam: a `@register_*` decorator, `register_extractor(...)`,
      a base class (`BaseDataset` / `PoseExtractor`), or the duck-typed embedder /
      BIO-tensor segmenter contract — so the new thing is discoverable.
- [ ] Google-style docstrings with `Args` / `Returns` / `Raises` on public API.
- [ ] Add it to the relevant `__all__` (and `DATASETS` / `EXTRACTOR_BACKENDS` /
      `ALL_DETECTORS` / `_TRANSLATION_DISPATCH_ORDER` / `METRIC_INFO` as applicable).
- [ ] A targeted test next to the existing examples (see `tests/`).
- [ ] `black sltk/ && ruff check sltk/ && mypy sltk/` pass (vendored `*_deps` are
      excluded).
- [ ] For a runnable walkthrough of any recipe, mirror
      `notebooks/10_extending_sltk.ipynb`.
