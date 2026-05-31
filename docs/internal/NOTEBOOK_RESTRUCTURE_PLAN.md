# SLTK Notebook Restructure Plan

_Produced 2026-05-31 from a 12-agent audit (9 per-notebook + master coverage matrix +
extension-story analysis + synthesis). Every load-bearing fact below was re-verified
against current `sltk/` source._

## Overall assessment

The current 9-notebook set is **accurate per-subsystem** (every import resolves; no stale
imports), and NB04 (metrics), NB05 (cropping), NB09 (CLI) are near-publication quality.
But three structural defects block the goal of "show EVERYTHING, in a sensible order, with
an extension path":

1. **Ordering** — core data contracts (`PoseSequence`/`Segment`/`SegmentList`/`Sample`,
   `sltk/data/core.py`) are used from NB01 onward but first introduced in NB06, so the
   early notebooks read as ad-hoc.
2. **No extension content** — ZERO hands-on coverage of any extension point, despite that
   being the user's top priority; and `docs/extending.md` is materially stale.
3. **Coverage holes + duplication** — RTMPose / SMPLFX / uplift / depth uncovered in NB01;
   the entire lower-level embedding+similarity API and the pooling registries invisible;
   NB02/NB03/NB09 each re-run extraction and the full pipeline.

## Target structure (00–10) — non-breaking: adds 00 + 10, rewrites 01–09 in place

| # | Title | Status | Scope |
|---|-------|--------|-------|
| 00 | Foundations & Core Data Contracts | **NEW** | `PoseSequence`/`Segment`/`SegmentList`/`Sample`; the 3 H5 schemas (dense / sparse WiLoR / flat `img_idx`); `PoseExtractor`/`ExtractionResult`/registry abstractions; `SLTKError` hierarchy; weights + `SLTK_AUTO_DOWNLOAD` env table. CPU-only. |
| 01 | Pose Extraction | REWRITE | All **5** backends (add **RTMPose**); fix wrong CLI-backends claim; `extract_from_frames`; full convenience-fn set; `result.success` guards; `get_extractor()`; pointers to SMPLFX/uplift/depth. Weights table → NB00. |
| 02 | Segmentation, Embeddings & Spotting | REWRITE | Segmenter ladder + **embedding fundamentals** (`SignRepEmbedder`→`EmbeddingStore`/`SimilaritySearch`→`SignRepPipeline`); enumerate `POOLING_METHODS`/`SEGMENT_POOLING`; set `SLTK_AUTO_DOWNLOAD`; teach `spot_segments` first; drop CLI block (→09). |
| 03 | NMS & ELAN Assembly | REWRITE | `detect_nms`/`export_results` + the frames↔ms↔seconds contract; `ElanDocument`; simpler write paths (`SegmentList.to_elan`, `write_eaf`, `write_spotting_eaf`); **the entire `sltk.io` safe-write layer** (17 exports); `read_eaf`/`get_eaf_metadata`. De-dup batch/pipeline (→09). |
| 04 | Evaluation Metrics | KEEP+ | Add 7 unshown segmentation fns; float-frame SSIM/PSNR; FGD ≥2-seq; fix cheat-sheet nits (BLEU cumulative, PSNR bound, METEOR core); cross-link CLI →09. |
| 05 | ROI & Lip Cropping | KEEP+ | Add custom-indices + non-lip (eye/hand) ROI; remove false "WiLoR/TEASER use crop_roi_batched" claim; explain affine-grid math. |
| 06 | Datasets & Data Loading | REWRITE | Runnable in-memory `BaseDataset`; **feature-management subsystem** (`FeatureConnectionManager`/`discover_features`/`plan_extraction`); `convert_dataset` + manifest round-trip. Sheds data-contract tour (→00) and pose-I/O internals (→08). Fix wrong "per-detection by design" H5 claim. |
| 07 | Visualization & Overlay | REWRITE | Add `draw_rtmpose_wholebody` + `draw_teaser_landmarks`; `progress_callback` + non-wilor overlay run; explain the dispatch seam; reorder production paths before mesh; fix `[nlf]`-ships-smplx claim. |
| 08 | Pose Processing & Features | REWRITE | densify→normalize→velocity/accel→angles→rotations→save→discover; use **real** `load_features_from_nlf_wilor` (not faked 104-dim); regenerate stale discovery section (4 H5s not 2); MediaPipe angle path; `RotationConverter.from_matrix`. Sheds contract/schema (→00). |
| 09 | CLI & Full Pipeline | REWRITE | Add 4 missing annotation verbs (`convert-annotations`/`validate-annotations`/`generate-manifest`/`annotation-info`); CLI-architecture cell (`click.group` + `cli/commands/`); fix WER-is-translation-metric claim; sole owner of runnable CLI demos. |
| 10 | Extending SLTK | **NEW** | Hands-on. Headline: a **NaiveVelocitySegmenter** (BIO tensor → `extract_segments` + `save_predictions`) and a **DummyEmbedder** (duck-typed `embed_video`/`is_loaded`/`embedding_dim` → `SimilaritySearch`/`EmbeddingStore` + `POOLING_METHODS`/`SEGMENT_POOLING`). Both CPU-only, no weights. Then live registries (`@register_format`/`@register_converter`/`@register_metric`/`@register_detector`) + link-out stubs (extractor/dataset/viz-drawer/CLI). |

## Verified extension mechanisms (source-grounded)

- **Segmenter** — *no base class / no registry.* `InferenceRunner` (`segmentation/runner.py:24`)
  hardcodes `Transformer_Encoder`. Two real paths: (A) checkpoint-swap via
  `get_runner(checkpoint_path=)` / `segment_h5(..., checkpoint_path=)` / `SLTK_SEGMENTOR_CHECKPOINT`;
  (B) a parallel runner whose `predict()` emits a per-frame BIO tensor (0=OUT/1=IN/2=BEGIN),
  reusing the model-agnostic `postprocess.{label_fixes,merge_begin_tags,extract_segments}` +
  `output.save_predictions(OutputFormat.JSON|ELAN|PT)`. Feature contract = 192-dim WiLoR 6D via
  `h5_loader.h5_to_features`. **Recommend** proposing a `BaseSegmenter` protocol + registry.
- **Spotter/embedding** — duck-typed, not an ABC. `SimilaritySearch(embedder)` accepts any object
  with `embed_video(path)->np.ndarray`, `is_loaded()->bool`, `embedding_dim:int`
  (`similarity.py:374,416,583`). `EmbeddingStore` (`similarity.py:96`) is the HDF5 cosine index.
  Pooling is two plain dicts: `POOLING_METHODS` (`pipeline.py:471`) and `SEGMENT_POOLING`
  (`pipeline.py:499`) — append a function to extend. `SignRepEmbedder` is the reference torch backend.
- **Live registries** (docs call these "mid-migration" — they are NOT): `register_extractor(name, *, module=, extractor_class=, config_class=)` (a **function**, not a decorator, `extraction/registry.py:60`); `@register_metric(name, kind)` for kind ∈ {translation, production} only (`metrics/registry.py:93`); `@register_detector(name, requires=(...))` (`nms/detectors/registry.py`).

## Correctness bugs to fix (verified)

- **NB01**: claims `sltk extract` accepts mediapipe/rtmpose. Actual `EXTRACTOR_BACKENDS = ["wilor","nlf","teaser"]` (`cli/_helpers.py:23`).
- **NB02**: never sets `SLTK_AUTO_DOWNLOAD` → fails to fetch SignRep weights on a fresh machine.
- **NB04/NB09**: "WER is a translation metric" — `wer` is NOT in `_VALID_TRANSLATION_METRICS` (`bleu1-4,rouge_l,chrf,ter,meteor,bertscore,bleurt`); `translation_metrics(metrics=["wer"])` raises `MetricsError`.
- **NB06**: "per-detection H5 axis is by design" — it is actually the `frame_idx`-missing fallback.
- **NB07**: claims `[nlf]` ships smplx — only `[wilor]`/`[smplfx]` do.
- **NB08**: stale discovery section (says 2 H5s; dir has 4) — its own saved output contradicts the prose.
- **NB05**: false "WiLoR/TEASER use crop_roi_batched internally" claim.

## docs/extending.md + ARCHITECTURE.md fixes (same pass as NB10)

1. Delete the "Registry status / mid-migration" hedge (lines 12–20) — all three registries are live.
2. Extractor recipe → real `register_extractor(...)` string-coordinate call (not a decorator).
3. NMS recipe → `@register_detector(name, requires=(...))` / `DetectorSpec` (the `if "<name>" in detectors` chain is gone).
4. Metric recipe → `@register_metric(name, kind)` + caveat: kind only translation/production; **segmentation metrics are not registry-backed**.
5. ADD sections: **New segmenter**, **New spotter/embedding**, **New visualization drawer**, **New CLI subcommand**.
6. ARCHITECTURE.md §5 "Where things live": CLI now `cli/commands/*.py` + `main.add_command`; add segmenter/spotter/viz-drawer rows.

## Duplications to resolve (owner → keep, others → cross-link)

- Data-contract tour: **NB00** owns; NB06/NB08 keep one construction line + back-ref.
- 3 H5 schemas: **NB00** owns the correct table; NB06 fixes by reference; NB08 keeps only `densify()`.
- GPU extraction: **NB01** (API) + **NB09** (`sltk pipeline`); NB03 loops pre-extracted H5s only.
- Full video→ELAN pipeline: **NB09** owns; NB03 keeps tier-assembly API only.
- `sltk segment`/`spot` CLI: **NB09** owns runnable; NB02 keeps Python API + pointer.
- `sltk evaluate` CLI: **NB09** runnable; NB04 keeps flag matrix; reciprocal links.
- Gloss-spotting tiers: replace NB03 hand-rolled tiers with `write_spotting_eaf` reference.
- `render_frame` sanity: keep 1-frame check in NB01 (labelled "see NB07"); NB07 references it.

## Execution order (priority)

1. **NB10 Extending** (top priority; CPU-only; reuses existing H5 + segmentor postprocess).
2. **Fix docs/extending.md + ARCHITECTURE.md** (same pass as NB10).
3. **NB00 Foundations** (CPU-only; unblocks de-dup/reordering in 01/06/08).
4. **Correctness bug fixes** across NB01/02/04/05/06/07/08/09.
5. **High-severity coverage gaps** in owning notebooks.
6. **De-duplication + reordering** with reciprocal cross-links.
7. **Polish** (NB05 custom ROI, NB06 runnable loader, NB04 nits, README/mkdocs index refresh).
