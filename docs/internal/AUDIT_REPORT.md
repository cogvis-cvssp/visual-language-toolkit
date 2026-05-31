# sltk Package Audit Report

## 1. Executive Summary

**Overall health: Concerning.** The `sltk` package is functional on its primary, tested paths but carries a significant load of silent-correctness defects, particularly around frame alignment, BIO segment boundaries, time-unit conversions, and coordinate-frame consistency. The most dangerous class of issue is **silently-wrong scientific output** — code that produces plausible-but-incorrect numbers (corrupted timestamps, merged signs, garbage 3D poses, mis-normalized metrics) with no error or warning. Several of these sit on public API paths with no end-to-end test coverage.

A recurring meta-theme is the codebase's own documented history of "sparse-per-detection vs dense-per-frame" desync — this audit found multiple fresh instances of exactly that class.

**Counts by severity (confirmed findings):**

| Severity | Count |
|----------|-------|
| Critical | 1 |
| High     | 13 |
| Medium   | 41 |
| Low      | 53 |
| **Total**| **108** |

Plus **3 uncertain** findings that need human judgment (severity disputed, not mechanism).

**Dominant themes:** (1) silent data loss / silent-wrong-output on the ELAN and frame-alignment paths; (2) inconsistent inclusive-vs-exclusive frame and seconds-to-ms conventions across modules; (3) unreleased OpenCV/pyrender resources on the exception path; (4) `weights_only`/`allow_pickle` deserialization hazards; (5) substantial dead code and stale packaging/config from the frontend strip-out; (6) tests that assert nothing or are skipped entirely in CI.

---

## 2. Findings by Severity

### CRITICAL

**[segmentation-2]** Same final-window stitching bug in `_signsegmentor_v2` inference, plus unguarded `a_overlap==0` slice — `sltk/segmentation/_signsegmentor_v2/inference.py:102-108`
The remainder window's real predictions live at output positions `[0..a_overlap-1]`, but `sign_crop = sign_level[-1, -a_overlap:]` reads the zero-padded tail, and the branch is unguarded so `a_overlap==0` accidentally slices the entire last window. Final stitched frames are garbage (confirmed numerically for num_frames=60/window=25).
*Fix:* Use `sign_crop = sign_level[-1, :a_overlap]` and guard `a_overlap==0` with `sign_level = sign_level.flatten(0,1)[:features.shape[0]]`, matching corrected runner.py logic.

---

### HIGH

**[segmentation-1]** Window stitching reads zero-padded garbage for the final partial window — `sltk/segmentation/runner.py:179-185`
The remainder window's valid predictions are at `[0..a_overlap-1]` but the code slices `[window-a_overlap..window-1]` (the zero-padded/masked region), so any sign in the last up-to-(window-1) frames of a non-multiple-length video is silently dropped.
*Fix:* `sign_crop = sign_level[-1, :a_overlap]`; add a regression test feeding a positional feature ramp and asserting stitched tail frame ids match input.

**[segmentation-3]** JSON/ELAN output writers ignore BEGIN boundaries and merge adjacent signs — `sltk/segmentation/output.py:95-112`
`_extract_segments_from_labels()` treats BEGIN(2) and IN(1) identically, only ending a segment on OUT(0), so back-to-back signs with no OUT frame collapse into one. The correct `postprocess.extract_segments()` exists but is never used by the writers.
*Fix:* Make the writers reuse `postprocess.extract_segments` (start a new segment whenever a BEGIN appears while inside a segment).

**[segmentation-4]** `SignSegmenterV2._predictions_to_segments` also ignores BEGIN, merging adjacent signs — `sltk/segmentation/segmenter_v2.py:248-264`
`active_mask = (preds==IN)|(preds==BEGIN)` folds BEGIN into the active run, so an adjacent new sign with no OUT between is merged — same defect as segmentation-3 on the v2 path.
*Fix:* Split active runs on BEGIN; ideally reuse `postprocess.extract_segments` and map inclusive frame ranges to seconds.

**[io-elan-1]** REF_ANNOTATION (referenced/symbolic) tiers silently dropped on read — `sltk/io/elan.py:86-111`
`read_eaf` only iterates ALIGNABLE_ANNOTATION; dependent tiers (mouthing, translation, phonology, most non-manuals) store content in `<REF_ANNOTATION>` and vanish with no warning. Propagates into `convert_elan()` (converters.py:111) causing silent data loss during corpus conversion; `ElanDocument.get_segments()` has the same limitation.
*Fix:* Parse `<REF_ANNOTATION>`, resolving ANNOTATION_REF up to the owning ALIGNABLE_ANNOTATION for time slots (distribute parent interval for Symbolic Subdivision). At minimum, warn when REF_ANNOTATION tiers are skipped.

**[cli-1]** `evaluate --task production` always fails: `PoseSequence.load()` called without required `format`/`fps` — `sltk/cli/main.py:211,216`
`PoseSequence.load(predictions)` is called with only the path, but `load(cls, path, format, fps, ...)` requires `format` and `fps`, so every production evaluation raises TypeError, re-wrapped as "Failed to load predictions pose file". CLI tests only exercise translation/segmentation, so it's never caught.
*Fix:* Add `--pose-format`/`--fps` options to the production path and pass them through; add a `--task production` integration test.

**[metrics-1]** Weighted MPJPE / PA-MPJPE not normalized by weight sum (scientifically wrong) — `sltk/metrics/production.py:41-49`
With `joint_weights`, `mpjpe` computes `mean(w_i*d_i)` instead of `sum(w_i*d_i)/sum(w_i)`, so uniform weights `[2,2,2]` double the reported MPJPE. `pa_mpjpe` inherits the bug; `pck`/`dtw_mje` DO normalize, so the path is internally inconsistent. The existing `test_joint_weights` encodes the wrong behavior.
*Fix:* Normalize by the NaN-aware summed weights (match pck/dtw_mje); update the test to assert uniform scaling is invariant.

**[extraction-3d-1]** IK uplift FK ignores parent rotation and uses meter-scale bones against pixel-space targets — `sltk/extraction/uplift.py:449-489`
`_forward_kinematics` never composes parent orientation, hardcodes 0.1 m bones, and projects orthographically in meters against pixel-space 2D targets, so `method="ik"` cannot converge to anything anatomically meaningful. The path is public (`uplift_poses(method="ik")`) and untested.
*Fix:* Either raise `NotImplementedError` for `method="ik"`, or implement real FK (composed parent rotations, per-bone lengths) with a perspective projection consistent with pixel-space targets.

**[data-core-1]** `matrix_to_axis_angle` returns a wrong axis near/at 180° — `sltk/data/rotations.py:88-108`
The axis is recovered only from the skew part `R-R^T = 2sin(θ)K`, which vanishes at θ→π, so the fallback substitutes `[0,0,1]` while θ stays π. Verified: 180° about X round-trips to 180° about Z. Reachable via `RotationConverter.from_matrix`/`rotation_6d_to_axis_angle`; near-π wrist/elbow rotations are physically common (WiLoR stores matrices).
*Fix:* For θ near π, recover the axis from the symmetric part `R+I = 2·outer(axis,axis)`; only use the `[0,0,1]` fallback near θ=0.

**[data-datasets-1]** YTSL-25 `_parse_time` mis-scales fractional seconds — `sltk/data/datasets/ytsl.py:236-246`
The fractional component is always divided by 1000 assuming 3 digits, so `.5` → 0.005s and `.123456` → 123.456s, silently corrupting all caption times when precision ≠ 3 digits. Sibling `YTASLDataset._parse_vtt_time` does it correctly.
*Fix:* Parse by digit count: `frac = int(ms) / (10 ** len(ms))` (or `float('0.'+ms)`).

**[data-datasets-5]** ASL Citizen silently returns ALL videos for every split with the real CSV layout — `sltk/data/datasets/asl_citizen.py:138-173`
`_load_index` only separates splits via `<split>.txt` files or a populated `split` field; the released distribution ships train/val/test CSVs and a metadata CSV with an empty `split` column, so it falls through to scanning the whole `videos/` dir — silent train/test contamination.
*Fix:* Parse the official per-split CSVs for IDs, and raise/warn instead of silently returning all videos when no split info resolves.

**[nms-1]** Oscillatory nod/shake ELAN labels not in the controlled vocabulary (invalid CV value + dangling CVE_REF) — `sltk/nms/detectors/head.py:92`
The detector emits `'head nod'`/`'head shake'`, but `_LABEL_MAP` only maps `'nod'`/`'shake'` and CV_HEAD_NOD only defines `['nod','single nod']`, so the exporter writes `ANNOTATION_VALUE='head nod'` with a CVE_REF that is never created. ELAN flags CV violations; oscillatory events are the primary head output.
*Fix:* Emit `'nod'`/`'shake'` from the detector, or add `'head nod'→'nod'`/`'head shake'→'shake'` to `_LABEL_MAP`.

**[nms-2]** Hardcoded FPS=25 silently corrupts all ELAN/CSV timestamps for non-25fps video — `sltk/nms/io/exporters.py:147,196-203`
All frame→ms conversions use the module constant `FPS=25`; `export_results()` never passes the real fps even though it is available on the TEASER H5 (`f.attrs['fps']`). Every timestamp/duration is off by `actual_fps/25` with no warning.
*Fix:* Read fps from the H5 attrs (or accept an fps param) and thread it through `export_elan` and all `duration_ms` computations; warn/raise if missing.

**[security-1]** `np.load(allow_pickle=True)` on shareable `.npz` feature files enables pickle RCE — `sltk/embedding/pipeline.py:1051,1242,1492`
Three sites deserialize `.npz` with `allow_pickle=True`, an RCE vector equivalent to unsafe `torch.load`. These files are not internal: `load_dictionary()` ingests a user-pointed directory and the repo ships `sample-data/spotting_dictionary/`. Only plain float/int arrays are read, so pickle is unnecessary.
*Fix:* Drop `allow_pickle=True` (default False) at all three sites, mirroring the stance in `sltk/data/formats.py`.

**[test-quality-1]** Module-level `importorskip('torch')` skips ~96 CPU-only CLI tests in CI — `tests/test_cli_integration.py:15`
The whole file is gated on torch, which CI's extras (`dev,analysis,metrics,data`) do not install, so the entire file is skipped. Most of these tests (help text, exit codes, argument parsing) don't need torch — a large silent CLI coverage hole.
*Fix:* Remove the module-level `importorskip`; gate only the few torch-backed tests per-test, following `tests/test_device.py`.

---

### MEDIUM

**[io-convert-h5-2]** PoseSequence ndarray metadata silently dropped on load — `sltk/io/h5.py:403-417`
`save_poses_h5` writes ndarray metadata as datasets in the `metadata` group, but `load_poses_h5` only iterates `meta_group.attrs`, so ndarray metadata is lost on round-trip with no warning.
*Fix:* After reading attrs, also iterate dataset keys in `meta_group` and load them into `metadata`.

**[io-convert-h5-3]** `_extract_frames` crashes on empty detection arrays and skips frames, breaking alignment — `sltk/io/h5.py:210-224`
`np.zeros_like(data[0])` raises IndexError on zero-row data; `continue` on out-of-range frames makes the output shorter than the requested `frames` list, silently misaligning positional callers.
*Fix:* Use `np.zeros(data.shape[1:], dtype=data.dtype)`; append a zero row instead of `continue`; return a correctly-shaped empty array.

**[io-elan-2]** Seconds→ms truncation causes systematic off-by-one; inconsistent with elan_roundtrip rounding — `sltk/io/elan.py:187,395-396,435-436`
`write_eaf`/`add_tier_to_eaf` use `int(time_sec*1000)` (truncates), losing ~1ms on most frame boundaries, while `elan_roundtrip._sec_to_ms` uses `round()` — the two write paths disagree by 1ms, breaking round-trip time-slot dedup.
*Fix:* Use `round(time_sec*1000)` consistently in both write paths.

**[io-elan-3]** A single malformed annotation (end < start) aborts the entire `read_eaf` — `sltk/io/elan.py:101-111`
`Segment.__post_init__` raises ValueError when end < start; one bad annotation aborts the whole file. In the BSLCP loader this is swallowed into an empty SegmentList — silent total loss of that sample.
*Fix:* Guard before constructing the Segment (skip/swap and warn) or wrap construction in try/except to skip individual bad annotations.

**[io-elan-5]** Annotations on time slots without a TIME_VALUE silently skipped — `sltk/io/elan.py:68-72,90-91`
ELAN legally permits unaligned TIME_SLOT entries (no TIME_VALUE); annotations referencing them fail the `start_slot not in time_slots` check and are dropped with no warning. Same in `ElanDocument.get_segments()`.
*Fix:* Log a warning counting skipped annotations, or implement unaligned-slot interpolation.

**[io-safewrite-1]** `os.write()` may write fewer bytes than requested, silently truncating the file — `sltk/io/safe_write.py:216`
`atomic_write()` ignores the return value of a single `os.write`, which is not guaranteed to write the whole buffer; a large export can be silently truncated and atomically committed as "correct", defeating the module's purpose.
*Fix:* Loop until all bytes are written, or use `os.fdopen(temp_fd,'wb')` + `f.write()` (handles short writes).

**[io-safewrite-2]** `atomic_write_with_callback` does not fsync temp file before rename (no durability) — `sltk/io/safe_write.py:297-318`
The callback variant never fsyncs the data the callback wrote before `os.replace`, so a crash can leave a zero-length/partial target. The primary ELAN export path (`safe_write_eaf`) routes through this.
*Fix:* After `write_func` returns, open and fsync the temp file before chmod/replace.

**[io-safewrite-3]** Parent directory not fsynced after `os.replace` — `sltk/io/safe_write.py:230`
Both atomic-write paths never fsync the containing directory, so a crash shortly after `os.replace` can lose the rename even though the data was fsynced — a real durability gap for a crash-safe-write module.
*Fix:* After `os.replace`, fsync the parent directory fd (guard `sys.platform != 'win32'`).

**[io-safewrite-4]** Custom `FileExistsError` shadows the builtin OSError subclass — `sltk/io/safe_write.py:45-48`
The module-scope `class FileExistsError(SafeWriteError)` shadows the builtin: it is not an OSError (so OS-level catches miss it), importers get a surprising non-OSError type, and the `except FileExistsError: raise` at line 323 is dead.
*Fix:* Rename to e.g. `FileAlreadyExistsError`; update all raises/imports/tests.

**[io-safewrite-5]** Lock file unlinked on release, creating a classic lock-file race — `sltk/io/safe_write.py:146-151`
Unlinking the `.lock` on release lets a new `open()` create a fresh inode that another process can flock independently, so two processes can believe they hold the lock — mutual exclusion is broken.
*Fix:* Do not unlink the lock file; keep a persistent sentinel and only release the flock.

**[embedding-2]** Activity probabilities computed from an untrained head and saved as valid output — `sltk/embedding/pipeline.py:836-849,876,972`
When heads are untrained the code warns "will use center-window heuristic" but still runs `active_head` (random weights) because `need_active=True` always, persisting meaningless `active_probs`. No heuristic is actually applied.
*Fix:* Gate active-prob computation on `getattr(self.model,'_has_trained_heads',False)`; fix the misleading warning.

**[visualization-1]** Mid-loop exception leaks VideoCapture and VideoWriter in `create_annotated_video` — `sltk/nms/overlay/renderer.py:211-378`
The render loop and final `release()` calls are not wrapped in try/finally; any exception (e.g. unguarded `boxes[data_idx]`) leaks both handles and can leave a corrupt partial output.
*Fix:* Wrap the loop in try/finally and release `cap`/`out` in finally, mirroring `pipeline.py`.

**[visualization-2 / resource-1]** pyrender `OffscreenRenderer` not released on `render()` exception — `sltk/visualization/mesh.py:116-138,175-201,246-276` (and `frames.py:1287-1291,1457-1459`)
`renderer.delete()` runs only after `render()` returns; any raise leaks the EGL/GL context and GPU buffers. Repeated per-frame failures exhaust GPU contexts. Pattern repeated across five renderer functions.
*Fix:* Wrap construction-through-render in try/finally with `renderer.delete()` in finally for all five functions.

**[visualization-3]** Per-frame `cap.set(CAP_PROP_POS_FRAMES)` seek can return a different frame than requested — `sltk/visualization/frames.py:114-115`
For inter-frame-compressed codecs OpenCV's frame-accurate seek is unreliable and can land on a keyframe, so the overlay is drawn on the wrong frame while poses are looked up by exact index — the codebase's frame-alignment desync class. Same risky seek in four other render functions.
*Fix:* Read sequentially for contiguous ranges (seek once, read forward); for arbitrary frames verify `cap.get(CAP_PROP_POS_FRAMES)`, or document that exact-frame seek requires all-intra sources.

**[metrics-2]** `ape_mean` propagates NaN from a single invalid frame, unlike mpjpe — `sltk/metrics/production.py:434`
`ape().mean()` (plain mean, not nanmean) turns the whole scalar to NaN if any frame is all-NaN, whereas mpjpe survives; given sparse missing-person frames this silently corrupts the reported scalar.
*Fix:* Use `float(np.nanmean(ape(predictions, references)))`.

**[metrics-3]** BLEU dict mixes incompatible definitions (bleu1-3 raw precisions vs bleu4 corpus BLEU) — `sltk/metrics/translation.py:360-363`
`bleu1..bleu3` are sacrebleu's raw modified n-gram precisions (no brevity penalty, not cumulative) while `bleu4` is full cumulative BLEU-4 with BP — a research-reporting hazard, since SLT papers report cumulative BLEU-1. Same for `bleu_score(n=1..3)`.
*Fix:* Compute cumulative BLEU-n for all n, or rename the precision keys (e.g. `precision_1`) and document.

**[processing-1]** `angle_features` and `hamer_features` can desync in length T — `sltk/processing/features.py:628-643`
`angle_features` is truncated to the (possibly shorter) MediaPipe length, but `hamer_features` is always `num_frames`, so the two returned arrays have different leading dims — the sparse-vs-dense alignment hazard; downstream per-frame stacking misaligns or crashes.
*Fix:* Enforce a common `T = min(len(angle), len(hamer))` (better: pad/truncate body_poses to `num_frames` and assert equality before returning).

**[processing-3]** `right_mask` indexed without bounds check in `load_features_from_nlf_wilor` — `sltk/processing/features.py:369`
`right_mask[det_idx]` is guarded only by `is not None`; a shorter WiLoR `right` dataset raises an unguarded IndexError. The sibling `load_features_from_h5` guards with `det_idx < len(right_mask)`.
*Fix:* Mirror the guard: `is_right = right_mask[det_idx] if (right_mask is not None and det_idx < len(right_mask)) else True` (also at line 701).

**[processing-5]** `scale_to_unit_*`/centering scale ALL coordinate channels including confidence — `sltk/processing/normalization.py:224`
`data = data / avg_torso` divides every channel, including any visibility/confidence channel, corrupting it. Same in shoulders/palm scaling and the centering functions.
*Fix:* Restrict scaling/centering to the spatial slice (`data[..., :3]`), or enforce that data contains only spatial coords.

**[extraction-wrappers-1]** `WiLoRExtractor.extract_from_frames` crashes when no hands detected (processor returns None) — `sltk/extraction/wilor.py:510-516`
`process_frames` returns None on no detection; `extract_from_video` tolerates it but `extract_from_frames` calls `results.get(...)` directly → AttributeError, violating the contract that failures are captured in `result.errors`.
*Fix:* Guard for None like `extract_from_video` (`if results is None: results = self._merge_batch_results([])`).

**[extraction-wrappers-2]** `NLFExtractor.get_smplx_params` crashes when no person detected (processor returns None) — `sltk/extraction/nlf.py:455-457`
`extract_from_video` guards `if results is None: results = {}` but `get_smplx_params` calls `results.get('smplx', {})` on a possibly-None value → AttributeError on any clip with no person.
*Fix:* Add `if results is None: return {}`.

**[extraction-wrappers-5]** NLF dense conversion keeps the LAST detection per frame but comment says "first" — `sltk/extraction/nlf.py:311-320`
`data[frame] = joints3d[det_idx]` lets the last detection overwrite earlier ones for multi-person clips, contradicting the "Take first detection per frame" comment and RTMPose's principled primary-signer selection.
*Fix:* Fix the comment, or skip already-filled frames to keep first, or pick the highest-confidence/largest-box detection deterministically.

**[extraction-3d-2]** MLP uplift concatenates predicted depth onto un-normalized pixel coordinates — `sltk/extraction/uplift.py:142-159`
The MLP predicts z in the normalized frame, but the result keeps x,y in pixel units, so the `(x,y,z)` triples mix incompatible scales/origins and the 3D output is geometrically inconsistent.
*Fix:* Use `poses_normalized` for x,y (or rescale depth back to pixel scale) so all three share one frame.

**[extraction-3d-3]** DLT triangulation divides by the homogeneous coord without a zero guard — `sltk/extraction/uplift.py:285`
`X[:3]/X[3]` yields inf/NaN for degenerate/ill-conditioned configurations, propagating silently into `poses_3d`.
*Fix:* Guard `abs(X[3]) < eps` (return NaN/flag) and surface a validity mask.

**[data-core-2]** `PoseSequence.__getitem__` with a negative integer index returns an empty sequence — `sltk/data/core.py:154-164`
`self.data[idx:idx+1]` for `idx=-1` becomes `[-1:0]` (empty), so `poses[-1]` returns a 0-frame sequence rather than the last frame.
*Fix:* Normalize negative indices (`i = idx % self.num_frames` with bounds checks) before slicing, or use `np.take`.

**[data-core-4]** PoseSequence slicing returns numpy views, so mutating a slice mutates the parent — `sltk/data/core.py:142-164`
`data`/`confidence` are not copied (only metadata is), so `ps[2:5].data[...] = x` corrupts the source — surprising given the advertised deep-`copy()` method.
*Fix:* Copy the sliced arrays, or document the view behavior and provide a `copy=True` option.

**[data-core-5]** WiLoR confidence marks a frame fully valid when only one of two requested hands was detected — `sltk/data/formats.py:291-318`
For `hand=='both'`, `confidence[valid_frames]=1.0` is set before the per-hand fill, so a one-hand frame reports 1.0 while the missing hand is zero-filled — a validity desync.
*Fix:* Track per-hand validity (e.g. `(T,2)` or `(T,42)` confidence) so an undetected hand reads 0.

**[data-datasets-2]** WLASL `get_class_samples`/`get_signer_samples` return empty when `split=='all'` — `sltk/data/datasets/wlasl.py:258-273`
These helpers filter `s['split']==self.split`, but no instance has split `'all'`, so the documented `split='all'` mode always yields empty — inconsistent with `_load_index`.
*Fix:* Include the sample when `self.split=='all' or s['split']==self.split`.

**[data-datasets-3]** WLASL Segment construction divides by per-instance fps with no zero guard — `sltk/data/datasets/wlasl.py:198-216`
`frame/fps` with `fps=instance.get('fps',25)` raises ZeroDivisionError when an annotation carries `fps:0`; `frame_start > frame_end` raises ValueError in `Segment.__post_init__`. Either crashes iteration rather than skipping the bad sample.
*Fix:* `fps = sample_meta['fps'] or 25`; validate `frame_start <= frame_end`; clamp/skip with a warning.

**[data-datasets-7]** Per-sample linear scan makes WLASL/How2Sign/Phoenix loaders O(n²) — `sltk/data/datasets/wlasl.py:182-190`
`_load_sample` scans the full list per access; combined with iteration this is quadratic (~21k WLASL instances). Same pattern in How2Sign and Phoenix loaders.
*Fix:* Build `self._by_id = {s['id']: s for s in self._samples}` once in `__init__` and look up by key.

**[segmentation-5]** `get_runner` singleton silently ignores checkpoint_path/device on later calls — `sltk/segmentation/runner.py:244-251`
The cached runner is returned without comparing the requested checkpoint/device, so switching checkpoints within a process silently runs the first model — a silently-wrong result.
*Fix:* Key the cache on `(resolved checkpoint_path, device)` and rebuild on change, or document "first call wins".

**[segmentation-6]** `torch.load(weights_only=False)` on checkpoints with no integrity/source check — `sltk/segmentation/runner.py:57`
Deserializes arbitrary pickles; a malicious `.ckpt` (via `SLTK_SEGMENTOR_CHECKPOINT` or user `model_path`) is an RCE surface, with no justifying comment (unlike segmenter_v2.py).
*Fix:* Prefer `weights_only=True` + `add_safe_globals` for Lightning metadata, or restrict to a hash-verified weights dir; at minimum mirror the explanatory comment.

**[segmentation-7]** `load_state_dict(strict=True)` crashes if checkpoint gloss-vocab size ≠ hardcoded 11265 — `sltk/segmentation/runner.py:69-78`
The dummy dataset hardcodes `gloss_vocab=range(11265)`, sizing `gloss_layer` to 11265; a checkpoint with a different gloss vocab raises a size-mismatch RuntimeError even though `gloss_layer` is irrelevant to inference.
*Fix:* Read the gloss-layer size from the checkpoint state_dict, or load with `strict=False` asserting sign/encoder keys are present.

**[nms-4]** `jaw_pose`, `mouth_threshold`, and `detect_mouth_open` plumbed through but never used — `sltk/nms/detectors/pipeline.py:12,22,110-118`
The `mouth` branch calls `detect_lip_activity` and never references `jaw_pose`/`mouth_threshold`; the adaptive threshold computation is wasted and the public jaw-based mouth detector is unreachable, misleading callers tuning `mouth_threshold`.
*Fix:* Either wire `detect_mouth_open(jaw_pose, threshold=mouth_threshold)` into the branch, or remove the params/adaptive block/detector from the surface.

**[misc-core-1]** `compute_pose_coverage` mis-handles 1-D `(T,)` confidence — `sltk/utils/research.py:494-516`
`np.mean(confidence, axis=-1)` on `(T,)` confidence reduces to a scalar, so `high_conf_mask` becomes 0-d and the reported high-conf counts/ratios are silently wrong — the sparse-vs-dense class again.
*Fix:* `high_conf_mask = (conf.mean(axis=-1) if conf.ndim==2 else conf) >= threshold`; assert shape `(T,)`.

**[misc-core-2]** `compute_pose_coverage` crashes on valid 2-D `(T, N*C)` pose data — `sltk/utils/research.py:491`
`np.any(poses.data != 0, axis=(1,2))` assumes 3-D and raises AxisError for permitted 2-D PoseSequence data.
*Fix:* `valid_mask = np.any(poses.data != 0, axis=tuple(range(1, poses.data.ndim)))`.

**[misc-core-3]** Blanket `except Exception: continue` discards parse errors in scientific stats — `sltk/utils/research.py:112-113,236-237,303-304,355-356`
Four hot loops silently skip malformed files (or real bugs) with no logging; statistics/vocabularies/exports are quietly computed over a subset. `compute_dataset_statistics` also reports `num_samples=len(elan_files)`, counting failed files.
*Fix:* Log skipped paths at WARNING, narrow the caught type, track a failed-file count, and subtract failures from `num_samples`.

**[misc-core-4]** MediaPipe model download is non-atomic and unverified — `sltk/cropping/lips.py:319-327`
`urlretrieve` writes directly to the final cache path with no timeout/checksum/temp-rename; an interrupted download leaves a truncated file that `model_path.exists()` then trusts forever.
*Fix:* Download to a temp path in the same dir and `os.replace` only on success; unlink temp on failure; verify size/hash.

**[error-handling-4]** Pose loading silently returns None on broad exception, logged only at debug — `sltk/data/datasets/base.py:310-317`
A broad `except Exception` logged at DEBUG turns a corrupt file or real loader bug into "no poses", silently dropping feature data. Same at lines 330-336.
*Fix:* Log at WARNING, narrow the caught exceptions, and let unexpected exceptions propagate.

**[error-handling-6]** Per-file stats loop swallows all exceptions with bare `continue` — `sltk/utils/research.py:112-113`
`compute_dataset_stats` (and lines 236/303/355/452) silently skips any error, so a systematic parsing bug yields empty/zero stats that look valid.
*Fix:* Catch narrower exceptions, log skipped files at WARNING with path+error, let unexpected exceptions propagate.

**[security-2]** `torch.load` without `weights_only` on Depth-Anything checkpoint — `sltk/extraction/depth_extraction.py:171`
Omits `weights_only`; safe on torch 2.9.1 but unsafe on the pinned `torch>=2.0.0` (2.0-2.5 default to False), an RCE vector since the path resolves from `SLTK_DEPTH_ANYTHING_*`. Inconsistent with every other `torch.load` in the package.
*Fix:* `torch.load(cfg.checkpoint_path, map_location="cpu", weights_only=True)` (pure tensor dict).

**[security-3]** `torch.load` silently falls back to `weights_only=False` on any exception — `sltk/embedding/pipeline.py:694-697`
A crafted checkpoint can deliberately make safe-load raise, guaranteeing the broad-`except` fallback runs the malicious pickle. The path comes from `SLTK_SIGNREP_CHECKPOINT`/HF download. (See also uncertain error-handling-3, which disputes only the severity.)
*Fix:* Register required globals via `add_safe_globals` and keep `weights_only=True`; if a fallback is unavoidable, gate it behind an explicit opt-in env flag and narrow the except to UnpicklingError.

**[resource-2]** pyrender `OffscreenRenderer` leaked on `render()` exception (2 renderers in frames.py) — `sltk/visualization/frames.py:1287-1291,1457-1459`
Same failure mode as resource-1; per-frame 3D mesh overlay leaks a GL context per frame on render failure.
*Fix:* Wrap the render call in try/finally so `renderer.delete()` always runs.

**[resource-3]** `cv2.VideoCapture` not released on exception in `read_video_frames` — `sltk/extraction/base.py:359-379`
No try/finally around the decode loop; any raise (corrupt frame, MemoryError) skips `cap.release()`, leaking the capture handle. `get_video_info` just above correctly uses try/finally.
*Fix:* Wrap the body in try/finally with `cap.release()` in finally.

**[resource-4]** `cv2.VideoCapture` leaks if processor inference raises in TEASER `extract_from_video` — `sltk/extraction/teaser.py:179-216`
`cap.release()` is only on the success path; an exception from `process_frames` is caught by the outer except which never releases `cap`.
*Fix:* Move `cap.release()` into a finally, or release in the except before returning.

**[resource-5]** `cv2.VideoCapture`/`VideoWriter` leak on exception in NMS dashboard renderer — `sltk/nms/overlay/renderer.py:92-378`
`render_dashboard` releases both only after the loop completes; any exception during rendering leaks the capture fd and encoder handle (and may leave a truncated/locked output).
*Fix:* Wrap the rendering loop in try/finally and release both in finally.

**[numerical-correctness-1]** `psnr()` default `data_range=255` silently wrong for normalized float frames — `sltk/metrics/production.py:315-354`
`psnr`/`psnr_video` hardcode `data_range=255` while sibling `ssim()` auto-detects; float32 `[0,1]` frames inflate PSNR by ~48 dB, so mixed-correct/incorrect numbers appear in one report.
*Fix:* Auto-detect `data_range` from dtype/value range like `ssim()`, or require it explicitly and validate.

**[mutable-defaults-typing-1]** `discover_features()` crashes with KeyError on the documented `gloss_based` naming pattern — `sltk/data/feature_discovery.py:62-65`
`.format(sample_id=, feature_type=)` raises `KeyError: 'source'` for the user-configurable `gloss_based` template `"{source}-{gloss}_{feature_type}.h5"`, aborting availability discovery before the fuzzy fallback.
*Fix:* Use `format_map(defaultdict(str, ...))` so unknown placeholders degrade gracefully, or explicitly thread `{source}/{gloss}` through.

**[test-quality-2]** `test_convert_success` asserts nothing and discards the CLI result — `tests/test_cli_integration.py:94-122`
The test doesn't bind the result or check exit_code/output/calls; the comment confirms it passes even if convert raises. No regression protection.
*Fix:* Capture `result`, assert `exit_code==0`, assert the mocked `load`/`to_format` were called, and that the output path is written.

**[test-quality-3]** Several BSLCP/BOBSL/ASLDict dataset tests assert nothing (print-only) — `tests/test_datasets.py:152-196,245,255`
`test_load_subtitles`/`test_vocabulary`/`test_split_stats` etc. only `print()`; they are also skipif-gated on hardcoded research-volume paths absent in CI, so they verify nothing.
*Fix:* Add concrete assertions; build a tiny committed synthetic fixture so parsing runs in CI.

**[test-quality-5]** Core config module has no test coverage — `sltk/config.py:1-457`
457 lines of env-override path logic (with a threading lock and many `SLTK_*` overrides) consumed by several datasets, with zero test references — exactly the kind of logic that silently regresses.
*Fix:* Add `tests/test_config.py` using `monkeypatch.setenv` to verify each override and the unset defaults.

---

### LOW

**[io-convert-h5-5]** File-level extra metadata is write-only for `load_poses_h5`; lists/dicts not JSON-decoded on read — `sltk/io/h5.py:328-335`
`save_poses_h5` JSON-encodes list/dict metadata into file-level attrs, but `load_poses_h5` never reads file-level attrs and `get_h5_metadata` doesn't `json.loads` them, so the encode/decode paths are asymmetric.
*Fix:* Store extra metadata in a marked group for symmetric `json.loads`, or have `get_h5_metadata` attempt `json.loads` on string attrs; load them in `load_poses_h5`.

**[io-convert-h5-6]** Dual-hand reconstruction overwrites on same-side collisions; arbitrary `is_right` default — `sltk/io/h5.py:451-456`
Two same-side detections in one frame overwrite into the same slot range (other hand stays zero) with no warning; a missing `right_mask` entry defaults `is_right=True` arbitrarily.
*Fix:* Detect/warn on same-side collisions; treat a missing `right_mask` entry as an error/warning.

**[io-elan-6]** `save()` never checks `check_disk_conflict`, silently clobbering external edits — `sltk/io/elan_roundtrip.py:504-555`
The round-trip module provides `check_disk_conflict()` but `save()` never calls it, so a read-modify-write overwrites concurrent ELAN-GUI edits via atomic replace — silent loss.
*Fix:* Add an optional `save(..., force=False)` that raises a conflict error unless `force`/`auto_version`.

**[io-elan-8]** DATE attribute hardcodes `+00:00` offset but uses local wall-clock — `sltk/io/elan.py:149`
`datetime.now()` (naive local) is emitted with a literal `+00:00`, mislabeling the timestamp by the local UTC offset. Same in elan_roundtrip.py:154-156.
*Fix:* Use `datetime.now(timezone.utc)` with the matching offset, as annotations.py already does.

**[io-elan-10]** `merge_tiers` docstring promises `FileNotFoundError` but raises `SLTKFileNotFoundError` — `sltk/io/elan.py:597-612`
If `SLTKFileNotFoundError` does not subclass the builtin, documented `except FileNotFoundError` callers will miss it. Same in `safe_add_tier`.
*Fix:* Make `SLTKFileNotFoundError` subclass `FileNotFoundError`, or correct the docstrings.

**[io-safewrite-6]** TOCTOU between existence check and atomic rename allows silent overwrite when `overwrite=False` — `sltk/io/safe_write.py:192-230`
`path.exists()` then `os.replace()` (which unconditionally overwrites) leaves a TOCTOU gap violating the no-overwrite guarantee. Same in `versioned_save`.
*Fix:* For `overwrite=False`, commit via `os.link` + `os.unlink(temp)` (fails atomically if the target appeared); keep `os.replace` only for `overwrite=True`.

**[io-safewrite-7]** Broad `except Exception` rewraps and discards the original exception chain — `sltk/io/safe_write.py:236-237`
Rewrapping as `AtomicWriteError` without `from e` loses ENOSPC/permission detail. Same at 326-327, 523-524.
*Fix:* `raise AtomicWriteError(...) from e`; consider re-raising OSError subclasses unwrapped.

**[embedding-1]** Segment end time computed without +1 although `end_frame` is inclusive — `sltk/embedding/pipeline.py:1155,1193,1397`
Segmentation uses an inclusive `end_frame` and converts as `(end_frame+1)/fps`; the spotting code omits the +1, so every spotted EAF/JSON end boundary is one frame too early (~33-40 ms) and inconsistent with the rest of the pipeline.
*Fix:* `end_ms = frame_to_ms(seg_end + 1, fps)` in `_match_segments` and `spot_segments`.

**[embedding-3]** `feats_np` can be unbound (NameError) when neither feature key is present — `sltk/embedding/pipeline.py:1243-1257,1493-1500`
If an `.npz` lacks all of `feature_key`/`'latents'`/`'features'`, the loop never assigns `feats_np`, and the next line raises an opaque NameError instead of naming the bad file. `load_dictionary` has the intended guard.
*Fix:* Init `feats_np=None`; raise a descriptive error naming the file and searched keys if still None.

**[embedding-4]** `spot()` with raw ndarray hardcodes stride=4 and fps=25 — `sltk/embedding/pipeline.py:1249-1252`
Fabricated `frame_indices = arange(len)*4` mis-maps windows to segments for any other stride (and the tail window doesn't follow the stride grid); fps=25 corrupts ms for non-25fps.
*Fix:* Require explicit `frame_indices`/`fps` for a bare ndarray, or document/raise that the path is stride-4/25fps only.

**[embedding-5]** `'first'`/`'last'` aggregation behaves differently between `embed_video` and `embed_frames` — `sltk/embedding/signrep.py:82-87,175,256-259`
`embed_video` maps first/last to `'middle'` (center window) while `embed_frames` takes literal `[0]`/`[-1]`; unknown aggregation is coerced to `mean_pool` in one and raises in the other.
*Fix:* Make the two paths agree on first/last, and make unknown-aggregation handling consistent (raise in both).

**[embedding-6]** `find_overlapping_windows` treats inclusive `end_frame` as exclusive — `sltk/embedding/pipeline.py:602-607`
`(starts < seg_end) & (ends > seg_start)` drops a window whose only overlap is the final frame; combined with embedding-1, the inclusive/exclusive convention is handled inconsistently throughout spotting.
*Fix:* `(starts <= seg_end) & (ends > seg_start)`, or convert `seg_end` to exclusive before comparison.

**[cli-2]** `extract --compile` is a no-op for nlf and teaser backends — `sltk/cli/main.py:912-914,950,957-975`
`--compile` is only consumed in the wilor branch; NLFConfig/TeaserConfig have no `use_compile`, so the flag is silently ignored for 2 of 3 backends despite generic help text.
*Fix:* Reject `--compile` for non-wilor backends, or clarify the help text.

**[cli-3]** `pipeline` command's output mkdir is unguarded, leaking a raw traceback — `sltk/cli/main.py:1380`
`out_dir.mkdir(...)` has no error handling; a PermissionError/NotADirectoryError escapes as an unhandled traceback, inconsistent with the rest of the CLI.
*Fix:* Wrap in try/except and raise `click.ClickException`, like `convert_annotations`.

**[cli-4]** `to-elan` validates start/end are float-convertible but passes raw values that Segment rejects — `sltk/cli/main.py:300-321`
Validation does `float(segment["start"])` but construction passes the raw value, so a numeric-string JSON passes CLI validation then fails inside `Segment.__post_init__` with a generic error.
*Fix:* Coerce while constructing: `start=float(s["start"]), end=float(s["end"])`.

**[cli-5]** `nms --detectors` silently drops unknown detector names — `sltk/cli/main.py:1261-1263,1285`
The free-form list is intersected with the known set in `detect_nms`, so a typo'd name runs nothing with no warning; help text lists no valid names.
*Fix:* Validate against the known set in the CLI and raise `ClickException` listing valid names; enumerate names in help.

**[cli-6]** Redundant double application of `label_fixes` in pipeline command — `sltk/cli/main.py:1475`
`predict()` already applies `label_fixes` internally (idempotent), so the outer call is misleading dead work.
*Fix:* Drop the outer `label_fixes`: `labels = runner.predict(features)`.

**[visualization-4]** Blink-rate-per-minute uses hardcoded FPS=25 instead of the real fps — `sltk/nms/overlay/renderer.py:54-55`
`precompute_frame_states` uses `FPS=25` for `valid_time` while `create_annotated_video` reads the real fps for timestamps, so the on-screen blinks/minute is wrong by `real_fps/25`.
*Fix:* Pass the real fps into `precompute_frame_states` for `valid_time`.

**[visualization-5]** `create_annotated_video`/`precompute_frame_states` are dead (unreferenced) — `sltk/nms/overlay/renderer.py:74-90`
~350 lines of unused rendering code (the CLI uses `visualization.pipeline.generate_overlay_video`), carrying latent issues (resource-1, unguarded `boxes/eyelid/valid` indexing).
*Fix:* Delete renderer.py/drawing.py and the re-export, or add a caller/test and bounds-check the indexing.

**[visualization-6]** Misleading comment claims SMPL-X verts are pelvis-centred when they are not — `sltk/visualization/frames.py:1438-1440`
The code uses `center_at_pelvis=False` (correct) but the inline comment says verts were centred at pelvis, risking a future "fix" that reintroduces a body-placement desync.
*Fix:* Correct the comment to state the body is kept in its native frame so NLF `trans` lands it correctly.

**[metrics-4]** `rouge_score`/`meteor_score` return NaN on empty input — `sltk/metrics/translation.py:151`
`np.mean([])` returns NaN with a RuntimeWarning; `bleurt_score` has the same issue. Unlike `wer`/segment metrics, these can silently corrupt averaged corpus scores.
*Fix:* Guard empty input (raise or return a documented value) consistent with the rest of the package.

**[metrics-5]** Micro label-F1 ignores matched pairs whose predicted label is None — `sltk/metrics/segmentation.py:1049-1054`
A matched pair with `pred.label is None` contributes nothing to tp/fp/fn though it consumed a reference, slightly inflating label precision/recall.
*Fix:* Decide and document the scoring (e.g. treat a matched ref with None pred as an FN for the ref's class) and handle the branch explicitly.

**[metrics-6]** Confusion matrix sentinel labels can collide with real labels — `sltk/metrics/segmentation.py:842-867`
Literal `'<NONE>'`/`'<FP>'`/`'<FN>'` keys merge with any real label equal to those strings, silently corrupting the matrix.
*Fix:* Use a non-string marker, or assert no real label equals the reserved strings.

**[processing-4]** First-detection dedup relies on all-zero joints, misclassifying legitimate zero detections — `sltk/processing/features.py:339-343`
`np.all(dense_joints[t]==0)` conflates "not yet filled" with "filled with a zero detection", so a legitimately zero first detection gets overwritten — not first-detection-wins, and nondeterministic w.r.t. ordering.
*Fix:* Track filled frames with an explicit boolean mask instead of inferring from zeros.

**[processing-6 / numerical-correctness-5]** `compute_velocity`/`compute_acceleration` moving-average `mode='same'` biases boundary frames toward zero — `sltk/processing/normalization.py:321-328`
`np.convolve(..., mode='same')` zero-pads edges, so the first/last ~window/2 samples are divided by the full window, attenuating the very sign onset/offset transitions segmentation cares about (and the nested Python loops are slow).
*Fix:* Renormalize the kernel at boundaries or use `scipy.ndimage.uniform_filter1d(axis=0, mode='nearest')`.

**[extraction-wrappers-4]** `WiLoRExtractor._decode_video_gpu` is dead code — `sltk/extraction/wilor.py:352-396`
`extract_from_video` decodes via `base.decode_video_frames`; no path calls `_decode_video_gpu`. It also sets a process-global decord torch bridge and a `use_gpu_decode` that extract ignores.
*Fix:* Remove the method and the unused `use_gpu_decode` field, or wire `extract_from_video` to honor it.

**[extraction-wrappers-7]** MediaPipe `extract_from_frames` crashes on empty frame array — `sltk/extraction/mediapipe.py:564-573`
For length-0 input, `np.array([])` produces shape `(0,)` not `(0,33,3)`, so `np.concatenate(axis=1)` raises instead of returning an empty PoseSequence. Other extractors emit a stable zero-length schema.
*Fix:* Early-return an empty PoseSequence (shape `(0,75,3)`) when `num_frames==0`.

**[extraction-3d-4]** Dead no-op statement evaluating `camera_matrices.shape[0]` — `sltk/extraction/uplift.py:230`
An expression statement with no effect, likely a leftover from a removed assignment.
*Fix:* Remove it, or assign to a named variable if the camera count is meant to be used.

**[data-core-3]** WiLoR loader crashes for `hand='both'` when the H5 has no `'right'` dataset — `sltk/data/formats.py:285-339`
With `right_flags is None`, control falls through to the single-hand branch which assigns a 21-keypoint detection into a 42-keypoint row → `ValueError` broadcasting `(21,3)` into `(42,3)`.
*Fix:* Handle `hand=='both'` with `right_flags is None` explicitly: raise a clear FormatError or fall back to a fixed-slot fill.

**[data-core-6]** `rotation_6d_to_matrix` uses an unnecessary per-sample QR Python loop — `sltk/data/rotations.py:156-181`
The Python loop over `T*num_joints` (tens of thousands per clip) calling scipy QR per 3×2 sample is orders of magnitude slower than necessary.
*Fix:* Replace with vectorized Gram-Schmidt (verified identical over 2000 random inputs), batched and scipy-free.

**[data-datasets-6]** How2Sign timing fields parsed with `float()` and no error handling — `sltk/data/datasets/how2sign.py:165-166`
A non-numeric timing cell raises ValueError and aborts loading the whole annotation file (parsing is eager in `__init__`), so one bad row makes the dataset unconstructable.
*Fix:* Wrap conversions in a helper returning 0.0 / skipping the row with a logged warning.

**[data-datasets-8]** BSLCP/BOBSL `get_vocabulary` re-loads every sample (and re-parses every EAF) per call — `sltk/data/datasets/bslcp.py:313-319`
`for sample in self` re-parses each ELAN from disk on every `get_vocabulary()` call (likely called repeatedly via `summary()`).
*Fix:* Cache parsed EAF results or memoize the vocabulary.

**[data-datasets-9]** BSLCP exception handling swallows EAF parse errors, silently yielding empty annotations — `sltk/data/datasets/bslcp.py:204-219`
A bare `except Exception` resets segments to empty with no logging, so a corrupt file is indistinguishable from an empty session. Same in `_load_poses`.
*Fix:* Log the exception with sample_id/path before falling back, and record the parse failure in metadata.

**[data-datasets-10]** YTSL-25 TSV column auto-detection can bind the wrong column via the 'id' substring — `sltk/data/datasets/ytsl.py:178-191`
Substring matching with last-wins overwrite binds `video_id` to the last column containing `id`/`video` (e.g. `sentence_id`), silently selecting the wrong field; the `len(row) < len(col_map)` guard also drops valid rows.
*Fix:* Match against an explicit case-insensitive allowlist of exact header names; stop after the first match per role.

**[segmentation-9]** JSON vs ELAN end-time convention is inconsistent — `sltk/segmentation/output.py:128-129`
`save_as_json` uses `end_frame/fps` (inclusive frame as time) while `save_as_elan` uses `(end_frame+1)/fps` (exclusive), so the two exports disagree by one frame.
*Fix:* Pick one convention (likely exclusive, as ELAN): `end_sec = round((end_frame+1)/fps, 4)`.

**[nms-5]** Every detector takes a required `valid` parameter that is never used — `sltk/nms/detectors/head.py:15,102,196` (and eyes.py, mouth.py, blinks.py)
The `valid` mask is never referenced; because segments come from `bridge_gap=2`, up to 2 invalid frames inside a segment are treated as valid signal — a misleading dead parameter and latent footgun.
*Fix:* Remove the unused `valid` parameter, or actually apply it to suppress detection on bridged-invalid frames.

**[nms-6]** `export_csv` writes two CSV header rows in one file when both blinks and NMS events exist — `sltk/nms/io/exporters.py:117-128`
The BlinkEvent table and the NMSEvent table (different columns) are written into one `.csv` with two headers, producing a non-rectangular file that `pandas.read_csv`/`csv.DictReader` cannot load.
*Fix:* Write separate `*_blinks.csv`/`*_nms_events.csv`, or use a unified schema with a `type` column.

**[numerical-correctness-2]** `matrix_to_axis_angle` returns wrong axis at (or within ~1e-8 of) θ=π — `sltk/data/rotations.py:88-106`
Same root cause as data-core-1 but framed as the measure-zero exact-π edge case (round-trip error ~1.4); silently wrong rather than raising.
*Fix:* Detect `cos_angle≈-1` and recover the axis from the symmetric part `R+I` (sign from off-diagonals).

**[numerical-correctness-3]** `KEYPOINT_INDICES['smplx']['nose']=24` is actually the SMPL-X right-eye joint — `sltk/processing/normalization.py:17-28`
`face_center` centers on the right-eye joint (no nose joint exists at 24), producing a laterally shifted, asymmetric face-centered frame (opt-in mode, so low impact).
*Fix:* Remove the incorrect SMPL-X nose/ear indices or map to correct landmarks; for smplx `face_center`, use the left/right eye midpoint (23,24).

**[numerical-correctness-4]** `mano_to_euler_angles` encodes only 13 of 15 MANO joints, zero-padding 2 dims — `sltk/processing/features.py:426-457`
`if idx+3 > 41: break` drops joints 13-14 (15×3=45 angles don't fit 41 dims), silently discarding two joints' rotation. Consistent run-to-run (legacy fixed-width features) but structurally lossy.
*Fix:* Make the width 45 (or document/assert the 41-dim packing and pack a deliberate subset rather than truncating).

**[deadcode-1]** Orphaned nms video-overlay subsystem (`create_annotated_video`) never called — `sltk/nms/overlay/renderer.py:74-106`
~485 lines (renderer.py + drawing.py) with zero call sites, only re-exported. Leftover from the frontend strip-out.
*Fix:* Delete renderer.py/drawing.py and the re-exports, or wire `create_annotated_video` into the nms CLI behind an opt-in flag.

**[deadcode-2]** Orphaned `SignSegmenterV2` / `_signsegmentor_v2` parallel implementation — `sltk/segmentation/segmenter_v2.py:1-282`
~747 lines never instantiated (only a docstring example), zero tests; the live path is `InferenceRunner` + `Transformer_Encoder`. (Note this is where critical segmentation-2 lives.)
*Fix:* Remove `SignSegmenterV2` and `_signsegmentor_v2/`, or wire it into `get_runner`/CLI and add tests. Do not keep two parallel engines.

**[deadcode-4]** `extract_wilor_features_for_segmentor_v2` is a dead duplicate of `h5_loader.h5_to_features` — `sltk/processing/features.py:646`
~100-line duplicate with zero call sites; the live 192-dim conversion lives in `segmentation/h5_loader.py`. Risks drift on frame-alignment/rotmat fixes.
*Fix:* Delete it; the pipeline uses `h5_loader.h5_to_features`.

**[deadcode-3]** Six unused config env-path getters in config.py — `sltk/config.py:404-457`
`get_nlf_model_path`, `get_wilor_model_path`, `get_signrep_root`, `get_signrep_checkpoint`, `get_segmentor_path`, `get_nlf_root` (and their backing `ENV_*` constants) are never called; resolution actually goes through `extraction/weights.get_weight_path`. (`get_ik_solver_root` is NOT dead.)
*Fix:* Delete the six getters and their `ENV_*` constants, or fold them into `get_weight_path`.

**[deadcode-5]** `save_spotted_elan` never called (CLI uses `SpottingResult.save_eaf`) — `sltk/segmentation/output.py:225`
A second divergent EAF writer for spotting results with zero call sites.
*Fix:* Delete it, or consolidate with `SpottingResult.save_eaf`.

**[deadcode-7]** `_boundary_precision` wrapper is never called — `sltk/metrics/segmentation.py:308`
A private thin wrapper around `_boundary_precision_with_tracking` with zero call sites.
*Fix:* Delete it; callers use `_boundary_precision_with_tracking`.

**[deadcode-8]** `get_weights_dir` is never called — `sltk/extraction/weights.py:275`
Returns the `WEIGHTS_DIR` constant; consumers import the constant directly.
*Fix:* Delete the getter.

**[deadcode-9]** `reset_config` is never called — `sltk/config.py:392`
Documented "useful for testing" but has zero call sites including conftest.py.
*Fix:* Remove it, or use it in a test fixture for config isolation.

**[deadcode-10]** Unused nms helpers: `find_video_path`, `merge_mouth_events`, `filter_by_side`, `detect_mouth_open` — `sltk/nms/io/video.py:6` (and others)
Only re-exported, never called; the top-level nms API exposes only `detect_nms`/`export_results`/`models`.
*Fix:* Remove these (and the now-empty `nms/io/video.py`) plus their re-exports, unless one is to be wired into the pipeline.

**[security-4]** MediaPipe model downloads have no checksum verification (all `MODEL_CHECKSUMS` are None) — `sltk/extraction/mediapipe.py:37-43,287,306`
`download_with_verification` supports SHA256 but every checksum is None so verification is skipped; `cropping/lips.py:327` uses bare `urlretrieve`. HTTPS + trusted host makes this hardening rather than active vuln.
*Fix:* Populate `MODEL_CHECKSUMS` with known SHA256s and pass verification to the lips.py download; fail closed on mismatch.

**[error-handling-7]** State-dict load result printed to stdout in a library model constructor — `sltk/embedding/signrep_models/final_model.py:25`
`print(res)` of the `load_state_dict` return pollutes program output with no logger/severity control.
*Fix:* Use a module logger: `logger.info("backbone load_state_dict result: %s", res)`; warn on unexpected keys.

**[error-handling-8]** Library status/diagnostic output via `print()` in nms/segmentation modules — `sltk/nms/processing/validity.py:17-58`
Several non-CLI modules emit diagnostics via `print()` (mostly verbose-gated), a maintainability hazard for embedding in larger pipelines/services.
*Fix:* Route through a module logger and drive verbosity via log level.

**[config-packaging-1]** README dev-install references a non-existent `api` extra — `README.md:54`
`pip install -e ".[dev,api,wilor,nlf,teaser]"` emits a "does not provide the extra api" warning (removed in the corpus refactor), so the documented dev setup is incomplete.
*Fix:* Drop the dead `api` token (add `analysis,metrics,data` to match CI).

**[config-packaging-8]** Dockerfile ships an `sltk` CLI image whose core commands cannot run — `Dockerfile:19`
`pip install -e .` installs no extras, so `extract`/`pipeline`/`segment`/`nms`/`spot` (needing torch/cv2/mediapipe) fail with ImportError; the libgl apt deps for OpenCV are also dead weight since opencv isn't installed.
*Fix:* Install a usable extra set (e.g. `.[wilor,nlf,teaser,vis]`), or document the image as supporting only lightweight commands and drop the unused apt deps.

**[config-packaging-2]** README claims 1697 tests; the suite collects 947 — `README.md:55,424`
Stale count from before the frontend strip-out.
*Fix:* Update both to ~947, or remove the hardcoded number.

**[config-packaging-3]** `data` extra (lmdb, msgpack) is entirely dead — `pyproject.toml:71-72`
Zero imports/references anywhere; CI installs it on every run for nothing.
*Fix:* Delete the `data` extra, remove it from `all` and the CI install commands, or add the LMDB loader code.

**[config-packaging-4]** `bleurt_score` ImportError points to the wrong extra (`metrics` instead of `metrics-neural`) — `sltk/metrics/translation.py:182`
bleurt-pytorch is only in `metrics-neural`, so following the message re-hits the same ImportError. The `bert_score` path is correct.
*Fix:* Change the message to `pip install sltk[metrics-neural]`.

**[config-packaging-5]** `analysis` extra declares scikit-learn but no code imports it — `pyproject.toml:90-91`
No `import sklearn` anywhere in non-vendored code (albumentations IS used).
*Fix:* Remove `scikit-learn` from the extra (fix the comment), or restore the code that needed it.

**[config-packaging-6]** `vis` extra declares matplotlib but only opencv is used — `pyproject.toml:93-94`
No `import matplotlib`/`pyplot` anywhere in non-vendored code.
*Fix:* Drop `matplotlib` from the `vis` extra unless plotting is planned.

**[config-packaging-9]** Optional deps pandas and jsonschema imported but not declared in any extra — `sltk/io/annotations.py:301`
`jsonschema` (strict validation) and `pandas` (`SegmentList.to_dataframe`) are lazily imported but have no documented install path; the pandas guard even says `pip install pandas` rather than an sltk extra.
*Fix:* Add a `validation = ["jsonschema>=4.0"]` extra and document/extra-ize pandas.

**[config-packaging-10]** Coverage omit list omits most of the segmentation package but not `postprocess.py` — `pyproject.toml:270-276`
`postprocess.py` imports torch at top level and is eagerly imported by the package `__init__`, so it can never be CPU-covered, contradicting the "keep in sync" invariant.
*Fix:* Add `sltk/segmentation/postprocess.py` to both omit lists, or extract its torch-free helpers.

**[concurrency-state-2]** `get_pipeline()` caches a sticky init error forever and ignores device/kwargs after first success — `sltk/embedding/pipeline.py:1536-1558`
A first construction failure sets `_pipeline_error` permanently (no reset), so a recoverable transient failure (missing-then-downloaded checkpoint, transient CUDA OOM) becomes permanent for the process; later device/kwargs are also ignored.
*Fix:* Drop the permanent error cache (retry each call) or add `reset_pipeline()`; key/validate the cache on device+kwargs.

**[concurrency-state-3]** `get_feature_manager()` lazy singleton init is not thread-safe — `sltk/data/feature_manager.py:543-551`
Unguarded check-then-set (unlike `get_config`/`get_runner`/`get_pipeline` which use double-checked locking) can construct two managers under concurrent first access, fragmenting the in-memory scan cache.
*Fix:* Guard the lazy init with a module lock and double-checked locking.

**[test-quality-4]** `test_draw_mediapipe_low_confidence_hidden` verifies nothing it claims — `tests/test_visualization.py:94-107`
The body sets all-zero confidence and only comments "we just verify it doesn't crash" — the suppression behavior is never asserted.
*Fix:* Capture the frame before/after and assert it is unchanged (e.g. `np.array_equal` / `frame.sum()==0`).

**[test-quality-6]** Non-test analysis scripts live under `tests/` — `tests/run_sr000_merged.py` (and run_bf06n_spot.py, run_sr000_center.py, run_sr000_spotting.py, extract_missing_glosses.py)
Five one-off scripts with no asserts, `sys.path` hacks, and hardcoded machine paths; not collected but they bloat `testpaths` and can break lint/format CI.
*Fix:* Move them to `scripts/` (or `scripts/experiments/`).

**[test-quality-7]** Dead no-op mock block inside `test_reencode_h264` — `tests/test_visualization.py:676-684`
A `with patch(...): pass` block sets up mocks that are immediately torn down, testing nothing; the real assertions are in the subsequent block.
*Fix:* Delete the dead block; the behavior is already covered by sibling tests.

---

## 3. Themes & Systemic Issues

**1. Silent data loss / silently-wrong scientific output is the dominant risk.** A large fraction of high/medium findings produce plausible but wrong numbers with no error: dropped REF_ANNOTATION/unaligned-slot annotations (io-elan-1/3/5), merged adjacent signs (segmentation-3/4), garbage stitched tail frames (segmentation-1/2), corrupted timestamps (nms-2, data-datasets-1, io-elan-2), un-normalized weighted metrics (metrics-1), NaN-poisoned scalars (metrics-2, metrics-4), and degenerate 3D (extraction-3d-1/2/3). These are far more dangerous than crashes because they pass review and contaminate downstream linguistics/ML results.

**2. The "sparse-per-detection vs dense-per-frame" alignment class recurs.** The codebase's own memory documents this history, and this audit found fresh instances: processing-1, processing-4, data-core-5, misc-core-1, extraction-wrappers-5, visualization-3, io-convert-h5-3. Any per-frame stream that can silently differ in length from its sibling is a landmine. A shared invariant-checking helper (assert equal leading T, explicit filled-masks instead of all-zero sentinels) would close most of these.

**3. Inconsistent inclusive/exclusive and unit conventions.** Frame-end handling (inclusive vs exclusive: embedding-1/6, segmentation-9) and seconds→ms (truncate vs round: io-elan-2) and fps (hardcoded 25 vs real: nms-2, embedding-4, visualization-4) are handled differently across modules that produce comparable outputs. Centralizing `frame_to_ms`/`frame_range_to_ms` and a single fps source would eliminate a whole cluster.

**4. Resource leaks on the exception path.** OpenCV `VideoCapture`/`VideoWriter` and pyrender `OffscreenRenderer` are consistently released only on the success path (resource-1..5, visualization-1/2). The correct try/finally pattern already exists elsewhere in the same files (`get_video_info`, `pipeline.py`) — these are mechanical fixes that should be applied uniformly.

**5. Deserialization safety is applied inconsistently.** `torch.load(weights_only=...)` and `np.load(allow_pickle=...)` vary site-to-site (security-1/2/3, segmentation-6), including a broad-`except` downgrade to unsafe load. `sltk/data/formats.py` already documents the right stance; it should be the package-wide rule.

**6. Broad `except Exception` that swallows or downgrades.** Recurring across io-elan-3, error-handling-4/6, data-datasets-9, misc-core-3, security-3 — these hide real bugs as "empty result" or "unsafe fallback", almost always with DEBUG-level or no logging. Narrow the catch, log at WARNING, track failure counts.

**7. Dead code and stale config from the frontend strip-out.** A whole cluster (deadcode-1..10, config-packaging-1..10, several `nms/overlay` and `_signsegmentor_v2` items) is leftover or never-wired. Notably the critical segmentation-2 bug lives inside the orphaned `_signsegmentor_v2` package — dead code still carries real bugs and maintenance cost.

**8. Tests that look like coverage but aren't.** Assertion-free print-only tests (test-quality-2/3/4/7), a whole CLI file skipped in CI (test-quality-1), non-test scripts in `tests/` (test-quality-6), and an untested core config module (test-quality-5). The suite size is also overstated in the README (config-packaging-2). Coverage numbers here are not trustworthy without remediation.

---

## 4. Uncertain / Needs Human Judgment

**[error-handling-3]** (proposed high → likely **medium**) `torch.load` fallback to `weights_only=False` on any exception — `sltk/embedding/pipeline.py:693-697`. The code defect is real: a bare `except Exception` masks the true error (missing file, OOM, corrupt archive), mislabels it as "weights_only=True failed", and unconditionally retries under unsafe unpickling. But the "RCE/security hole/regression" framing is not supported: the checkpoint resolves from a local operator-controlled path (`SLTK_SIGNREP_CHECKPOINT`/weights dir), not network/user upload, so exploitation already requires local code execution. The "re-introduces a previously hardened hole" claim could not be corroborated in the audit memory. Treat as a real error-handling/maintainability defect at medium, not a high-severity RCE. (Overlaps with confirmed security-3, which proposes the same fix.)

**[io-elan-4]** (proposed medium → likely **low/robustness-only**) `reorder_tiers` deletes tiers without TIER_ID and collapses duplicate tier names — `sltk/io/elan_roundtrip.py:462-467`. The mechanism is accurate: the dict comprehension skips TIER_ID-less elements and last-wins-collapses duplicates, and `save()` persists the mutation. But this only triggers on schema-invalid EAF (TIER_ID is `#REQUIRED` and document-unique; ELAN never emits otherwise), and the entire `ElanDocument` class already keys on TIER_ID, so reorder introduces no uniquely new hazard. Spec-conformant documents round-trip without loss. The "irreversible data loss / medium" framing overstates a marginal robustness gap — needs a human call on whether defensive handling is worth it.

**[processing-2]** (proposed medium → likely **low**) Missing/zero joints silently produce a constant π/2 angle instead of NaN/sentinel — `sltk/processing/features.py:106-114`. The arithmetic is real and reproducible (`arccos(0)=π/2` for a zero-vector joint, indistinguishable from a real 90° bend), and the existing test only checks shape. However, these angle functions are documented LEGACY features with **no live consumer** (referenced only by tests and the package `__init__` re-export; no segmenter/pipeline/production path calls them). So the "corrupts live scientific output" premise does not hold — it's a latent quality issue confined to effectively-dead code. Appropriate severity is low, contingent on confirming these functions are truly unused going forward.