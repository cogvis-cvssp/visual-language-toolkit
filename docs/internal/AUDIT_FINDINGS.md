# Confirmed findings (all 134)


## CRITICAL (1)

- **[segmentation-2]** `sltk/segmentation/_signsegmentor_v2/inference.py:102-108` — Same final-window stitching bug in _signsegmentor_v2 inference, plus unguarded a_overlap==0 slice  
  inference_windowed() has the identical tail-misalignment defect as runner.py: the remainder window's real predictions are at output positions [0 .. a_overlap-1] but `sign_crop = sign_level[-1, -a_overlap:]` reads the zero-padded tail [window-a_overlap .. window-1] (confirmed numerically: for num_fra  
  _Fix:_ Use `sign_crop = sign_level[-1, :a_overlap]` and guard the a_overlap==0 case: if a_overlap==0, just `sign_level = sign_level.flatten(0, 1)[:features.shape[0]]` (matching the corrected runner.py logic).


## HIGH (14)

- **[cli-1]** `sltk/cli/main.py:211, 216` — `evaluate --task production` always fails: PoseSequence.load() called without required format/fps args  
  In the production branch of the `evaluate` command the code calls `PoseSequence.load(predictions)` and `PoseSequence.load(references)` with only the path. But `PoseSequence.load(cls, path, format, fps, **kwargs)` (sltk/data/core.py:183-189) declares `format` and `fps` as required positional paramete  
  _Fix:_ Add `--pred-format`/`--ref-format` (or a shared `--pose-format`) and `--fps` options to the production path and pass them through: `PoseSequence.load(predictions, format=pose_format, fps=fps)`. Alternatively give `PoseSequence.load` sensibl

- **[data-datasets-5]** `sltk/data/datasets/asl_citizen.py:138-173` — ASL Citizen silently returns ALL videos for every split when only the real CSV layout is present  
  _load_index only honors split separation if per-split <split>.txt files exist or if metadata rows carry a non-empty 'split' field. The released ASL-Citizen distribution ships split CSVs (train.csv/val.csv/test.csv) and a metadata CSV whose rows in _load_metadata are stored with split = row.get('spli  
  _Fix:_ Also parse the official per-split CSVs (train.csv/val.csv/test.csv) for IDs, and raise or warn instead of silently returning all videos when no split information can be resolved.

- **[data-datasets-1]** `sltk/data/datasets/ytsl.py:236-246` — YTSL-25 _parse_time mis-scales fractional seconds, corrupting caption timestamps  
  In YTSL25Dataset._parse_time the fractional component of a timestamp is always divided by 1000, assuming it is a 3-digit millisecond field. The regex groups capture an arbitrary-length digit run, so '.5' (half a second) becomes int('5')/1000 = 0.005s, '.25' becomes 0.025s, and '.123456' becomes 123.  
  _Fix:_ Parse the fractional part by digit count, e.g. frac = float('0.' + ms) if ms else 0.0, and add frac to the seconds total. Or normalize: int(ms) / (10 ** len(ms)).

- **[data-core-1]** `sltk/data/rotations.py:88-108` — matrix_to_axis_angle returns a completely wrong axis for rotations near/at 180 degrees  
  The axis is recovered solely from the skew-symmetric part R - R^T = 2*sin(theta)*K. As theta approaches pi, sin(theta) -> 0 so the skew part vanishes and the axis becomes unrecoverable from this term. The near-zero-norm fallback then substitutes the default axis [0,0,1] (line 103) while the angle st  
  _Fix:_ Detect the near-pi case (angle close to pi where the skew part is degenerate) and recover the axis from the symmetric part: for theta near pi, R + I = 2 * outer(axis, axis), so axis = sqrt(diag((R+I)/2)) with signs resolved from the off-dia

- **[security-1]** `sltk/embedding/pipeline.py:1051, 1242, 1492` — np.load(allow_pickle=True) on shareable feature/.npz dictionary files enables pickle RCE  
  Three call sites deserialize .npz feature files with allow_pickle=True. numpy's allow_pickle path will execute arbitrary code embedded in a maliciously crafted .npz/.npy via the pickle reducer mechanism (same RCE class as torch.load). These files are not strictly internal: load_dictionary() ingests   
  _Fix:_ Drop allow_pickle=True (let it default to False) at all three sites, since only ndarray data is read. If object arrays are genuinely needed, validate provenance or load with a restricted unpickler. Mirror the security stance already documen

- **[extraction-3d-1]** `sltk/extraction/uplift.py:449-489` — IK uplift forward-kinematics ignores parent rotation and uses meter-scale bones against pixel-space targets, making method="ik" produce meaningless 3D  
  _forward_kinematics computes each bone offset purely from that bone's own angles in the global frame (it never composes the parent's orientation), uses a hard-coded bone_length = 0.1 m for every joint, and places the root at the origin. _project_to_2d then projects orthographically (just takes x,y o  
  _Fix:_ Either remove the IK path from the public API until a real kinematic solver is implemented, or implement proper FK (compose parent world rotations, per-bone learned/measured lengths) and a perspective projection with intrinsics consistent w

- **[io-elan-1]** `sltk/io/elan.py:86-111` — REF_ANNOTATION (referenced/symbolic) tiers are silently dropped on read  
  read_eaf only iterates ALIGNABLE_ANNOTATION elements. ELAN dependent tiers (Symbolic Association / Symbolic Subdivision — extremely common for mouthing, translation, phonology, and most non-manual tiers) store their content in <REF_ANNOTATION> elements that reference a parent annotation rather than   
  _Fix:_ Also parse <REF_ANNOTATION> elements: resolve their ANNOTATION_REF up the parent chain to the owning ALIGNABLE_ANNOTATION to obtain time slots (and handle Symbolic Subdivision by distributing the parent interval across children). At minimum

- **[metrics-1]** `sltk/metrics/production.py:41-49` — Weighted MPJPE / PA-MPJPE not normalized by weight sum (scientifically wrong values)  
  When joint_weights is supplied, mpjpe multiplies the per-joint distance by the weight and then takes a plain np.nanmean, i.e. it computes mean(w_i * d_i) = sum(w_i*d_i)/N rather than a true weighted mean sum(w_i*d_i)/sum(w_i). Consequently the returned value is no longer in coordinate units and scal  
  _Fix:_ Normalize by the (NaN-aware) sum of weights, matching pck/dtw_mje: compute weighted = dist * joint_weights[None,:], then return float(np.nansum(weighted) / np.nansum(np.where(np.isnan(dist), 0.0, 1.0) * joint_weights[None,:])). Update test_

- **[nms-1]** `sltk/nms/detectors/head.py:92` — Oscillatory nod/shake ELAN labels are not in the controlled vocabulary (invalid CV value + dangling CVE_REF)  
  detect_head_oscillations emits label=tier.lower().replace('-', ' '), i.e. 'head nod' / 'head shake'. In exporters.clean_label the _LABEL_MAP only has keys 'nod'/'shake' (not 'head nod'/'head shake'), so these labels pass through unchanged. The controlled vocabulary CV_HEAD_NOD only defines entries [  
  _Fix:_ Emit a CV-valid label from the detector (e.g. label='nod'/'shake') or add 'head nod'->'nod' and 'head shake'->'shake' to _LABEL_MAP so clean_label maps oscillatory events onto a defined CV entry.

- **[nms-2]** `sltk/nms/io/exporters.py:147,196-203` — Hardcoded FPS=25 silently corrupts all ELAN/CSV timestamps for non-25fps video  
  All frame->millisecond conversions (blink/event start_ms, end_ms, width_ms, duration_ms throughout the package) use the module constant FPS=25. export_results() in runner.py never passes an fps argument to export_elan(), so it always defaults to 25. The true frame rate is stored on the TEASER H5 as   
  _Fix:_ Read fps from the TEASER H5 attrs (or accept an fps parameter on detect_nms/export_results) and thread it through to export_elan and all duration_ms computations; warn/raise if the attr is missing instead of silently assuming 25.

- **[segmentation-3]** `sltk/segmentation/output.py:95-112` — JSON/ELAN output writers ignore BEGIN boundaries and merge adjacent signs into one segment  
  _extract_segments_from_labels() (used by save_as_json and save_as_elan) treats BEGIN(2) and IN(1) identically — a segment only ends on OUT(0). The whole point of the BIO BEGIN tag is to split two signs that are back-to-back with no OUT frame between them. The correctly-implemented `extract_segments(  
  _Fix:_ Make the writers use the BEGIN-aware boundary logic (reuse postprocess.extract_segments): start a new segment whenever a BEGIN(2) is seen while already inside a segment, closing the previous one at i-1.

- **[segmentation-1]** `sltk/segmentation/runner.py:179-185` — Window stitching reads zero-padded garbage for the final partial window (tail frames silently wrong)  
  In InferenceRunner.predict(), the remainder window (last `num_frames % window` frames) is padded with left/right edge replication and then `pad_sequence` appends ZERO padding to reach the full window length. The conv (kernel=3, padding=0) and the src_mask both place the remainder's real predictions   
  _Fix:_ Take the remainder predictions from the FRONT of the masked region, not the tail: `sign_crop = sign_level[-1, :a_overlap]`. (Equivalently, build the batch so the remainder is left-aligned and slice the valid prefix.) Add a regression test t

- **[segmentation-4]** `sltk/segmentation/segmenter_v2.py:248-264` — SignSegmenterV2._predictions_to_segments also ignores BEGIN, merging adjacent signs  
  _predictions_to_segments() builds segments from `active_mask = (preds==IN) | (preds==BEGIN)` and finds contiguous active runs via np.diff. Because BEGIN is folded into the active mask, a BEGIN that marks the start of a new sign immediately adjacent to the previous sign (no OUT frame between) does no  
  _Fix:_ Split runs on BEGIN as well: treat a BEGIN(2) inside an active run as the start of a new segment (close the prior segment at that frame). Reusing postprocess.extract_segments and mapping its inclusive frame ranges to seconds would unify the

- **[test-quality-1]** `tests/test_cli_integration.py:15` — Module-level importorskip('torch') skips ~96 CPU-only CLI tests in CI  
  The whole file is gated by a module-level `torch = pytest.importorskip("torch", reason="torch required for CLI integration tests")`. CI installs `.[dev,analysis,metrics,data]` and runs `pytest -m "not gpu"`; none of those extras pull in torch (verified: core deps have no torch; albumentations only d  
  _Fix:_ Remove the module-level importorskip. Gate only the few tests that actually invoke torch-backed paths (e.g. with a per-test `@pytest.mark.skipif(not HAS_TORCH, ...)` or method-level `pytest.importorskip("torch")`), following the pattern alr


## MEDIUM (57)

- **[config-packaging-8]** `Dockerfile:19` — Dockerfile ships an sltk CLI image whose core commands cannot run (no extras installed)  
  The image installs the package with `pip install --no-cache-dir -e .` (no extras) and sets `ENTRYPOINT ["sltk"]`. The CLI commands the README/docs advertise as the primary use (sltk extract / pipeline / segment / nms / spot) all require torch, cv2 and/or mediapipe, which live only in optional extras  
  _Fix:_ Install a usable extra set in the image (e.g. `pip install --no-cache-dir -e ".[wilor,nlf,teaser,vis]"`), or document the image as supporting only the lightweight commands (info/convert/evaluate/to-elan) and drop the unused libgl apt deps.

- **[config-packaging-1]** `README.md:54` — README development-install command references a non-existent `api` extra  
  The documented dev-install command uses an `api` extra that does not exist in pyproject.toml (the frontend/API was removed in the corpus refactor; only mediapipe/wilor/nlf/teaser/rtmpose/smplfx/torch/data/metrics/metrics-neural/metrics-video/analysis/vis/mesh-viz/dev/docs/all are declared). `pip ins  
  _Fix:_ Drop the dead `api` token: `pip install -e ".[dev,wilor,nlf,teaser]"` (add `analysis,metrics,data` if you want the test deps that CI installs).

- **[test-quality-5]** `sltk/config.py:1-457` — Core config module (sltk/config.py) has no test coverage  
  sltk/config.py is a 457-line path/configuration module with branching env-var-override logic (e.g. _get_research_data_root falls back to /vol/research only when the env var is unset, plus a threading lock and many SLTK_* overrides). It is consumed by sltk/data/datasets/{bslcp,asldict,bobsl}.py and s  
  _Fix:_ Add a tests/test_config.py that uses monkeypatch.setenv to verify each SLTK_* override resolves correctly and that defaults are returned when unset (no filesystem dependency needed since the logic is pure path computation).

- **[misc-core-4]** `sltk/cropping/lips.py:319-327` — MediaPipe model download is non-atomic and unverified — corrupt cache poisons future runs  
  _init_face_landmarker downloads face_landmarker.task with urllib.request.urlretrieve directly to the final cache path, with no timeout, no checksum/size verification, and no temp-file-then-rename. If the download is interrupted (Ctrl-C, network drop) a truncated file is left at model_path; the next   
  _Fix:_ Download to a temporary path in the same directory (e.g. model_path.with_suffix('.task.tmp')) and os.replace() into place only on success; wrap in try/except that unlinks the temp file on failure; ideally verify expected size or a known has

- **[data-core-2]** `sltk/data/core.py:154-164` — PoseSequence.__getitem__ with a negative integer index silently returns an empty (zero-frame) sequence  
  For an integer index the code slices self.data[idx:idx+1] to keep a 3D shape. For a negative index this produces the wrong range: idx=-1 becomes self.data[-1:0], which is an empty slice, so poses[-1] returns a 0-frame PoseSequence instead of the last frame. Verified empirically: ps[-1] yields data.s  
  _Fix:_ Normalize negative indices before slicing, e.g. `i = idx % self.num_frames` (with bounds checking / raise IndexError if out of range), then slice self.data[i:i+1]; or use np.take(self.data, [idx], axis=0) which handles negatives correctly.

- **[data-core-4]** `sltk/data/core.py:142-164` — PoseSequence slicing returns numpy views, so mutating a slice silently mutates the parent (shared mutable state)  
  __getitem__ assigns new_data = self.data[idx] / self.data[idx:idx+1]; numpy slicing returns a view, not a copy. The metadata dict is copied (.copy()) but the large data and confidence arrays are not, so the returned PoseSequence shares memory with the parent. Verified: ps[2:5].data[0,0,0] = 999 muta  
  _Fix:_ Copy the sliced arrays (new_data = self.data[idx].copy(), likewise confidence), or clearly document that __getitem__ returns a view and provide a copy=True option. Given copy() is advertised as the deep-copy path, making slices independent 

- **[error-handling-4]** `sltk/data/datasets/base.py:310-317` — Pose loading silently returns None on broad exception, logged only at debug  
  PoseSequence.load failures are caught with a broad `except Exception as e`, logged only at DEBUG level, and the method returns None. A corrupt pose file, a shape/format bug in PoseSequence.load, or a genuine programming error is therefore silently turned into 'no poses for this sample', which can si  
  _Fix:_ Log at WARNING (not DEBUG) so silent data loss is visible, narrow the caught exceptions where possible (e.g. OSError, the loader's own format error), and let unexpected exceptions propagate rather than masking bugs.

- **[data-datasets-2]** `sltk/data/datasets/wlasl.py:258-273` — WLASL get_class_samples/get_signer_samples return empty when split=='all'  
  _load_index treats split=='all' specially (returns every sample regardless of its per-instance split). But get_class_samples and get_signer_samples filter with s['split'] == self.split. No WLASL instance has split=='all' (instance splits are 'train'/'val'/'test'), so when the dataset is constructed   
  _Fix:_ Apply the same split semantics as _load_index: include the sample when self.split == 'all' or s['split'] == self.split.

- **[data-datasets-3]** `sltk/data/datasets/wlasl.py:198-216` — WLASL Segment construction divides by per-instance fps with no zero guard (ZeroDivisionError)  
  _load_sample computes segment start/end as frame_start/fps and frame_end/fps where fps = instance.get('fps', 25). The default only applies when the key is absent; if an annotation explicitly carries fps: 0 (or any 0 value), this raises ZeroDivisionError and crashes _load_sample for that sample with   
  _Fix:_ Guard fps (fps = sample_meta['fps'] or 25) and validate frame_start <= frame_end before constructing the Segment; clamp or skip with a logged warning on invalid timing.

- **[data-datasets-7]** `sltk/data/datasets/wlasl.py:182-190` — Per-sample linear scan makes WLASL/How2Sign/Phoenix loaders O(n^2) over full iteration  
  _load_sample finds the sample metadata by scanning the full list on every access (for s in self._samples: if s['id'] == sample_id). Combined with BaseDataset.__iter__ / __getitem__, iterating the dataset is O(n^2). For WLASL2000 (~21k instances) and the comparable patterns in How2Sign._load_sample (  
  _Fix:_ Build a dict mapping sample_id -> metadata once during initialization (e.g. self._by_id = {s['id']: s for s in self._samples}) and look up by key in _load_sample. Apply the same to How2Sign and Phoenix.

- **[mutable-defaults-typing-1]** `sltk/data/feature_discovery.py:62-65` — discover_features() crashes with KeyError on documented gloss_based naming pattern  
  discover_features() calls naming_pattern.format(sample_id=..., feature_type=...) supplying only the sample_id and feature_type keys. However NAMING_PATTERNS in feature_manager.py advertises a 'gloss_based' template "{source}-{gloss}_{feature_type}.h5" and FeatureSource.naming_pattern is freely user-  
  _Fix:_ Either validate/reject unsupported placeholders up front, or make the substitution tolerant of missing keys. Simplest robust fix: use format_map with a defaulting dict (e.g. naming_pattern.format_map(collections.defaultdict(str, sample_id=s

- **[data-core-5]** `sltk/data/formats.py:291-318` — WiLoR confidence marks a frame fully valid even when only one of the two requested hands was detected  
  For hand=='both', confidence is shape (T,) and set to 1.0 for every frame with any detection (confidence[valid_frames] = 1.0 at line 300, before the left/right fill). Inside the fill loop a frame may have only a right-hand detection (right_mask.any() True, left_mask.any() False), leaving data[frame,  
  _Fix:_ For hand=='both', track per-hand validity (e.g. use a (T, 2) or (T, 42) confidence, or set confidence per-hand) so that an undetected hand is reflected as 0 confidence for its keypoints rather than a blanket 1.0 for the frame.

- **[embedding-2]** `sltk/embedding/pipeline.py:836-849, 876, 972` — Activity probabilities silently computed from untrained head and saved as valid scientific output  
  load_model detects whether the checkpoint contains trained heads and, when it does not, warns 'Trained heads not found. Dictionary mode will use center-window heuristic.' and stores model._has_trained_heads=False (lines 736-744). However _extract_batched is always called with need_active=True (lines  
  _Fix:_ Gate active-prob computation on the model flag, e.g. pass need_active=getattr(self.model, '_has_trained_heads', False) (or skip storing active_probs and fill zeros) when heads are untrained, and update the misleading 'center-window heuristi

- **[security-3]** `sltk/embedding/pipeline.py:694-697` — torch.load silently falls back to weights_only=False on any exception, defeating safe-load  
  load_model() first attempts weights_only=True, but on ANY Exception it logs a warning and retries with weights_only=False, which unpickles arbitrary objects (RCE vector). A maliciously crafted checkpoint can deliberately trigger the safe-load to raise (e.g. by including a disallowed global), guarant  
  _Fix:_ Prefer registering required globals via torch.serialization.add_safe_globals(...) and keep weights_only=True. If a fallback is unavoidable, gate it behind an explicit opt-in (e.g. env flag SLTK_ALLOW_UNSAFE_CHECKPOINT) and narrow the except

- **[resource-3]** `sltk/extraction/base.py:359-379` — cv2.VideoCapture not released on exception in read_video_frames  
  read_video_frames opens cap = cv2.VideoCapture(...) and only calls cap.release() at the end of the function after the read loop. There is no try/finally. cap.set/cap.read/cv2.cvtColor or np.array can raise (corrupt frame, MemoryError on large clips); on any such exception cap.release() is skipped, l  
  _Fix:_ Wrap the body in try/finally with cap.release() in finally, matching the pattern used by get_video_info().

- **[security-2]** `sltk/extraction/depth_extraction.py:171` — torch.load without weights_only on Depth-Anything checkpoint (unsafe pickle on torch < 2.6)  
  This torch.load omits weights_only entirely. The installed torch is 2.9.1 (defaults weights_only=True, safe), but pyproject.toml pins only `torch>=2.0.0`; on torch 2.0-2.5 the default is weights_only=False, which unpickles arbitrary objects and allows RCE if the checkpoint is attacker-controlled. Th  
  _Fix:_ Add weights_only=True (state_dict is loaded with load_state_dict(state, strict=True), so it is a pure tensor dict): `state = torch.load(cfg.checkpoint_path, map_location="cpu", weights_only=True)`.

- **[extraction-wrappers-2]** `sltk/extraction/nlf.py:455-457` — NLFExtractor.get_smplx_params crashes when no person is detected (processor returns None)  
  NLFProcessorOptimized.process_frames returns None when no person is detected (nlf_deps/nlf_processor.py:605/470/429). extract_from_video correctly guards this (`if results is None: results = {}` at nlf.py:215-216), but get_smplx_params does not — it directly calls `results.get('smplx', {})` on a pos  
  _Fix:_ Add a None guard mirroring extract_from_video: `results = self._processor.process_frames(...)`; `if results is None: return {}`; `return results.get('smplx', {})`.

- **[extraction-wrappers-5]** `sltk/extraction/nlf.py:311-320` — NLF dense conversion keeps the LAST detection per frame, but comment claims 'first'  
  _results_to_poses iterates all per-detection rows in order and writes `data[frame] = joints3d[det_idx]` whenever multiple detections share the same img_idx, so the LAST detection for a frame overwrites earlier ones — yet the comment states 'Take first detection per frame'. With multi-person clips th  
  _Fix:_ Either fix the comment to say 'last detection wins', or skip frames that are already filled (`if confidence[frame].any(): continue`) to keep the first detection, or select the highest-confidence/largest-box detection per frame deterministic

- **[resource-4]** `sltk/extraction/teaser.py:179-216` — cv2.VideoCapture leaks if processor inference raises in TEASER extract_from_video  
  cap = cv2.VideoCapture(...) is opened inside the try block, and cap.release() is only reached at line 216 on the success path. The loop calls self._processor.process_frames(...) which runs model inference and can raise (OOM, shape error, model bug). The enclosing except (line 239) catches the except  
  _Fix:_ Move cap.release() into a finally clause (try/finally around the open+loop), or release cap in the except handler before returning.

- **[extraction-3d-2]** `sltk/extraction/uplift.py:142-159` — MLP uplift concatenates predicted depth onto un-normalized pixel coordinates, mixing two coordinate scales in the output 3D  
  _uplift_mlp normalizes the 2D poses (center on root, divide by std → roughly unit scale) and feeds the normalized poses to the MLP to predict depth. It then builds the 3D pose by concatenating the depth onto the ORIGINAL, un-normalized poses_2d (raw pixel coordinates): poses_3d = concatenate([poses_  
  _Fix:_ Concatenate depth with the same coordinates the MLP was trained against (use poses_normalized, or rescale depth by the per-sample scale/root used in _normalize_poses_2d) so x, y, z share one coordinate frame.

- **[extraction-3d-3]** `sltk/extraction/uplift.py:285` — DLT triangulation divides by homogeneous coordinate without guarding against zero, producing inf/NaN 3D points  
  _triangulate_point returns X[:3] / X[3] where X is the last singular vector from SVD. For degenerate configurations (point near the plane at infinity, ill-conditioned / near-parallel views, or all-zero observations) X[3] can be ~0, yielding inf/NaN that then propagate into poses_3d via _uplift_trian  
  _Fix:_ Guard the dehomogenization: if abs(X[3]) < eps, return NaNs or skip/flag the point, and surface a validity mask so callers can drop unreliable triangulations.

- **[extraction-wrappers-1]** `sltk/extraction/wilor.py:510-516` — WiLoRExtractor.extract_from_frames crashes when no hands are detected (processor returns None)  
  WiLORProcessorOptimized.process_frames returns None when no hands are detected (wilor_deps/wilor_processor.py:646-647: `if boxes is None: return None`). The batched extract_from_video path tolerates this because _merge_batch_results skips None batches (wilor.py:257 `if batch_result is not None`). Bu  
  _Fix:_ Guard for None like extract_from_video does: `results = self._processor.process_frames(...)`; `if results is None: results = self._merge_batch_results([])` (which emits the full zero-length schema), then proceed. Alternatively wrap the body

- **[io-elan-2]** `sltk/io/elan.py:187, 395-396, 435-436` — Seconds->milliseconds truncation causes systematic off-by-one; inconsistent with elan_roundtrip rounding  
  write_eaf and add_tier_to_eaf convert seconds to ms with int(time_sec * 1000), which truncates toward zero rather than rounding. For typical frame-derived times this loses 1ms on most boundaries (e.g. frame 2 at 30fps = 0.06666...s becomes 66ms instead of 67ms). Verified end-to-end: writing Segment(  
  _Fix:_ Use round(time_sec * 1000) consistently (matching elan_roundtrip._sec_to_ms) in write_eaf and add_tier_to_eaf for both time-slot creation and the start_ms/end_ms used for slot lookup.

- **[io-elan-3]** `sltk/io/elan.py:101-111` — A single malformed annotation (end < start) aborts the entire read_eaf  
  read_eaf constructs Segment() directly inside the per-annotation loop. Segment.__post_init__ (sltk/data/core.py:275-276) raises ValueError when end < start. If an .eaf contains even one annotation whose TIME_SLOT_REF1 resolves to a time later than TIME_SLOT_REF2 (annotator error, or slots not chrono  
  _Fix:_ Guard before constructing the Segment: if time_slots[end_slot] < time_slots[start_slot], log a warning and skip (or swap) that annotation rather than letting it abort the whole file. Consider wrapping Segment construction in try/except to s

- **[io-elan-5]** `sltk/io/elan.py:68-72, 90-91` — Annotations on time slots without a TIME_VALUE are silently skipped  
  When building the time-slot map, slots are only stored if both TIME_SLOT_ID and TIME_VALUE are present (line 71). ELAN legally permits TIME_SLOT entries with no TIME_VALUE (unaligned slots used by interpolated/linked annotations). Any ALIGNABLE_ANNOTATION referencing such an unaligned slot fails the  
  _Fix:_ Either log a warning counting skipped annotations whose referenced slots are missing/unaligned, or implement ELAN's unaligned-slot interpolation. At minimum surface the drop so users know annotations were lost.

- **[io-convert-h5-2]** `sltk/io/h5.py:403-417` — PoseSequence ndarray metadata silently dropped on load (write/read asymmetry)  
  `save_poses_h5` writes ndarray-valued entries of `poses.metadata` as DATASETS inside the `metadata` group (lines 341-342: `meta_group.create_dataset(key, data=value, ...)`), while scalar/str/list/dict entries go to `meta_group.attrs`. But `load_poses_h5` only iterates `meta_group.attrs.keys()` and n  
  _Fix:_ After reading `meta_group.attrs`, also iterate dataset keys in `meta_group` (e.g. `for key in meta_group.keys(): if isinstance(meta_group[key], h5py.Dataset): metadata[key] = meta_group[key][:]`).

- **[io-convert-h5-3]** `sltk/io/h5.py:210-224` — _extract_frames crashes on empty detection arrays and skips frames, breaking frame-to-output alignment  
  Two problems: (1) For a frame with no detection, it appends `np.zeros_like(data[0])`; if `data` has zero rows this raises IndexError. (2) When `frame_num >= len(frame_idx)` it does `continue`, so the returned stacked array has FEWER rows than the requested `frames` list. Callers indexing the output   
  _Fix:_ Guard against empty `data` (use `np.zeros(data.shape[1:], dtype=data.dtype)` instead of `np.zeros_like(data[0])`); for out-of-range frames append a zero row instead of `continue` so output length always equals len(frames); return a correctl

- **[io-safewrite-1]** `sltk/io/safe_write.py:216` — os.write() may write fewer bytes than requested, silently truncating the file  
  atomic_write() writes content with a single os.write(temp_fd, content) call and ignores the return value. os.write is a thin wrapper over the POSIX write(2) syscall and is NOT guaranteed to write the entire buffer in one call -- it returns the number of bytes actually written, which can be fewer tha  
  _Fix:_ Replace the raw os.write with a loop or buffered write, e.g.:
    view = memoryview(content)
    total = 0
    while total < len(view):
        total += os.write(temp_fd, view[total:])
or wrap the fd: with os.fdopen(temp_fd, 'wb') as f: f.w

- **[io-safewrite-2]** `sltk/io/safe_write.py:297-318` — atomic_write_with_callback does not fsync temp file before rename (no durability)  
  atomic_write() fsyncs the temp file before os.replace (line 217), but the callback variant atomic_write_with_callback() never fsyncs the data the callback wrote. It opens a NamedTemporaryFile only to capture its name, closes it, lets write_func write to the path, then immediately calls os.replace. A  
  _Fix:_ After write_func returns, open the temp file and fsync it before chmod/replace: fd = os.open(temp_path, os.O_RDONLY); os.fsync(fd); os.close(fd). Ideally also fsync the parent directory after os.replace (see io-safewrite-3).

- **[io-safewrite-3]** `sltk/io/safe_write.py:230` — Parent directory not fsynced after os.replace, so the rename may not survive a crash  
  Both atomic_write (line 230) and atomic_write_with_callback (line 317) commit via os.replace(temp_path, path) but never fsync the containing directory. On POSIX, the durability of a rename (the directory entry change) is only guaranteed after fsync() on the parent directory file descriptor. Without   
  _Fix:_ After os.replace, fsync the parent directory: dir_fd = os.open(path.parent, os.O_DIRECTORY); try: os.fsync(dir_fd); finally: os.close(dir_fd). Guard with sys.platform != 'win32' since O_DIRECTORY/dir fsync is not supported on Windows.

- **[io-safewrite-4]** `sltk/io/safe_write.py:45-48` — Custom FileExistsError shadows the builtin OSError subclass, breaking except clauses elsewhere  
  The module defines class FileExistsError(SafeWriteError) at module scope, which shadows Python's builtin FileExistsError (a subclass of OSError raised by the OS, e.g. by open(..., 'x') or os.mkdir on an existing path). Within this module, any reference to FileExistsError is the custom one, not the b  
  _Fix:_ Rename the custom exception to something like FileAlreadyExistsError (subclass of SafeWriteError) and update all raises/imports/tests. This removes the builtin shadow and makes the dead 'except FileExistsError: raise' at line 323 either mea

- **[io-safewrite-5]** `sltk/io/safe_write.py:146-151` — Lock file is unlinked on release, creating a classic lock-file race (mutual exclusion can be lost)  
  file_lock() removes the .lock file in its finally block. fcntl.flock locks are associated with the open file description / inode, not the path. The unlink-on-release pattern has a well-known race: process A opens lock_path and acquires flock; process B opens the SAME lock_path (gets the same inode,   
  _Fix:_ Do not unlink the lock file on release; keep a persistent .lock sentinel and only release the flock (the file's continued existence is harmless and avoids the inode-replacement race). If cleanup is required, it must be done while holding th

- **[metrics-2]** `sltk/metrics/production.py:434` — ape_mean propagates NaN from a single invalid frame, unlike mpjpe  
  production_metrics computes the 'ape_mean' scalar as float(ape(predictions, references).mean()). ape() returns np.nan for any frame whose joints are all NaN (np.nanmean over an all-NaN slice), and the subsequent plain .mean() (not nanmean) then turns the entire scalar into NaN. So a single dropped/i  
  _Fix:_ Use float(np.nanmean(ape(predictions, references))) so invalid frames are skipped consistently with mpjpe; or document and guarantee that ape never returns NaN frames.

- **[numerical-correctness-1]** `sltk/metrics/production.py:315-354` — psnr() default data_range=255 silently wrong for normalized/float frames (inconsistent with ssim auto-detection)  
  psnr() and psnr_video() hard-code data_range=255.0, whereas the sibling ssim() in the same module auto-detects the data range from dtype/min-max. The two are routinely computed on the same frames for production evaluation. If frames are float32 in [0,1] (a very common normalization for generated sig  
  _Fix:_ Auto-detect data_range from dtype/value range the same way ssim() does (255 for uint8, else max-min with a fallback), or require the caller to pass data_range explicitly and validate that frame values do not exceed it.

- **[metrics-3]** `sltk/metrics/translation.py:360-363` — BLEU dict mixes incompatible definitions: bleu1/2/3 are raw n-gram precisions, bleu4 is corpus BLEU with brevity penalty  
  _compute_bleu fills results['bleu1'..'bleu3'] with sacrebleu's individual modified n-gram precisions (bleu.precisions, in 0-100 percent, NO brevity penalty, NOT cumulative), then overwrites bleu4 with bleu.score, which is the geometric-mean cumulative BLEU-4 WITH brevity penalty. The four values the  
  _Fix:_ Compute cumulative BLEU-n consistently for all n (e.g. call sacrebleu/BLEU with max_ngram_order=n per order, or document explicitly that bleu1-3 are raw modified precisions and bleu4 is cumulative). At minimum rename the precision keys (e.g

- **[nms-4]** `sltk/nms/detectors/pipeline.py:12,22,110-118` — jaw_pose, mouth_threshold and detect_mouth_open are plumbed through but never used (dead pipeline path / misleading adaptive threshold)  
  detect_all_nms accepts jaw_pose (line 12) and mouth_threshold (line 22) and runner.py computes an adaptive mouth_threshold (adaptive.py:57-62, from jaw_pose) and passes both in, but the 'mouth' detector branch calls detect_lip_activity (expression/lip-velocity based, threshold=lip_threshold) and nev  
  _Fix:_ Either wire detect_mouth_open(jaw_pose, threshold=mouth_threshold) into the 'mouth' branch (and merge with lip activity), or remove jaw_pose/mouth_threshold parameters, the adaptive mouth_threshold block, and detect_mouth_open from the publ

- **[visualization-1]** `sltk/nms/overlay/renderer.py:211-378` — Mid-loop exception leaks VideoCapture and VideoWriter in create_annotated_video  
  The main rendering loop opens a cv2.VideoCapture (cap) and cv2.VideoWriter (out) but the `while True` frame loop and the final `cap.release()` / `out.release()` calls are NOT wrapped in a try/finally. Any exception raised inside the loop (e.g. the unguarded `boxes[data_idx]` access on line 223, an O  
  _Fix:_ Wrap the render loop in try/finally and release cap and out in the finally block, mirroring generate_overlay_video in pipeline.py.

- **[deadcode-1]** `sltk/nms/overlay/renderer.py:74-106` — Orphaned nms video-overlay subsystem (create_annotated_video) never called  
  create_annotated_video is the entry point of the nms video-overlay renderer (~420 lines in renderer.py plus ~65 lines of helpers in nms/overlay/drawing.py). It has zero call sites anywhere in sltk/ or tests/ -- it is only re-exported by nms/overlay/__init__.py and never invoked. The nms CLI command   
  _Fix:_ Delete sltk/nms/overlay/renderer.py and sltk/nms/overlay/drawing.py (and the create_annotated_video/precompute_frame_states re-exports in nms/overlay/__init__.py), or wire create_annotated_video into the nms CLI behind an opt-in flag if ove

- **[resource-5]** `sltk/nms/overlay/renderer.py:92-378` — cv2.VideoCapture/VideoWriter leak on exception in NMS dashboard renderer  
  render_dashboard opens cap (line 92) and out = cv2.VideoWriter (lines 164/170/174) and only calls cap.release()/out.release() at line 377-378 after the per-frame while loop completes. There is no try/finally around the long rendering loop. Any exception during the loop (cv2 drawing op, out.write, fr  
  _Fix:_ Wrap the rendering loop in try/finally and release both cap and out in the finally block.

- **[processing-1]** `sltk/processing/features.py:628-643` — angle_features and hamer_features can desync in length (T) in load_features_from_h5  
  num_frames is derived from the WiLoR file's frame_idx/img_idx (lines 564-570), but body_poses comes from a separate MediaPipe H5 file. angle_features is built from body_poses[:num_frames] and then compute_angle_features() truncates all angle blocks to min_len of body/right/left (features.py:52-56).   
  _Fix:_ After computing both, enforce a common length: T = min(len(angle_features), len(hamer_features)); angle_features = angle_features[:T]; hamer_features = hamer_features[:T]. Better: pad/truncate body_poses to exactly num_frames before compute

- **[processing-3]** `sltk/processing/features.py:369` — right_mask indexed without bounds check in load_features_from_nlf_wilor (IndexError on mismatched H5)  
  In load_features_from_nlf_wilor, _assign reads right_mask[det_idx] guarded only by 'right_mask is not None'. If the WiLoR 'right' dataset is shorter than the hand_pose/detection arrays (a real possibility with partially-written or mismatched H5 files), this raises an unguarded IndexError. The siblin  
  _Fix:_ Mirror the load_features_from_h5 guard: is_right = right_mask[det_idx] if (right_mask is not None and det_idx < len(right_mask)) else True. The same applies to extract_wilor_features_for_segmentor_v2 line 701.

- **[deadcode-4]** `sltk/processing/features.py:646` — extract_wilor_features_for_segmentor_v2 is a dead duplicate of h5_loader.h5_to_features  
  extract_wilor_features_for_segmentor_v2 (a ~100-line function that converts WiLoR MANO H5 into the 192-dim SignSegmenterV2 feature tensor) has zero call sites and is not in processing/__init__.py __all__. The actually-used 192-dim conversion lives in sltk/segmentation/h5_loader.py (h5_to_features /   
  _Fix:_ Delete extract_wilor_features_for_segmentor_v2 from processing/features.py; the segmentation pipeline already uses sltk.segmentation.h5_loader.h5_to_features.

- **[processing-5]** `sltk/processing/normalization.py:224` — scale_to_unit_torso/shoulders/palm scale ALL coordinate channels including confidence/non-spatial dims  
  scale_to_unit_torso divides the entire data array (data = data / avg_torso). PoseSequence data can carry more than spatial XYZ in the last axis -- e.g. a 4th channel often holds visibility/confidence (MediaPipe landmarks include visibility). The scale factor is derived from a spatial distance (torso  
  _Fix:_ Restrict scaling/centering to the spatial coordinate slice (e.g. data[..., :3]) and leave any trailing confidence/visibility channels untouched, or document and enforce that data must contain only spatial coordinates.

- **[segmentation-5]** `sltk/segmentation/runner.py:244-251` — get_runner singleton silently ignores checkpoint_path/device on subsequent calls  
  The module-level singleton returns the first-created InferenceRunner and never compares the requested checkpoint_path or device against the cached instance. After segment_h5(..., checkpoint_path=A) is called, a later segment_h5(..., checkpoint_path=B) silently runs model A — a silently-wrong scienti  
  _Fix:_ Key the cache on (resolved checkpoint_path, device) and rebuild when they differ, or document loudly that the first call wins and have segment_h5 pass an explicit instance when a non-default checkpoint is requested.

- **[segmentation-6]** `sltk/segmentation/runner.py:57` — torch.load(weights_only=False) on checkpoints with no integrity/source check  
  Both checkpoint loaders use weights_only=False, which deserializes arbitrary pickled objects and can execute arbitrary code if a malicious .ckpt is supplied (e.g. via SLTK_SEGMENTOR_CHECKPOINT or a user-provided model_path). runner.py has no justifying comment; segmenter_v2.py (line 110-114) documen  
  _Fix:_ Prefer weights_only=True and register the specific safe globals needed (torch.serialization.add_safe_globals) for Lightning metadata, or restrict loading to a trusted, hash-verified weights directory and document the trust boundary. At mini

- **[segmentation-7]** `sltk/segmentation/runner.py:69-78` — model.load_state_dict(strict=True) crashes if checkpoint gloss-vocab size differs from hardcoded 11265  
  The dummy dataset hardcodes gloss_vocab = list(range(11265)), which sizes Transformer_Encoder.gloss_layer to (hidden, 11265). The checkpoint is then loaded with the default strict=True (line 78). Any segmentor checkpoint trained with a different gloss vocabulary size will raise a size-mismatch Runti  
  _Fix:_ Read the gloss-layer size from the checkpoint's state_dict (e.g. ckpt['state_dict']['gloss_layer.weight'].shape[0]) to construct the model, or load sign-relevant weights with strict=False and assert sign_layer/encoder keys are present. The 

- **[deadcode-2]** `sltk/segmentation/segmenter_v2.py:1-282` — Orphaned SignSegmenterV2 / _signsegmentor_v2 parallel implementation (never instantiated, no tests)  
  SignSegmenterV2 (segmenter_v2.py) and its private backing package _signsegmentor_v2/ (model.py, inference.py, postprocess.py) total ~747 lines and are an orphaned parallel segmentation implementation. SignSegmenterV2 is only re-exported in segmentation/__init__.py __all__; it is never instantiated a  
  _Fix:_ Either remove SignSegmenterV2 and the _signsegmentor_v2/ package (and the __init__ export) if InferenceRunner is the intended path, or, if SignSegmenterV2 is the future implementation, wire it into get_runner/CLI and add tests. Do not leave

- **[misc-core-1]** `sltk/utils/research.py:494-516` — compute_pose_coverage mis-handles 1-D (T,) confidence — silently wrong high-conf counts  
  PoseSequence.confidence is documented as shape (T, N) OR (T,) (see sltk/data/core.py line 33, and load_poses_h5 stores whatever shape was saved). When confidence is the 1-D (T,) form, `np.mean(poses.confidence, axis=-1)` reduces the ENTIRE array to a single scalar instead of producing a per-frame ma  
  _Fix:_ Reduce only when confidence is 2-D: `conf = poses.confidence; high_conf_mask = (conf.mean(axis=-1) if conf.ndim == 2 else conf) >= threshold`. Guard that the result has shape (T,) before computing sum/mean.

- **[misc-core-2]** `sltk/utils/research.py:491` — compute_pose_coverage crashes on valid 2-D (T, N*C) pose data  
  PoseSequence explicitly permits 2-D data of shape (T, N*C) (see sltk/data/core.py lines 66-74 and num_coords handling line 127). `np.any(poses.data != 0, axis=(1, 2))` assumes 3-D data and will raise numpy.AxisError ('axis 2 is out of bounds for array of dimension 2') for any 2-D PoseSequence, so co  
  _Fix:_ Reduce over all non-frame axes regardless of rank: `valid_mask = np.any(poses.data != 0, axis=tuple(range(1, poses.data.ndim)))`.

- **[misc-core-3]** `sltk/utils/research.py:112-113, 236-237, 303-304, 355-356` — Blanket `except Exception: continue` silently discards parse errors in scientific stats  
  Four hot loops (compute_dataset_statistics, find_gloss_examples, export_segments_for_training, create_vocabulary_mapping) wrap per-file ELAN reading in `except Exception: continue` with no logging. Any malformed file — or a real bug in read_eaf/indexing — is silently skipped, so the resulting statis  
  _Fix:_ Log the offending path and exception at WARNING (e.g. `logger.warning("Skipping %s: %s", elan_path, exc)`), narrow the caught type where possible, and track a failed-file count so callers can detect partial results; subtract failures from n

- **[error-handling-6]** `sltk/utils/research.py:112-113` — Per-file stats loop swallows all exceptions with bare 'continue', hiding bugs  
  compute_dataset_stats iterates over ELAN files inside a broad `try/except Exception: continue`. Any error -- including programming errors (AttributeError, TypeError) and not just unreadable files -- is silently skipped with no logging, so a systematic bug parsing every file would produce empty/zero   
  _Fix:_ Catch narrower exceptions (file/parse errors) and at minimum log skipped files at WARNING with the path and error so silent total failures are detectable; let truly unexpected exceptions propagate.

- **[visualization-3]** `sltk/visualization/frames.py:114-115` — Per-frame cap.set(CAP_PROP_POS_FRAMES) seek can return a different frame than requested, desyncing overlay from pose  
  All single-frame / frame-range render paths seek with cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num) immediately followed by cap.read(). For many inter-frame-compressed codecs (H.264/H.265 etc.) OpenCV's frame-accurate seek is unreliable and can land on the nearest keyframe, returning image content for  
  _Fix:_ For contiguous ranges, read sequentially from the first frame (seek once, then read forward). For arbitrary single frames, verify the returned position with cap.get(cv2.CAP_PROP_POS_FRAMES) or decode forward from the previous keyframe; alte

- **[resource-2]** `sltk/visualization/frames.py:1287-1291, 1457-1459` — pyrender OffscreenRenderer leaked on render() exception (2 renderers in frames.py)  
  Two more OffscreenRenderer instances are created and only delete()-d after render(), with no try/finally. Same failure mode as resource-1: if renderer.render() raises, the EGL/GL context is never released. These are part of the per-frame 3D mesh overlay path, so failures during batch/video rendering  
  _Fix:_ Wrap the render call in try/finally so renderer.delete() always runs even if render() raises.

- **[visualization-2]** `sltk/visualization/mesh.py:116-138` — pyrender OffscreenRenderer not released on render() exception (GPU/EGL resource leak)  
  Every mesh renderer creates a pyrender.OffscreenRenderer and only calls renderer.delete() AFTER renderer.render(scene, ...) returns. If render() (or any code between construction and delete) raises, renderer.delete() is never reached, leaking the EGL/OpenGL context and GPU buffers. Repeated failures  
  _Fix:_ Wrap from renderer construction through renderer.render in try/finally and call renderer.delete() in the finally block in all five renderer functions.

- **[resource-1]** `sltk/visualization/mesh.py:116-138, 175-197, 246-272` — pyrender OffscreenRenderer leaked on render() exception (3 mesh renderers, per-frame)  
  render_mano_hands, render_smplx_body, and render_flame_face each construct a pyrender.OffscreenRenderer (which allocates an EGL/OpenGL context + GPU framebuffer) and only call renderer.delete() on the line AFTER renderer.render(...). There is no try/finally. pyrender's render() can raise (EGL contex  
  _Fix:_ Wrap usage in try/finally: create the renderer, then `try: color, _ = renderer.render(...) finally: renderer.delete()`. Apply to all three functions.

- **[test-quality-2]** `tests/test_cli_integration.py:94-122` — test_convert_success asserts nothing and discards the CLI result  
  The test invokes the `convert` command but does not even bind the return value, never checks `result.exit_code`, output, that the output file was created, or that the mocked `PoseSequence.load`/`to_format` were called. The trailing comment 'Even if it fails due to file format, the CLI structure is t  
  _Fix:_ Capture `result = runner.invoke(...)` and assert `result.exit_code == 0`, assert `mock_pose_seq.load.assert_called_once()` / `mock_instance.to_format.assert_called_once_with(...)`, and that the output path is reported/written.

- **[test-quality-3]** `tests/test_datasets.py:152-196, 245, 255` — Several BSLCP/BOBSL/ASLDict dataset tests assert nothing (print-only)  
  test_load_subtitles, test_vocabulary, test_split_stats (and test_sources, test_filter_by_word) only call dataset methods and `print()` the results without any assertion. They cannot fail except on an exception. Compounding this, they are skipif-gated on hardcoded research-volume paths (BSLCP_ROOT=/v  
  _Fix:_ Add concrete assertions (e.g. assert len(vocab) > 0, assert all isinstance(w, str), assert expected keys in stats). Better: build a tiny synthetic fixture dataset committed to tests/fixtures so the parsing logic is exercised in CI rather th


## LOW (62)

- **[config-packaging-2]** `README.md:55, 424` — README claims 1697 tests; the suite actually collects 947  
  Both the dev-install snippet and the testing section claim the suite has 1697 tests, but `pytest --collect-only` reports 947 tests collected (949 `def test_` definitions). The count is stale from before the front-end strip-out removed large swaths of tests, so the README materially overstates the su  
  _Fix:_ Update both occurrences to ~947, or remove the hard-coded number to avoid future drift.

- **[config-packaging-3]** `pyproject.toml:71-72` — `data` optional extra (lmdb, msgpack) is entirely dead — no code uses it  
  The `data` extra declares lmdb and msgpack 'for LMDB support', but grep across the whole repo (including scripts and even vendored dirs) finds zero imports or references to lmdb or msgpack. sltk/data/formats.py registers no LMDB/msgpack format. The extra installs two unused dependencies, and CI's te  
  _Fix:_ Delete the `data` extra and remove `data` from the `all` list (line 121) and from the CI install commands in test.yml, or re-add the LMDB loader code if it was meant to exist.

- **[config-packaging-5]** `pyproject.toml:90-91` — `analysis` extra declares scikit-learn but no code imports it  
  The `analysis` extra is documented as 'scikit-learn for metrics, albumentations for SignRep', but there is no `import sklearn`/`from sklearn` anywhere in non-vendored sltk/ (exhaustive grep returns nothing). albumentations IS used (sltk/embedding/pipeline.py, augmentation), so only the scikit-learn   
  _Fix:_ Remove `scikit-learn>=1.3.0` from the `analysis` extra (and fix the comment), or restore the clustering/metrics code that was supposed to use it.

- **[config-packaging-6]** `pyproject.toml:93-94` — `vis` extra declares matplotlib but only opencv is used  
  The `vis` extra declares matplotlib and opencv-python. opencv (cv2) is used widely (e.g. sltk/nms/overlay/drawing.py, renderer.py, embedding/pipeline.py), but there is no `import matplotlib`/`pyplot` anywhere in non-vendored sltk/. matplotlib is an unused declared dependency.  
  _Fix:_ Drop `matplotlib>=3.7.0` from the `vis` extra unless plotting code is planned/restored.

- **[config-packaging-10]** `pyproject.toml:270-276` — Coverage omit list omits most of the segmentation package but not postprocess.py, contradicting its 'keep in sync' invariant  
  The omit list comment (lines 240) states it tracks all torch+weights modules and must be kept in sync. For the segmentation package it omits model.py, runner.py, segmenter_v2.py, h5_loader.py, output.py and transformer/*, but NOT postprocess.py — yet sltk/segmentation/postprocess.py imports torch at  
  _Fix:_ Add `sltk/segmentation/postprocess.py` to both [tool.coverage.run].omit and [tool.coverage.report].omit (or extract the torch-free helpers so the module no longer needs torch at import).

- **[cli-2]** `sltk/cli/main.py:912-914, 950, 957-975` — `extract --compile` is a no-op for nlf and teaser backends despite generic help text  
  The `--compile` flag's help text ("Enable torch.compile (slow first run)") implies it applies to extraction generally, but the `compile` argument is only consumed in the wilor branch (`WiLoRConfig(device=device, use_compile=compile)`). The nlf and teaser branches never reference `compile`, and NLFCo  
  _Fix:_ Either reject `--compile` for non-wilor backends (e.g. `if compile and backend != 'wilor': raise click.ClickException('--compile is only supported for the wilor backend')`), or clarify the help text to state it only applies to wilor.

- **[cli-3]** `sltk/cli/main.py:1380` — pipeline command's output mkdir is unguarded, leaking a raw traceback on failure  
  The `pipeline` command calls `out_dir.mkdir(parents=True, exist_ok=True)` with no error handling. A PermissionError (or NotADirectoryError if `--output` points at an existing file) escapes as an unhandled traceback with a non-ClickException exit, inconsistent with the rest of the CLI which converts   
  _Fix:_ Wrap the mkdir in try/except like convert_annotations: `try: out_dir.mkdir(parents=True, exist_ok=True) except (PermissionError, OSError) as e: raise click.ClickException(f"Failed to create output directory {out_dir}: {e}")`.

- **[cli-4]** `sltk/cli/main.py:300-321` — to-elan validates start/end are float-convertible but passes raw values that Segment rejects  
  to-elan validates each segment with `float(segment["start"])` / `float(segment["end"])` (accepting numeric strings like "1.5"), then constructs `Segment(start=s["start"], ...)` with the raw, un-coerced value. Segment.__post_init__ (sltk/data/core.py) enforces `isinstance(self.start, (int, float))` a  
  _Fix:_ Coerce while constructing: `start=float(s["start"]), end=float(s["end"])`, so the validated/converted value is what reaches Segment.

- **[cli-5]** `sltk/cli/main.py:1261-1263, 1285` — nms --detectors silently drops unknown detector names (no validation/feedback)  
  The `--detectors` option is a free-form comma-separated string. The CLI builds `det_set = set(d.strip() for d in detectors.split(","))` and forwards it; detect_nms then silently intersects with the known set (`det_set &= ALL_DETECTORS` in sltk/nms/runner.py:83), discarding any typo'd name. So `sltk   
  _Fix:_ Validate det_set against the known detector set in the CLI before calling detect_nms and raise a ClickException listing valid names for any unknown entry, or at minimum emit a warning for dropped names. Also enumerate valid names in the hel

- **[cli-6]** `sltk/cli/main.py:1475` — Redundant double application of label_fixes in pipeline command  
  In the pipeline command, `labels = label_fixes(runner.predict(features))` re-applies label_fixes even though InferenceRunner.predict already calls `label_fixes(labels)` internally (sltk/segmentation/runner.py:191). label_fixes is idempotent (verified in sltk/segmentation/postprocess.py:13-63), so th  
  _Fix:_ Drop the outer label_fixes call: `labels = runner.predict(features)`. The internal post-processing already applies it.

- **[deadcode-3]** `sltk/config.py:404-457` — Six unused config env-path getters in config.py  
  get_nlf_model_path, get_wilor_model_path, get_signrep_root, get_signrep_checkpoint, get_segmentor_path and get_nlf_root are defined but never called anywhere in sltk/ or tests/ (config.py has no __all__, so they are not a declared public API). They are the sole consumers of the ENV constants ENV_NLF  
  _Fix:_ Delete the six unused getters and their backing ENV_* constants, or fold their resolution into extraction/weights.get_weight_path if env overrides are desired (note get_weight_path already supports ENV_OVERRIDES).

- **[deadcode-9]** `sltk/config.py:392` — reset_config is never called  
  reset_config() resets the global _config singleton and is documented as 'useful for testing', but it has zero call sites anywhere in sltk/ or tests/ (including conftest.py). config.py has no __all__ so it is not a declared public API.  
  _Fix:_ Remove reset_config, or actually use it in a test fixture if config-isolation between tests is needed.

- **[data-datasets-8]** `sltk/data/datasets/bslcp.py:313-319` — BSLCP/BOBSL get_vocabulary re-load every sample (and re-parse every EAF) on each call  
  BSLCPDataset.get_vocabulary iterates `for sample in self`, which invokes _load_sample for every session, and _load_sample re-parses the ELAN file (get_eaf_tiers + read_eaf) from disk each time. For a corpus of hundreds of sessions this re-reads and re-parses every EAF on every get_vocabulary() call,  
  _Fix:_ Cache parsed EAF results or memoize the computed vocabulary; at minimum read each EAF once and reuse across get_vocabulary/summary calls.

- **[data-datasets-9]** `sltk/data/datasets/bslcp.py:204-219` — BSLCP exception handling swallows EAF parse errors, silently yielding empty annotations  
  When reading an EAF fails for any reason, the bare `except Exception` resets segments to an empty SegmentList with no logging. The sample then loads successfully but with zero glosses, so a corrupt/unreadable annotation file is indistinguishable from a genuinely empty session in downstream vocabular  
  _Fix:_ Log the exception (logger.warning with sample_id and path) before falling back to an empty SegmentList, and consider recording the parse failure in sample metadata so it is not counted as a valid empty session.

- **[data-datasets-6]** `sltk/data/datasets/how2sign.py:165-166` — How2Sign timing fields parsed with float() and no error handling  
  _parse_csv converts START_REALIGNED/END_REALIGNED to float with no try/except. A malformed or non-numeric timing cell (common in scraped/realigned CSVs, e.g. stray header repeats, 'NaN', empty-but-whitespace) raises ValueError and aborts loading the entire annotation file rather than skipping the of  
  _Fix:_ Wrap the float() conversions in a helper that returns 0.0 (or skips the row with a logged warning) on ValueError, so a single bad row does not crash dataset construction.

- **[data-datasets-10]** `sltk/data/datasets/ytsl.py:178-191` — YTSL-25 TSV column auto-detection can bind the wrong column via the 'id' substring  
  _parse_tsv guesses column roles by substring tests on lowercased headers, with `if 'video' in col_lower or 'id' in col_lower` mapping to video_id. Because the test is a substring match and overwrites col_map['video_id'] on each match, a file whose header contains more than one column matching 'id'/'  
  _Fix:_ Match column names against an explicit allowlist of exact header names (case-insensitive) and stop after the first match for each role; do not overwrite an already-resolved role.

- **[concurrency-state-3]** `sltk/data/feature_manager.py:543-551` — get_feature_manager() lazy singleton init is not thread-safe (inconsistent with the other singletons)  
  Unlike get_config(), get_runner(), and get_pipeline() -- which all use a lock with double-checked locking -- get_feature_manager() performs an unguarded check-then-set on the module global _manager. Under concurrent first access two FeatureConnectionManager instances can be constructed; the loser is  
  _Fix:_ Guard the lazy init with a module-level threading.Lock and double-checked locking, matching get_config()/get_runner().

- **[data-core-3]** `sltk/data/formats.py:285-339` — WiLoR loader crashes for hand='both' when the H5 has no 'right' dataset  
  When hand=='both' the output array is allocated as (num_frames, num_keypoints*2, num_coords) (line 287). The first branch that actually fills it requires `right_flags is not None` (line 302). If 'right' is absent, right_flags is None (line 266 reads it defensively as optional), so control falls thro  
  _Fix:_ Handle hand=='both' with right_flags is None explicitly: either raise a clear FormatError stating handedness flags are required for 'both', or fall back to placing each detection in a fixed slot. Do not let it reach the single-hand assignme

- **[data-core-6]** `sltk/data/rotations.py:156-181` — rotation_6d_to_matrix uses an unnecessary Python per-sample QR loop, killing batched performance  
  The function loops over n_batch in pure Python, calling scipy.linalg.qr on a 3x2 matrix per sample. For pose sequences this batch dimension is T*num_joints (can be tens of thousands per clip), making conversion orders of magnitude slower than necessary. The numerically-stable Gram-Schmidt the docstr  
  _Fix:_ Replace the per-sample QR loop with vectorized Gram-Schmidt: b1 = a1/||a1||; b2 = a2 - (b1.a2)b1, b2 /= ||b2||; b3 = cross(b1,b2); stack columns. This is batched, dependency-free (no scipy), and produces the same matrices.

- **[numerical-correctness-2]** `sltk/data/rotations.py:88-106` — matrix_to_axis_angle returns wrong axis for rotations at (or within ~1e-8 of) theta = pi  
  The axis is recovered from the skew-symmetric part R - R^T, which equals 2*sin(theta)*K. At theta = pi, sin(theta) = 0 so R - R^T is the zero matrix; the extracted axis vector is ~0, the small-norm branch fires, and the function returns the default axis [0,0,1] scaled by pi, i.e. [0,0,pi] regardless  
  _Fix:_ Detect the theta~=pi case (cos_angle close to -1) separately and recover the axis from the symmetric part: for theta=pi, R = 2*a*a^T - I, so the axis is the (normalized) column/row of (R+I) with the largest norm, with the sign disambiguated

- **[embedding-1]** `sltk/embedding/pipeline.py:1155, 1193, 1397` — Segment end time computed without +1 although end_frame is inclusive (off-by-one in EAF/JSON output)  
  Segments produced by the segmentation module use an INCLUSIVE end_frame (sltk/segmentation/output.py:106 sets end_frame = i - 1; postprocess.py:76 documents the tuples as inclusive). That module converts to milliseconds as (end_frame + 1) / fps * 1000 (output.py:191) precisely because the last frame  
  _Fix:_ Convert the inclusive end frame consistently with the segmentation module: end_ms=frame_to_ms(seg_end + 1, fps) (or introduce a frame_range_to_ms helper). Apply to _match_segments (both the empty-window and matched branches) and spot_segmen

- **[embedding-3]** `sltk/embedding/pipeline.py:1243-1257, 1493-1500` — feats_np can be unbound (NameError) when neither feature key is present in loaded .npz  
  In spot() (str/Path branch) and spot_batch(), feats_np is only assigned inside a for-loop that breaks on the first matching key. If an .npz lacks all of feature_key/'latents'/'features', the loop completes without assigning feats_np, and the next line (torch.from_numpy(feats_np)...) raises an opaque  
  _Fix:_ Initialize feats_np = None before the loop and raise a descriptive KeyError/ValueError naming the file and the keys searched if it is still None after the loop, mirroring the guard already used in load_dictionary.

- **[embedding-4]** `sltk/embedding/pipeline.py:1249-1252` — spot() with raw ndarray hardcodes stride=4 for frame indices, silently mis-aligning windows to segments  
  When spot() is given a raw numpy feature array, it fabricates frame_indices_np = np.arange(len(features)) * 4, assuming the features were extracted with stride=4. find_overlapping_windows then uses these synthetic indices to decide which windows overlap each segment's [start_frame, end_frame]. If th  
  _Fix:_ Do not silently assume stride/fps for raw arrays. Require an explicit frame_indices (and fps) argument when passing a bare ndarray, or document that the ndarray path is only valid for stride-4/25fps features; ideally raise if the caller can

- **[embedding-6]** `sltk/embedding/pipeline.py:602-607` — find_overlapping_windows treats inclusive end_frame as exclusive (drops last-frame windows)  
  Segments carry an inclusive end_frame, so the segment spans frames [seg_start, seg_end]. The overlap test uses mask = (starts < seg_end) & (ends > seg_start), i.e. it treats seg_end as an exclusive upper bound. A sliding window whose only overlap with the segment is the final frame seg_end (start ==  
  _Fix:_ Use the inclusive end consistently: mask = (starts <= seg_end) & (ends > seg_start) (treating window [start, start+L) against inclusive segment [seg_start, seg_end]), or convert seg_end to an exclusive bound (seg_end + 1) before the compari

- **[concurrency-state-2]** `sltk/embedding/pipeline.py:1536-1558` — get_pipeline() caches a sticky init error forever and ignores device/kwargs after first success  
  Two distinct global-state hazards in the SignRep pipeline singleton. (1) On the first construction failure, _pipeline_error is set to the exception string and never reset (no reset function exists in the module or embedding/__init__.py). Every subsequent get_pipeline() call then raises RuntimeError   
  _Fix:_ Do not cache the error permanently: either drop the _pipeline_error cache entirely (let each call retry construction) or provide a reset_pipeline() that clears both _pipeline and _pipeline_error. Also key/validate the cache on device+kwargs

- **[embedding-5]** `sltk/embedding/signrep.py:82-87, 175, 256-259` — 'first'/'last' aggregation behaves differently between embed_video and embed_frames  
  SignRepEmbedder exposes the same 'aggregation' parameter on embed_video and embed_frames, but they resolve it differently. embed_video maps both 'first' and 'last' to the pipeline pooling method 'middle' via _AGGREGATION_TO_POOLING, so it returns the CENTER window. embed_frames implements 'first'/'l  
  _Fix:_ Make the two paths agree: either implement true first/last window selection in the pipeline pooling set and map embed_video to it, or document that only mean/max are meaningful and reject first/last consistently in both methods. Also make u

- **[error-handling-7]** `sltk/embedding/signrep_models/final_model.py:25` — State-dict load result printed to stdout in library model constructor  
  The Model constructor prints the raw `load_state_dict` return (missing/unexpected keys) to stdout via `print(res)`. This is library code with no logger; printing to stdout pollutes program output and provides no severity/control, where missing-key diagnostics for model weights should go through logg  
  _Fix:_ Replace with `logger.info("backbone load_state_dict result: %s", res)` using a module-level logger; warn explicitly if there are unexpected keys.

- **[extraction-wrappers-7]** `sltk/extraction/mediapipe.py:564-573` — MediaPipe extract_from_frames crashes on empty frame array  
  When frames has length 0, body_data/left_hand_data/right_hand_data are empty lists, so `np.array([], dtype=np.float32)` produces a 1-D array of shape (0,) rather than (0,33,3). The subsequent `np.concatenate([...], axis=1)` then raises `AxisError`/`ValueError` because the arrays are 1-D, instead of   
  _Fix:_ Early-return an empty PoseSequence (data shaped (0,75,3)) when num_frames == 0, or reshape the accumulator arrays to their known per-frame shape before concatenation.

- **[security-4]** `sltk/extraction/mediapipe.py:37-43, 287, 306` — MediaPipe model downloads have no checksum verification (all MODEL_CHECKSUMS are None)  
  download_with_verification() supports SHA256 verification, but MODEL_CHECKSUMS maps every model to None, so MODEL_CHECKSUMS.get(...) returns None and verification is skipped (only a warning is logged). The cropping/lips.py face_landmarker download (line 327) uses urllib.request.urlretrieve directly   
  _Fix:_ Populate MODEL_CHECKSUMS with the known SHA256 of each pinned model asset and pass the same verification to the cropping/lips.py download (replace the bare urlretrieve with download_with_verification). Fail closed when a checksum is configu

- **[extraction-3d-4]** `sltk/extraction/uplift.py:230` — Dead no-op statement evaluating camera_matrices.shape[0] in triangulation uplift  
  Line 230 computes camera_matrices.shape[0] but discards the result — it is an expression statement with no effect (likely a leftover from a removed num_cams assignment). It is harmless but misleading and indicates incomplete editing of the triangulation entry point.  
  _Fix:_ Remove the dead statement, or assign it to a named variable if the camera count is intended to be validated/used.

- **[deadcode-8]** `sltk/extraction/weights.py:275` — get_weights_dir is never called  
  get_weights_dir() simply returns the module-level WEIGHTS_DIR constant and has zero call sites in sltk/ or tests/. WEIGHTS_DIR itself is used directly (e.g. teaser_deps/flame/flame_model.py imports the constant), so only the getter wrapper is dead.  
  _Fix:_ Delete get_weights_dir; consumers can import WEIGHTS_DIR directly as they already do.

- **[extraction-wrappers-4]** `sltk/extraction/wilor.py:352-396` — WiLoRExtractor._decode_video_gpu is dead code  
  WiLoRExtractor defines _decode_video_gpu (45 lines), but extract_from_video decodes frames via sltk.extraction.base.decode_video_frames (wilor.py:227) and no other code path calls the method (verified by grep: the only callers of _decode_video_gpu are in nlf.py). This dead method also sets the proce  
  _Fix:_ Remove WiLoRExtractor._decode_video_gpu and the now-unused use_gpu_decode field on WiLoRConfig, or wire extract_from_video to honor use_gpu_decode if GPU decode is actually desired.

- **[config-packaging-9]** `sltk/io/annotations.py:301` — Optional deps pandas and jsonschema imported but not declared in any extra  
  annotations.py (strict validation) imports jsonschema and sltk/data/core.py:471 imports pandas, neither of which is declared in core dependencies or any optional extra. Both imports are lazy and guarded with try/except ImportError that raises a helpful message, so this degrades gracefully rather tha  
  _Fix:_ Add a small extra (e.g. `validation = ["jsonschema>=4.0"]`) and either an extra for pandas or document `pip install pandas`, so users can discover/install these optional features through the package.

- **[io-elan-8]** `sltk/io/elan.py:149` — DATE attribute hardcodes +00:00 offset but uses local wall-clock time  
  datetime.now() returns naive local time, but the format string appends a literal '+00:00' (UTC) offset. The emitted DATE therefore claims to be UTC while actually being the machine's local time, mislabeling the timestamp by the local UTC offset. Same defect in elan_roundtrip.py:154-156.  
  _Fix:_ Use datetime.now(timezone.utc) (and emit the matching offset), matching the correct pattern already used in annotations.py (datetime.now(timezone.utc).isoformat()).

- **[io-elan-10]** `sltk/io/elan.py:597-612` — merge_tiers docstring promises FileNotFoundError but raises SLTKFileNotFoundError  
  The docstring states 'Raises: FileNotFoundError: If source file doesn't exist', but the implementation raises SLTKFileNotFoundError. If SLTKFileNotFoundError does not subclass FileNotFoundError, callers writing `except FileNotFoundError` per the documented contract will not catch it. Same mismatch i  
  _Fix:_ Either make SLTKFileNotFoundError subclass FileNotFoundError (if not already) or correct the docstrings to document SLTKFileNotFoundError as the raised type.

- **[io-elan-6]** `sltk/io/elan_roundtrip.py:504-555` — save() never checks check_disk_conflict, silently clobbering external edits  
  ElanDocument provides check_disk_conflict() (lines 489-498) to detect that the .eaf was modified on disk since open(), but save() never calls it. A read-modify-write cycle will overwrite concurrent external changes (e.g. edits made in the ELAN GUI) with no error, losing the external work. The atomic  
  _Fix:_ Add an optional check (e.g. save(..., force=False)) that calls check_disk_conflict() and raises a clear conflict error unless force/auto_version is set, so callers cannot silently overwrite externally modified files.

- **[io-convert-h5-5]** `sltk/io/h5.py:328-335` — save/load file-level extra metadata is write-only for load_poses_h5; lists/dicts not JSON-decoded on read  
  `save_poses_h5` writes the caller-supplied `metadata` dict into FILE-LEVEL `f.attrs`, JSON-encoding list/dict values (lines 332-335). `load_poses_h5` never reads file-level attrs back into the returned PoseSequence (it only reads fps/format and the `metadata` group), so this extra metadata is not re  
  _Fix:_ Either store extra metadata in a dedicated group with a marker so it can be json.loads'd symmetrically on read, or have get_h5_metadata attempt json.loads on string attrs. Also load these into load_poses_h5 if they are meant to round-trip.

- **[io-convert-h5-6]** `sltk/io/h5.py:451-456` — Dual-hand reconstruction overwrites when two same-hand detections share a frame; arbitrary is_right default  
  In the WiLoR dual-hand branch, both detections in a frame are written by hand-side offset. If two detections in the same frame are the same side (e.g. two right hands, or a misclassified pair), the second overwrites the first into the same 21-slot range and the other hand stays all-zero, with no war  
  _Fix:_ Detect and warn on same-side collisions within a frame, and treat a missing right_mask entry as an error/warning rather than silently assuming the detection is a right hand.

- **[io-safewrite-6]** `sltk/io/safe_write.py:192-230` — TOCTOU between existence check and atomic rename allows silent overwrite when overwrite=False  
  atomic_write() checks path.exists() (line 192) and raises if it exists and not overwrite, but then commits with os.replace() (line 230), which unconditionally overwrites the destination if it exists. There is a time-of-check/time-of-use gap: if another process or thread creates path after the check   
  _Fix:_ When overwrite=False, commit with os.link(temp_path, path) followed by os.unlink(temp_path) (link fails atomically with FileExistsError if the target appeared), instead of os.replace which silently clobbers. Keep os.replace only for the ove

- **[io-safewrite-7]** `sltk/io/safe_write.py:236-237` — Broad 'except Exception' rewraps and discards original exception chain (loses ENOSPC/permission detail)  
  atomic_write() catches every Exception and rewraps it as AtomicWriteError using an f-string interpolation of str(e), without 'raise ... from e'. The same pattern appears at lines 326-327 and 523-524. This discards the original exception type and traceback chain, so callers lose the ability to distin  
  _Fix:_ Use 'raise AtomicWriteError(f"Failed to atomically write to {path}: {e}") from e' to preserve the exception chain; consider re-raising OSError subclasses (ENOSPC/permission) unwrapped or as typed subclasses so callers can react.

- **[metrics-5]** `sltk/metrics/segmentation.py:1049-1054` — Micro label-F1 ignores matched pairs whose predicted label is None, biasing precision/recall  
  In _compute_label_metrics, matched pairs are only counted toward tp/fp/fn when m.pred_segment.label is not None. A matched pair with a correct non-None label increments tp; a matched pair with a wrong non-None label increments BOTH fp and fn; but a matched pair whose predicted label is None contribu  
  _Fix:_ Decide and document how None-labelled matched predictions are scored (e.g. treat a matched ref with a None pred label as a false negative for the ref's class), and handle that branch explicitly rather than dropping it.

- **[metrics-6]** `sltk/metrics/segmentation.py:842-867` — Confusion matrix sentinel labels can collide with real labels  
  confusion_matrix uses the literal strings '<NONE>', '<FP>', and '<FN>' as bucket keys. If the dataset legitimately contains a gloss/label equal to any of these strings, real counts get merged with the false-positive/false-negative/None buckets, silently corrupting the matrix and any downstream per-c  
  _Fix:_ Use sentinel keys that cannot be valid labels (e.g. a non-string marker object, or assert that no real label equals these reserved strings and raise otherwise).

- **[deadcode-7]** `sltk/metrics/segmentation.py:308` — _boundary_precision wrapper is never called  
  _boundary_precision is a private thin wrapper that calls _boundary_precision_with_tracking and discards the matched-refs set. It has zero call sites (verified: only its own def line matches). All callers use _boundary_precision_with_tracking directly.  
  _Fix:_ Delete _boundary_precision; callers already use _boundary_precision_with_tracking.

- **[metrics-4]** `sltk/metrics/translation.py:151` — rouge_score / meteor_score return NaN on empty input instead of a defined value  
  rouge_score returns float(np.mean(scores)) and meteor_score returns float(np.mean(scores)); with empty predictions/references lists the loop produces an empty list and np.mean([]) returns nan with a RuntimeWarning (verified). bleurt_score (line 202) has the same issue with np.mean(all_scores). Unlik  
  _Fix:_ Guard for empty input at the top of each function (raise ValueError or return 0.0 with a documented convention), consistent with the empty-input handling used elsewhere in the metrics package.

- **[config-packaging-4]** `sltk/metrics/translation.py:182` — bleurt_score ImportError points users to the wrong extra (`metrics` instead of `metrics-neural`)  
  When bleurt-pytorch is missing, the error tells the user to `pip install sltk[metrics]`, but bleurt-pytorch is declared only in the `metrics-neural` extra (pyproject.toml lines 78-82), not `metrics` (which only has sacrebleu/rouge-score). Following the suggested command will NOT install bleurt-pytor  
  _Fix:_ Change the message to `pip install sltk[metrics-neural]` to match where bleurt-pytorch is actually declared.

- **[nms-5]** `sltk/nms/detectors/head.py:15,102,196` — Every detector takes a required `valid` parameter that is never used  
  detect_head_oscillations, detect_single_head_movements, detect_head_tilts (head.py), detect_eyebrow_events/detect_eye_gaze_events/detect_eye_squint (eyes.py:14,127,233), detect_mouth_open/detect_lip_activity (mouth.py:14,75) and detect_blinks (blinks.py:109) all accept a `valid` boolean mask argumen  
  _Fix:_ Remove the unused `valid` parameter from all detector signatures (and pipeline call sites), or actually apply it to suppress detection on bridged-invalid frames within a segment.

- **[nms-6]** `sltk/nms/io/exporters.py:117-128` — export_csv writes two CSV header rows in one file when both blinks and NMS events exist  
  When both blinks and nms_events are present, export_csv writes the BlinkEvent table (its own header + rows), then f.write('\n') and a second DictWriter header for NMSEvent fields followed by the NMS rows -- all into a single .csv file. The two record types have different, non-overlapping columns, pr  
  _Fix:_ Write blinks and NMS events to separate files (e.g. *_blinks.csv / *_nms_events.csv), or emit a single unified schema with a 'type' column and shared fields, so the output is a valid single-table CSV.

- **[deadcode-10]** `sltk/nms/io/video.py:6` — Unused nms helper functions: find_video_path, merge_mouth_events, filter_by_side, detect_mouth_open  
  Several nms helpers are only re-exported by their sub-package __init__.py and never actually called: find_video_path (nms/io/video.py:6 -- the only symbol in that module, so the whole module is dead), merge_mouth_events (nms/processing/utils.py:42), filter_by_side (nms/processing/validity.py:45), an  
  _Fix:_ Remove find_video_path (and the now-empty nms/io/video.py), merge_mouth_events, filter_by_side, and detect_mouth_open, plus their re-exports in the nms sub-package __init__.py files, unless one is intended to be wired into the detector pipe

- **[visualization-4]** `sltk/nms/overlay/renderer.py:54-55` — Blink-rate-per-minute uses hardcoded FPS=25 instead of the video's real fps  
  precompute_frame_states computes valid_time = cumulative_valid / FPS using the module constant FPS=25 (sltk/nms/constants.py), then blink_rate = cumulative_blinks / (valid_time/60). Meanwhile create_annotated_video reads the actual stream fps via cap.get(cv2.CAP_PROP_FPS) (renderer.py:98) and uses i  
  _Fix:_ Pass the actual fps from create_annotated_video into precompute_frame_states and use it for valid_time instead of the FPS constant.

- **[visualization-5]** `sltk/nms/overlay/renderer.py:74-90` — create_annotated_video / precompute_frame_states are dead (unreferenced) code  
  create_annotated_video (and the only other public function precompute_frame_states) is re-exported by sltk/nms/overlay/__init__.py but is never invoked anywhere in the package, tests, or scripts (the only repo references are the re-export and pyproject coverage globs). The CLI's overlay path uses sl  
  _Fix:_ If this is not a public API, delete renderer.py/drawing.py and the overlay package re-export; otherwise add a caller/test and bounds-check boxes/eyelid/valid indexing.

- **[error-handling-8]** `sltk/nms/processing/validity.py:17-58` — Library status/diagnostic output via print() instead of logging in nms modules  
  Several non-CLI library modules emit diagnostic/status output with print() to stdout instead of logging, e.g. validity.py (filter drop counts, valid-frame fractions), nms/detectors/pipeline.py (event counts), nms/processing/adaptive.py, segmentation/segmenter_v2.py (lines 164-168 'Model loaded ...')  
  _Fix:_ Introduce a module logger and replace `print(...)` with `logger.info/debug(...)`; drive verbosity via log level instead of a bool printing to stdout.

- **[processing-4]** `sltk/processing/features.py:339-343` — First-detection dedup guard relies on all-zero joints, misclassifies legitimate zero detections  
  In the img_idx densification path for NLF body joints, the 'take first detection per frame' logic uses np.all(dense_joints[t] == 0) as the 'frame still empty' test. This conflates two distinct states: (a) frame not yet filled, and (b) frame filled with a detection whose joints2d happen to all be zer  
  _Fix:_ Track filled frames with an explicit boolean mask (filled = np.zeros(num_frames, bool)) instead of inferring emptiness from all-zero values, so a legitimately zero-valued first detection is still recorded and not overwritten.

- **[numerical-correctness-4]** `sltk/processing/features.py:426-457` — mano_to_euler_angles encodes only 13 of 15 MANO joints, silently zero-padding 2 dims  
  The loop fills 3 Euler angles per joint into a 41-dim vector but guards with 'if idx + 3 > 41: break'. After 13 joints idx=39, and joint 13 (the 14th) would need idx 39,40,41 -> 42 > 41, so the loop breaks. Joints 13 and 14 (two finger joints) are never encoded, and output dims 39-40 remain zero. 15  
  _Fix:_ Make the angle feature width match 15*3=45 (or explicitly document and assert the 41-dim packing), so all MANO joints are represented; if 41 is a hard model constraint, pack a deliberate joint subset rather than truncating whichever joints 

- **[processing-6]** `sltk/processing/normalization.py:323-328` — compute_velocity/compute_acceleration moving-average uses mode='same', biasing boundary frames  
  Smoothing uses np.convolve(..., mode='same') with a uniform kernel of weight 1/smooth_window. 'same' zero-pads the edges, so the first and last ~smooth_window/2 velocity/acceleration samples are divided by the full window count while only partially overlapping real data, attenuating boundary values   
  _Fix:_ Either renormalize the kernel at the boundaries (divide by the count of valid taps per output sample), use mode='valid' with explicit edge handling, or use scipy.ndimage.uniform_filter1d(axis=0) which both handles edges more sensibly and ve

- **[numerical-correctness-3]** `sltk/processing/normalization.py:17-28` — KEYPOINT_INDICES['smplx']['nose']=24 is actually the SMPL-X right-eye joint, biasing face_center laterally  
  In the canonical SMPL-X 55-joint order the joints after the 22 body joints are 22=jaw, 23=left_eye, 24=right_eye, 25-39=left hand, 40-54=right hand (the same convention used by compute_body_angles_from_smplx, which treats 25/40 as hand joints). There is no 'nose' joint at index 24. face_center() use  
  _Fix:_ Remove the incorrect 'nose'/'left_ear'/'right_ear' SMPL-X indices (25/26 are hand joints, not ears) or map them to the correct face landmarks from the extended SMPL-X joint set; for face_center on smplx, fall back to the left/right eye midp

- **[numerical-correctness-5]** `sltk/processing/normalization.py:321-328` — compute_velocity/compute_acceleration use np.convolve(mode='same') uniform smoothing, biasing boundary frames toward zero  
  Smoothing uses a uniform kernel of ones/window with np.convolve(..., mode='same'). At the sequence edges, mode='same' zero-pads, so the first/last ~window/2 velocity (and acceleration) values are divided by the full window size despite fewer than 'window' real samples contributing, biasing edge velo  
  _Fix:_ Use an edge-aware smoother (e.g. scipy.ndimage.uniform_filter1d with mode='nearest'/'reflect', or normalize by the count of valid contributing samples per output position) so boundary velocities are not artificially divided by the full wind

- **[segmentation-9]** `sltk/segmentation/output.py:128-129` — JSON vs ELAN end-time convention is inconsistent (inclusive frame vs exclusive frame)  
  save_as_json computes end_sec = end_frame / fps (treating the inclusive last frame index directly as a time), while save_as_elan computes end_ms = int((end_frame + 1) / fps * 1000) (exclusive end, accounting for the inclusive end_frame). The two exported formats therefore disagree on segment end tim  
  _Fix:_ Pick one convention (most likely exclusive end as ELAN does) and apply it consistently: end_sec = round((seg['end_frame'] + 1) / fps, 4).

- **[deadcode-5]** `sltk/segmentation/output.py:225` — save_spotted_elan never called (CLI uses SpottingResult.save_eaf)  
  save_spotted_elan builds an ELAN EAF from a SpottingResult but has zero call sites and is not exported in segmentation/__init__.py __all__. The `sltk spot` CLI command writes its EAF via result.save_eaf(...) (a method on SpottingResult in embedding/pipeline.py:209), not via this function. This is a   
  _Fix:_ Delete save_spotted_elan, or consolidate it with SpottingResult.save_eaf so there is a single EAF writer for spotting output.

- **[visualization-6]** `sltk/visualization/frames.py:1438-1440` — Misleading comment claims SMPL-X verts are pelvis-centred in render_composite_aligned_frame when they are not  
  render_composite_aligned_frame builds the body with _build_smplx_at_origin(..., center_at_pelvis=False), so body_verts retain SMPL-X's native pose-dependent pelvis position (this is correct, because NLF's predicted `trans` is calibrated for the native, non-centred body — per the _build_smplx_at_orig  
  _Fix:_ Correct the comment to state that the body is kept in its native (non-pelvis-centred) frame so NLF's predicted trans lands it correctly in image-camera space.

- **[test-quality-6]** `tests/run_sr000_merged.py:1-20 (also tests/run_bf06n_spot.py, tests/run_sr000_center.py, tests/run_sr000_spotting.py, tests/extract_missing_glosses.py)` — Non-test analysis scripts live under tests/ (no asserts, hardcoded user paths)  
  Five standalone scripts sit in tests/ but contain zero test functions and zero asserts; they are one-off spotting/extraction run scripts (with `sys.path.insert` hacks and hardcoded scratch/research paths). pytest does not collect them (no test_ prefix), but they masquerade as part of the test suite,  
  _Fix:_ Move these run_*.py / extract_missing_glosses.py scripts out of tests/ into scripts/ (or scripts/experiments/), so tests/ contains only real, CI-collected tests.

- **[test-quality-4]** `tests/test_visualization.py:94-107` — test_draw_mediapipe_low_confidence_hidden verifies nothing it claims  
  The test name and docstring assert behavior ('Joints with confidence < 0.1 are not drawn'), but the body sets all-zero confidence, calls draw_mediapipe_skeleton, and then only has a comment 'We just verify it doesn't crash' with no assertion. It does not check that the frame was left unmodified (e.g  
  _Fix:_ Capture the frame before/after and assert the suppression: e.g. `before = frame.copy(); draw_mediapipe_skeleton(frame, kpts, confidence); assert np.array_equal(frame, before)` (or assert frame.sum() stays 0 on a black frame). If partial dra

- **[test-quality-7]** `tests/test_visualization.py:676-684` — Dead no-op mock block inside test_reencode_h264 leak test  
  Inside the ffmpeg-failure cleanup test, there is a `with patch(...): with patch('subprocess.run', side_effect=Exception(...)): pass` block whose entire body is `pass`. It sets up mocks that are immediately torn down without invoking anything, so it tests nothing and is misleading dead code (the comm  
  _Fix:_ Delete the dead `with ... pass` block (lines 676-684). The generic-Exception-not-caught behavior is already covered by test_reencode_h264_uncaught_exception_type and test_reencode_h264_leaks_temp_on_unexpected_exception.


# Completeness-critic extra findings (missed by main pass)

- **[io-conv-1]** (high) `sltk/io/converters.py:218-233` — WLASL JSON converter produces negative-duration segments for frame_end == -1 (full-clip sentinel)
  convert_wlasl_json reads end = instance.get('frame_end') with no special handling for the WLASL sentinel value -1, which means 'until end of video'. Real WLASL_v0.3.json instances use frame_end: -1 for clips that span the whole video. The guard at line 223 (start is not None and end is not None and fps) is True for end == -1, so the code computes end_sec = -1 / fps (negative) and emits a Segment with start_sec >= 0 and a negative end. This yields a negative-duration segment that corrupts downstream duration/IoU/timing computations. The sibling dataset loader sltk/data/datasets/wlasl.py:203-204 handles this correctly (it only divides frame_end/fps when frame_end > 0), proving the converter path is the buggy one.
  _Fix:_ Treat frame_end <= 0 as 'unknown/full clip': only create a bounded segment when end is not None and end > start, e.g. `if start is not None and end is not None and end > 0 and fps:` (mirror wlasl.py's `if sample_meta['frame_end'] > 0` check), otherwise omit the segment or set end to the video duration.

- **[seg-layers-1]** (medium) `sltk/segmentation/transformer/layers.py:39-40, 137, 142` — build_activation returns a function (not a class) for 'tanh', so activation_fnc() crashes
  build_activation returns nn.Module subclasses (nn.ReLU, nn.GELU, nn.SiLU) for relu/gelu/swish, but returns the bare function torch.tanh for 'tanh'. PositionwiseFeedForward then instantiates the result with activation_fnc() (line 142). For activation='tanh' this calls torch.tanh() with no arguments and raises `TypeError: tanh() received an invalid combination of arguments` / missing required 'input'. The activation string is config-reachable (propagated via kwargs.get('activation','relu') at line 277 and passed down at lines 222/342), so any model/checkpoint configured with activation='tanh' fails to build. The other three branches work because they return classes.
  _Fix:_ Return nn.Tanh (the module class) instead of the functional torch.tanh: `elif activation == 'tanh': return nn.Tanh`. This keeps the uniform 'return a class, caller instantiates' contract.

- **[ext-rtmpose-1]** (medium) `sltk/extraction/rtmpose.py:177` — RTMPose rounds video fps to an integer, corrupting timestamps for non-integer frame rates
  extract_from_video computes fps = round(vr.get_avg_fps()), discarding the fractional part. For common broadcast/web rates (29.97 -> 30, 23.976 -> 24, 59.94 -> 60) this drifts frame->time mapping by ~0.1% which accumulates over a clip (e.g. ~1 frame of drift per ~33s at 29.97), and the rounded fps is then written into the H5 attrs (line 516) and the PoseSequence (line 481), propagating to all downstream timestamp/segment alignment. Every other extractor preserves the float fps: mediapipe.py:485 (info['fps']), depth_extraction.py:276 (vid.get_avg_fps()), base.py:316 (cap.get(CAP_PROP_FPS)). RTMPose is the lone outlier, so the value also disagrees with the other modalities the SMPLFX pipeline fuses.
  _Fix:_ Keep the float fps: `fps = float(vr.get_avg_fps())` (consistent with the other extractors). If an int is genuinely needed somewhere, round only at that specific use site, not at the source.

- **[data-formats-1]** (medium) `sltk/data/formats.py:285-339` — WiLoRFormat.load silently returns all-zeros when hand=='both' and 'right' flags are absent
  When hand=='both', the output array is allocated as (T, num_keypoints*2, C) (line 287). The only code path that fills both halves is the `if hand == 'both' and right_flags is not None:` branch (lines 302-318). If the H5 has no 'right' dataset (right_flags is None at line 266), that branch is skipped, and execution falls to the `elif len(valid_frames) > 0:` single-hand branch (line 319), which writes `data[frame_num] = filtered[0]` — but data rows are width num_keypoints*2 while filtered[0] is width num_keypoints, so that assignment would raise a broadcast error, OR (if the elif's len check is False) data stays entirely zeros. Either way a 'both hands, no handedness' file produces no valid hand data with no warning/error, a silent scientific-output corruption.
  _Fix:_ Handle the hand=='both' && right_flags is None case explicitly: either raise FeatureNotFoundError('right') with a clear message, or log a warning and place each detection deterministically (e.g. first detection -> first 21, second -> last 21). Do not let it silently fall through to the single-hand branch.


# Uncertain (need human judgment)

- **[io-elan-4]** `sltk/io/elan_roundtrip.py:462-467` — reorder_tiers permanently deletes tiers without TIER_ID and collapses duplicate tier names
  I read sltk/io/elan_roundtrip.py:456-483 and the surrounding class. The described MECHANISM is accurate at the source level: line 462-464 builds `existing` as a dict comprehension `{tid: t for t in self._root.findall("TIER") if (tid := t.get("TIER_ID")) is not None}` — this both (a) skips any TIER element whose TIER_ID is None, and (b) collapses duplicate TIER_IDs to last-wins because it's a dict. Lines 466-467 then remove ALL <TIER> elements from root, and lines 481-483 re-insert only the values in `existing`. save() (line 504-555) writes self._tree, which reorder_tiers mutated in place with no defensive copy, so any dropped tier is permanently lost on disk. So mechanically the claim holds.

However, I cannot confirm this is a real, triggerable bug on any valid input. The EAF (ELAN) format defines TIER_ID as a #REQUIRED, document-unique attribute (it is the tier's primary key; PARENT_REF/linkage key off it). A <TIER> with no TIER_ID, or two tiers sharing a TIER_ID, is a schema-invalid document ELAN never emits. Moreover the ENTIRE ElanDocument class already assumes TIER_ID is the unique key: _find_tier (275-277) returns the first match, tiers()/stats (299-300, 318-319), add_tier/rename_tier all key on TIER_ID. So a TIER_ID-less or duplicate tier is already unaddressable/lossy throughout the class before reorder_tiers is ever reached — reorder does not introduce a uniquely new hazard. The only caller is the test suite (tests/test_elan_roundtrip.py:392-400), which exercises normal well-formed reordering and passes.

Net: the code does exhibit the described behavior, but only on malformed/non-spec input that the format forbids and that the rest of the module already mishandles. The "irreversible data loss" + medium severity framing overstates a marginal robustness gap. Real spec-conformant documents round-trip through reorder without loss.

- **[processing-2]** `sltk/processing/features.py:106-114` — Missing/zero joints silently produce a constant pi/2 angle instead of NaN/sentinel
  The arithmetic in the finding is correct and reproducible from source. In sltk/processing/features.py:106-114 (and the analogous compute_hand_angles 175-183, compute_body_angles_from_smplx 259-266), a zero-vector joint gives cos_angle = np.sum(v1*v2)=0 divided by (0*0 + 1e-8) = 0, then np.clip(0,-1,1)=0 and np.arccos(0)=pi/2 (~1.5708). So an all-zero (missing/dropped) frame is encoded as a constant, plausible joint angle rather than a NaN/sentinel, and nothing distinguishes "90-degree bend" from "no data." The existing test test_compute_body_angles_zero_input (tests/test_feature_processing.py:27-35) only asserts the call does not crash and the shape is correct — it never validates the values, so this behavior is real and unguarded.

However, the finding's framing of impact/severity is not supported by the source. The module docstring (features.py:7-8) states these are LEGACY features: "These features were used by the legacy segmenter. The v2 segmenter uses WiLoR H5 features directly." I traced all callers across the repo (excluding vendored deps and tests): compute_angle_features / compute_body_angles / compute_hand_angles / compute_body_angles_from_smplx are referenced ONLY by tests/test_feature_processing.py and re-exported in sltk/processing/__init__.py. The top-level sltk/__init__.py imports only normalize_poses and compute_velocity from this package. No segmenter, pipeline, or production code path actually invokes these angle functions. Therefore the central claim — that this "silently pollutes the angle feature stream" and "corrupts the scientific feature output without any warning" — does not hold: there is no live consumer of these outputs. It is a genuine latent quality issue (sentinel collision on missing data) confined to dead/legacy code, not a real bug on a common path. The mechanism is real (so not outright rejected), but the medium severity premised on corrupting live scientific output is refuted; appropriate severity is low.

- **[error-handling-3]** `sltk/embedding/pipeline.py:693-697` — torch.load fallback to weights_only=False on any exception (unsafe unpickling + masked error)
  The cited code at sltk/embedding/pipeline.py:693-697 matches the evidence verbatim: torch.load(weights_only=True) wrapped in a bare `except Exception:` that warns "weights_only=True failed" and retries with weights_only=False. So the code pattern is real.

However, the finding's headline framing is overstated and partly unsubstantiated:

1. Provenance defeats the "arbitrary code execution security hole" claim. I traced the caller (SignRepExtractor.__init__, line 796-807): checkpoint_path resolves from get_weight_path("signrep_checkpoint") or the SLTK_SIGNREP_CHECKPOINT env var — i.e. a local file the operator places in their own weights directory (sltk/weights/signrep/ckpt.pt). It is not network-fetched or user-uploaded. Exploiting the weights_only=False unpickle requires an attacker who can already write to the user's local filesystem, who already has code execution. This is a defense-in-depth weakness, not an exploitable RCE on a common path.

2. The "re-introduces a previously hardened hole" claim is unsupported. I searched the entire .claude audit memory (audit-action-plan.md and all .claude md files) with grep for torch.load/weights_only/unpickl — zero hits. The MEMORY.md note the finding leans on cannot be corroborated as referring to this code.

3. The valid part: the bare `except Exception:` is genuinely overbroad. A missing file, OOM, or corrupt-archive error gets swallowed, mislabeled as "weights_only=True failed", and then re-attempted under weights_only=False — masking the true error and degrading diagnostics. The original exception is not logged. The rest of the codebase that uses weights_only=False (segmenter_v2.py:109-114, smplfx_fitting.py:571-574) does so deliberately with an explanatory comment, not as a blind exception fallback. So the unconditional fallback + masked error is a real, defensible error-handling/maintainability defect.

Net: the specific code defect described (broad except masking errors + misleading warning + unconditional unsafe fallback) is real, but the "high / security hole / regression" severity and the RCE/regression narrative are not warranted by the source. Hence uncertain (the finding is right about the smell, wrong about the severity and the security/regression framing), severity adjusted to medium.

