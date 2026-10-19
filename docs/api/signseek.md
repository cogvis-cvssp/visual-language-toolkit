# SignSeek (sign retrieval)

Embed an **isolated sign clip** of 2D pose and look it up in a dictionary.

## Overview

The `vlt.embedding.signseek` package integrates
[SignSeek](https://github.com/sobhanasasi/SignSeek):
a pose encoder that turns one sign clip of **RTMPose COCO-WholeBody-133**
keypoints (x, y, confidence) into a **128-d** vector. Vectors are L2-normalised,
so retrieval is cosine similarity against a dictionary of embedded clips; a
gloss scores the best match among its clips.

Only the inference path of the released encoder is ported (the encoder, the pose
preprocessing, retrieval metrics). The code is a port with the dead,
training-only branches removed; its numerics are verified against the original to
1e-5 on CPU (1e-4 on GPU) by a parity fixture generated from the original code
(`scripts/make_signseek_reference.py`). Training code, SignSeek's data loaders
and its demo are not part of VLT.

### Quick start

```python
from vlt.embedding.signseek import SignRetriever

# A dictionary of pose clips (embedded once; reused from store_path afterwards) ...
retriever = SignRetriever.from_poses(["dictionary/"], store_path="dict.h5")

# ... then the top glosses for a query clip: [GlossMatch(gloss, score, stem), ...]
retriever.lookup("clip_rtmpose.h5", k=5)
retriever.lookup("video_rtmpose.h5", start=10, end=42)    # an inclusive frame range
retriever.lookup(keypoints)                                # (T, 133, 3) x, y, confidence

# The segments of a continuous video (e.g. from `vlt segment`), one file read:
glosses = retriever.gloss_segments("video_rtmpose.h5", [(10, 42), (50, 71)], fps=25.0)
glosses.save_eaf("video.eaf")                              # Gloss + Gloss candidates tiers
```

`SignRetriever` is the high-level entry point; it needs `VLT_SIGNSEEK_DIR` (see
Weights). The pieces it wraps are available on their own:

```python
from vlt.embedding import get_embedder
from vlt.embedding.signseek import build_dictionary, find_pose_files, rank_glosses

embedder = get_embedder("signseek")       # cached
vec = embedder.embed_poses(keypoints)     # (128,), unit length; keypoints (T, 133, 3)
vec = embedder.embed_h5("clip_rtmpose.h5", start=10, end=42)

store, report = build_dictionary(find_pose_files(["dictionary/"]), embedder)
rank_glosses(vec, store, k=5)             # [(gloss, score, stem), ...]
```

From the command line:

```bash
vlt extract rtmpose clip.mp4 -o clip_rtmpose.h5 --kpt-thr 0.3
vlt retrieve clip_rtmpose.h5 -D dictionary/ -k 5
```

See the [CLI reference](cli.md#retrieve).

---

## Input poses

* **2D RTMPose COCO-WholeBody, 133 keypoints** with confidences: VLT's RTMPose H5
  files (`vlt extract rtmpose`) or SignSeek-format H5 files (`keypoints (T, 133, 2)`
  plus `keypoint_scores (T, 133)`), read by `PoseClips`. Unfiltered RTMPose files
  (`person_<i>/` groups) are rejected. One clip is one sign.
* **Coordinates must be pixels** (or scaled equally in x and y). The normalisation
  is invariant to translation and *uniform* scale only, so keypoints normalised to
  `[0, 1]` per axis are distorted when the frame is not square. `PoseClips`
  rescales such a file when it records the resolution, and warns otherwise.
* **Confidence threshold.** SignSeek drops joints with confidence ≤ 0.3 itself.
  VLT's default `--kpt-thr 0.5` has already discarded the joints between 0.3 and
  0.5, so extract with `vlt extract rtmpose --kpt-thr 0.3` (or lower). `vlt
  retrieve` warns about files extracted above 0.3. VLT zeroes the *coordinates*
  of joints below the threshold as well. SignSeek makes hands wrist-relative and the
  face nose-tip-relative using those joints' coordinates even when their confidence is
  low, so frames in which a wrist or the nose tip is below the threshold are not
  identical to unthresholded input (`--kpt-thr 0` keeps the coordinates). Whether
  SignSeek's own training poses were stored unthresholded has not been checked here.
* **Several people.** One person slot is embedded: by default the slot with the most
  valid frames (the rule `vlt extract rtmpose` uses for its primary signer), or the
  one given as `person`.
* VLT decodes video frames as RGB, while the vendored RTMPose processor documents BGR
  input; this may differ from how SignSeek's training poses were produced. Not changed
  here.

## Batching and long clips

* **Batch-1 semantics.** The encoder's squeeze-and-excitation pooling is not
  masked (as in the original), so zero-padding a clip to a longer length changes its
  embedding (cosine about 0.97 for a 40-frame clip padded to 100, with the released
  weights). `embed_batch` therefore never pads: it groups only clips of identical
  length, and each clip gets the embedding it would get alone, up to float rounding
  (about 1e-7). The default `batch_size=1` runs one clip per forward pass, as
  SignSeek's own evaluation does. `vlt retrieve -b N` has the same semantics.
* **Clips over 256 frames** are subsampled to 256 evenly spaced frames
  (`np.linspace(0, T - 1, 256)`, rounded). The original draws a random sample, which
  is not acceptable for a library call; clips up to 256 frames are unaffected.
* The model always runs in eval mode. It runs in fp32 unless `dtype="bf16"` (or
  `"fp16"`) is set: SignSeek's own retrieval evaluation runs the whole model in bf16
  (its `--dtype` default), so use `dtype="bf16"` on CUDA to match it. The returned
  embedding is always float32, L2-normalised in fp32, and differs slightly from the fp32
  one.

---

## Embedder

::: vlt.embedding.base
    options:
      members:
        - BasePoseEmbedder

::: vlt.embedding.signseek.embedder
    options:
      members:
        - SignSeekEmbedder
        - SignSeekEmbedderConfig

`get_embedder("signseek", device=..., weights_dir=..., batch_size=..., max_frames=..., dtype=...)`
returns a cached, loaded `SignSeekEmbedder`. A pose embedder is not a spotter input:
`get_spotter(..., embedder="signseek")` raises a `TypeError`.

## Preprocessing

::: vlt.embedding.signseek.preprocessing
    options:
      members:
        - preprocess_clip
        - sample_frames
        - split_keypoints
        - has_enough_body_points

## Pose loader

`PoseClips` reads a file **once**; `clip(start, end, person)` then slices memory.
`end` is **inclusive** and clamped to the file. A clip with fewer than four
confident body keypoints logs a warning (it embeds as an all-zero input) rather than
raising.

::: vlt.embedding.signseek.h5_loader
    options:
      members:
        - PoseClips

## Dictionary and ranking

::: vlt.embedding.signseek.retrieval
    options:
      members:
        - SignRetriever
        - GlossMatch
        - RetrievalResults
        - VideoGlosses
        - SegmentGlosses
        - rank_glosses
        - build_dictionary
        - load_dictionary_store
        - embed_pose_files
        - find_pose_files
        - load_gloss_csv
        - pose_stem
        - gloss_of

Dictionary entries are keyed by file stem (`HOUSE-12_rtmpose.h5` → `HOUSE-12`); the
gloss comes from a `stem,gloss` CSV, else from the stem without its numeric suffix
(`HOUSE`; `THANK_YOU-12` → `THANK_YOU`) or, in SignSeek's own convention, without a
trailing `_<n>` (`LOOK_2.h5` → `LOOK`, `COVID-19_2.h5` → `COVID-19`; write multi-word
glosses with `-`, as in `THANK-YOU.h5`). A gloss that itself ends in `-<digits>`
(`COVID-19.h5`) is read as `COVID` with id 19: label it with the CSV or give it a `_<n>`
suffix. A store saved with `store_path` / `--store` is reused while a clip's file (path,
size, mtime), the weights (the sha256 of `model.safetensors`) and the dtype are
unchanged, and rewritten to hold exactly the current dictionary.

## Model

::: vlt.embedding.signseek.model
    options:
      members:
        - SignSeekEncoder
        - SignSeekConfig

## Retrieval metrics

Class-level retrieval under the ASL-Citizen protocol (a class scores the maximum
cosine similarity over its gallery clips). R@K, MRR and DCG are fractions in
`[0, 1]`; a query whose class is absent from the gallery counts as a miss.

::: vlt.metrics.retrieval
    options:
      members:
        - class_retrieval_metrics
        - class_ranks

---

## Weights

The released checkpoint is converted to a folder of `config.json` +
`model.safetensors` (tensors stored as in the checkpoint, bf16, cast to fp32 on
load; the checkpoint's internal training config is not copied):

```bash
python scripts/convert_signseek_checkpoint.py \
    --checkpoint signseek_agcn_rtm.pth --output-dir signseek-agcn-rtm
export VLT_SIGNSEEK_DIR=$PWD/signseek-agcn-rtm
```

The folder is resolved as:

1. An explicit `weights_dir` (`SignSeekEmbedderConfig.weights_dir`, `--weights-dir`).
2. `VLT_SIGNSEEK_DIR`: the folder holding `config.json` and `model.safetensors`.
3. The VLT weights cache (`vlt.extraction.weights`, `vlt.weights.hub`), under the
   `"signseek"` model group.

A missing file (for example from an interrupted download) is fetched again on the next
call, as for the other model groups.

Install the dependencies with:

```bash
pip install "visual-language-toolkit[signseek]"
```

Loading is strict: a missing or unexpected tensor raises instead of leaving a
renamed layer at its random initialisation.

---

## CLI

```bash
vlt retrieve query.h5 -D dictionary/ --store dict_embeddings.h5 -k 5 -o results.json
vlt retrieve video_rtmpose.h5 -D dict_embeddings.h5 -s video_segments.json --eaf-out video.eaf
```

With `-s/--segments` (a `vlt segment -f json` file), each segment of one continuous
video is glossed; see the [tutorial](../tutorials/signseek.md#3-gloss-a-continuous-video).
