# Matching Dictionary Signs with SignMatch

This tutorial uses SignMatch to answer three questions about sign language
video, given a dictionary of isolated sign clips:

- **Which sign is this clip?** Rank the dictionary against an isolated clip.
- **Where is this sign?** Find a dictionary sign in continuous signing, with no
  segmentation needed.
- **What is signed in each segment?** Rank the dictionary for each segment that
  `sltk segment` found.

## How SignMatch Works

SignMatch ([Wong et al., BMVC 2026](https://arxiv.org/abs/2609.01886)) uses a Hiera
backbone that was initialised from SignRep's weights and then trained further, and
it reads 32-frame windows instead of 16. SignRep was only the starting point: the
trained model is a different embedding space, so SignMatch vectors cannot be
compared with SignRep's. It has two heads that output vectors in one 512-d space:

```
Dictionary clip → every 2nd frame (≤ 80) → 32-frame windows → Hiera → LSTM head ──► one 512-d vector
                                                                                         │
Continuous video → 32-frame windows, stride 16 → Hiera → clip head ──► 512-d per window ─┤
                                                                                         │
                                                                               cosine similarity
```

The dictionary head reads all of a clip's windows together, so a dictionary
sign gets one vector instead of an average of its windows. [SignRep
spotting](similarity.md) embeds both sides the same way, and its vectors are not
interchangeable with SignMatch's.

## Prerequisites

```bash
pip install "signlangtk[signmatch]"
```

The weights (about 250 MB) download on first use. To use a local copy, set
`SLTK_SIGNMATCH_CHECKPOINT=/path/to/signmatch_rgb_v1.pt`.

You need a folder of dictionary clips, one sign per video, named after the gloss:

```
dictionary/
  HOUSE.mp4
  CAT-0412.mp4      # a numeric -<id> suffix is dropped: gloss CAT
  DOG.mp4
```

SignMatch was trained on **signer-cropped, 25 fps** video. Other frame rates
log a warning; uncropped wide shots match less well.

## Quick Start

```python
from sltk.embedding.signmatch import SignMatcher

matcher = SignMatcher.from_videos(["dictionary/"], cache_dir="dictionary_cache/")

# Which sign is this clip?
for match in matcher.lookup("clip.mp4", k=5):
    print(f"{match.gloss:12s} {match.score:.3f}")

# Where is HOUSE signed?
for hit in matcher.find("signing.mp4", glosses=["HOUSE"], top_k=3):
    print(f"{hit.gloss} {hit.start_ms}–{hit.end_ms} ms ({hit.score:.3f})")

# What is signed in each segment?
result = matcher.gloss_segments("signing.mp4", "segments.json", k=5)
result.save_eaf("signing_glosses.eaf", media_path="signing.mp4")
```

`cache_dir` saves each clip's embedding as an `.npz` file and reuses it on the
next run, so only new clips are embedded. Without it, the dictionary is embedded
in memory each time.

## Building the Dictionary

```python
matcher = SignMatcher.from_videos(
    ["dictionary/", "more_signs/"],
    cache_dir="dictionary_cache/",   # dictionary_cache/dictionary/, dictionary_cache/more_signs/
    deduplicate=True,                # one entry per gloss (see below)
    device="cuda",
)
print(len(matcher), matcher.glosses[:10])
```

**Deduplication.** An entry's gloss is its file name without the extension and
without a trailing `-<digits>` ID, so `CAT-12.mp4` and `CAT-87.mp4` are both
`CAT`. With `deduplicate=True` (the default) only the first entry for each gloss
is kept: files in sorted name order within a folder, and folders in the order you
list them. The rest are dropped, including other signers' clips of the same sign.
Pass `deduplicate=False` to keep every clip as its own entry; `find` and
`gloss_segments` then report which entry matched.

Reopen an embedded dictionary without the videos:

```python
matcher = SignMatcher.from_dictionary(["dictionary_cache/dictionary/"])
```

Each `.npz` file records the model that made it. Loading SignMatch files into the
SignRep spotter (or the reverse) raises an error, since the two models'
embedding spaces are unrelated.

### Trimming dictionary clips

Dictionary clips often start and end with the signer at rest. SignMatch trims
them to the signing before embedding, using SignRep's activity head. Turn this on
with `trim_dictionary=True`:

```python
matcher = SignMatcher.from_videos(
    ["dictionary/"],
    trim_dictionary=True,
    trim_checkpoint="signrep_v0.0.1_ckpt.pt",
)
```

Trimming needs a SignRep checkpoint with a trained activity head: `ckpt.pt` from
the [SignRep `v0.0.1` release](https://github.com/ryanwongsa/SignRep/releases/tag/v0.0.1).
SLTK's default SignRep checkpoint has no activity head. The trimming rule is the
one SignMatch used on ASL-Citizen, so trimmed clips match the paper's.

## Finding Signs in Continuous Video

`find` scores every window of the video against the dictionary and returns the
best hits:

```python
hits = matcher.find(
    "signing.mp4",
    glosses=["HOUSE", "CAT"],   # None searches the whole dictionary
    top_k=10,
    per_gloss=3,                # at most 3 hits per sign
    gap=32,                     # hits of one sign at least 32 frames apart
    threshold=0.4,              # drop weaker hits
)
for hit in hits:
    print(hit.gloss, hit.start_frame, hit.end_frame, hit.score)
```

Each `SignHit` covers one 32-frame window: `end_frame` is inclusive, as in
segment JSON.

## Glossing Segments

`gloss_segments` takes the segments JSON that `sltk segment` writes, or a list
of `{"start_frame", "end_frame"}` dicts, and ranks the dictionary for each one.
A segment overlaps several windows, and each window has its own similarity to a
dictionary entry. `pooling` sets how those window scores combine into the
segment's one score for that entry (it does not affect how dictionary clips are
embedded):

| `pooling` | Segment score for an entry |
|-----------|----------------------------|
| `"max"` (default) | The best window's score |
| `"mean"` | The average over the overlapping windows |
| `"softmax_weighted"` | A weighted average where better windows count more (softmax with temperature 0.1) |

```python
result = matcher.gloss_segments(
    "signing.mp4",
    [{"start_frame": 120, "end_frame": 151}, {"start_frame": 160, "end_frame": 190}],
    k=3,
)
for seg in result.segments:
    print(seg.start_ms, seg.end_ms, [g["gloss"] for g in seg.top_glosses])
```

The result is the same `SpottingResult` as SignRep spotting, so `save_json` and
`save_eaf` work as in the [gloss spotting tutorial](similarity.md).

## From the Command Line

`sltk spot` runs SignMatch with `--spotter signmatch`. A `-D` folder can hold
dictionary videos, which are embedded on the fly, or `.npz` files:

```bash
sltk spot signing.mp4 -s segments.json -D dictionary/ --spotter signmatch -k 5 -o glosses.eaf
```

## Lower-Level Access

`SignMatcher` sits on the registered backends, which follow the same pattern as
SignRep's:

```python
from sltk.embedding import get_embedder, get_spotter

embedder = get_embedder("signmatch")
vector = embedder.embed_dictionary("dictionary/HOUSE.mp4")          # (512,), dictionary head
features, _, starts, fps, n = embedder.embed_windows("signing.mp4", stride=16)  # (N, 512)

spotter = get_spotter("signmatch")     # uses the signmatch embedder
result = spotter.spot_from_video("signing.mp4", "segments.json", ["dictionary/"])
```

`embed_video` and `embed_frames` also use the dictionary head, since they embed
an isolated clip, so `SimilaritySearch(get_embedder("signmatch"))` compares
clips the way SignMatch compares dictionary entries.

The embedder's settings are `SignMatchConfig` fields, passed as keyword
arguments to `get_embedder`, `get_spotter` or `SignMatcher.from_videos`:

| Field | Default | Meaning |
|-------|---------|---------|
| `frame_stride` | 1 | Keep every n-th frame of continuous video |
| `batch_size` | 16 | Windows per backbone pass |
| `block_frames` | 1024 | Continuous frames decoded at a time (memory) |
| `amp` | `False` | bf16 autocast on CUDA; SignMatch's numbers are fp32 |
| `trim_dictionary` | `False` | Trim dictionary clips with SignRep |

The frames between windows (default 16) is a per-call `stride`: pass it to `find`,
`gloss_segments`, `embed_windows` or `sltk spot --stride`.

!!! note "Stride"
    The paper's retrieval used a stride of 2 for continuous video. SLTK defaults
    to 16, which is much faster and usually close in practice; lower `stride` for
    finer hit boundaries at a higher cost. Dictionary windows always use a
    stride of 16, whatever `stride` is.

## Citation

```bibtex
@inproceedings{wong2026signmatch,
  title     = {SignMatch: Matching Dictionary Signs to Continuous Sign Language Video},
  author    = {Wong, Ryan and Jang, Youngjoon and Momeni, Liliane and Varol, G{\"u}l and Zisserman, Andrew},
  booktitle = {British Machine Vision Conference (BMVC)},
  year      = {2026}
}
```

SignMatch and its weights are for non-commercial use only, under the
[SignMatch Non-Commercial License](https://github.com/ryanwongsa/signmatch/blob/master/LICENSE),
a copy of which ships with SLTK in `sltk/embedding/signmatch/LICENSE`.
