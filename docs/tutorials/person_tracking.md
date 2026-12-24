# Person Tracking

This tutorial covers working with multi-person videos: assigning stable person IDs and keeping only one signer's WiLoR hands. This is useful when other people are in frame and WiLoR also detects their hands (or detects extra hands), which would otherwise confuse segmentation and other hand-based processing.

!!! warning "Experimental"
    `vlt.tracking` is experimental and may change or break between releases. Its functions emit an `ExperimentalWarning` when called.

## How It Works

```
NLF H5 (body detections)
    │
    └─ track_persons ──► left-to-right person IDs (person 0 = leftmost)

WiLoR H5 (hand detections) + tracked persons
    │
    └─ match_wilor_hands ──► person ID for every hand, -1 if unmatched
```

1. **`track_persons`** finds the people in the NLF output. Each persistent body detection becomes a track, numbered left to right by its mean horizontal position, so person 0 is the leftmost person. Detections present in fewer than 5% of frames (`min_presence`) are discarded as noise.
2. **`match_wilor_hands`** assigns each WiLoR hand to the tracked person it belongs to. It checks whether the hand lies within that person's NLF 2D keypoints for the matching side (left or right), and falls back to the person's body box. Each person can own at most one left and one right hand per frame, so extra detections are not attributed to the same person. If a hand lies within more than one person's region, it goes to the person whose region centre is nearest.
3. **`write_person_ids`** (optional) saves the IDs into the H5 file so downstream tools, such as segmentation, can reuse them without re-running tracking.

## Prerequisites

You need NLF and WiLoR H5 files for the same video:

```bash
pip install "visual-language-toolkit[nlf,wilor]"
```

```bash
vlt extract nlf video.mp4 -o video_nlf.h5
vlt extract wilor video.mp4 -o video_wilor.h5
```

## Quick Start

This example extracts both files, tracks the people, picks the signer, and prints how many hands per frame remain:

```python
from pathlib import Path

import torch

from vlt.extraction.base import get_video_info
from vlt.extraction.registry import get_extractor
from vlt.io.detections import load_detections
from vlt.tracking import match_wilor_hands, track_persons, write_person_ids

video = Path("video.mp4")
nlf_h5 = video.with_name(f"{video.stem}_nlf.h5")
wilor_h5 = video.with_name(f"{video.stem}_wilor.h5")
device = "cuda:0" if torch.cuda.is_available() else "cpu"


def extract(backend: str, out: Path) -> None:
    extractor_cls, config_cls = get_extractor(backend)
    with extractor_cls(config_cls(device=device)) as ext:
        ext.load_model()
        ext.extract_from_video(video, out)


# 1. Extract body (NLF) and hands (WiLoR)
extract("nlf", nlf_h5)
extract("wilor", wilor_h5)

# 2. Track the people in the NLF output, then assign each WiLoR hand to a person
info = get_video_info(video)
nlf, wilor = load_detections(nlf_h5), load_detections(wilor_h5)
tracking = track_persons(nlf, frame_width=info["width"], frame_height=info["height"])
person_id = match_wilor_hands(wilor, nlf, tracking)  # (T, D) int32; -1 = unmatched

# 3. Choose the signer: here, the person with the most hand detections
signer = max(
    tracking.tracks,
    key=lambda t: (wilor.valid & (person_id == t.person_id)).sum(),
).person_id
keep = wilor.valid & (person_id == signer)  # (T, D) bool mask of the signer's hands

print(f"{tracking.num_persons} people found, signer = person {signer}")
print(f"hands/frame: before {wilor.valid.sum(1).mean():.2f}, after {keep.sum(1).mean():.2f}")

# 4. Save the person IDs into the WiLoR H5 so downstream tools can use them
write_person_ids(wilor_h5, person_id, primary_person_id=signer)
```

On a two-person clip where a second person walks into frame, this takes the hand detections from 3.03 per frame to 2.00 per frame, the signer's two hands.

`wilor.valid` and `keep` have the same `(T, D)` shape as the detection arrays. To read the signer's hand keypoints, index with the mask:

```python
for t in range(wilor.num_frames):
    for d in keep[t].nonzero()[0]:
        side = "left" if wilor.handedness[t, d] == 0 else "right"
        joints = wilor.keypoints_3d[t, d]   # (21, 3)
```

## Choosing the Signer

`track_persons` marks one person as *primary* (`select_primary=True`, the default): the person whose centre is closest to the frame centre. `tracking.primary_person_id` holds their ID.

That works well for a single signer filmed face-on, but in multi-person footage the person nearest the centre is not always the signer. Pick the signer to suit your data:

```python
# The person with the most hand detections (used in the example above)
signer = max(
    tracking.tracks,
    key=lambda t: (wilor.valid & (person_id == t.person_id)).sum(),
).person_id

# The person visible in the most frames
signer = max(tracking.tracks, key=lambda t: t.presence_rate).person_id

# A fixed position: the leftmost person
signer = 0
```

If you pick the signer yourself, pass `select_primary=False` to `track_persons`, and pass your choice as `primary_person_id` when you call `write_person_ids`.

Each `PersonTrack` has:

| Field | Meaning |
|-------|---------|
| `person_id` | 0 = leftmost person, 1 = next, and so on |
| `slot_idx` | Index into the NLF detection axis (`D`) |
| `avg_x_center`, `avg_y_center` | Mean body-centre position in pixels |
| `presence_rate` | Fraction of frames with a valid detection |
| `is_primary` | `True` for the person closest to the frame centre |

## Reading the Results

`match_wilor_hands` returns a `(T, D)` int32 array aligned with the WiLoR detection arrays:

| Value | Meaning |
|-------|---------|
| `0`, `1`, … | The hand belongs to this person |
| `-1` | Not matched to any tracked person, or not a valid detection |

Hands are matched using the NLF body detections, so a hand in a frame where NLF found no body cannot be matched and comes back as `-1`. Check how many valid hands are unmatched before relying on the filter:

```python
unmatched = (wilor.valid & (person_id == -1)).sum()
print(f"{unmatched} of {wilor.valid.sum()} hands unmatched")
```

## Reusing Saved IDs

`write_person_ids` stores a `person_id` dataset in the H5 file, plus a `primary_person_id` attribute. Reading the file back restores them:

```python
wilor = load_detections("video_wilor.h5")
wilor.person_id                                # (T, D) int32
signer_hands = wilor.valid & (wilor.person_id == 0)
```

Segmenting a WiLoR file that has saved IDs uses them as they are. With `select_primary=True`, the segmenter keeps only the hands of `primary_person_id`, even when an NLF file is also found.

Hands tagged `-1` are never used. If `primary_person_id` has no matched hands, the signer's features are zero rather than another person's hands. Segmenting an untagged WiLoR file with an NLF file runs `match_wilor_hands` itself, so it keeps the same hands as a tagged file. Without either, the segmenter uses the first hand of each side in every frame, and it logs a warning when more than 1% of frames have more than two hands.

The CLI does this for you. `vlt pipeline` tracks people after extraction and writes IDs into both the NLF and WiLoR files. Pass `--no-select-primary` to get one result per person rather than only the primary signer:

```bash
vlt pipeline video.mp4
vlt pipeline video.mp4 --no-select-primary    # multi-person output
```

`vlt segment` has the same flag. For classifying signs in a multi-person recording, see [Multi-person recordings](indexing.md#multi-person-recordings).

## Limitations

- `track_persons` averages each NLF detection slot over the whole video and does not match people from frame to frame. NLF orders the people in each frame by detector confidence, so if two people are detected with similar confidence, they can swap slots between frames and their positions and hands get mixed. When one person is clearly more visible, such as a partner who is mostly out of frame, the order stays stable.
- People who swap places during the video are mixed up for the same reason.

## Next Steps

- [Pose extraction](extraction.md) — producing the NLF and WiLoR H5 files
- [Sign segmentation](segmentation.md) — segmenting a tracked signer
- [Index detection](indexing.md#multi-person-recordings) — choosing a signer with `--person-id`
- [I/O reference](../api/io.md) — the `person_id` dataset in detection H5 files
