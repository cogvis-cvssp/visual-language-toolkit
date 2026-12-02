# Matching Signs to a Dictionary

VLT has three models that match signing to a dictionary of known signs: **SignRep**,
**SignMatch** and **SignSeek**. They answer two questions:

| Task | You have | You get | Command |
|------|----------|---------|---------|
| **Lookup** | One isolated sign clip | The closest dictionary glosses | `vlt retrieve` (SignSeek), `SignMatcher.lookup` (SignMatch) |
| **Spotting** | A continuous recording plus its segments (from `vlt segment`) | The closest glosses for each segment | `vlt spot` (SignRep, SignMatch), `vlt retrieve --segments` (SignSeek) |

## Which model, which input

| | SignRep | SignMatch | SignSeek |
|---|---|---|---|
| Input | RGB video | RGB video | RTMPose keypoints (H5) |
| How it matches | Sliding windows over the video, pooled per segment | Dictionary clips against sliding windows over the video | One vector per isolated pose clip; each segment is cut out and embedded as a clip |
| Embedding size | 768 | 512 | 128 |
| Dictionary | Videos, `.npz` folders or `.pt` files | Videos or `.npz` folders | Pose H5 files, or a saved store (`--store`) |
| Spotting command | `vlt spot --spotter signrep` (default) | `vlt spot --spotter signmatch` | `vlt retrieve --segments` |
| Lookup of an isolated clip | Python only | `SignMatcher.lookup` | `vlt retrieve` |
| Find a sign in unsegmented video | No | `SignMatcher.find` | No |
| Extra install | none | none | `[signseek]` |

SignSeek is the only model that reads poses, so it cannot be driven through
`get_spotter`, which expects a video embedder. It does not need to be: a spotter
exists to turn a long video into per-segment features, and SignSeek already works on
clips. Cut each segment out of the pose file and rank it, which is what
`vlt retrieve --segments` does.

SignRep and SignMatch are chosen with `vlt spot --spotter`. Which model is best for
your data is not something VLT decides for you: SignMatch's checkpoint was trained
for dictionary-to-video matching, SignSeek's for isolated-sign retrieval from poses,
and none of the three is benchmarked against the others here.

## Routes

### Spotting in RGB video (SignRep or SignMatch)

```bash
vlt segment video.mp4 -f json -o video_segments.json   # extracts WiLoR hand features first
vlt spot video.mp4 -s video_segments.json -D dictionary_videos/ -o video.eaf
vlt spot video.mp4 -s video_segments.json -D dictionary_videos/ --spotter signmatch
```

### Spotting from poses (SignSeek)

This route needs two extractions, because segmentation uses WiLoR hand features and
SignSeek uses RTMPose:

```bash
vlt segment video.mp4 -f json -o video_segments.json   # WiLoR, for the boundaries
vlt extract rtmpose video.mp4 -o video_rtmpose.h5 --kpt-thr 0.3
vlt retrieve video_rtmpose.h5 -D dict_poses/ --store dict.h5 \
    -s video_segments.json --eaf-out video.eaf
```

### Looking up an isolated clip

```bash
vlt extract rtmpose clip.mp4 -o clip_rtmpose.h5 --kpt-thr 0.3
vlt retrieve clip_rtmpose.h5 -D dict_poses/ -k 5
```

```python
from vlt.embedding.signmatch import SignMatcher      # RGB video
from vlt.embedding.signseek import SignRetriever     # RTMPose H5

SignMatcher.from_videos(["dictionary/"]).lookup("clip.mp4", k=5)
SignRetriever.from_poses(["dict_poses/"]).lookup("clip_rtmpose.h5", k=5)
```

## Errors that point you to the other command

* `vlt spot` given an `.h5` file, or `get_spotter("signseek")`, tells you to use
  `vlt retrieve --segments`.
* `vlt retrieve` given a video tells you to run `vlt extract rtmpose` first, or to
  use `vlt spot` for SignRep and SignMatch.

## Results differ between the commands

The two commands were built separately and keep their own output:

| | `vlt spot` | `vlt retrieve` |
|---|---|---|
| Output | ELAN file with Rank-k and Score-k tiers | JSON on stdout, plus `--eaf-out` with Gloss and Gloss candidates tiers |
| Ranking | Per dictionary entry (SignMatch keeps every clip of a gloss) | Per gloss, scored by its best clip |
| Result keys | `similarity`, `dict_file` | `score`, `stem` |
| Gloss from file name | Trailing `-<digits>` removed | Trailing `-<digits>` or `_<digits>` removed, or a `--gloss-csv` |

## Licences

SignMatch carries its own non-commercial licence
([`vlt/embedding/signmatch/LICENSE`](https://github.com/cogvis-cvssp/visual-language-toolkit/blob/main/vlt/embedding/signmatch/LICENSE)).
SignSeek is released with the toolkit under the PolyForm Noncommercial License 1.0.0.
See `THIRD_PARTY_NOTICES.md` for everything bundled.

See also: [Gloss Spotting](../tutorials/similarity.md),
[SignMatch](../tutorials/signmatch.md), [SignSeek](../tutorials/signseek.md) and the
[CLI reference](../api/cli.md).
