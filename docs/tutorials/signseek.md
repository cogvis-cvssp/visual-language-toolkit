# Sign Retrieval with SignSeek

This tutorial looks up isolated signs in a dictionary of RTMPose clips with
[SignSeek](../api/signseek.md). You give it a folder of RTMPose poses (the dictionary)
and a query clip, and it returns the closest glosses.

SignSeek embeds **one isolated sign per clip**. To gloss a continuous video, cut it into
signs with `vlt segment` first; [section 3](#3-gloss-a-continuous-video) shows how.

## What you need

- **A dictionary folder of RTMPose H5 files**, one sign per file, named
  `GLOSS-<n>_rtmpose.h5` (for example `HOUSE-1_rtmpose.h5`, `HOUSE-2_rtmpose.h5`,
  `TREE-1_rtmpose.h5`). The gloss is the name without the `_rtmpose` suffix and
  numeric id, so these give the glosses `HOUSE` and `TREE`. SignSeek's own naming
  (`LOOK.h5`, `LOOK_2.h5`; `-` inside multi-word glosses) works too; a gloss ending in
  `-<digits>` (`COVID-19`) needs a `stem,gloss` CSV. Files are searched
  recursively.
- **A query pose file**: one sign, in the same format.
- **Poses extracted with `--kpt-thr 0.3`.** SignSeek applies its own 0.3 confidence
  threshold, and VLT's default of 0.5 has already thrown away the joints in between.
  Re-extract if your files used the default; `vlt retrieve` warns when it sees them.

```bash
# only needed for the query clip (and any dictionary clips you extract yourself)
vlt extract rtmpose query.mp4 -o query_rtmpose.h5 --kpt-thr 0.3
```

- **The SignSeek weights and extra:**

```bash
pip install "visual-language-toolkit[signseek]"
export VLT_SIGNSEEK_DIR=/path/to/signseek-agcn-rtm   # folder with config.json + model.safetensors
```

See [Weights](../api/signseek.md#weights) for how the folder is resolved and how to
make it from the released checkpoint.

Throughout this tutorial the dictionary is `dictionary/` and the query is
`query_rtmpose.h5`.

## 1. Look up a clip from the command line

```bash
vlt retrieve query_rtmpose.h5 -D dictionary/ -k 5
```

The first run embeds every dictionary clip, then prints the top 5 glosses as JSON:

```json
[{"query": "query_rtmpose.h5",
  "results": [{"gloss": "HOUSE", "score": 0.83, "stem": "HOUSE-2"}]}]
```

`score` is cosine similarity (higher is closer), and `stem` is the dictionary clip that
matched best. A gloss with several clips scores its best one, so a gloss with many
exemplars is not favoured over one with few. The numbers above are illustrative.

### Reuse the dictionary embeddings

Embedding a large dictionary is the slow part. Save it once with `--store`:

```bash
vlt retrieve query_rtmpose.h5 -D dictionary/ --store dictionary_store.h5
vlt retrieve other_query.h5 -D dictionary_store.h5      # a saved store works as -D
```

With `--store`, later runs reuse a clip's embedding while its file and the weights are
unchanged, and re-embed anything new or changed. The store is rewritten to match the
dictionary folder exactly.

### Many queries

Pass several files or a folder, and write the results to a file:

```bash
vlt retrieve queries/ -D dictionary_store.h5 -o results.json
```

### Custom glosses

If your file names don't follow `GLOSS-<n>`, label the clips with a CSV that has
`stem,gloss` columns:

```csv
stem,gloss
clip_0001,HOUSE
clip_0002,TREE
```

```bash
vlt retrieve query_rtmpose.h5 -D dictionary/ --gloss-csv glosses.csv
```

## 2. The same thing in Python

```python
from vlt.embedding.signseek import SignRetriever

retriever = SignRetriever.from_poses(
    ["dictionary/"],
    store_path="dictionary_store.h5",         # optional; reuse across runs
)
r = retriever.report
print(f"{r.embedded} embedded, {r.reused} reused, {len(r.skipped)} skipped")

for gloss, score, stem in retriever.lookup("query_rtmpose.h5", k=5):
    print(f"{gloss:20s} {score:.3f}  {stem}")
```

`from_poses` loads the SignSeek model once, and raises `ValueError` if two files share a
stem or no clip could be embedded. Files that can't be read are skipped and listed in
`retriever.report.skipped`. To reuse a saved store without the pose files, use
`SignRetriever.from_store("dictionary_store.h5")`. Pass `device=` or `weights_dir=` to
either constructor to configure the model.

`lookup` returns `GlossMatch(gloss, score, stem)` tuples, best first. If the query file is
also in the dictionary it is left out (`exclude_self=False` keeps it), as in the CLI.

### Many queries

```python
results = retriever.lookup_many(["queries/"], k=5)
for path, matches in results.matches.items():
    print(path.name, matches[0].gloss)
print(results.skipped)         # files that could not be read, with the reason
```

### Part of a file

`start` and `end` (inclusive) select a frame range, which is useful when one pose file
holds a sign whose boundaries you already know (for example from an annotation):

```python
retriever.lookup("video_rtmpose.h5", start=120, end=151)
retriever.lookup("video_rtmpose.h5", start=180, end=214)
```

Each call reads the file again. For many ranges of one video, use `gloss_segments`
([section 3](#in-python)), which reads the file once.

### Lower-level pieces

`SignRetriever` wraps `get_embedder("signseek")`, `build_dictionary`, `embed_h5` and
`rank_glosses`, which you can call directly; see the
[API reference](../api/signseek.md#dictionary-and-ranking).

## 3. Gloss a continuous video

SignSeek looks up one sign at a time, so a continuous video is first cut into signs with
`vlt segment`. Each segment is then cut from the video's poses and looked up like a clip.

```bash
vlt extract rtmpose video.mp4 -o video_rtmpose.h5 --kpt-thr 0.3
vlt segment video.mp4 -o video_segments.json              # sign boundaries
vlt retrieve video_rtmpose.h5 -D dictionary_store.h5 \
    --segments video_segments.json -o video_glosses.json --eaf-out video.eaf
```

The output lists the glosses of each segment:

```json
{"query": "video_rtmpose.h5", "person": 0, "fps": 25.0, "frame_offset": 0,
 "segments": [{"start_frame": 120, "end_frame": 151, "start_sec": 4.8, "end_sec": 6.08,
               "results": [{"gloss": "HOUSE", "score": 0.83, "stem": "HOUSE-2"}]}],
 "skipped": [{"start_frame": 300, "end_frame": 302, "reason": "fewer than 4 confident body keypoints"}]}
```

`--eaf-out` adds two tiers to an ELAN file: **Gloss** with each segment's best gloss, and
**Gloss candidates** with the top `-k` glosses and their scores. If the file exists (for
example the one written by `vlt segment -f elan`) it is updated in place, and a later run
replaces these tiers instead of adding more.

Frames in the segments file count from where `vlt segment` started (`--start`), and
`vlt retrieve` lines them up with the pose file. A segment that can't be looked up is
skipped and listed under `skipped`, not fatal. Reasons include ending before it starts,
lying outside the pose file, or having too few body keypoints.

**Several people.** If the segments file has segments for several people, choose whose
with `--segments-person`. Those ids come from `vlt segment`'s tracking, and the RTMPose
file numbers its people separately, so also choose the matching pose slot with `--person`
(by default the slot with the most valid frames).

### In Python

```python
from vlt.embedding.signseek import SignRetriever
from vlt.segmentation import read_segments_json

retriever = SignRetriever.from_store("dictionary_store.h5")
segments = read_segments_json("video_segments.json")   # spans, fps, frame offset

glosses = retriever.gloss_segments("video_rtmpose.h5", segments, k=5)
for seg in glosses.segments:
    best = seg.matches[0]
    print(seg.start_frame, seg.end_frame, best.gloss, f"{best.score:.2f}")

glosses.save_json("video_glosses.json")      # the same JSON as the CLI
glosses.save_eaf("video.eaf")                # the Gloss and Gloss candidates tiers
```

`read_segments_json` takes `video_key=` and `person_id=` for files with several videos or
people. Segments can also come from anywhere else as inclusive `(start, end)` frame pairs:

```python
glosses = retriever.gloss_segments("video_rtmpose.h5", [(120, 151), (180, 214)], fps=25.0)
```

Pass `frame_offset=` when those frames don't count from the start of the pose file,
`person=` to choose the pose slot, and `min_frames=` to skip very short segments. A
`PoseClips` you have already read can be passed instead of the path.

## 4. Things that affect results

- **One sign per clip.** A clip that holds several signs, or cuts one in half, will match
  poorly. Clips over 256 frames are subsampled to 256 evenly spaced frames. For a
  continuous video, glosses are only as good as the segment boundaries.
- **Same extraction settings everywhere.** Use `--kpt-thr 0.3` for the dictionary and
  the query, not a mix.
- **Several people in the file.** One person is embedded: by default the one with the most
  valid frames. Use `--person` (CLI) or `person=` (Python) to choose another for a query.
  Dictionary files always use their default person.
- **Coordinates in pixels.** Poses normalised to `[0, 1]` per axis are distorted unless the
  file records its resolution; see [Input poses](../api/signseek.md#input-poses).
- **Batching.** `-b/--batch-size` only groups clips of identical length, because padding
  changes the embedding. The default of 1 is the reference setting.
- **Scores need calibrating on your data.** Every query returns its nearest glosses,
  including for signs that aren't in the dictionary. If you need to reject unknown signs,
  choose a score threshold, or a margin over the second-best gloss, by testing on your own
  dictionary.

## Next steps

- [SignSeek API reference](../api/signseek.md): input requirements, weights, preprocessing,
  and retrieval metrics.
- [CLI reference: retrieve](../api/cli.md#retrieve): all options.
- [Pose Extraction](extraction.md): producing the RTMPose files.
