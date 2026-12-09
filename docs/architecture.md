# Architecture

## Subpackages

| Package | Responsibility |
|---------|----------------|
| `vlt.data` | Core data structures (`PoseSequence`, `Sample`, `Segment`, `SegmentList`), dataset loaders and pose formats |
| `vlt.io` | Reading and writing HDF5, ELAN (`.eaf`), annotation JSON and other formats |
| `vlt.extraction` | Pose extractors (MediaPipe, WiLoR, NLF, TEASER, EHM) behind one registry, plus RTMPose (run directly, not registered) and SMPLFX fitting |
| `vlt.segmentation` | Per-frame sign segmentation from hand features, and conversion to segments, ELAN and JSON |
| `vlt.embedding` | Video and pose embeddings, gloss spotting and retrieval (SignRep, SignMatch, SignSeek) |
| `vlt.indexing` | Index Proposal Network: classify segments as index or lexical |
| `vlt.nms` | Non-manual-signal detection from face parameters (**Experimental**) |
| `vlt.tracking` | Person tracking for multi-person videos (**Experimental**) |
| `vlt.processing` | Pose normalisation and feature computation |
| `vlt.cropping` | Region-of-interest and lip cropping |
| `vlt.metrics` | Translation, production, segmentation and retrieval metrics |
| `vlt.visualization` | Skeleton and mesh overlays on video frames |
| `vlt.weights` | Model-weight download and cache management |
| `vlt.cli` | The `vlt` command-line interface |
| `vlt.utils` | Small shared helpers |

## Structure

- **Registries.** Extractors, segmenters, embedders, spotters, NMS detectors, metrics and index
  detectors are registered by name and created lazily, so `import vlt` does not import torch or load
  models. Each registry has a `register_*` function for adding your own backend.
- **Dependency direction.** The CLI depends on the subsystems, and the subsystems depend on the
  data kernel in `vlt.data.core`. `vlt.data` and `vlt.io` import each other lazily on purpose.
- **Data contracts.** Extractors write the same per-video HDF5 layout, which segmentation, NMS and
  visualization read back. See the extraction tutorial for the schemas.
- **Vendored code.** Third-party model code lives in `vlt/extraction/*_deps/` and a few other
  directories. It keeps its own licence and notices (see
  [THIRD_PARTY_NOTICES.md](https://github.com/cogvis-cvssp/visual-language-toolkit/blob/main/THIRD_PARTY_NOTICES.md))
  and is excluded from linting.

To **add** a new extractor, dataset, metric, pose format, NMS detector, annotation converter,
segmenter, index detector, spotter, visualization drawer, or CLI subcommand, see the
[Extending VLT](extending.md) guide, with a runnable, CPU-only walkthrough in
`notebooks/10_extending_vlt.ipynb`.
