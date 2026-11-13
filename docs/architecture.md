# Architecture

The canonical architecture reference for VLT lives at the repository root in
[`ARCHITECTURE.md`](https://github.com/cogvis-cvssp/visual-language-toolkit/blob/main/ARCHITECTURE.md).
It is the single source of truth and covers:

- **Subpackage map** — what each `vlt.*` subsystem is responsible for.
- **Dependency direction** — `cli → subsystems → data.core` (the kernel), and the
  deliberate lazy-import relationship between `vlt.data` and `vlt.io`.
- **Core data contracts** — the shapes and invariants of `PoseSequence`,
  `Segment`, `SegmentList`, and `Sample`, plus the WiLoR / NLF / TEASER H5
  schemas.
- **Vendoring layout** — where third-party model code lives
  (`vlt/extraction/*_deps/`) and why it is excluded from linting.
- **"Where things live"** — a quick lookup table for common tasks.

To **add** a new extractor, dataset, metric, pose format, NMS detector,
annotation converter, segmenter, index detector, spotter, visualization drawer, or CLI
subcommand, see the [Extending VLT](extending.md) guide — with a runnable,
CPU-only walkthrough in `notebooks/10_extending_vlt.ipynb`.
