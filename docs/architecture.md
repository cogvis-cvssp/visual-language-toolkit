# Architecture

The canonical architecture reference for SLTK lives at the repository root in
[`ARCHITECTURE.md`](https://github.com/ed-fish/Sign-Language-Toolkit/blob/main/ARCHITECTURE.md).
It is the single source of truth and covers:

- **Subpackage map** — what each `sltk.*` subsystem is responsible for.
- **Dependency direction** — `cli → subsystems → data.core` (the kernel), and the
  deliberate lazy-import relationship between `sltk.data` and `sltk.io`.
- **Core data contracts** — the shapes and invariants of `PoseSequence`,
  `Segment`, `SegmentList`, and `Sample`, plus the WiLoR / NLF / TEASER H5
  schemas.
- **Vendoring layout** — where third-party model code lives
  (`sltk/extraction/*_deps/`) and why it is excluded from linting.
- **"Where things live"** — a quick lookup table for common tasks.

To **add** a new extractor, dataset, metric, pose format, NMS detector,
annotation converter, segmenter, index detector, spotter, visualization drawer, or CLI
subcommand, see the [Extending SLTK](extending.md) guide — with a runnable,
CPU-only walkthrough in `notebooks/10_extending_sltk.ipynb`.
