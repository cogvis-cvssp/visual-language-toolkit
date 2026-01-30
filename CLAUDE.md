# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Build & Development Commands

```bash
# Install (editable)
pip install -e .                    # Core only
pip install -e ".[dev]"             # With dev tools
pip install -e ".[all]"             # All optional deps

# Testing
pytest                              # Run all tests with coverage
pytest tests/test_file.py -v        # Run specific test file
pytest tests/test_file.py::TestClass::test_method -v  # Single test

# Linting & Formatting
black vltk tests                    # Format (100-char lines)
ruff check vltk tests               # Lint
mypy vltk                           # Type check

# Dev server (API + frontend)
./scripts/run_dev.sh                # Starts FastAPI :8000 + Vite :5173
```

## Architecture Overview

**VLTK** is a sign language research toolkit providing unified data loading, pose extraction, analysis, and ELAN annotation integration. It is composed of two components with different users in mind. The vltk is a set of reusable code functions that can be used by machine learning researchers for loading datasets, exploring features, and evaluating models easily. Each component is designed such that it can be imported and used in isolation - or these components can be chained together for specific tasks. The other side of the toolkit is a frontend designed for people who want to explore the data and extract features but may not have experience directly with python. The key thing is that all the functions available to the programmers should also be available in the front end. As we continue to develop new models, extraction techniques, and datasets - it should be easy to add them in to the tool and frontend. 

### Core Data Model

The canonical pose format is `PoseSequence` with shape `(T, N, C)` - frames × keypoints × coordinates. Related structures:
- `Segment`: Temporal annotation (start, end, label, tier, confidence)
- `SegmentList`: Collection with tier management
- `Sample`: Complete dataset sample (poses + annotations)

### Module Structure

| Module | Purpose |
|--------|---------|
| `vltk/data/` | Core structures: PoseSequence, Segment, Sample, format converters |
| `vltk/data/datasets/` | 11 dataset loaders (WLASL, How2Sign, BOBSL, BSLCP, Phoenix, etc.) with common base class |
| `vltk/extraction/` | Pose extractors: MediaPipe, WiLoR (MANO hands), NLF (SMPL-X body) |
| `vltk/processing/` | Normalization (shoulder/hip/wrist-centered), feature extraction |
| `vltk/analysis/` | Clustering, linguistic analysis, dataset statistics |
| `vltk/io/` | ELAN (.eaf) and HDF5 I/O |
| `vltk/metrics/` | Translation (BLEU, WER, BLEURT, LLM METRICS) and segmentation metrics |
| `vltk/api/` | FastAPI REST API |
| `vltk/cli/` | Click-based CLI |

### Key Patterns

- **Lazy imports**: Heavy dependencies (torch, mediapipe, sklearn) are imported lazily to keep core fast
- **Extraction pattern**: Each extractor has a `Config` dataclass + `extract_*()` convenience functions
- **Dataset pattern**: All loaders inherit from a common base class with filtering and statistics methods
- **Type hints**: Used throughout with `TYPE_CHECKING` guards for optional deps
- Ensure all features are tested fully and all tests pass when adding new features. 

### Data Paths (Research Network)

```
Features:  /vol/research/SignFeaturePool/features2/{dataset}/{wilor,smpl}/
Videos:  /vol/research/datasets/{singlevideo,multiview,mixedmode}/{dataset}/
Annotation files and transcripts can be found in /vol/research/datasets/{singlevideo,multiview,mixedmode}/{dataset}/ the annotations could be json, csv, or elan format
```

## CLI Reference

```bash
vltk convert <in> <out> --from <fmt> --to <fmt>   # Format conversion
vltk evaluate <preds> <refs> --task translation   # Metrics
vltk to-elan <input.json> --output <out.eaf>      # Export to ELAN
vltk from-elan <input.eaf> --output <out.json>    # Import from ELAN
vltk info <file.h5|file.eaf>                      # File info
```

## Instructions and workflow

You can edit anything except dataset paths. Datasets cannot be moved or edited. 
You should commit changes everytime you have finished a feature and it passes all tests. 
You are an expert in UI, UX, engineering, machine learning, data processing, sign language linguistics. 
You should run planning for initial stages, once we are agreed on a plan you will launch multiple agents to get the work done. 
One agent should be the critic - challenging design choices and finding problems with the code. The critic generates reports and the other agents action the items.  