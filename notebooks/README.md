# VLTK Notebooks

Interactive tutorials for the Visual Language Toolkit.

## Notebooks

### Getting Started
| Notebook | Description |
|----------|-------------|
| [01_getting_started.ipynb](01_getting_started.ipynb) | Core data structures, basic usage |
| [02_datasets.ipynb](02_datasets.ipynb) | Loading BSLCP, BOBSL, ASLDict datasets |
| [03_pose_processing.ipynb](03_pose_processing.ipynb) | Normalization, velocity, clustering |
| [04_glossing.ipynb](04_glossing.ipynb) | Vocabulary management, gloss encoding |

### Pose Extraction
| Notebook | Description |
|----------|-------------|
| [05_extraction_overview.ipynb](05_extraction_overview.ipynb) | Overview of all extraction methods |
| [06_mediapipe_extraction.ipynb](06_mediapipe_extraction.ipynb) | MediaPipe body/hand extraction |
| [07_wilor_mano_extraction.ipynb](07_wilor_mano_extraction.ipynb) | WiLoR and MANO hand poses |
| [08_nlf_smplx_extraction.ipynb](08_nlf_smplx_extraction.ipynb) | NLF and SMPLX full body poses |
| [09_feature_viewer.ipynb](09_feature_viewer.ipynb) | Viewing all extracted features |

## Prerequisites

```bash
pip install -e ..
pip install jupyter matplotlib
```

For pose features with LZ4 compression:
```bash
pip install hdf5plugin
```

For MediaPipe extraction:
```bash
pip install mediapipe
```

## Running

```bash
cd notebooks
jupyter notebook
```

## Data Paths

The notebooks assume access to:
- BSLCP: `/vol/research/datasets/multiview/BSLCP`
- BOBSL: `/vol/research/datasets/mixedmode/BOBSL/bobsl-v1-release`
- ASLDict: `/vol/research/datasets/singlevideo/asldict`
- Features: `/vol/research/SignFeaturePool/features2/BSLCP2`

Modify paths as needed for your environment.

## Extraction Methods

| Method | Output | GPU Required | Best For |
|--------|--------|--------------|----------|
| MediaPipe | Body + Hands | No | Quick prototyping |
| WiLoR | MANO hands | Yes | High-quality hands |
| NLF | SMPLX body | Yes | Full body + hands |
