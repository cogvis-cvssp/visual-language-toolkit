# Phase 0: Existing Codebase Analysis

This document summarizes findings from exploring existing codebases to inform the VLTK architecture design.

---

## Executive Summary

Seven existing projects provide the foundation for VLTK:

| Project | Purpose | Key Reusable Components |
|---------|---------|------------------------|
| **SignRep** | Feature extraction (Hiera MAE) | HDF5 storage patterns, 768-dim representations |
| **ik_solver** | 2D→3D pose uplift | MediaPipe processing, forward kinematics, skeleton classes |
| **signmunculusisambard** | MANO/SMPL-X extraction | H5 format spec, frame_idx sparse indexing, WiLoR/NLF processors |
| **auto-segmenter** | Automatic segmentation | Docker pipeline, segment boundary detection |
| **signdata** | Data loading framework | LMDB builder, rotation converters, augmentations, DataConfig |
| **sign-spotter** | Sign spotting (I3D) | Sliding window processing, vocabulary handling |
| **spotdict** | Clustering/comparison | k-NN with cosine, PCA, t-SNE, word embeddings |

---

## 1. SignRep (`/home/ef0036/Projects/SignRep`)

### Purpose
Extracts self-supervised video representations using a hierarchical vision transformer (Hiera MAE backbone).

### Key Files
- `extract_all.py` - Main extraction script (386 lines)
- `models/final_models/FINAL_hiera_latent_model_head_v25_active.py` - Model definition
- `models/head_models/dict_head_v6_FINAL_thoughtful.py` - Multi-task projection head
- `augmentation/video/base_video_aug.py` - Video transforms

### Data Format (HDF5)
```
output.h5
├── @segment_length: 16
├── @model_checkpoint: "path/to/ckpt.pt"
├── /glosses/{gloss_key}/
│   ├── features: (768,) float32
│   ├── latent: (768,) float32
│   └── @source_file: "video.mp4"
└── /continuous/{video_id}/segment_{start}_{end}/
    ├── features: (768,) float32
    ├── latent: (768,) float32
    └── @start_frame, @end_frame, @feature_start_frame, @feature_end_frame
```

### Key Patterns
- **Segment handling**: Short segments padded with last frame, long segments use center window
- **Feature dimensions**: 768-dim features and latents from backbone
- **Multi-task outputs**: Pose, angles, distances predictions for supervision

### Dependencies
torch, torchvision, numpy, opencv-python, h5py, tqdm, albumentations

### Reusable for VLTK
- HDF5 storage patterns for video features
- Center-frame extraction strategy
- Video transformation pipeline (albumentations-based)

---

## 2. ik_solver (`/home/ef0036/Projects/ik_solver`)

### Purpose
2D to 3D pose reconstruction combining MediaPipe detection with neural network uplift and inverse kinematics optimization.

### Key Files
- `uplift_release.py` - Neural network 2D→3D uplift
- `ik_solver.py` - Inverse kinematics optimization (SolverIK class)
- `forward_kinematics.py` - FK engine
- `skeleton.py` - Skeleton definitions (HumanSkeleton, BodyMediaPipeSkeletonForSignLanguageSpine, HandSkeletonNew)
- `process_sequences.py` - MediaPipe JSON processing
- `models/mlp_body.ckpt`, `models/mlp_hand.ckpt` - Pre-trained uplift models

### Pipeline
```
Video → MediaPipe Holistic → JSON (tar.xz)
  → processMediapipe() → 2D poses + weights
  → MLP Uplift → 3D angles + offsets
  → Forward Kinematics → 3D poses
  → (Optional) IK Optimization → Refined poses
```

### Key Classes
```python
class HumanSkeleton:  # ~61 nodes (body + hands)
    roots: List[Joint]
    num_nodes, num_offsets, getNumberOfAngles()
    angles_constraints, offsets_constraints
    getConnections()  # For visualization

class SolverIK:
    optimizeSkeleton(poses_3d, poses_2d, P, skeleton, ...)
    # Supports: IS_3D, IS_REPROJ, IS_COMBINED modes
    # Losses: 3D, reprojection, temporal, intersection
```

### Rotation Convention
- **ZXY Euler angles**: R = Rz @ Rx @ Ry
- Consistent throughout pipeline

### Reusable for VLTK
- Skeleton class hierarchy (body, hands, composite)
- Forward kinematics engine
- MediaPipe processing utilities
- IK optimization for pose refinement

---

## 3. signmunculusisambard (`/home/ef0036/Projects/signmunculusisambard`)

### Purpose
GPU-optimized extraction of SMPL-X body poses (NLF) and MANO hand poses (WiLoR) from sign language videos.

### Key Files
- `Wilor_SIF/wilor_processor.py` - MANO hand extraction (671 lines)
- `NLF_SIF/nlf_processor.py` - SMPL-X body extraction
- `Wilor_SIF/utils.py`, `NLF_SIF/utils.py` - Utility functions
- `docs/h5_feature_guide_v2.ipynb` - **CRITICAL** format documentation

### H5 Format Specification

**WiLoR (MANO hands):**
```
video_wilor.h5
├── METADATA: video_name, fps, num_frames, resolution, focal_length=5000, img_size=256
├── frame_idx: (num_frames, 2) int32  ← SPARSE LOOKUP TABLE
├── img_idx: (N,) int32
├── right: (N,) bool  ← handedness
├── bboxes: (N, 4) float16
├── cam: (N, 3) float16  ← weak-perspective
├── kpts_2d: (N, 21, 2) float16
├── kpts_3d: (N, 21, 3) float16
└── mano/
    ├── global_orient: (N, 1, 3, 3) float16  ← ROTATION MATRICES
    ├── hand_pose: (N, 15, 3, 3) float16     ← ROTATION MATRICES
    └── betas: (N, 10) float16
```

**NLF (SMPL-X body):**
```
video_nlf.h5
├── METADATA: video_name, fps, num_frames, resolution, fov=55.0
├── frame_idx: (num_frames, 2) int32
├── img_idx: (N,) int32
├── boxes: (N, 5) float32
├── joints2d: (N, 55, 2) float32
├── joints3d: (N, 55, 3) float32
├── joint_uncertainties: (N, 55) float32
└── smplx/
    ├── global_orient: (N, 3) float32      ← AXIS-ANGLE
    ├── body_pose: (N, 63) float32         ← AXIS-ANGLE (21 joints × 3)
    ├── betas: (N, 10) float32
    ├── trans: (N, 3) float32
    ├── left_hand_pose: (N, 45) float32    ← AXIS-ANGLE
    ├── right_hand_pose: (N, 45) float32   ← AXIS-ANGLE
    ├── jaw_pose: (N, 3) float32
    ├── leye_pose: (N, 3) float32
    └── reye_pose: (N, 3) float32
```

### Critical: frame_idx Sparse Indexing
```python
frame_idx[frame_num] = [start_idx, count]
# start_idx: First detection index in flat arrays
# count: Number of detections for this frame
# If start_idx == -1 or count == 0: NO detections

# Usage:
start, count = frame_idx[frame]
if start >= 0 and count > 0:
    detections = kpts_2d[start:start+count]
```

### Rotation Format Difference (CRITICAL)
| Model | Parameter | Format |
|-------|-----------|--------|
| NLF (SMPL-X) | all poses | Axis-angle (3D) |
| WiLoR (MANO) | all poses | Rotation matrices (3×3) |

### Reusable for VLTK
- H5 format specification (canonical for VLTK)
- frame_idx sparse indexing system
- WiLoR/NLF processor wrappers
- Visualization utilities

---

## 4. auto-segmenter (`/home/ef0036/Projects/auto-segmenter`)

### Purpose
Automatically segment continuous sign language videos using Uplift skeleton and HaMeR features.

### Key Files
- `auto_segment.py` - Main orchestration script
- Docker images: `edwardfish/uplift`, `edwardfish/hamer`, `edwardfish/segmenter`

### Pipeline Architecture
```
1_input_videos/ → [Docker: uplift] → 2_uplift_skeletons/*.pt
                → [Docker: hamer]  → 3_hamer_features/*.lzma
                                   ↓
                     [Docker: segmenter]
                                   ↓
                     4_segmentation_output/all_predictions.pt
                                   ↓
                     [Local: split_and_report]
                                   ↓
                     5_segmented_videos/{video}/segment_NNN.mp4
                     6_final_report/report.json
```

### Segmentation Output Format
```python
predictions = torch.load("all_predictions.pt")
# {video_key: tensor([0, 0, 1, 1, 2, 2, 0, ...])}
# Classes: 0=background, 1=sign, 2=sign
```

### Post-Processing Logic
1. Find frames with class 1 or 2 (active)
2. Group into contiguous active blocks
3. Split at midpoints between blocks
4. Export video segments + JSON report

### Report Format
```json
{
  "original_video_id": "video_name",
  "segment_id": 1,
  "segment_path": "5_segmented_videos/video_name/segment_001.mp4",
  "start_frame": 0,
  "end_frame": 48,
  "start_timestamp": "00:00:00.000",
  "end_timestamp": "00:00:01.600"
}
```

### Reusable for VLTK
- Segmentation output format
- Segment boundary detection algorithm
- JSON report structure for ELAN export

---

## 5. signdata (`/home/ef0036/Projects/signdata`)

### Purpose
High-performance data loading framework for sign language pose features with LMDB storage.

### Key Files
- `dataset/config.py` - DataConfig dataclass (487 lines)
- `dataset/dataloader.py` - SignLanguageDataset (1,334 lines)
- `database/builder.py` - LMDBBuilder (400+ lines)
- `database/reader.py` - LMDBReader (200+ lines)
- `database/rotations.py` - Rotation converters (200+ lines)
- `augmentations/pose_augmentor.py` - Augmentation pipeline (252 lines)

### DataConfig Highlights
```python
@dataclass
class DataConfig:
    # Data sources
    lmdb_path: str
    csv_path: Optional[str]  # Text annotations

    # Feature selection (55+ options)
    include_smpl_joints2d: bool = True
    include_wilor_right_kpts2d: bool = True
    # ...

    # Rotation format: "axis_angle" | "rotation_6d" | "rotation_matrix"
    rotation_format: str = "rotation_6d"

    # Position normalization: "pixel" | "resolution" | "body_relative" | "bbox"
    position_normalization: str = "resolution"

    # Sampling: "fixed" | "random" | "full"
    sampling_mode: str = "random"

    # Augmentation
    augment: bool = True
    temporal_shift: bool = True
    temporal_scale: bool = True
    rotation_noise: bool = True
    # ...

    # Factory methods
    @classmethod
    def for_training(cls, lmdb_path, **kwargs): ...
    @classmethod
    def for_evaluation(cls, lmdb_path, **kwargs): ...
```

### Rotation Conversion System
```python
# Supported formats:
# - axis_angle: [3] - native SMPL-X, compact but discontinuous at π
# - rotation_matrix: [3, 3] - native WiLoR, interpretable
# - rotation_6d: [6] - first two columns of rotation matrix (continuous, recommended for NNs)

class RotationConverter:
    def from_axis_angle(self, aa): ...
    def from_matrix(self, mat): ...
    # Uses Gram-Schmidt orthogonalization for 6D→matrix
```

### Signer Selection Strategies
- `"center"`: Closest to frame center
- `"largest"`: Largest bounding box
- `"smallest"`: Smallest bounding box
- `"all"`: All signers (left-to-right)
- `"primary"`: Most consistently detected

### Augmentation Pipeline
1. **Temporal shift**: ±5 frames, circular/padding
2. **Temporal scale**: 0.8-1.2x speed
3. **Spatial scale**: 0.9-1.1x 2D positions
4. **Rotation noise**: Gaussian std=0.02, re-orthogonalizes 6D
5. **Mirror**: Left/right flip (use carefully for sign language)

### LMDB Entry Structure
```python
{
    'video_id': str,
    'segment_id': int,
    'dataset': str,
    'sign_language': str,
    'fps': float,
    'text': str,
    'smpl': {
        'frame_to_detection': [(local_frame, det_start, det_count), ...],
        'joints2d': ndarray,
        'body_pose': ndarray,  # In configured rotation format
        # ...
    },
    'wilor': {
        'frame_to_detection': [...],
        'right': ndarray,  # Handedness
        'kpts_2d': ndarray,
        'hand_pose': ndarray,
        # ...
    }
}
```

### Reusable for VLTK
- **DataConfig pattern** - Comprehensive, validated configuration
- **Rotation conversion utilities** - axis-angle ↔ matrix ↔ 6D
- **LMDB builder/reader** - Efficient storage with msgpack
- **Augmentation pipeline** - Pose-aware augmentations
- **Signer selection logic** - Multi-person handling
- **Collate function** - Variable-length batch handling

---

## 6. sign-spotter (`/home/ef0036/Projects/sign-spotter`)

### Purpose
Sign spotting in continuous videos using I3D (Inflated 3D ConvNet).

### Key Files
- `models/i3d.py` - I3D architecture (Inception-v1 3D)
- `predict_videos.py` - Main inference pipeline
- `filter_predictions.py` - Post-processing

### Model Configuration
```python
model = InceptionI3d(
    num_classes=2281,           # BSL vocabulary
    spatiotemporal_squeeze=True,
    num_in_frames=16,           # Fixed 16-frame input
    activation_func="swish",
    include_embds=True          # Extract 1024-dim embeddings
)
# Input: (B, 3, 16, 224, 224)
# Output: logits (B, num_classes), embds (B, 1024)
```

### Sliding Window Processing
```python
# stride=1 for frame-by-frame predictions
for start_frame in range(0, total_frames - num_in_frames + 1, stride):
    clip = video[:, start_frame:start_frame + 16]
    logits, embds = model(clip)
    probs = softmax(logits)
```

### Output Formats
1. **Predictions CSV**: `start_frame, predicted_gloss, confidence`
2. **Filtered CSV**: Thresholded, temporally clustered
3. **Embeddings**: `.lzma.pkl`, shape `(T, 1024)`
4. **Probabilities**: `.lzma.pkl`, shape `(T, num_classes)`
5. **GradCAM**: PNG frames with attention heatmaps

### Reusable for VLTK
- Sliding window processing pattern
- Vocabulary loading/handling
- Prediction filtering (confidence threshold, temporal clustering)
- GradCAM visualization integration

---

## 7. spotdict (`/home/ef0036/Projects/spotdict`)

### Purpose
Sign language dictionary with embedding comparison and clustering for gesture similarity.

### Key Files
- `basic_experiment.py` - Main pipeline (204 lines)
- `dictionary_builder_cont.py` - Continuous video processing (171 lines)
- `dictionary_builder_6d.py` - 6D rotation features
- `gloss_map.py` - WordNet expansion
- `build_graph.py` - Semantic graph building

### Feature Extraction
```python
# Hand shape signature (48D per hand):
signature = [global_orient (3D), hand_pose (45D)]

# 6D rotation signature (90D per hand):
# 15 joints × 6D = 90D

# 3D keypoint normalization:
# Centers at wrist, scales by palm size
normalized = (kpts - kpts[0]) / (norm(kpts[9] - kpts[0]) + 1e-6)
```

### Similarity Search
```python
# k-NN with cosine distance
nn = NearestNeighbors(n_neighbors=6, metric='cosine')
nn.fit(feature_matrix)
distances, indices = nn.kneighbors(query)
```

### Dimensionality Reduction
```python
# PCA for feature compression
pca = PCA(n_components=min(32, matrix.shape[1]))
reduced = pca.fit_transform(matrix)

# t-SNE for visualization
tsne = TSNE(n_components=3, perplexity=15)
embeddings = tsne.fit_transform(matrix)
```

### Word Embedding Integration
- Loads GloVe embeddings
- Cosine similarity in semantic space
- WordNet synonym expansion for pseudo-gloss generation

### Reusable for VLTK
- k-NN similarity search with cosine metric
- PCA-based feature compression
- t-SNE visualization
- Hand shape normalization
- Word embedding integration

---

## Key Architecture Decisions for VLTK

### 1. Canonical Data Formats

Based on signmunculusisambard and signdata, adopt:

```python
@dataclass
class PoseSequence:
    data: np.ndarray  # (T, N, C) - frames × keypoints × coords
    fps: float
    format: str  # 'mediapipe', 'smplx', 'mano', etc.
    confidence: Optional[np.ndarray]  # (T, N) or (T,)
    metadata: Dict[str, Any]
```

### 2. Rotation Format Strategy

- **Storage**: Keep original format (axis-angle for SMPL-X, matrices for WiLoR)
- **Runtime**: Convert to 6D for neural networks (continuous, well-behaved gradients)
- **Reuse**: signdata's RotationConverter

### 3. Sparse Frame Indexing

Adopt signmunculusisambard's `frame_idx` system:
```python
frame_idx[frame] = [start_idx, count]
# Enables O(1) lookup for variable detections per frame
```

### 4. Data Loading Architecture

Adopt signdata patterns:
- **Configuration**: DataConfig dataclass with validation
- **Storage**: LMDB for training, H5 for analysis
- **Augmentation**: Pose-aware temporal/spatial/rotation augmentations

### 5. ELAN Integration

Create bidirectional I/O:
- **Import**: Read .eaf → SegmentList
- **Export**: SegmentList → .eaf with video linking

### 6. Extraction Pipeline

Wrap existing extractors with consistent interface:
```python
class Extractor(Protocol):
    def extract(self, video_path: Path) -> PoseSequence: ...
    def extract_batch(self, video_paths: List[Path]) -> List[PoseSequence]: ...
```

### 7. Metrics Module

Combine translation metrics (BLEU, ROUGE) with segmentation metrics (boundary F1, IoU).

### 8. Analysis Module

Integrate spotdict patterns:
- Clustering with k-NN + cosine
- Dimensionality reduction (PCA, t-SNE/UMAP)
- Embedding visualization

---

## Dependencies Summary

### Core (Always Required)
- numpy, scipy, h5py, tqdm, pyyaml, click

### Pose Extraction
- mediapipe (MediaPipe)
- torch (WiLoR, NLF, I3D)
- opencv-python (video I/O)

### Data Loading
- lmdb, msgpack (efficient storage)

### Metrics
- sacrebleu, rouge-score (translation)
- evaluate (HuggingFace metrics)

### Analysis
- scikit-learn (PCA, k-NN)
- umap-learn, hdbscan (clustering)

### Visualization
- matplotlib (basic plots)

---

## Recommended Module Structure

```
vltk/
├── data/
│   ├── core.py           # PoseSequence, Segment, Sample
│   ├── formats.py        # Format registry, converters
│   ├── rotations.py      # Rotation utilities (from signdata)
│   └── datasets/         # Dataset loaders
├── extraction/
│   ├── base.py           # Extractor protocol
│   ├── mediapipe.py      # MediaPipe wrapper
│   ├── wilor.py          # WiLoR wrapper
│   ├── nlf.py            # NLF wrapper
│   └── uplift.py         # 2D→3D uplift (from ik_solver)
├── segmentation/
│   ├── base.py           # Segmenter protocol
│   └── auto.py           # Auto-segmenter wrapper
├── glossing/
│   ├── dictionary.py     # Dictionary lookup
│   └── embeddings.py     # Word embedding similarity
├── metrics/
│   ├── translation.py    # BLEU, ROUGE, etc.
│   └── segmentation.py   # Boundary F1, IoU
├── analysis/
│   ├── clustering.py     # k-NN, HDBSCAN
│   └── embeddings.py     # PCA, UMAP, t-SNE
├── io/
│   ├── elan.py           # ELAN .eaf read/write
│   ├── h5.py             # H5 utilities
│   └── lmdb.py           # LMDB utilities
└── cli/
    └── main.py           # CLI commands
```

---

## Next Steps

1. **User approval** of this analysis
2. **Phase 1**: Project setup (pyproject.toml, directory structure)
3. **Phase 2**: Core data structures (PoseSequence, Segment, Sample)
4. **Phase 3**: Dataset loaders (need specific dataset paths)
5. **Phase 4**: ELAN I/O
6. **Continue** with remaining phases...
