# Visualisation Module

Visualization tools for poses, segments, and analysis results.

## Overview

SLTK provides visualization functions for:

| Category | Functions | Description |
|----------|-----------|-------------|
| **Poses** | `plot_pose_2d`, `plot_pose_sequence`, `plot_hand_keypoints`, `create_pose_video` | Visualize skeletal keypoints |
| **Segments** | `plot_segments`, `plot_segment_comparison` | Timeline visualizations |
| **Analysis** | `plot_vocabulary_distribution`, `plot_embedding_clusters`, `plot_duration_histogram` | Statistical plots |

---

## Pose Visualisation

### Single Frame

```python
from sltk.visualisation import plot_pose_2d
from sltk.io import load_poses_h5

poses = load_poses_h5("video.h5")

# Plot single frame
fig = plot_pose_2d(
    poses[0],              # First frame
    format="mediapipe",    # Keypoint format
    show_labels=False,     # Hide keypoint indices
    figsize=(8, 8),
)
fig.savefig("pose_frame.png")
```

### Pose Sequence

```python
from sltk.visualisation import plot_pose_sequence

# Plot multiple frames as grid
fig = plot_pose_sequence(
    poses[:16],            # First 16 frames
    format="mediapipe",
    ncols=4,               # 4 columns
    figsize=(12, 12),
)
fig.savefig("pose_sequence.png")
```

### Hand Keypoints

```python
from sltk.visualisation import plot_hand_keypoints

# Visualize hand landmarks
fig = plot_hand_keypoints(
    hand_poses[0],         # Single frame
    hand="right",          # "left" or "right"
    show_connections=True,
    figsize=(6, 6),
)
```

### Create Pose Video

Overlay skeleton on video:

```python
from sltk.visualisation import create_pose_video

create_pose_video(
    video_path="input.mp4",
    poses=poses,
    output_path="output_with_skeleton.mp4",
    format="mediapipe",
    line_thickness=2,
    point_radius=3,
    fps=25.0,
)
```

---

## Segment Visualisation

### Timeline View

```python
from sltk.visualisation import plot_segments
from sltk.io import read_eaf

segments = read_eaf("annotations.eaf")

# Plot timeline
fig = plot_segments(
    segments,
    duration=60.0,         # Total duration in seconds
    figsize=(14, 4),
    show_labels=True,      # Show gloss labels
    tier="Gloss",          # Filter to specific tier
)
fig.savefig("timeline.png")
```

### Compare Predictions to Ground Truth

```python
from sltk.visualisation import plot_segment_comparison

predictions = read_eaf("predicted.eaf")
references = read_eaf("ground_truth.eaf")

fig = plot_segment_comparison(
    predictions,
    references,
    duration=30.0,
    labels=["Predicted", "Reference"],
    figsize=(14, 6),
)
fig.savefig("comparison.png")
```

---

## Analysis Visualisation

### Vocabulary Distribution

```python
from sltk.visualisation import plot_vocabulary_distribution
from sltk.analysis import lexical_statistics

stats = lexical_statistics(segments_by_file)

fig = plot_vocabulary_distribution(
    stats.frequencies,
    top_n=30,              # Show top 30 glosses
    figsize=(12, 6),
    title="Vocabulary Distribution",
)
fig.savefig("vocabulary.png")
```

### Embedding Clusters

```python
from sltk.visualisation import plot_embedding_clusters
from sltk.analysis import cluster_embeddings, reduce_dimensions

# Cluster embeddings
result = cluster_embeddings(embeddings, sample_ids, method="hdbscan")

# Reduce to 2D for visualization
reduced = reduce_dimensions(embeddings, n_components=2, method="umap")

fig = plot_embedding_clusters(
    reduced,
    labels=result.labels,
    sample_ids=sample_ids,
    figsize=(10, 10),
    title="Sign Clusters",
)
fig.savefig("clusters.png")
```

### Duration Histogram

```python
from sltk.visualisation import plot_duration_histogram
from sltk.analysis import analyze_duration_patterns

durations = analyze_duration_patterns(segments_by_file)

fig = plot_duration_histogram(
    durations,
    bins=50,
    figsize=(10, 6),
    title="Sign Duration Distribution",
)
fig.savefig("durations.png")
```

---

## Common Patterns

### Save Multiple Visualizations

```python
from pathlib import Path
from sltk.visualisation import plot_segments, plot_pose_sequence
from sltk.io import read_eaf, load_poses_h5

output_dir = Path("figures/")
output_dir.mkdir(exist_ok=True)

for eaf_file in Path("annotations/").glob("*.eaf"):
    stem = eaf_file.stem

    # Load data
    segments = read_eaf(eaf_file)
    poses = load_poses_h5(f"poses/{stem}.h5")

    # Generate figures
    fig1 = plot_segments(segments, duration=poses.duration)
    fig1.savefig(output_dir / f"{stem}_timeline.png")

    fig2 = plot_pose_sequence(poses[::10][:16])  # Every 10th frame
    fig2.savefig(output_dir / f"{stem}_poses.png")
```

### Interactive Notebook Visualization

```python
# In Jupyter notebook
import matplotlib.pyplot as plt
from sltk.visualisation import plot_pose_2d
from sltk.io import load_poses_h5

poses = load_poses_h5("video.h5")

# Interactive frame slider
from ipywidgets import interact, IntSlider

@interact(frame=IntSlider(min=0, max=len(poses)-1, step=1))
def show_frame(frame):
    plt.figure(figsize=(8, 8))
    plot_pose_2d(poses[frame], format="mediapipe")
    plt.show()
```

---

## Customization

### Color Schemes

```python
from sltk.visualisation import plot_segments

# Custom colors per tier
colors = {
    "Gloss": "#2ecc71",
    "Translation": "#3498db",
    "NonManual": "#e74c3c",
}

fig = plot_segments(
    segments,
    tier_colors=colors,
    duration=60.0,
)
```

### Export Formats

All visualization functions return matplotlib figures, supporting multiple export formats:

```python
fig = plot_segments(segments)

# PNG (raster)
fig.savefig("output.png", dpi=300)

# PDF (vector)
fig.savefig("output.pdf")

# SVG (vector, editable)
fig.savefig("output.svg")
```
