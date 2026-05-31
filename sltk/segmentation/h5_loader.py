"""H5 feature extraction pipeline for WiLoR hand pose data.

Converts WiLoR HDF5 files to 192-dimensional feature tensors:
  - Left hand: global_orient (6D) + hand_pose (15 joints x 6D) = 96 dims
  - Right hand: same = 96 dims
  - Total: 192 dims

The 6D rotation representation drops the last column of each 3x3 rotation
matrix (Zhou et al. 2019).

Adapted from segmenterv2/segmenter/data/h5_loader.py.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import torch

try:
    import hdf5plugin  # noqa: F401 - registers LZ4/other compression filters
except ImportError:
    pass

logger = logging.getLogger(__name__)


def matrix_to_rotation_6d(matrix: np.ndarray) -> np.ndarray:
    """Convert 3x3 rotation matrices to 6D representation.

    Args:
        matrix: Array of shape (..., 3, 3).

    Returns:
        Array of shape (..., 6).
    """
    batch_dim = matrix.shape[:-2]
    return matrix[..., :2, :].copy().reshape(*batch_dim, 6)


def h5_to_features(file_path: Path) -> torch.Tensor:
    """Convert a WiLoR H5 file to a 192-dim feature tensor (per frame, 2 hands).

    Reads through the unified detection reader, so it works on both the
    canonical dense schema and every legacy WiLoR layout (flat ``img_idx`` or
    sparse ``frame_idx``). The two-hand layout is slot 0 = left, slot 1 = right
    (keyed on the ``handedness`` flag), each hand 96 dims = hand_pose (15 x 6D)
    + global_orient (6D). Frames/hands with no detection stay zero.

    Args:
        file_path: Path to the .h5 file.

    Returns:
        Tensor of shape (num_frames, 192).
    """
    from sltk.io.detections import load_detections

    det = load_detections(Path(file_path))
    num_frames = det.num_frames
    features = np.zeros((num_frames, 2, 96), dtype=np.float32)

    go_all = det.params.get("mano/global_orient")  # (T, D, 1, 3, 3)
    hp_all = det.params.get("mano/hand_pose")  # (T, D, 15, 3, 3)
    if go_all is None or hp_all is None or det.handedness is None:
        logger.warning(
            "%s has no MANO/handedness data (likely zero hand detections); "
            "segmentation features will be all zeros.",
            file_path,
        )
        return torch.zeros((num_frames, 192), dtype=torch.float32)

    for t in range(num_frames):
        filled: set[int] = set()
        for d in range(det.num_detections):
            if not det.valid[t, d]:
                continue
            slot = int(det.handedness[t, d])  # 1=right -> slot 1, 0=left -> slot 0
            if slot not in (0, 1) or slot in filled:
                continue
            filled.add(slot)
            go_6d = matrix_to_rotation_6d(go_all[t, d].squeeze(0))  # (6,)
            hp_6d = matrix_to_rotation_6d(hp_all[t, d].reshape(15, 3, 3)).reshape(15, 6)
            features[t, slot] = np.concatenate([hp_6d.reshape(-1), go_6d])  # 90 + 6 = 96

    return torch.tensor(features, dtype=torch.float32).reshape(num_frames, -1)


def load_h5_directory(dir_path: Path, recursive: bool = True) -> dict[str, torch.Tensor]:
    """Load all H5 files from a directory.

    Args:
        dir_path: Directory containing .h5 files.
        recursive: Whether to search subdirectories.

    Returns:
        Dict mapping video name (stem) to feature tensor (N, 192).
    """
    dir_path = Path(dir_path)
    pattern = "**/*.h5" if recursive else "*.h5"
    h5_files = sorted(dir_path.glob(pattern))

    result = {}
    for h5_path in h5_files:
        try:
            features = h5_to_features(h5_path)
            result[h5_path.stem] = features
        except Exception as e:
            logger.warning("Error processing %s: %s", h5_path.name, e)

    return result
