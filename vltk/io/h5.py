"""
H5 file utilities for loading extracted pose features.

Supports WiLoR and SMPL-X H5 formats with sparse frame_idx indexing.
"""

from pathlib import Path
from typing import Union, Dict, Any, Optional, List
import numpy as np


def load_h5_features(
    path: Union[str, Path],
    features: Optional[List[str]] = None,
    frames: Optional[List[int]] = None,
) -> Dict[str, np.ndarray]:
    """
    Load features from H5 file.

    Args:
        path: Path to H5 file
        features: Optional list of feature keys to load. If None, loads all.
        frames: Optional list of frame indices to load. If None, loads all.

    Returns:
        Dictionary mapping feature names to arrays

    Example:
        >>> data = load_h5_features("video_wilor.h5", features=["kpts_3d", "mano/hand_pose"])
        >>> print(data["kpts_3d"].shape)
        (1000, 21, 3)
    """
    import h5py

    path = Path(path)
    result = {}

    with h5py.File(path, "r") as f:
        # Determine which keys to load
        if features is None:
            features = _get_all_keys(f)

        frame_idx = f["frame_idx"][:] if "frame_idx" in f else None

        for key in features:
            if key not in f and "/" not in key:
                # Try to find in groups
                for group_name in f.keys():
                    if isinstance(f[group_name], h5py.Group):
                        full_key = f"{group_name}/{key}"
                        if full_key in f:
                            key = full_key
                            break

            if key in f:
                data = f[key][:]

                # If frames specified and we have frame_idx, filter
                if frames is not None and frame_idx is not None:
                    data = _extract_frames(data, frame_idx, frames)

                result[key.replace("/", "_")] = data

    return result


def get_h5_metadata(path: Union[str, Path]) -> Dict[str, Any]:
    """
    Get metadata from H5 file attributes.

    Args:
        path: Path to H5 file

    Returns:
        Dictionary of metadata attributes

    Example:
        >>> meta = get_h5_metadata("video_wilor.h5")
        >>> print(meta["fps"], meta["num_frames"])
        25.0 1000
    """
    import h5py

    path = Path(path)
    metadata = {}

    with h5py.File(path, "r") as f:
        # Get file-level attributes
        for key in f.attrs.keys():
            value = f.attrs[key]
            # Convert numpy types to Python types
            if isinstance(value, np.ndarray):
                value = value.tolist()
            elif isinstance(value, (np.integer, np.floating)):
                value = value.item()
            elif isinstance(value, bytes):
                value = value.decode("utf-8")
            metadata[key] = value

        # Add computed metadata
        if "frame_idx" in f:
            metadata["num_frames"] = f["frame_idx"].shape[0]

        # Detect format type
        if "mano" in f:
            metadata["format"] = "wilor"
        elif "smplx" in f:
            metadata["format"] = "smplx"

        # List available features
        metadata["features"] = _get_all_keys(f)

    return metadata


def get_frame_detections(
    h5_file,
    frame_num: int,
    frame_idx: np.ndarray,
) -> tuple[int, int]:
    """
    Get detection indices for a specific frame using sparse frame_idx.

    Args:
        h5_file: Open h5py File object
        frame_num: Frame number to query
        frame_idx: The frame_idx array from the H5 file

    Returns:
        Tuple of (start_idx, end_idx) for slicing detection arrays.
        Returns (-1, -1) if no detections for this frame.

    Example:
        >>> with h5py.File("video.h5", "r") as f:
        ...     frame_idx = f["frame_idx"][:]
        ...     start, end = get_frame_detections(f, 100, frame_idx)
        ...     if start >= 0:
        ...         kpts = f["kpts_3d"][start:end]
    """
    if frame_num >= len(frame_idx):
        return (-1, -1)

    start_idx, count = frame_idx[frame_num]

    if start_idx < 0 or count == 0:
        return (-1, -1)

    return (int(start_idx), int(start_idx + count))


def _get_all_keys(h5_file, prefix: str = "") -> List[str]:
    """Recursively get all dataset keys from H5 file."""
    import h5py

    keys = []
    for key in h5_file.keys():
        full_key = f"{prefix}/{key}" if prefix else key
        if isinstance(h5_file[key], h5py.Group):
            keys.extend(_get_all_keys(h5_file[key], full_key))
        else:
            keys.append(full_key)
    return keys


def _extract_frames(
    data: np.ndarray,
    frame_idx: np.ndarray,
    frames: List[int],
) -> np.ndarray:
    """
    Extract data for specific frames using frame_idx mapping.

    This reconstructs frame-aligned data from sparse detection arrays.
    """
    # Determine output shape
    # For detection arrays, we need to handle variable detections per frame
    # For simplicity, take first detection per frame

    result_list = []
    for frame_num in frames:
        if frame_num >= len(frame_idx):
            continue

        start_idx, count = frame_idx[frame_num]
        if start_idx >= 0 and count > 0:
            result_list.append(data[start_idx])
        else:
            # No detection - use zeros
            result_list.append(np.zeros_like(data[0]))

    if result_list:
        return np.stack(result_list)
    return np.array([])
