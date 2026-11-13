"""Rotation conversion utilities for the EHM module.

Provides ``axis_angles_to_matrix``, ``matrix_to_axis_angle``, and
``matrix_to_rotation_6d`` used by EHM.py and SMPLX.py, replacing the
original ``src.utils.converter`` import that referenced an external project.

All functions are torch-based and handle arbitrary leading batch dimensions.
Falls back to pytorch3d when available for numerical accuracy; otherwise
uses the local rotation_converter (Rodrigues / quaternion path).
"""

from __future__ import annotations

import torch


def axis_angles_to_matrix(axis_angle: torch.Tensor) -> torch.Tensor:
    """Convert axis-angle rotations to rotation matrices.

    Args:
        axis_angle: ``(..., 3)`` axis-angle tensor.

    Returns:
        ``(..., 3, 3)`` rotation matrices.
    """
    try:
        from pytorch3d.transforms import axis_angle_to_matrix

        return axis_angle_to_matrix(axis_angle)
    except ImportError:
        pass

    from .rotation_converter import batch_axis2matrix

    orig = axis_angle.shape
    mats = batch_axis2matrix(axis_angle.reshape(-1, 3))
    return mats.reshape(*orig[:-1], 3, 3)


def matrix_to_axis_angle(matrix: torch.Tensor) -> torch.Tensor:
    """Convert rotation matrices to axis-angle representation.

    Args:
        matrix: ``(..., 3, 3)`` rotation matrices.

    Returns:
        ``(..., 3)`` axis-angle tensor.
    """
    try:
        from pytorch3d.transforms import matrix_to_axis_angle as p3d_m2aa

        return p3d_m2aa(matrix)
    except ImportError:
        pass

    from .rotation_converter import batch_matrix2axis

    orig = matrix.shape
    aa = batch_matrix2axis(matrix.reshape(-1, 3, 3))
    return aa.reshape(*orig[:-2], 3)


def matrix_to_rotation_6d(matrix: torch.Tensor) -> torch.Tensor:
    """Convert rotation matrices to the 6-D continuous representation.

    Uses the first two columns of each rotation matrix, as in
    Zhou et al. (2019) "On the Continuity of Rotation Representations".

    Args:
        matrix: ``(..., 3, 3)`` rotation matrices.

    Returns:
        ``(..., 6)`` 6-D rotation representation.
    """
    return matrix[..., :2].clone().reshape(*matrix.shape[:-2], 6)
