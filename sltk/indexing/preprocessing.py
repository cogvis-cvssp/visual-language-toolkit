"""Pose preprocessing: raw SMPL-X body + WiLoR hands of one segment to the
``(12, 50, 3)`` network input, exactly as in training.

Ported from the ``ipn`` package (index-model repo). Numerics are unchanged
from the original.
"""

from __future__ import annotations

import numpy as np
import torch

from sltk.indexing.graph import BODY_JOINTS, HAND_EDGES, HAND_JOINTS

NUM_FRAMES = 12
RIGHT_WRIST, LEFT_WRIST = 21, 20  # SMPL-X joint indices
RIGHT_SHOULDER, LEFT_SHOULDER = 17, 16
BODY_SCALE_TARGET = 0.075  # target ratio of hand to arm bone length
# SMPL-X arm and shoulder bones, used to estimate the body scale.
ARM_EDGES = [(21, 19), (19, 17), (17, 16), (16, 18), (18, 20), (17, 0), (16, 0), (17, 22), (16, 22)]


def preprocess_segment(body, right, left, num_frames: int = NUM_FRAMES) -> torch.Tensor:
    """Normalise one segment.

    body (T, 55, 3) SMPL-X joints3d, right/left (T, 21, 3) WiLoR keypoints,
    numpy or torch. Returns ``(num_frames, 50, 3)`` float32.
    """
    idx = _sample_frames(len(body), num_frames)
    pose = _normalize(_take(body, idx), _take(right, idx), _take(left, idx))
    if len(pose) < num_frames:  # short segment: zero-pad at the end
        pose = torch.cat([pose, pose.new_zeros(num_frames - len(pose), *pose.shape[1:])])
    return pose


def _sample_frames(total: int, num_frames: int) -> np.ndarray:
    """``num_frames`` uniformly spaced indices, or all frames if there are fewer."""
    if total < num_frames:
        return np.arange(total)
    return np.linspace(0, total - 1, num_frames).astype(np.int64)


def _take(x, idx: np.ndarray) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        return x[torch.from_numpy(idx)].float()
    return torch.from_numpy(np.asarray(x)[idx]).float()


def _normalize(body: torch.Tensor, right: torch.Tensor, left: torch.Tensor) -> torch.Tensor:
    # 1. Rescale the body so hand and body bone lengths have a fixed ratio.
    body_len = _median_bone_length(body, ARM_EDGES)
    hand_len = float(
        np.median([_median_bone_length(right, HAND_EDGES), _median_bone_length(left, HAND_EDGES)])
    )
    if body_len > 0 and hand_len > 0:
        body = body * ((hand_len / body_len) / BODY_SCALE_TARGET)

    # 2. Mirror the left hand along x, then move both hands onto the wrists.
    left = left.clone()
    left[:, :, 0] = 2.0 * left[:, :1, 0] - left[:, :, 0]
    right = right + (body[:, RIGHT_WRIST] - right[:, 0]).unsqueeze(1)
    left = left + (body[:, LEFT_WRIST] - left[:, 0]).unsqueeze(1)
    x = torch.cat([body, right, left], dim=1)

    # 3. Reorient axes (x, y, z) -> (x, z, -y), centre on the pelvis, scale by shoulder width.
    x = torch.stack([x[..., 0], x[..., 2], -x[..., 1]], dim=-1)
    x = x - x[:, :1]
    width = torch.linalg.norm(x[:, RIGHT_SHOULDER] - x[:, LEFT_SHOULDER], dim=-1, keepdim=True)
    x = x * torch.where(width > 1e-8, 1.0 / width, torch.ones_like(width)).unsqueeze(-1)

    # 4. Keep the 8 body joints and both hands; rotate each frame so the shoulders lie on y = 0.
    n_body = body.shape[1]
    x = torch.cat([x[:, BODY_JOINTS], x[:, n_body : n_body + 2 * HAND_JOINTS]], dim=1)
    return _rotate_shoulders_to_xz(x, 2, 3)


def _median_bone_length(seq: torch.Tensor, edges) -> float:
    lengths = torch.cat([torch.linalg.norm(seq[:, a] - seq[:, b], dim=-1) for a, b in edges])
    return float(torch.median(lengths).item())


def _rotate_shoulders_to_xz(
    points: torch.Tensor, a: int, b: int, eps: float = 1e-8
) -> torch.Tensor:
    """Per frame, rotate the normal of the plane through the origin and joints
    ``a`` and ``b`` onto +y, so both joints end up at y = 0."""
    T = points.shape[0]
    n = torch.cross(points[:, a], points[:, b], dim=-1)
    n_norm = torch.linalg.norm(n, dim=-1, keepdim=True)
    v = n / n_norm.clamp_min(eps)

    y_axis = points.new_tensor([0.0, 1.0, 0.0]).expand(T, 3)
    axis = torch.cross(v, y_axis, dim=-1)
    axis_norm = torch.linalg.norm(axis, dim=-1, keepdim=True)
    cos_theta = (v * y_axis).sum(dim=-1, keepdim=True).clamp(-1.0, 1.0)
    theta = torch.acos(cos_theta)
    aligned = axis_norm < 1e-6
    opposite = aligned & (cos_theta < 0.0)
    axis = axis / axis_norm.clamp_min(eps)

    if opposite.any():  # normal points along -y: rotate by pi about an axis orthogonal to it
        c1 = torch.cross(v, points.new_tensor([1.0, 0.0, 0.0]).expand(T, 3), dim=-1)
        c2 = torch.cross(v, points.new_tensor([0.0, 0.0, 1.0]).expand(T, 3), dim=-1)
        pick = torch.linalg.norm(c1, dim=-1, keepdim=True) >= torch.linalg.norm(
            c2, dim=-1, keepdim=True
        )
        chosen = torch.where(pick, c1, c2)
        chosen = chosen / torch.linalg.norm(chosen, dim=-1, keepdim=True).clamp_min(eps)
        axis = torch.where(opposite, chosen, axis)
        theta = torch.where(opposite, torch.full_like(theta, torch.pi), theta)

    # Rodrigues rotation; identity where the normal is degenerate or already aligned.
    ax, ay, az = axis.unbind(-1)
    zero = torch.zeros_like(ax)
    K = torch.stack(
        [
            torch.stack([zero, -az, ay], dim=-1),
            torch.stack([az, zero, -ax], dim=-1),
            torch.stack([-ay, ax, zero], dim=-1),
        ],
        dim=-2,
    )
    I = torch.eye(3, dtype=points.dtype, device=points.device).expand(T, 3, 3)
    R = I + torch.sin(theta).view(T, 1, 1) * K + (1.0 - torch.cos(theta).view(T, 1, 1)) * (K @ K)
    R = torch.where(((n_norm <= 1e-6) | aligned).view(T, 1, 1), I, R)
    return torch.einsum("tjc,tck->tjk", points, R.transpose(1, 2))
