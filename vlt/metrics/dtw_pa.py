"""Torch half of :mod:`vlt.metrics.dtw`: batched Procrustes and the DTW-PA-JPE cost matrix."""

from __future__ import annotations

import numpy as np
import torch

from vlt.metrics.dtw import MIN_VARIANCE


def rigid_align_batch(source: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Batched similarity alignment of ``source`` (B, N, 3) onto ``target`` (B, N, 3), in float32."""
    orig_dtype = source.dtype
    with torch.autocast(source.device.type, enabled=False):
        p, q = source.float(), target.float()
        centroid_p = torch.mean(p, dim=1, keepdim=True)
        centroid_q = torch.mean(q, dim=1, keepdim=True)
        cov = torch.matmul((p - centroid_p).transpose(1, 2), q - centroid_q) / p.shape[1]
        device = cov.device
        # ⚠ ROCm: the batched 3x3 svd / det segfaults on MI355X, so it runs on CPU there
        if torch.version.hip:
            cov = cov.cpu()
        u, s, vt = torch.linalg.svd(cov)
        flip = torch.det(torch.matmul(vt.transpose(1, 2), u.transpose(1, 2))) < 0.0
        vt[flip, -1] *= -1.0
        s[flip, -1] *= -1.0
        u, s, vt = u.to(device), s.to(device), vt.to(device)
        rot = torch.matmul(vt.transpose(1, 2), u.transpose(1, 2))  # (B, 3, 3)
        var_p = torch.var(p, dim=1, correction=0).sum(dim=-1).clamp_min(MIN_VARIANCE)
        scale = (1 / var_p * torch.sum(s, dim=-1))[:, None, None]  # (B, 1, 1)
        trans = -torch.matmul(scale * rot, centroid_p.transpose(1, 2)) + centroid_q.transpose(1, 2)
        aligned = torch.matmul(scale * rot, p.transpose(1, 2)) + trans  # (B, 3, N)
    return aligned.transpose(1, 2).to(orig_dtype)


def cost_matrix_pa(
    pred: np.ndarray,
    ref: np.ndarray,
    joint_idx: list[int] | None = None,
    device: str = "cpu",
    chunk: int = 65536,
) -> np.ndarray:
    """(T1, T2) mean joint error after Procrustes-aligning each frame pair on ALL joints."""
    num_pred, num_ref = len(pred), len(ref)
    pred_t = torch.as_tensor(np.ascontiguousarray(pred), dtype=torch.float32, device=device)
    ref_t = torch.as_tensor(np.ascontiguousarray(ref), dtype=torch.float32, device=device)
    pairs = num_pred * num_ref
    out = torch.empty(pairs, device=device)
    for start in range(0, pairs, chunk):
        idx = torch.arange(start, min(start + chunk, pairs), device=device)  # row-major (i, j)
        a, b = pred_t[idx // num_ref], ref_t[idx % num_ref]  # (chunk, J, D): one chunk in memory
        aligned = rigid_align_batch(a, b)
        if joint_idx is not None:
            aligned, b = aligned[:, joint_idx], b[:, joint_idx]
        out[start : start + chunk] = (aligned - b).pow(2).sum(-1).sqrt().mean(-1)
    return out.reshape(num_pred, num_ref).double().cpu().numpy()
