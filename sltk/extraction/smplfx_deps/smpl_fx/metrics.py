# Based on OSX and SOKE metrics
# https://github.com/IDEA-Research/OSX
# https://github.com/2000ZRL/SOKE

import warnings
from functools import partial
from math import isinf

import numpy as np
import torch
from numpy import argmin, array, full, inf, zeros
from smplx.utils import SMPLXOutput, to_tensor
from torch import Tensor

from .body_models import SMPLX

try:
    import fastdtw

    FAST_DTW = True
except ImportError:
    FAST_DTW = False
    warnings.warn("fastdtw not installed, falling back to (much) slower DTW implementation.")


# Helper Functions
def rigid_transform_3D(A, B):
    n, dim = A.shape
    centroid_A = np.mean(A, axis=0)
    centroid_B = np.mean(B, axis=0)
    H = np.dot(np.transpose(A - centroid_A), B - centroid_B) / n
    U, s, V = np.linalg.svd(H)
    R = np.dot(np.transpose(V), np.transpose(U))
    if np.linalg.det(R) < 0:
        s[-1] = -s[-1]
        V[2] = -V[2]
        R = np.dot(np.transpose(V), np.transpose(U))

    varP = np.var(A, axis=0).sum()
    c = 1 / varP * np.sum(s)

    t = -np.dot(c * R, np.transpose(centroid_A)) + np.transpose(centroid_B)
    return c, R, t


def rigid_transform_3D_fast(A, B):
    # A, B: (N, 3)
    n = A.shape[0]
    centroid_A = A.mean(0)
    centroid_B = B.mean(0)

    A_centered = A - centroid_A
    B_centered = B - centroid_B

    H = (A_centered.T @ B_centered) / n
    U, s, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T

    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T

    # total variance (scalar)
    varP = np.sum(A_centered**2) / n
    c = np.sum(s) / varP

    t = centroid_B - c * R @ centroid_A
    return c, R, t


@torch.no_grad()
def rigid_transform_3D_torch_batch(P, Q):
    """
    Ref: https://hunterheidenreich.com/posts/kabsch_algorithm/
    Computes the optimal rotation and translation to align two sets of points (P -> Q),
    and their RMSD, in a batched manner.
    :param P: A BxNx3 matrix of points
    :param Q: A BxNx3 matrix of points
    :return: A tuple containing the optimal rotation matrix, the optimal
             translation vector, and the RMSD.
    """
    _, n, dim = P.shape
    assert P.shape == Q.shape, "Matrix dimensions must match"

    # Compute centroids
    centroid_P = torch.mean(P, dim=1, keepdims=True)  # Bx1x3
    centroid_Q = torch.mean(Q, dim=1, keepdims=True)  #

    # Optimal translation
    t = centroid_Q - centroid_P  # Bx1x3
    t = t.squeeze(1)  # Bx3

    # Center the points
    p = P - centroid_P  # BxNx3
    q = Q - centroid_Q  # BxNx3

    # Compute the covariance matrix
    H = torch.matmul(p.transpose(1, 2), q) / n  # Bx3x3

    # SVD
    U, S, Vt = torch.linalg.svd(H)  # Bx3x3
    # print(S.shape)

    # Validate right-handed coordinate system
    d = torch.det(torch.matmul(Vt.transpose(1, 2), U.transpose(1, 2)))  # B
    flip = d < 0.0
    if flip.any().item():
        Vt[flip, -1] *= -1.0
        S[flip, -1] *= -1.0

    # Optimal rotation
    R = torch.matmul(Vt.transpose(1, 2), U.transpose(1, 2))

    # # RMSD
    # rmsd = torch.sqrt(torch.sum(torch.square(torch.matmul(p, R.transpose(1, 2)) - q), dim=(1, 2)) / P.shape[1])

    varP = torch.var(P, dim=1, correction=0).sum(dim=-1)  # align with np.var()
    c = 1 / varP * torch.sum(S, dim=-1)
    c = c.unsqueeze(-1).unsqueeze(-1)

    # print(c.shape, R.shape)
    t = -torch.matmul(c * R, centroid_P.transpose(1, 2)) + centroid_Q.transpose(1, 2)

    return c, R, t


def rigid_align(A, B):
    c, R, t = rigid_transform_3D_fast(A, B)
    A2 = np.transpose(np.dot(c * R, np.transpose(A))) + t
    return A2


def rigid_align_torch(A, B):
    A_t = torch.from_numpy(A[None]).cuda()
    B_t = torch.from_numpy(B[None]).cuda()
    _c, _R, _t = rigid_transform_3D_torch_batch(A_t, B_t)
    _c, _R, _t = _c[0, 0, 0], _R[0], _t[0, :, 0]
    _A2 = ((_c * _R) @ A_t[0].T).T + _t[None, :]
    return _A2.detach().cpu().numpy()


def rigid_align_torch_batch(P, Q):
    c, R, t = rigid_transform_3D_torch_batch(P, Q)
    # print(c.shape, R.shape, t.shape)
    P2 = torch.matmul(c * R, P.transpose(1, 2)).transpose(1, 2) + t.transpose(1, 2)
    return P2


# Apply DTW
def dtw(x, y, dist, warp=1, w=inf, s=1.0):
    """
    Computes Dynamic Time Warping (DTW) of two sequences.

    :param array x: N1*M array
    :param array y: N2*M array
    :param func dist: distance used as cost measure
    :param int warp: how many shifts are computed.
    :param int w: window size limiting the maximal distance between indices of matched entries |i,j|.
    :param float s: weight applied on off-diagonal moves of the path. As s gets larger, the warping path is increasingly biased towards the diagonal
    Returns the minimum distance, the cost matrix, the accumulated cost matrix, and the wrap path.
    """
    assert len(x)
    assert len(y)
    assert isinf(w) or (w >= abs(len(x) - len(y)))
    assert s > 0
    # print(x.shape, y.shape)
    r, c = len(x), len(y)
    if not isinf(w):
        D0 = full((r + 1, c + 1), inf)
        for i in range(1, r + 1):
            D0[i, max(1, i - w) : min(c + 1, i + w + 1)] = 0
        D0[0, 0] = 0
    else:
        D0 = zeros((r + 1, c + 1))
        D0[0, 1:] = inf
        D0[1:, 0] = inf
    D1 = D0[1:, 1:]  # view
    for i in range(r):
        for j in range(c):
            if isinf(w) or (max(0, i - w) <= j <= min(c, i + w)):
                D1[i, j] = dist(x[i], y[j])
    C = D1.copy()
    jrange = range(c)
    for i in range(r):
        if not isinf(w):
            jrange = range(max(0, i - w), min(c, i + w + 1))
        for j in jrange:
            min_list = [D0[i, j]]
            for k in range(1, warp + 1):
                i_k = min(i + k, r)
                j_k = min(j + k, c)
                min_list += [D0[i_k, j] * s, D0[i, j_k] * s]
            D1[i, j] += min(min_list)
    if len(x) == 1:
        path = zeros(len(y)), range(len(y))
    elif len(y) == 1:
        path = range(len(x)), zeros(len(x))
    else:
        path = _traceback(D0)
    return D1[-1, -1], C, D1, path


def _traceback(D):
    i, j = array(D.shape) - 2
    p, q = [i], [j]
    while (i > 0) or (j > 0):
        tb = argmin((D[i, j], D[i, j + 1], D[i + 1, j]))
        if tb == 0:
            i -= 1
            j -= 1
        elif tb == 1:
            i -= 1
        else:  # (tb == 2):
            j -= 1
        p.insert(0, i)
        q.insert(0, j)
        # print(i,j)
    return array(p), array(q)


def l2_dist_align(x, y, wanted=None, align_idx=None):
    # joints -> align -> L2 dist
    # x,y [N,3]
    # print(x.shape, max(wanted))
    if align_idx is None:
        x = rigid_align(x, y)
    else:
        x = x - x[align_idx : align_idx + 1] + y[align_idx : align_idx + 1]
    if wanted is not None:
        x = x[wanted]
        y = y[wanted]
    dist = np.mean(np.sqrt(((x - y) ** 2).sum(axis=1)))
    # print(dist)
    return dist


def l2_dist(x, y, wanted=None):
    # x,y [N,3]
    # print(x.shape, max(wanted))
    if wanted is not None:
        x = x[wanted]
        y = y[wanted]
    dist = np.mean(np.sqrt(((x - y) ** 2).sum(axis=1)))
    # print(dist)
    return dist


def l1_dist(x, y, wanted=None):
    # x,y [N,3]
    # print(x.shape, max(wanted))
    if wanted is not None:
        x = x[wanted]
        y = y[wanted]
    dist = np.mean(np.abs(((x - y)).sum(axis=0)))
    # print(dist)
    return dist


def clean_inputs(
    gt: SMPLXOutput = None,
    out: SMPLXOutput = None,
    mesh_gt: Tensor | np.ndarray = None,
    mesh_out: Tensor | np.ndarray = None,
    joints_gt: Tensor | np.ndarray = None,
    joints_out: Tensor | np.ndarray = None,
    all_tensors: bool = False,
    device="cpu",
):
    """Clean and validate inputs for DTW_JPE and JPE."""
    if gt is not None:
        mesh_gt = gt.vertices.detach()
        joints_gt = gt.joints.detach()
    elif mesh_gt is None or joints_gt is None:
        raise ValueError("Either gt or (mesh_gt and mesh_out) must be provided")

    if out is not None:
        mesh_out = out.vertices.detach()
        joints_out = out.joints.detach()
    elif mesh_out is None or joints_out is None:
        raise ValueError("Either out or (mesh_gt and mesh_out) must be provided")

    # Convert to tensor if numpy
    if isinstance(mesh_gt, np.ndarray):
        mesh_gt = to_tensor(mesh_gt, dtype=torch.float32)
        mesh_gt.to(device)
    if isinstance(mesh_out, np.ndarray):
        mesh_out = to_tensor(mesh_out, dtype=torch.float32)
        mesh_out.to(device)
    if all_tensors:
        if isinstance(joints_gt, np.ndarray):
            joints_gt = to_tensor(joints_gt, dtype=torch.float32)
            joints_gt.to(device)
        if isinstance(joints_out, np.ndarray):
            joints_out = to_tensor(joints_out, dtype=torch.float32)
            joints_out.to(device)
    else:
        # Convert to numpy if tensors
        if isinstance(joints_gt, Tensor):
            joints_gt = joints_gt.cpu().numpy()
        if isinstance(joints_out, Tensor):
            joints_out = joints_out.cpu().numpy()

    return mesh_gt, mesh_out, joints_gt, joints_out


# Key Metrics
def DTW_JPE(
    model: SMPLX,
    gt: SMPLXOutput = None,
    out: SMPLXOutput = None,
    mesh_gt: Tensor | np.ndarray = None,
    mesh_out: Tensor | np.ndarray = None,
    joints_gt: Tensor | np.ndarray = None,
    joints_out: Tensor | np.ndarray = None,
    PA=True,
):
    """
    Compute Dynamic Time Warping Joint Position Error (DTW-JPE) for SMPL-X sequences.

    Measures temporal alignment error between predicted and ground-truth joint trajectories
    for body and hands, optionally using Procrustes alignment.

    Warning: Not fully torch based, so gradients cannot be backpropagated.

    Args:
        model (SMPLX): SMPL-X model instance with joint/part mappings.
        gt (SMPLXOutput, optional): Ground-truth SMPL-X output.
        out (SMPLXOutput, optional): Predicted SMPL-X output.
        mesh_gt (Tensor, optional): Ground-truth mesh vertices (T, V, 3).
        mesh_out (Tensor, optional): Predicted mesh vertices (T, V, 3).
        joints_gt (Tensor, optional): Ground-truth joint positions (T, J, 3).
        joints_out (Tensor, optional): Predicted joint positions (T, J, 3).
        PA (bool, default=True): Apply Procrustes alignment before DTW.

    Returns:
        tuple[float, float, float]:
            body_value: DTW distance for upper-body joints.
            lhand_value: DTW distance for left-hand joints.
            rhand_value: DTW distance for right-hand joints.
    """
    mesh_gt, mesh_out, joints_gt, joints_out = clean_inputs(
        gt,
        out,
        mesh_gt,
        mesh_out,
        joints_gt,
        joints_out,
        device=model.v_template.device,
        all_tensors=False,
    )
    f_dtw = fastdtw.fastdtw if FAST_DTW else dtw

    align_idx = None if PA else 0
    joint_idx = model.mapping.joint_part2idx["upper_body"]
    dist_func = partial(l2_dist_align, wanted=joint_idx, align_idx=align_idx)
    body_value = f_dtw(joints_out, joints_gt, dist=dist_func)[0]

    joint_gt_lhand = torch.matmul(model.J_lhand_regressor, mesh_gt)
    joint_gt_lhand = joint_gt_lhand.float().cpu().numpy()
    joint_out_lhand = torch.matmul(model.J_lhand_regressor, mesh_out)
    joint_out_lhand = joint_out_lhand.float().cpu().numpy()
    dist_func = partial(l2_dist_align, align_idx=align_idx)
    lhand_value = f_dtw(joint_out_lhand, joint_gt_lhand, dist=dist_func)[0]

    joint_gt_rhand = torch.matmul(model.J_rhand_regressor, mesh_gt)
    joint_gt_rhand = joint_gt_rhand.float().cpu().numpy()
    joint_out_rhand = torch.matmul(model.J_rhand_regressor, mesh_out)
    joint_out_rhand = joint_out_rhand.float().cpu().numpy()
    dist_func = partial(l2_dist_align, align_idx=align_idx)
    rhand_value = f_dtw(joint_out_rhand, joint_gt_rhand, dist=dist_func)[0]
    return body_value, lhand_value, rhand_value


def JPE(
    model: SMPLX,
    gt: SMPLXOutput = None,
    out: SMPLXOutput = None,
    mesh_gt: Tensor | np.ndarray = None,
    mesh_out: Tensor | np.ndarray = None,
    joints_gt: Tensor | np.ndarray = None,
    joints_out: Tensor | np.ndarray = None,
):
    """
    Compute mean Joint Position Error (JPE) for SMPL-X outputs.

    Evaluates per-frame spatial accuracy of predicted body and hand joints,
    with and without Procrustes alignment.

    Warning: Not fully torch based, so gradients cannot be backpropagated.

    Args:
        model (SMPLX): SMPL-X model instance with joint regressors and mappings.
        gt (SMPLXOutput, optional): Ground-truth SMPL-X output.
        out (SMPLXOutput, optional): Predicted SMPL-X output.
        mesh_gt (Tensor, optional): Ground-truth mesh vertices (T, V, 3).
        mesh_out (Tensor, optional): Predicted mesh vertices (T, V, 3).
        joints_gt (Tensor, optional): Ground-truth joint positions (T, J, 3).
        joints_out (Tensor, optional): Predicted joint positions (T, J, 3).

    Returns:
        tuple[float, float, float, float]:
            body_PA_value: Body JPE with Procrustes alignment.
            body_value: Body JPE without alignment (pelvis-normalized).
            hand_PA_value: Mean hand JPE with Procrustes alignment.
            hand_value: Mean hand JPE without alignment (wrist-normalized).

    """
    mesh_gt, mesh_out, joints_gt, joints_out = clean_inputs(
        gt,
        out,
        mesh_gt,
        mesh_out,
        joints_gt,
        joints_out,
        all_tensors=True,
        device=model.v_template.device,
    )
    # Body PA: Procrustes Aligned
    joint_gt_b = torch.matmul(model.J_14_regressor, mesh_gt)
    joint_out_b = torch.matmul(model.J_14_regressor, mesh_out)
    joint_out_b_a = rigid_align_torch_batch(joint_out_b, joint_gt_b)
    body_PA_values = torch.sqrt(torch.sum((joint_out_b_a - joint_gt_b) ** 2, dim=-1))
    body_PA_value = torch.mean(body_PA_values, dim=-1).sum()

    # Body No PA
    pel_idx = model.mapping.J_regressor_idx["pelvis"]
    joint_out_b_a = (
        joint_out_b - joints_out[:, pel_idx : pel_idx + 1] + joints_gt[:, pel_idx : pel_idx + 1]
    )
    body_values = torch.sqrt(torch.sum((joint_out_b_a - joint_gt_b) ** 2, dim=-1))
    body_value = torch.mean(body_values, dim=-1).sum()

    # Hand PA: Procrustes Aligned
    joint_gt_lh = torch.matmul(model.J_lhand_regressor, mesh_gt)
    joint_out_lh = torch.matmul(model.J_lhand_regressor, mesh_out)
    joint_out_lh_a = rigid_align_torch_batch(joint_out_lh, joint_gt_lh)
    joint_gt_rh = torch.matmul(model.J_rhand_regressor, mesh_gt)
    joint_out_rh = torch.matmul(model.J_rhand_regressor, mesh_out)
    joint_out_rh_a = rigid_align_torch_batch(joint_out_rh, joint_gt_rh)
    lh_PA_values = torch.sqrt(torch.sum((joint_out_lh_a - joint_gt_lh) ** 2, dim=-1))
    rh_PA_values = torch.sqrt(torch.sum((joint_out_rh_a - joint_gt_rh) ** 2, dim=-1))
    lh_PA_value = torch.mean(lh_PA_values, dim=-1).sum()
    rh_PA_value = torch.mean(rh_PA_values, dim=-1).sum()
    hand_PA_value = (lh_PA_value + rh_PA_value) / 2.0

    # Hand No PA
    lwri_idx = model.mapping.J_regressor_idx["lwrist"]
    rwri_idx = model.mapping.J_regressor_idx["rwrist"]
    joint_out_lh_a = (
        joint_out_lh
        - joints_out[:, lwri_idx : lwri_idx + 1]
        + joints_gt[:, lwri_idx : lwri_idx + 1]
    )
    joint_out_rh_a = (
        joint_out_rh
        - joints_out[:, rwri_idx : rwri_idx + 1]
        + joints_gt[:, rwri_idx : rwri_idx + 1]
    )
    lhand_values = torch.sqrt(torch.sum((joint_out_lh_a - joint_gt_lh) ** 2, dim=-1))
    rhand_values = torch.sqrt(torch.sum((joint_out_rh_a - joint_gt_rh) ** 2, dim=-1))
    lhand_value = torch.mean(lhand_values, dim=-1).sum()
    rhand_value = torch.mean(rhand_values, dim=-1).sum()
    hand_value = (lhand_value + rhand_value) / 2.0

    return body_PA_value, body_value, hand_PA_value, hand_value
