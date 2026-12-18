"""Frame-aligned reconstruction errors (SOKE ``MRMetrics``); ⚠ ``MPJPE_body`` is LSP-14 with legs."""

from __future__ import annotations

import pickle
from collections.abc import Iterable
from functools import lru_cache
from pathlib import Path

import numpy as np

from vlt.metrics.body_adapters import find_asset, hand_regressors, resolve_smplx_dir

ROOTS = {"pelvis": 0, "lwrist": 20, "rwrist": 21, "neck": 12}  # SMPL-X joint indices


@lru_cache(maxsize=4)
def _assets(model_dir: str, device: str):
    """J14 regressor (14, V), MANO hand vertex ids, FLAME face vertex ids."""
    import torch

    with open(find_asset(model_dir, "SMPLX_to_J14.pkl"), "rb") as f:
        j14 = torch.from_numpy(pickle.load(f, encoding="latin1")).float().to(device)
    with open(find_asset(model_dir, "MANO_SMPLX_vertex_ids.pkl"), "rb") as f:
        hand_ids = pickle.load(f, encoding="latin1")
    face_ids = np.load(find_asset(model_dir, "SMPL-X__FLAME_vertex_ids.npy"))
    return j14, hand_ids["left_hand"], hand_ids["right_hand"], face_ids


def frame_errors(
    joints_rst: np.ndarray,
    joints_ref: np.ndarray,
    vertices_rst: np.ndarray,
    vertices_ref: np.ndarray,
    model_dir: str | Path | None = None,
    device: str = "cpu",
) -> dict[str, np.ndarray]:
    """Per-frame ``MP{V,J}PE[_PA]_<part>`` (T,) in metres of equal-length SMPL-X joints and vertices.

    ``model_dir`` also holds ``SMPLX_to_J14.pkl``, ``MANO_SMPLX_vertex_ids.pkl`` and
    ``SMPL-X__FLAME_vertex_ids.npy`` (in ``smplx/`` or ``shared/``).
    """
    import torch

    from vlt.metrics.dtw_pa import rigid_align_batch

    if not len(joints_rst) == len(joints_ref) == len(vertices_rst) == len(vertices_ref):
        raise ValueError("reconstruction errors are frame-aligned: equal lengths required")
    model_dir = resolve_smplx_dir(model_dir)
    j14_reg, lh_ids, rh_ids, face_ids = _assets(model_dir, device)
    hand_reg = hand_regressors(model_dir, device)
    j_rst, j_ref, v_rst, v_ref = (
        torch.as_tensor(np.asarray(x), device=device).float()
        for x in (joints_rst, joints_ref, vertices_rst, vertices_ref)
    )
    delta = {k: j_rst[:, i : i + 1] - j_ref[:, i : i + 1] for k, i in ROOTS.items()}

    def mpe(pred, gt):
        return torch.sqrt(torch.sum((pred - gt) ** 2, dim=-1)).mean(dim=-1)

    def regress(reg):
        return [torch.einsum("jv,bvd->bjd", reg, v) for v in (v_rst, v_ref)]

    with torch.no_grad(), torch.autocast(torch.device(device).type, enabled=False):
        sets = {  # (metric, part) -> generated, reference, root joint
            ("MPVPE", "all"): (v_rst, v_ref, "pelvis"),
            ("MPVPE", "lhand"): (v_rst[:, lh_ids], v_ref[:, lh_ids], "lwrist"),
            ("MPVPE", "rhand"): (v_rst[:, rh_ids], v_ref[:, rh_ids], "rwrist"),
            ("MPVPE", "face"): (v_rst[:, face_ids], v_ref[:, face_ids], "neck"),
            ("MPJPE", "body"): (*regress(j14_reg), "pelvis"),  # LSP-14
            ("MPJPE", "lhand"): (*regress(hand_reg["left"]), "lwrist"),
            ("MPJPE", "rhand"): (*regress(hand_reg["right"]), "rwrist"),
        }
        out = {}
        for (metric, part), (rst, ref, root) in sets.items():
            out[f"{metric}_{part}"] = mpe(rst - delta[root], ref)
            out[f"{metric}_PA_{part}"] = mpe(rigid_align_batch(rst, ref), ref)
        for kind in ("MPVPE_", "MPVPE_PA_", "MPJPE_", "MPJPE_PA_"):
            out[f"{kind}hand"] = (out[f"{kind}lhand"] + out[f"{kind}rhand"]) / 2
        for kind in ("MPVPE_", "MPVPE_PA_"):  # SOKE reports the vertex errors of both hands only
            del out[f"{kind}lhand"], out[f"{kind}rhand"]
    return {k: v.cpu().numpy() for k, v in out.items()}


def score_reconstruction(
    clips: Iterable[tuple[dict[str, np.ndarray], dict[str, np.ndarray]]],
    model_dir: str | Path | None = None,
    device: str = "cpu",
) -> dict[str, float]:
    """Frame-weighted mean (mm) of :func:`frame_errors` over equal-length ``features_to_joints`` pairs."""
    totals: dict[str, float] = {}
    num_frames = 0
    for rst, ref in clips:
        errs = frame_errors(
            rst["body"], ref["body"], rst["vertices"], ref["vertices"], model_dir, device
        )
        for key, value in errs.items():
            totals[key] = totals.get(key, 0.0) + float(value.sum())
        num_frames += len(rst["body"])
    if not num_frames:
        raise ValueError("score_reconstruction needs at least one frame")
    return {k: v / num_frames * 1000.0 for k, v in totals.items()}
