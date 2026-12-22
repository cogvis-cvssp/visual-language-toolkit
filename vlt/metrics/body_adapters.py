"""(T, 184) SMPL-FX features -> SMPL-X joints, posed as SOKE does; see docs/tutorials/production_eval.md."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from vlt.metrics.sign_production import apply_soke_protocol, resample_to_fps, score_clip
from vlt.metrics.smplfx_features import BODY_JOINTS, FEATURE_SLICES, NUM_FEATURES

RENDER_BETAS = (-0.07284723, 0.1795129, -0.27608207, 0.135155, 0.10748172, 0.16037364,
                -0.01616933, -0.03450319, 0.01369138, 0.01108842)  # SOKE's fixed SMPL-X shape  # fmt: skip

# Hand joints = (SMPL-X J_regressor row | mesh vertex) per point: wrist, then per finger
# (thumb, index, middle, ring, pinky) three joints and the fingertip vertex.
_HAND_POINTS: dict[str, list[tuple[str, Any]]] = {
    "left": [
        ("j", [20, 37, 38, 39]), ("v", 5361), ("j", [25, 26, 27]), ("v", 4933),
        ("j", [28, 29, 30]), ("v", 5058), ("j", [34, 35, 36]), ("v", 5169),
        ("j", [31, 32, 33]), ("v", 5286),
    ],
    "right": [
        ("j", [21, 52, 53, 54]), ("v", 8079), ("j", [40, 41, 42]), ("v", 7669),
        ("j", [43, 44, 45]), ("v", 7794), ("j", [49, 50, 51]), ("v", 7905),
        ("j", [46, 47, 48]), ("v", 8022),
    ],
}  # fmt: skip
_INPUTS = ("global_orient", "body_pose", "left_hand_pose", "right_hand_pose", "jaw_pose",
           "leye_pose", "reye_pose", "betas", "expression", "transl")  # fmt: skip


@lru_cache(maxsize=4)
def smplx_layer(model_dir: str, device: str):
    """Neutral SMPL-X layer of SOKE's evaluation (cached per model directory and device)."""
    try:
        import smplx
    except ImportError as err:
        raise ImportError(
            'the sign production metrics need smplx: pip install "visual-language-toolkit[production-eval]"'
        ) from err

    no_params = {f"create_{name}": False for name in _INPUTS}
    layer = smplx.create(model_dir, "smplx", gender="NEUTRAL", use_pca=False, use_face_contour=True,
                         num_betas=10, num_expression_coeffs=10, **no_params)  # fmt: skip
    return layer.to(device)


@lru_cache(maxsize=4)
def hand_regressors(model_dir: str, device: str):
    """{'left', 'right'}: (21, V) regressors from the posed mesh to the hand joints."""
    import torch

    joint_reg = smplx_layer(model_dir, device).J_regressor.cpu().numpy()
    out = {}
    for side, points in _HAND_POINTS.items():
        # a "v" row is one-hot on the fingertip vertex
        rows = [
            joint_reg[i] if kind == "j" else np.eye(1, joint_reg.shape[1], i) for kind, i in points
        ]
        out[side] = torch.from_numpy(np.concatenate(rows)).float().to(device)
    return out


def find_asset(root: str | Path, name: str) -> Path:
    """``name`` in ``root`` or its ``smplx/``, ``flame/`` or ``shared/`` folder (flat or weights-cache layout)."""
    for folder in ("", "smplx", "flame", "shared"):
        if (Path(root) / folder / name).exists():
            return Path(root) / folder / name
    raise FileNotFoundError(f"{name} not found in {root} (or its smplx/, flame/, shared/ folders)")


def resolve_model_root(
    arg: str | Path | None, env: str, weights: tuple[str, ...], what: str
) -> Path:
    """``arg``, else ``$env`` (empty counts as unset), else the weights-cache root of ``weights``."""
    path = arg or os.environ.get(env) or None
    if path is None:
        from vlt.extraction.weights import get_weight_path

        found = [p.absolute() for name in weights if (p := get_weight_path(name))]
        roots = {p.parents[1] for p in found}  # <root>/smplx/SMPLX_NEUTRAL.npz, <root>/flame/...
        if len(found) < len(weights) or len(roots) > 1 or found[0].parent.name != "smplx":
            raise FileNotFoundError(
                f"{what} not found in one weights folder: pass it, set {env}, or run `vlt download-weights`"
            )
        path = roots.pop()
    return Path(path)


def resolve_smplx_dir(model_dir: str | Path | None = None) -> str:
    """Directory holding ``smplx/SMPLX_NEUTRAL.npz``: argument, ``VLT_SMPLX_DIR``, or the weights cache."""
    return str(
        resolve_model_root(model_dir, "VLT_SMPLX_DIR", ("smplx_model",), "SMPL-X (--smplx-dir)")
    )


def features_to_joints(
    features: np.ndarray, model_dir: str | Path | None = None, device: str = "cpu"
) -> dict[str, np.ndarray]:
    """``body`` (T, 144, 3), ``lhand`` / ``rhand`` (T, 21, 3), ``vertices`` (T, 10475, 3) in metres.

    Neutral SMPL-X, render betas, zero root, spine and expression (face landmarks follow the jaw
    only). SOKE drops the spine (body_pose joints 2, 5, 8) with the lower body, so it is not posed.
    """
    features = np.asarray(features, dtype=np.float32)
    if features.ndim != 2 or features.shape[1] != NUM_FEATURES:
        raise ValueError(f"expected (T, {NUM_FEATURES}) features, got {features.shape}")
    import torch

    model_dir = resolve_smplx_dir(model_dir)
    layer = smplx_layer(model_dir, device)
    feats = torch.as_tensor(features, device=device)  # (T, 184)
    num_frames = len(feats)
    with torch.no_grad(), torch.autocast(torch.device(device).type, enabled=False):
        # SOKE subtracts the hand mean, the layer adds it back: kept for bit-exact parity
        pose_mean = layer.pose_mean.to(feats)
        feats = feats.clone()
        lhand, rhand = FEATURE_SLICES["lhand"], FEATURE_SLICES["rhand"]
        feats[:, lhand] -= pose_mean[75:120]
        feats[:, rhand] -= pose_mean[120:165]
        body = torch.zeros(num_frames, 21, 3, device=device)
        body[:, BODY_JOINTS] = feats[:, FEATURE_SLICES["body"]].reshape(-1, 10, 3)
        zeros = torch.zeros(num_frames, 3, device=device)
        out = layer(
            betas=torch.tensor([RENDER_BETAS], device=device).repeat(num_frames, 1),
            body_pose=body.reshape(num_frames, 63),
            global_orient=zeros,
            left_hand_pose=feats[:, lhand],
            right_hand_pose=feats[:, rhand],
            jaw_pose=feats[:, FEATURE_SLICES["jaw"]],
            leye_pose=zeros,
            reye_pose=zeros,
            expression=torch.zeros(num_frames, 10, device=device),
        )
        regressors = hand_regressors(model_dir, device)
        posed = {"body": out.joints, "vertices": out.vertices}
        posed |= {f"{s[0]}hand": torch.matmul(reg, out.vertices) for s, reg in regressors.items()}
    return {key: value.cpu().numpy() for key, value in posed.items()}


def clip_from_features(
    generated: np.ndarray,
    reference: np.ndarray,
    model_dir: str | Path | None = None,
    device: str = "cpu",
) -> dict[str, np.ndarray]:
    """``score_clip`` input from generated and reference (T, 184) features."""
    clip = {}
    for side, feats in (("rst", generated), ("ref", reference)):
        joints = features_to_joints(feats, model_dir, device)
        clip.update({f"{part}_{side}": joints[part] for part in ("body", "lhand", "rhand")})
    return clip


def evaluate_clip(
    generated: str | Path | np.ndarray,
    reference: str | Path | np.ndarray,
    fps: float = 25.0,
    target_fps: float = 25.0,
    dataset: str | None = None,
    pa: bool = True,
    face: bool = False,
    model_dir: str | Path | None = None,
    smplfx_assets: str | Path | None = None,
    device: str = "cpu",
    ref_fps: float | None = None,
) -> dict[str, float]:
    """Motion (and ``face``) columns of a generated / reference pair of SMPL-FX fit H5s or (T, 184) arrays.

    Args:
        fps: Frame rate of array inputs (H5 files carry their own).
        target_fps: Without ``dataset``, both sides are resampled to this rate before scoring. Face
            columns always use this rate.
        dataset: how2sign / csl / phoenix applies SOKE's frame protocol to the joint columns
            (:func:`~vlt.metrics.sign_production.apply_soke_protocol`) at each side's native rate,
            with no resampling, as SOKE does; face columns score every frame.
        model_dir: SMPL-X directory (:func:`resolve_smplx_dir`).
        smplfx_assets: SMPL-FX root (:func:`~vlt.metrics.face.resolve_smplfx_assets`).
        ref_fps: Frame rate of an array ``reference`` when it differs from ``fps``.
    """
    from vlt.metrics.smplfx_features import load_smplfx_features

    sides = [
        (x, rate) if isinstance(x, np.ndarray) else load_smplfx_features(x)
        for x, rate in ((generated, fps), (reference, fps if ref_fps is None else ref_fps))
    ]
    gen, ref = (resample_to_fps(feats, rate, target_fps) for feats, rate in sides)
    if dataset is None:
        clip = clip_from_features(gen, ref, model_dir, device)
    else:  # SOKE never resamples: its rate rule runs once from the native rate
        (gen_native, gen_fps), (ref_native, ref_fps) = sides
        clip = clip_from_features(gen_native, ref_native, model_dir, device)
        clip = apply_soke_protocol(clip, dataset, gen_fps, ref_fps)
    out = score_clip(clip, pa=pa, device=device)
    if face:
        from vlt.metrics.face import score_face

        out.update(score_face(gen, ref, smplfx_assets, device=device))
    return out
