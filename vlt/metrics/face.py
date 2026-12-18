"""SMPL-FX face metrics (SOKE ``FaceMetrics``) in mm; see docs/tutorials/production_eval.md."""

from __future__ import annotations

import pickle
from functools import lru_cache
from pathlib import Path

import numpy as np

from vlt.metrics.body_adapters import find_asset, resolve_model_root
from vlt.metrics.dtw import dtw_accumulate, pad_to_length
from vlt.metrics.smplfx_features import BODY_JOINTS, FEATURE_SLICES, NUM_FEATURES

REGIONS = {"all": "face", "mouth": "lips", "brows": "forehead", "eyes": "eye_region"}
COLUMNS = (*(f"FACEVPE_{r}" for r in REGIONS), "DTWNORM_FACE", "DTWGT_FACE", "VPE_all")
DTW_STRIDE, DTW_CHUNK = 4, 64  # face DTW on every 4th face vertex, 64 rows at a time


def resolve_smplfx_assets(assets: str | Path | None = None) -> Path:
    """Root with ``smplx/`` and ``flame/``: argument, ``VLT_SMPLFX_ASSETS``, or the weights cache."""
    names = ("smplx_model", "smplfx_flame_model", "smplfx_flame_masks", "smplfx_flame_corr")
    return resolve_model_root(assets, "VLT_SMPLFX_ASSETS", names, "SMPL-FX (--smplfx-assets)")


def build_smplfx_layer(assets: str | Path | None = None, device: str = "cpu"):
    """Neutral SMPL-FX layer (300 FLAME betas, 50 expressions, eyelids), cached per assets and device."""
    return _cached_layer(str(resolve_smplfx_assets(assets).resolve()), str(device))


@lru_cache(maxsize=4)
def _cached_layer(assets: str, device: str):
    import sys

    from vlt.extraction.smplfx_deps.smpl_fx.body_models import SMPLFX

    # The FLAME / SMPL-X pickles reference chumpy (no dependency, broken on recent Python): use VLT's stub.
    if "chumpy" not in sys.modules:
        try:
            import chumpy  # noqa: F401
        except (ImportError, AttributeError):
            from vlt.extraction.wilor_deps import chumpy_stub

            sys.modules["chumpy"] = chumpy_stub

    root = Path(assets)
    # A flat asset folder may ship SMPLX_NEUTRAL.pkl; the weights cache has the .npz of the same model.
    ext = "pkl" if (root / "smplx" / "SMPLX_NEUTRAL.pkl").exists() else "npz"
    layer = SMPLFX(
        model_path=str(root), corr_fname=str(find_asset(root, "SMPL-X__FLAME_vertex_ids.npy")),
        gender="neutral", num_betas=10, num_betas_flame=300, num_expression_coeffs=50, use_pca=False,
        ext=ext, ext_flame="pkl", batch_size=1, flat_hand_mean=True, use_eyelids=True, neck_blend="native",
    )  # fmt: skip
    return layer.to(device).eval()


@lru_cache(maxsize=4)
def _flame_regions(assets: str) -> dict[str, np.ndarray]:
    """SMPL-FX vertex ids of each FLAME region in :data:`REGIONS`."""
    root = Path(assets)
    with open(find_asset(root, "FLAME_masks.pkl"), "rb") as f:
        masks = pickle.load(f, encoding="latin1")
    corr = np.load(find_asset(root, "SMPL-X__FLAME_vertex_ids.npy"))
    return {name: corr[np.asarray(masks[region])] for name, region in REGIONS.items()}


def face_vertices(layer, features: np.ndarray, device: str = "cpu"):
    """(T, 184) features -> (T, V, 3) SMPL-FX vertices (torch) at zero root, spine, shape and translation.

    The spine stays at rest, as in the joint columns (SOKE does not pose it).
    """
    if features.shape[1:] != (NUM_FEATURES,):  # wider layouts would be sliced silently
        raise ValueError(f"expected (T, {NUM_FEATURES}) features, got {features.shape}")
    import torch

    feats = torch.from_numpy(np.ascontiguousarray(features)).float().to(device)
    num_frames = len(feats)
    body = feats.new_zeros(num_frames, 21, 3)
    body[:, BODY_JOINTS] = feats[:, FEATURE_SLICES["body"]].reshape(num_frames, 10, 3)
    zeros = torch.zeros(num_frames, 3, device=device)
    with torch.no_grad():
        out = layer(
            betas=torch.zeros(num_frames, 10, device=device),
            shape=torch.zeros(num_frames, 300, device=device),
            global_orient=zeros,
            body_pose=body.reshape(num_frames, 63),
            left_hand_pose=feats[:, FEATURE_SLICES["lhand"]],
            right_hand_pose=feats[:, FEATURE_SLICES["rhand"]],
            jaw_pose=feats[:, FEATURE_SLICES["jaw"]],
            expression=feats[:, FEATURE_SLICES["expression"]],
            eyelid_params=feats[:, FEATURE_SLICES["eyelids"]],
            leye_pose=zeros,
            reye_pose=zeros,
        )
    return out.vertices


def canonical_head(features: np.ndarray) -> np.ndarray:
    """Body at rest (the spine never is posed): the head stops moving, jaw, expression and eyelids still do."""
    out = np.array(features, copy=True)
    out[:, FEATURE_SLICES["body"]] = 0
    return out


def score_face(
    generated: np.ndarray,
    reference: np.ndarray,
    assets: str | Path | None = None,
    device: str = "cpu",
) -> dict[str, float]:
    """Every face column (:data:`COLUMNS`, mm) for one clip of (T', 184) generated and (T, 184) reference features."""
    raw, ref = (np.asarray(x, dtype=np.float32) for x in (generated, reference))
    import torch

    assets = str(resolve_smplfx_assets(assets).resolve())
    layer, regions = build_smplfx_layer(assets, device), _flame_regions(assets)
    with torch.autocast(torch.device(device).type, enabled=False):
        v_ref = face_vertices(layer, canonical_head(ref), device)
        v_raw = face_vertices(layer, canonical_head(raw), device)
        v_rst = torch.from_numpy(pad_to_length(v_raw.cpu().numpy(), len(ref))).to(v_raw)
        out = {
            f"FACEVPE_{name}": float((v_rst[:, idx] - v_ref[:, idx]).norm(dim=-1).mean() * 1000)
            for name, idx in regions.items()
        }
        sub_raw, sub_ref = (v[:, regions["all"][::DTW_STRIDE]] for v in (v_raw, v_ref))
        cost = torch.cat(
            [
                (sub_raw[s : s + DTW_CHUNK, None] - sub_ref[None]).norm(dim=-1).mean(-1)
                for s in range(0, len(sub_raw), DTW_CHUNK)
            ]
        )  # (T', T) mean vertex distance
        total, path_len = dtw_accumulate(cost.double().cpu().numpy())
        out["DTWNORM_FACE"] = 1000 * total / path_len
        out["DTWGT_FACE"] = 1000 * total / len(ref)
        full_ref = face_vertices(layer, ref, device)
        full_rst = face_vertices(layer, pad_to_length(raw, len(ref)), device)
        out["VPE_all"] = float((full_rst - full_ref).norm(dim=-1).mean() * 1000)
    return out
