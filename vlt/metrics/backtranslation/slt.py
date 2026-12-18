"""SLT back-translation (SignSparK BT, vendored in :mod:`.signspark_deps`) of (T, 184) features.

SOKE (Zuo et al.) evaluation protocol, see docs/tutorials/production_eval.md.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import torch

from vlt.extraction.smplfx_deps.rotation_conversions import (
    axis_angle_to_matrix,
    axis_angle_to_quaternion,
    matrix_to_rotation_6d,
    quaternion_to_axis_angle,
)
from vlt.metrics.backtranslation.scoring import SLT_BLEU, bt_scores
from vlt.metrics.backtranslation.signspark_deps import (
    back_translate,
    make_back_translation_model,
    pad_features,
)
from vlt.metrics.backtranslation.signspark_deps.data.text import normalize_text
from vlt.metrics.backtranslation.signspark_deps.helpers import load_config
from vlt.metrics.smplfx_features import FEATURE_SLICES, NUM_FEATURES, ROTATION_DIMS

PIPELINE_FPS = 25.0
EMBED_BATCH = 64


def to_bt_features(features: torch.Tensor) -> torch.Tensor:
    """(T, 184) axis-angle -> (T, 240) 6D rotations of the 10 body and 30 hand joints."""
    joints = features[:, : FEATURE_SLICES["rhand"].stop].reshape(len(features), 40, 3)
    return matrix_to_rotation_6d(axis_angle_to_matrix(joints)).reshape(len(features), 240)


def _slerp(q0: torch.Tensor, q1: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    dot = (q0 * q1).sum(-1, keepdim=True)
    q1 = torch.where(dot < 0, -q1, q1)
    omega = torch.acos(dot.abs().clamp(max=1.0))
    sin_omega = torch.sin(omega)
    near = sin_omega < 1e-6
    a = torch.where(near, 1 - weight, torch.sin((1 - weight) * omega) / sin_omega.clamp(min=1e-6))
    b = torch.where(near, weight, torch.sin(weight * omega) / sin_omega.clamp(min=1e-6))
    q = a * q0 + b * q1
    return q / q.norm(dim=-1, keepdim=True)


def to_native_rate(features: np.ndarray, native_fps: float | None) -> np.ndarray:
    """Resample (T, 184) float32 features from 25 fps to ``native_fps``: slerp on rotations, lerp on the rest.

    None or a rate within 0.5 fps returns the input unchanged.
    """
    if not len(features) or native_fps is None or abs(native_fps - PIPELINE_FPS) <= 0.5:
        return features
    if native_fps <= 0:
        raise ValueError(f"native_fps must be positive, got {native_fps}")
    num_out = max(1, round(len(features) * native_fps / PIPELINE_FPS))
    times = np.minimum(np.arange(num_out) * (PIPELINE_FPS / native_fps), len(features) - 1)
    start = np.floor(times).astype(int)
    weight = (times - start).astype(np.float32)[:, None]
    x0, x1 = features[start], features[np.minimum(start + 1, len(features) - 1)]
    out = x0 * (1 - weight) + x1 * weight  # (T_out, 184)
    q0, q1 = (
        axis_angle_to_quaternion(torch.from_numpy(x[:, ROTATION_DIMS]).reshape(num_out, -1, 3))
        for x in (x0, x1)
    )
    q = _slerp(q0, q1, torch.from_numpy(weight)[:, None])
    q = torch.where(q[..., :1] < 0, -q, q)
    out[:, ROTATION_DIMS] = quaternion_to_axis_angle(q).reshape(num_out, -1).numpy()
    return out


def frechet_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Fréchet distance of the Gaussians fitted to (N, H) and (M, H) features, two or more rows each."""
    from scipy import linalg

    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    cov_a, cov_b = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    root = linalg.sqrtm(cov_a @ cov_b)
    if not np.isfinite(root).all():  # singular covariances: small diagonal, as pytorch-fid
        offset = np.eye(len(cov_a)) * 1e-6
        root = linalg.sqrtm((cov_a + offset) @ (cov_b + offset))
    return float(((a.mean(0) - b.mean(0)) ** 2).sum() + np.trace(cov_a + cov_b - 2 * root.real))


class SLTBackTranslator:
    """One SignSparK BT model directory, its data config and text normalisation."""

    def __init__(self, model_dir: str | Path, device: str | None = None):
        self.data_cfg = load_config(Path(model_dir) / "config.yaml")["data"]
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = make_back_translation_model(model_dir, use_cuda=False).to(self.device)

    def features(self, features: np.ndarray, native_fps: float | None = None) -> torch.Tensor:
        """(T, 184) features at 25 fps -> (T', 240) model input; (T, >= 240) model input is only truncated."""
        max_frames = self.data_cfg.get("max_sgn_length", 300)
        features = np.asarray(features, np.float32)
        if features.shape[1] != NUM_FEATURES:
            # SignSparK LMDBs also store the face, after the 240 columns the model reads
            return torch.from_numpy(features[:max_frames, :240])
        return to_bt_features(torch.from_numpy(to_native_rate(features, native_fps)[:max_frames]))

    def translate(self, poses: Sequence[torch.Tensor]) -> list[str]:
        """Back-translate model-input tensors, in order."""
        return back_translate(model=self.model, poses=poses)

    @torch.no_grad()
    def embed(self, poses: Sequence[torch.Tensor]) -> np.ndarray:
        """(N, H) mean-pooled encoder features of non-empty sequences."""
        out = []
        for start in range(0, len(poses), EMBED_BATCH):
            batch = pad_features(poses[start : start + EMBED_BATCH])
            sgn, mask, lengths = (x.to(self.device) for x in batch)
            enc, _ = self.model.encode(sgn, mask, lengths)  # (B, T, H)
            keep = mask.transpose(1, 2).float()  # (B, T, 1)
            out.append(((enc * keep).sum(1) / keep.sum(1)).float().cpu().numpy())
        return np.concatenate(out)

    def references(self, texts: Sequence[str]) -> list[str]:
        """Reference sentences normalised as in training, but whitespace-tokenised as SOKE does."""
        lower = self.data_cfg.get("txt_lowercase", True)
        punct = self.data_cfg.get("normalize_punctuation", True)
        return [" ".join(normalize_text(t, str.split, lower, punct)) for t in texts]


def scoring_language(data_cfg: Mapping) -> str:
    """``"zh"`` (per-character scoring) for a CSL-Daily model config, else ``"other"``.

    Matches upstream ``score_translations``: any ``version`` containing ``csldaily``, any case.
    """
    return "zh" if "csldaily" in str(data_cfg.get("version", "")).lower() else "other"


def evaluate_slt(
    translator: SLTBackTranslator,
    generated: Mapping[str, np.ndarray],
    reference: Mapping[str, np.ndarray],
    texts: Mapping[str, str],
    native_fps: Mapping[str, float] | None = None,
) -> tuple[dict[str, float], dict[str, dict[str, str]]]:
    """BT scores of generated (``_rst``) and reference (``_ref``) poses for one language.

    Args:
        translator: The language's :class:`SLTBackTranslator`.
        generated: Clip id -> (T, 184) features at 25 fps.
        reference: Clip id -> (T, 184) features at the native rate, or (T, >= 240) 6D model input.
        texts: Clip id -> reference sentence.
        native_fps: Clip id -> rate the generated clip is resampled to (How2Sign only).

    Returns:
        Scores (:func:`.scoring.bt_scores` columns ``_rst`` / ``_ref``, ``fid`` with two or more
        clips, ``bleu4_norm`` = rst / ref) and, per clip id, the ``reference`` sentence and the
        ``rst`` / ``ref`` back-translations.
    """
    ids = list(generated)
    poses = {
        "rst": [translator.features(generated[i], (native_fps or {}).get(i)) for i in ids],
        "ref": [translator.features(reference[i]) for i in ids],
    }
    refs = translator.references([texts[i] for i in ids])
    hyps = {tag: translator.translate(p) for tag, p in poses.items()}
    language = scoring_language(translator.data_cfg)
    scores = {
        f"{column}_{tag}": value
        for tag in hyps
        for column, value in bt_scores(hyps[tag], refs, language, SLT_BLEU).items()
    }
    pairs = [(r, g) for r, g in zip(poses["ref"], poses["rst"]) if len(r) and len(g)]
    if len(pairs) > 1:
        scores["fid"] = frechet_distance(*(translator.embed(side) for side in zip(*pairs)))
    if scores["bleu4_ref"] > 0:
        scores["bleu4_norm"] = scores["bleu4_rst"] / scores["bleu4_ref"]
    rows = zip(ids, refs, hyps["rst"], hyps["ref"])
    return scores, {i: {"reference": r, "rst": h, "ref": g} for i, r, h, g in rows}
