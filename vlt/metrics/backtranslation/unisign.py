"""Uni-Sign back-translation of (T, 184) SMPL-FX features.

SMPL-FX posed with the clip's shape -> COCO-WholeBody keypoints through the dataset's typical
camera -> Uni-Sign -> text. Upstream Uni-Sign has no licence, so it is not vendored: pass a clone
of github.com/ZechengLi19/Uni-Sign @ eed438b (``unisign_root`` or ``VLT_UNISIGN_ROOT``). Kits and
checkpoints: docs/tutorials/production_eval.md.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from vlt.metrics.backtranslation.scoring import DEFAULT_BLEU, bt_scores
from vlt.metrics.face import build_smplfx_layer, resolve_smplfx_assets
from vlt.metrics.smplfx_features import BODY_JOINTS, FEATURE_SLICES, NUM_FEATURES, SPINE_JOINTS

LANGUAGES = {"asl": "English", "csl": "Chinese", "dgs": "German"}
SPOKEN_CODES = {"English": "en", "Chinese": "zh", "German": "de"}
POSE_FPS = 25.0  # rate of the generated (T, 184) features
MAX_FRAMES = 256  # Uni-Sign's --max_length: longer clips are strided down
BATCH_SIZE = 32

# COCO-WholeBody keypoint -> SMPL-FX joint (127-joint output). Arms, hands and eyes as SOKE's
# RTM map, plus nose, ears, hips, knees and ankles; face 23..90 = FLAME's 68 landmarks (computed
# from the vertices); feet stay empty.
_RTM_IDX = [6, 8, 10, 5, 7, 9] + list(range(112, 133)) + list(range(91, 112)) + [2, 1]
_SMPLX_IDX = (
    [17, 19, 21, 16, 18, 20]
    + [21, 52, 53, 54, 71, 40, 41, 42, 72, 43, 44, 45, 73, 49, 50, 51, 74, 46, 47, 48, 75]
    + [20, 37, 38, 39, 66, 25, 26, 27, 67, 28, 29, 30, 68, 34, 35, 36, 69, 31, 32, 33, 70]
    + [24, 23]
)
COCO_TO_SMPLX: dict[int, int] = {
    **dict(zip(_RTM_IDX, _SMPLX_IDX)),
    **{0: 55, 3: 59, 4: 58, 11: 1, 12: 2, 13: 4, 14: 5, 15: 7, 16: 8},
}
FACE_KEYPOINTS = range(23, 91)


@dataclass
class View:
    """A dataset's typical camera: root orientation (axis-angle), translation, K, [R|t], image size."""

    orient: np.ndarray
    transl: np.ndarray
    K: np.ndarray
    RT: np.ndarray
    image_size: np.ndarray


@dataclass
class ClipInfo:
    """A test clip's reference text, SMPL-X betas (10,), FLAME shape (300,) and native fps."""

    text: str
    betas: np.ndarray
    face_shape: np.ndarray
    fps: float


@dataclass
class Kit:
    """One language's evaluation kit (see :func:`load_kit`)."""

    language: str
    clips: dict[str, ClipInfo]
    view: View
    profile: np.ndarray  # (133,) typical detector confidence per keypoint


def load_kit(language: str, root: str | Path) -> Kit:
    """Read the kit ``<root>/<language>/{clips,view,profile}.json``."""
    folder = Path(root) / language
    clips = {
        cid: ClipInfo(c["text"], np.asarray(c["betas"]), np.asarray(c["face_shape"]), c["fps"])
        for cid, c in json.loads((folder / "clips.json").read_text("utf-8")).items()
    }
    view = json.loads((folder / "view.json").read_text())
    profile = np.asarray(json.loads((folder / "profile.json").read_text()))
    return Kit(
        language, clips, View(**{k: np.asarray(v, np.float32) for k, v in view.items()}), profile
    )


def build_kit(
    language: str,
    texts: Mapping[str, str],
    fps: Mapping[str, float],
    base: str | Path,
    root: str | Path,
    fits_dir: str | Path | None = None,
) -> Kit:
    """Write the kit of your test clips to ``<root>/<language>/`` and load it.

    Args:
        language: Kit language (asl / csl / dgs).
        texts: Clip id -> reference sentence.
        fps: Clip id -> native frame rate of the clip (the rate the BT model was trained on).
        base: Kit base folder: ``view.json``, ``profile.json`` and ``shape.json`` (the dataset's
            mean ``betas`` and ``face_shape``).
        root: Where to write the kit.
        fits_dir: VLT SMPL-FX fits ``<id>_smplfx.h5``; each clip then takes its own fitted shape
            (the per-clip protocol of the stored runs) instead of the mean shape.
    """
    base, folder = Path(base), Path(root) / language
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("view.json", "profile.json"):
        shutil.copyfile(base / name, folder / name)
    if fits_dir is None:
        mean = json.loads((base / "shape.json").read_text())
        shapes = {cid: mean for cid in texts}
    else:
        import h5py

        shapes = {}
        for cid in texts:
            with h5py.File(Path(fits_dir) / f"{cid}_smplfx.h5", "r") as f:
                params = f["params/smplx"]
                shapes[cid] = {
                    "betas": params["betas"][0, 0].tolist(),
                    "face_shape": params["shape"][0, 0].tolist(),
                }
    clips = {
        cid: {"text": text, **shapes[cid], "fps": float(fps[cid])} for cid, text in texts.items()
    }
    (folder / "clips.json").write_text(json.dumps(clips, ensure_ascii=False), "utf-8")
    return load_kit(language, root)


@lru_cache(maxsize=4)
def _landmark_embedding(assets: Path) -> tuple[np.ndarray, np.ndarray]:
    """FLAME's 68 landmarks (faces, barycentric coordinates): DECA's file, or the one with eyes."""
    names = ("landmark_embedding.npy", "landmark_embedding_with_eyes.npy")
    path = next((p for p in (assets / "flame" / n for n in names) if p.exists()), None)
    if path is None:
        raise FileNotFoundError(f"FLAME landmark embedding not found in {assets / 'flame'}")
    emb = np.load(path, allow_pickle=True, encoding="latin1").item()
    return (
        np.asarray(emb["full_lmk_faces_idx"]).reshape(-1)[:68],
        np.asarray(emb["full_lmk_bary_coords"]).reshape(-1, 3)[:68],
    )


def _pose(layer, features: np.ndarray, clip: ClipInfo, view: View, device: str):
    """SMPL-FX ``(vertices, joints)`` with the clip's shape, the view's root and the eyelids open."""
    import torch

    feats = torch.from_numpy(np.ascontiguousarray(features)).float().to(device)
    num_frames = len(feats)

    def shared(value):  # (D,) -> (T, D), the same for every frame
        tensor = torch.as_tensor(np.asarray(value, np.float32), device=device)
        return tensor.reshape(1, -1).expand(num_frames, -1)

    body = feats.new_zeros(num_frames, 21, 3)
    body[:, BODY_JOINTS] = feats[:, FEATURE_SLICES["body"]].reshape(num_frames, 10, 3)
    body[:, SPINE_JOINTS] = feats[:, FEATURE_SLICES["spine"]].reshape(num_frames, 3, 3)
    zeros = feats.new_zeros(num_frames, 3)
    with torch.no_grad():
        out = layer(
            betas=shared(clip.betas),
            shape=shared(clip.face_shape),
            global_orient=shared(view.orient),
            body_pose=body.reshape(num_frames, 63),
            left_hand_pose=feats[:, FEATURE_SLICES["lhand"]],
            right_hand_pose=feats[:, FEATURE_SLICES["rhand"]],
            jaw_pose=feats[:, FEATURE_SLICES["jaw"]],
            expression=feats[:, FEATURE_SLICES["expression"]],
            eyelid_params=feats.new_zeros(num_frames, 2),
            leye_pose=zeros,
            reye_pose=zeros,
        )
    shift = shared(view.transl)[:, None]  # (T, 1, 3)
    return out.vertices + shift, out.joints + shift


def project_keypoints(
    features: np.ndarray,
    clip: ClipInfo,
    view: View,
    assets: str | Path | None = None,
    device: str = "cpu",
    chunk: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    """(T, 184) features -> (T, 133, 2) pixel keypoints and (T, 133) 0/1 scores through ``view``."""
    import torch

    if features.ndim != 2 or features.shape[1] != NUM_FEATURES:  # (T, 240) 6D would slice silently
        raise ValueError(f"expected (T, {NUM_FEATURES}) features, got {features.shape}")
    assets = resolve_smplfx_assets(assets)
    layer = build_smplfx_layer(assets, device)
    faces_idx, bary = _landmark_embedding(assets)
    triangles = layer.FLAME.faces_tensor.cpu().numpy()[faces_idx].reshape(-1)  # (68 * 3,)
    bary_weights = torch.from_numpy(bary).float().to(device)[None, :, :, None]  # (1, 68, 3, 1)
    num_frames = len(features)
    points = torch.zeros(num_frames, 133, 3, dtype=torch.float32, device=device)
    with torch.autocast(torch.device(device).type, enabled=False):
        for start in range(0, num_frames, chunk):
            vertices, joints = _pose(layer, features[start : start + chunk], clip, view, device)
            for coco, joint in COCO_TO_SMPLX.items():
                points[start : start + chunk, coco] = joints[:, joint]
            corners = vertices[:, layer.flame_corr][:, triangles].reshape(len(vertices), 68, 3, 3)
            points[start : start + chunk, 23:91] = (corners * bary_weights).sum(2)
        tensor = lambda v: torch.as_tensor(np.asarray(v, np.float32), device=device)  # noqa: E731
        cam = points @ tensor(view.RT[:, :3]).T + tensor(view.RT[:, 3])
        uv = cam @ tensor(view.K).T
        uv = uv[..., :2] / uv[..., 2:3].clamp(min=1e-3)
    scores = np.zeros((num_frames, 133), np.float16)
    scores[:, list(COCO_TO_SMPLX) + list(FACE_KEYPOINTS)] = 1
    return uv.cpu().numpy().astype(np.float32), scores


def resample_keypoints(
    keypoints: np.ndarray, scores: np.ndarray, src_fps: float, dst_fps: float
) -> tuple[np.ndarray, np.ndarray]:
    """Linear time resampling of (T, J, 2) keypoints and (T, J) scores."""
    if min(src_fps, dst_fps) <= 0:  # would silently collapse the clip to one frame
        raise ValueError(f"frame rates must be positive, got {src_fps} and {dst_fps}")
    if abs(src_fps - dst_fps) < 1e-3:
        return keypoints, scores
    num_out = max(1, round(len(keypoints) * dst_fps / src_fps))
    t_src, t_out = np.arange(len(keypoints)), np.linspace(0, len(keypoints) - 1, num_out)
    flat = keypoints.reshape(len(keypoints), -1)
    kp_out = np.stack([np.interp(t_out, t_src, flat[:, j]) for j in range(flat.shape[1])], 1)
    sc_out = np.stack([np.interp(t_out, t_src, scores[:, j]) for j in range(scores.shape[1])], 1)
    return (
        kp_out.reshape(num_out, *keypoints.shape[1:]).astype(np.float32),
        sc_out.astype(np.float32),
    )


def eval_frame_index(num_frames: int, max_length: int = MAX_FRAMES) -> np.ndarray:
    """All frames, or a uniform stride down to ``max_length`` (deterministic, unlike upstream's sampler)."""
    if num_frames <= max_length:
        return np.arange(num_frames)
    return np.linspace(0, num_frames - 1, max_length).round().astype(int)


def to_unisign_inputs(
    keypoints: np.ndarray, scores: np.ndarray, image_size: np.ndarray
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Pixels / max(W, H) on both axes, NaN keypoints get score 0; per-frame (1, 133, 2) / (1, 133)."""
    keypoints = np.asarray(keypoints, np.float32)
    scores = np.asarray(scores, np.float32)
    missing = np.isnan(keypoints).any(-1) | np.isnan(scores)
    extent = np.float32(max(np.asarray(image_size, np.float32)))
    keypoints = np.where(missing[..., None], 0.0, keypoints) / np.array(
        [extent, extent], np.float32
    )
    scores = np.where(missing, 0.0, scores)
    return list(keypoints[:, None]), list(scores[:, None])


def _import_unisign(root: str | Path | None) -> SimpleNamespace:
    """Upstream Uni-Sign's top-level modules from a local checkout."""
    path = root or os.environ.get("VLT_UNISIGN_ROOT") or None
    if path is None or not (Path(path) / "models.py").exists():
        raise FileNotFoundError(
            "Uni-Sign checkout not found: pass unisign_root or set VLT_UNISIGN_ROOT to a clone of "
            "github.com/ZechengLi19/Uni-Sign (commit eed438b) with pretrained_weight/mt5-base"
        )
    path = Path(path).resolve()
    names = ("config", "datasets", "models", "utils")
    stale = [
        n
        for n in names
        if n in sys.modules
        and Path(getattr(sys.modules[n], "__file__", None) or "/").resolve().parent != path
    ]
    if stale:  # e.g. Hugging Face `datasets`, or another package's top-level `utils`
        raise ImportError(
            f"modules {stale} are already imported from outside {path}; Uni-Sign's top-level "
            "modules share these names, so build UniSignBackTranslator first (or in a fresh process)"
        )
    if str(path) in sys.path:
        sys.path.remove(str(path))
    sys.path.insert(0, str(path))
    import config

    config.mt5_path = str(path / "pretrained_weight" / "mt5-base")  # upstream's path is relative
    import datasets
    import models
    import utils

    return SimpleNamespace(models=models, datasets=datasets, utils=utils)


class UniSignBackTranslator:
    """A fine-tuned Uni-Sign pose-only model translating projected keypoints to text."""

    def __init__(
        self,
        checkpoint: str | Path,
        spoken: str,  # "German", or a kit language ("dgs")
        unisign_root: str | Path | None = None,
        device: str = "cuda",
    ) -> None:
        import torch

        self.upstream = _import_unisign(unisign_root)
        args = self.upstream.utils.get_args_parser().parse_args([])
        model = self.upstream.models.Uni_Sign(args)
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)["model"]
        model.load_state_dict(state, strict=True)
        model.lang = LANGUAGES.get(
            spoken, spoken
        )  # upstream prompts "Translate sign language video to {lang}: "
        self.model = model.to(device).eval()
        self.device = torch.device(device)

    def _batch(self, items: Sequence[tuple[str, np.ndarray, np.ndarray, np.ndarray]]):
        samples: list[tuple] = []
        for cid, keypoints, scores, image_size in items:
            idx = eval_frame_index(len(keypoints))
            skeletons, confs = to_unisign_inputs(keypoints[idx], scores[idx], image_size)
            parts = self.upstream.datasets.load_part_kp(skeletons, confs, force_ok=True)
            samples.append((cid, parts, "", "", {}))
        collate = self.upstream.datasets.Base_Dataset.collate_fn
        return collate(SimpleNamespace(rgb_support=False), samples)

    def translate(
        self, items: Sequence[tuple[str, np.ndarray, np.ndarray, np.ndarray]]
    ) -> list[str]:
        """Back-translate (clip id, (T, 133, 2) px keypoints, (T, 133) scores, image size) items, in order."""
        import torch

        hyps: list[str] = []
        for start in range(0, len(items), BATCH_SIZE):
            src_input, tgt_input = self._batch(items[start : start + BATCH_SIZE])
            src_input = {
                k: (
                    v.to(self.device, torch.float32 if v.is_floating_point() else v.dtype)
                    if torch.is_tensor(v)
                    else v
                )
                for k, v in src_input.items()
            }
            with torch.no_grad(), torch.autocast(self.device.type, dtype=torch.bfloat16):
                stack_out = self.model(src_input, tgt_input)
                out = self.model.generate(stack_out, max_new_tokens=100, num_beams=4)
            hyps += self.model.mt5_tokenizer.batch_decode(out, skip_special_tokens=True)
        return hyps


def back_translate(
    poses: Mapping[str, np.ndarray],
    kit: Kit,
    translator: UniSignBackTranslator,
    assets: str | Path | None = None,
    device: str | None = None,
    pose_fps: float = POSE_FPS,
) -> dict[str, dict[str, str]]:
    """Back-translate generated (T, 184) features of test clips: ``{clip id: {"hyp", "ref"}}``.

    Every id must be a clip of the kit; empty sequences give an empty hypothesis. The output keeps
    the input order. ``device`` (projection) defaults to the translator's.
    """
    device = device or str(translator.device)
    unknown = [cid for cid in poses if cid not in kit.clips]
    if unknown:
        raise ValueError(
            f"{len(unknown)} ids are not clips of the {kit.language} kit: {unknown[:3]}"
        )
    items = []
    for cid, feats in poses.items():
        if len(feats):
            clip = kit.clips[cid]
            keypoints, scores = project_keypoints(
                np.asarray(feats, np.float32), clip, kit.view, assets, device
            )
            scores = scores.astype(np.float32) * kit.profile
            keypoints, scores = resample_keypoints(keypoints, scores, pose_fps, clip.fps)
            items.append((cid, keypoints, scores, kit.view.image_size))
    hyps = dict(zip([item[0] for item in items], translator.translate(items)))
    return {cid: {"hyp": hyps.get(cid, ""), "ref": kit.clips[cid].text} for cid in poses}


def score_back_translations(results: Mapping[str, Mapping[str, str]], language: str) -> dict:
    """:func:`.scoring.bt_scores` (``DEFAULT_BLEU``) of :func:`back_translate` output for asl / csl / dgs."""
    hyps = [r["hyp"] for r in results.values()]
    refs = [r["ref"] for r in results.values()]
    return bt_scores(hyps, refs, SPOKEN_CODES[LANGUAGES[language]], DEFAULT_BLEU)
