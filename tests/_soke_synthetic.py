"""Seeded synthetic joints and (T, 184) features of the sign production tests (no dataset content)."""

from __future__ import annotations

import numpy as np

# case -> (generated frames, reference frames, joints, scored joints or None)
JOINT_CASES = {"a": (40, 25, 45, None), "b": (25, 40, 45, None), "c": (30, 30, 60, list(range(30))),
               "d": (1, 12, 45, None)}  # fmt: skip
# clip -> (SOKE dataset protocol, generated frames, reference frames)
JOINT_CLIPS = {"clip_a": ("how2sign", 70, 84), "clip_b": ("csl", 96, 30),
               "clip_c": ("phoenix", 60, 75)}  # fmt: skip
FEATURE_CLIPS = {**JOINT_CLIPS, "clip_b": ("csl", 96, 88)}
PARTS = {"body": 144, "lhand": 21, "rhand": 21}


def joint_cases() -> dict[str, tuple[np.ndarray, np.ndarray, list[int] | None]]:
    """(generated (T1, J, 3), reference (T2, J, 3), scored joints) per case, standard normal.

    Entry ``rigid``: two (20, 3) point sets for Procrustes, drawn last.
    """
    rng = np.random.default_rng(0)
    out = {}
    for case, (num_rst, num_ref, num_joints, wanted) in JOINT_CASES.items():
        out[case] = (
            rng.normal(size=(num_rst, num_joints, 3)),
            rng.normal(size=(num_ref, num_joints, 3)),
            wanted,
        )
    out["rigid"] = rng.normal(size=(20, 3)), rng.normal(size=(20, 3)), None
    return out


def _smooth(
    rng: np.random.Generator, num_frames: int, shape: tuple[int, ...], scale: np.ndarray
) -> np.ndarray:
    """Per-dim offset plus two random sinusoids, (T, *shape)."""
    t = np.arange(num_frames).reshape(-1, *([1] * len(shape))) / 25.0
    offset = rng.normal(size=shape) * scale
    wave = sum(
        rng.normal(size=shape) * scale * 0.5
        * np.sin(2 * np.pi * rng.uniform(0.2, 2.0, shape) * t + rng.uniform(0, 6.3, shape))
        for _ in range(2)
    )  # fmt: skip
    return offset + wave


def _warp(ref: np.ndarray, num_frames: int) -> np.ndarray:
    """Linear time resampling of (T, ...) to ``num_frames``."""
    flat = ref.reshape(len(ref), -1)
    src = np.linspace(0, len(ref) - 1, num_frames)
    out = [np.interp(src, np.arange(len(ref)), flat[:, d]) for d in range(flat.shape[1])]
    return np.stack(out, 1).reshape(num_frames, *ref.shape[1:])


def joint_clips() -> dict[str, tuple[str, dict[str, np.ndarray]]]:
    """(dataset, ``score_clip`` input) per clip: float32 joints in metres; generated = warped reference + noise."""
    rng = np.random.default_rng(144)
    out = {}
    for name, (dataset, num_rst, num_ref) in JOINT_CLIPS.items():
        clip = {}
        for part, num_joints in PARTS.items():
            scale = np.full((num_joints, 3), 0.3 if part == "body" else 0.08)
            ref = _smooth(rng, num_ref, (num_joints, 3), scale)
            rst = _warp(ref, num_rst) + 0.1 * _smooth(rng, num_rst, (num_joints, 3), scale)
            clip[f"{part}_rst"] = rst.astype(np.float32)
            clip[f"{part}_ref"] = ref.astype(np.float32)
        out[name] = (dataset, clip)
    return out


def _features(rng: np.random.Generator, num_frames: int) -> np.ndarray:
    """Smooth (T, 184) features (radians / FLAME units)."""
    scale = np.full(184, 0.25)
    scale[123:173], scale[173:175], scale[175:184] = 0.8, 0.3, 0.08
    return _smooth(rng, num_frames, (184,), scale).astype(np.float32)


def feature_pairs() -> dict[str, tuple[str, np.ndarray, np.ndarray]]:
    """(dataset, generated (T1, 184), reference (T2, 184)) per clip; generated = warped reference + noise."""
    rng = np.random.default_rng(184)
    out = {}
    for name, (dataset, num_rst, num_ref) in FEATURE_CLIPS.items():
        ref = _features(rng, num_ref)
        rst = (_warp(ref, num_rst) + 0.3 * _features(rng, num_rst)).astype(np.float32)
        out[name] = (dataset, rst, ref)
    return out
