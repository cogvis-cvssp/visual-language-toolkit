"""Seeded synthetic (T, 184) features for the SLT back-translation tests (no dataset motion)."""

from __future__ import annotations

import hashlib

import numpy as np

STORES = {"asl": "How2Sign", "csl": "CSL-Daily", "dgs": "PHOENIX-2014T"}


def synthetic_features(seed: int) -> dict[str, np.ndarray]:
    """Three clips of smooth random poses (rotations within about 0.5 rad)."""
    rng = np.random.default_rng(seed)
    clips = {}
    for k, num_frames in enumerate((24, 57, 90)):
        knots, times = rng.normal(0.0, 0.25, size=(4, 184)), np.linspace(0, 3, num_frames)
        features = [np.interp(times, np.arange(4), knot) for knot in knots.T]
        clips[f"syn{k}"] = np.stack(features, 1).astype(np.float32)
    return clips


def text_hash(text: str) -> str:
    """Hypotheses are stored hashed: a translation model can emit sentences of its training data."""
    return hashlib.sha256(text.encode()).hexdigest()
