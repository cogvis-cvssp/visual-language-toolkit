"""Torch-free SiCLIP helpers: weights folder, the 133 layout, frame rules, ranks and recalls."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from vlt.metrics import siclip


def test_resolve_root(monkeypatch, tmp_path):
    monkeypatch.setenv("VLT_SICLIP_ROOT", "/elsewhere")
    assert siclip.resolve_siclip_root(tmp_path) == tmp_path
    assert siclip.resolve_siclip_root() == Path("/elsewhere")
    monkeypatch.setenv("VLT_SICLIP_ROOT", "")
    with pytest.raises(FileNotFoundError, match="VLT_SICLIP_ROOT"):
        siclip.resolve_siclip_root()


def test_features_to_soke133():
    features = np.arange(2 * 184, dtype=np.float32).reshape(2, 184)
    expected = features[:, :133].copy()  # body, hands, jaw, expression[:10]
    expected[:, 30:120] -= 1
    motion = siclip.features_to_soke133(features, np.ones(90))
    np.testing.assert_array_equal(motion, expected)
    with pytest.raises(ValueError, match="184"):
        siclip.features_to_soke133(motion, np.ones(90))


@pytest.mark.parametrize(("frames", "expected"), [(10, 40), (41, 40), (123, 120), (500, 400)])
def test_prepare_motion(frames, expected):
    motion = siclip.prepare_motion(np.full((frames, 133), 3.0), np.ones(133), np.full(133, 2.0))
    np.testing.assert_allclose(motion, np.ones((expected, 133)))


def test_resample_to_24fps():
    motion = np.arange(50)
    assert siclip.resample_to_24fps(motion, 24.0) is motion
    expected = np.linspace(0, 49, 24, dtype=int)
    np.testing.assert_array_equal(siclip.resample_to_24fps(motion, 50.0), expected)


def test_ranks_and_recalls():
    stored = json.loads((Path(__file__).parent / "fixtures" / "siclip_reference.json").read_text())
    ranks = siclip.retrieval_ranks(map(np.asarray, stored["similarities"]))
    assert ranks.tolist() == stored["ranks"]
    recalls = siclip.retrieval_recalls(np.array([0, 1, 4, 5, 9, 10, 44, 0]))
    assert recalls == {"R@1": 25.0, "R@5": 50.0, "R@10": 75.0}
