"""Torch-free helpers of vlt.metrics.backtranslation.unisign (the model: tests/integration/test_unisign_bt.py)."""

import json
import sys
from types import ModuleType

import h5py
import numpy as np
import pytest

from vlt.metrics.backtranslation.unisign import (
    COCO_TO_SMPLX,
    FACE_KEYPOINTS,
    _import_unisign,
    build_kit,
    eval_frame_index,
    resample_keypoints,
    score_back_translations,
    to_unisign_inputs,
)


def test_keypoint_map_covers_body_hands_and_face_but_not_feet():
    assert set(COCO_TO_SMPLX) | set(FACE_KEYPOINTS) == set(range(17)) | set(range(23, 133))


def test_eval_frame_index_is_a_deterministic_stride():
    assert np.array_equal(eval_frame_index(10), np.arange(10))
    idx = eval_frame_index(1000)
    assert len(idx) == 256 and idx[0] == 0 and idx[-1] == 999 and np.all(np.diff(idx) > 0)


def test_resample_keypoints_linear():
    kp = np.arange(10, dtype=np.float32).reshape(5, 1, 2)  # (T=5, J=1, 2)
    sc = np.ones((5, 1), np.float32)
    out_kp, out_sc = resample_keypoints(kp, sc, 25.0, 50.0)
    assert len(out_kp) == len(out_sc) == 10 and out_kp[0, 0, 0] == 0 and out_kp[-1, 0, 0] == 8
    assert resample_keypoints(kp, sc, 25.0, 25.0)[0] is kp
    with pytest.raises(ValueError, match="positive"):
        resample_keypoints(kp, sc, 25.0, 0.0)


def test_to_unisign_inputs_isotropic_and_masks_nan():
    kp = np.array([[[100.0, 50.0], [np.nan, 1.0]]], np.float32)  # (T=1, J=2, 2)
    skeletons, confs = to_unisign_inputs(kp, np.array([[0.9, 0.9]]), np.array([200, 100]))
    np.testing.assert_allclose(skeletons[0][0], [[0.5, 0.25], [0.0, 0.0]])
    np.testing.assert_allclose(confs[0][0], [0.9, 0.0])


def test_score_back_translations_scores_chinese_per_character():
    scores = score_back_translations({"a": {"hyp": "你好吗", "ref": "你好吗"}}, "csl")
    assert scores["bleu1"] == scores["chrf"] == 100


@pytest.mark.parametrize("value", [None, ""])
def test_missing_unisign_checkout_names_the_variable(monkeypatch, value):
    if value is None:
        monkeypatch.delenv("VLT_UNISIGN_ROOT", raising=False)
    else:
        monkeypatch.setenv("VLT_UNISIGN_ROOT", value)
    with pytest.raises(FileNotFoundError, match="VLT_UNISIGN_ROOT"):
        _import_unisign(None)


def test_foreign_module_with_an_upstream_name_is_rejected(monkeypatch, tmp_path):
    (tmp_path / "models.py").touch()
    (tmp_path / "sub").mkdir()
    monkeypatch.chdir(tmp_path / "sub")
    monkeypatch.setitem(sys.modules, "config", ModuleType("config"))  # no __file__
    with pytest.raises(ImportError, match="config"):
        _import_unisign(tmp_path)


@pytest.mark.parametrize("per_clip", [False, True])
def test_build_kit(tmp_path, per_clip):
    base = tmp_path / "base"
    base.mkdir()
    view = {"orient": [0, 0, 0], "transl": [0, 0, 5], "K": np.eye(3).tolist()}
    view |= {"RT": np.eye(3, 4).tolist(), "image_size": [640, 480]}
    (base / "view.json").write_text(json.dumps(view))
    (base / "profile.json").write_text(json.dumps([0.5] * 133))
    (base / "shape.json").write_text(json.dumps({"betas": [1.0] * 10, "face_shape": [2.0] * 300}))
    fits = tmp_path / "fits" if per_clip else None
    if fits:
        fits.mkdir()
        with h5py.File(fits / "a_smplfx.h5", "w") as f:
            f["params/smplx/betas"] = np.full((4, 1, 10), 3.0)
            f["params/smplx/shape"] = np.full((4, 1, 300), 4.0)
    kit = build_kit("dgs", {"a": "grüß"}, {"a": np.float32(25)}, base, tmp_path / "kit", fits)
    clip = kit.clips["a"]
    assert (clip.text, clip.fps, kit.view.image_size.tolist()) == ("grüß", 25.0, [640, 480])
    assert (clip.betas[0], clip.face_shape[-1]) == ((3.0, 4.0) if per_clip else (1.0, 2.0))
    assert kit.profile.shape == (133,)
