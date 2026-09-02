"""Unit tests for SMPLFX fitting module.

Covers:
- SMPLFXFittingConfig creation and device resolution
- FittingResult namedtuple
- _clip_first_dim  (tensor and array variants)
- _align_smpl_translation  (analytical re-alignment)
- SMPLFXFitter._infer_num_frames
- SMPLFXFitter._resolve_weight_paths  (missing / present paths)
- _append_h5_datasets  (creates nested groups, overwrites existing)

The SMPLFXFitter._save_keypoints_h5 coordinate-frame behaviour is
covered separately in test_smplfx_coordinate_frames.py.
"""

from __future__ import annotations

from pathlib import Path
from types import ModuleType
from unittest.mock import MagicMock, patch

import h5py
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from sltk.extraction.smplfx_fitting import (
    FittingResult,
    SMPLFXFitter,
    SMPLFXFittingConfig,
    _align_smpl_translation,
    _append_h5_datasets,
    _clip_first_dim,
)


# ---------------------------------------------------------------------------
# SMPLFXFittingConfig
# ---------------------------------------------------------------------------

class TestSMPLFXFittingConfig:
    def test_defaults(self):
        cfg = SMPLFXFittingConfig()
        assert cfg.max_iters == 350
        assert cfg.depth_weight_loss == 20.0
        assert cfg.mesh_intersection_weight == 100.0
        assert cfg.optimize_hands is False
        assert cfg.optimize_shape is False
        assert cfg.optimize_faces is True
        assert cfg.optimize_body_pose is True
        assert cfg.nlf_person == "largest"
        assert cfg.chunk_size == 700

    def test_device_resolved_from_auto(self):
        cfg = SMPLFXFittingConfig(device="auto")
        # resolve_device returns "cpu" or "cuda:X" — must be a non-empty string
        assert isinstance(cfg.device, str)
        assert len(cfg.device) > 0

    def test_explicit_device_preserved(self):
        cfg = SMPLFXFittingConfig(device="cpu")
        assert cfg.device == "cpu"

    def test_custom_values_stored(self):
        cfg = SMPLFXFittingConfig(
            max_iters=100,
            lr=1e-3,
            model_path="/tmp/smplx.npz",
            optimize_hands=True,
        )
        assert cfg.max_iters == 100
        assert cfg.lr == 1e-3
        assert cfg.model_path == "/tmp/smplx.npz"
        assert cfg.optimize_hands is True


# ---------------------------------------------------------------------------
# FittingResult
# ---------------------------------------------------------------------------

class TestFittingResult:
    def test_named_fields(self, tmp_path):
        p = tmp_path / "out.h5"
        r = FittingResult(smplfx_h5=p, num_frames=42)
        assert r.smplfx_h5 == p
        assert r.num_frames == 42

    def test_iterable(self, tmp_path):
        p = tmp_path / "out.h5"
        smplfx_h5, num_frames = FittingResult(smplfx_h5=p, num_frames=10)
        assert smplfx_h5 == p
        assert num_frames == 10


# ---------------------------------------------------------------------------
# _clip_first_dim
# ---------------------------------------------------------------------------

class TestClipFirstDim:
    def test_tensor_clips(self):
        t = torch.ones(10, 5)
        clipped = _clip_first_dim(t, 4)
        assert clipped.shape == (4, 5)

    def test_tensor_shorter_than_n_unchanged(self):
        t = torch.ones(3, 5)
        clipped = _clip_first_dim(t, 10)
        assert clipped.shape == (3, 5)

    def test_array_clips(self):
        a = np.ones((8, 3))
        clipped = _clip_first_dim(a, 5)
        assert clipped.shape == (5, 3)

    def test_array_exact_length_unchanged(self):
        a = np.ones((4, 2))
        clipped = _clip_first_dim(a, 4)
        assert clipped.shape == (4, 2)

    def test_0d_tensor_unchanged(self):
        t = torch.tensor(3.14)
        result = _clip_first_dim(t, 5)
        assert result == t

    def test_values_preserved_after_clip(self):
        a = np.arange(10, dtype=np.float32)
        clipped = _clip_first_dim(a, 3)
        np.testing.assert_array_equal(clipped, [0.0, 1.0, 2.0])


# ---------------------------------------------------------------------------
# _align_smpl_translation
# ---------------------------------------------------------------------------

class TestAlignSmplTranslation:
    def _make_K(self, fx, fy, cx, cy) -> torch.Tensor:
        K = torch.zeros(3, 3)
        K[0, 0] = fx
        K[1, 1] = fy
        K[0, 2] = cx
        K[1, 2] = cy
        K[2, 2] = 1.0
        return K

    def test_identity_when_K_unchanged(self):
        K = self._make_K(fx=500, fy=500, cx=320, cy=240)
        transl = torch.tensor([[1.0, 2.0, 5.0]])
        result = _align_smpl_translation(transl, K, K)
        torch.testing.assert_close(result, transl)

    def test_depth_scales_with_focal_ratio(self):
        K_old = self._make_K(fx=500, fy=500, cx=320, cy=240)
        K_new = self._make_K(fx=1000, fy=500, cx=320, cy=240)
        transl = torch.tensor([[0.0, 0.0, 10.0]])
        result = _align_smpl_translation(transl, K_old, K_new)
        # tz_new = tz_old * (fx_new / fx_old) = 10 * 2 = 20
        assert pytest.approx(float(result[0, 2])) == 20.0

    def test_principal_point_shift_corrects_tx(self):
        K_old = self._make_K(fx=500, fy=500, cx=300, cy=240)
        K_new = self._make_K(fx=500, fy=500, cx=320, cy=240)
        transl = torch.tensor([[0.0, 0.0, 10.0]])
        result = _align_smpl_translation(transl, K_old, K_new)
        # tx_new = tx_old + (tz/fx) * (cx_old - cx_new)
        # = 0 + (10/500) * (300 - 320) = -0.4
        assert pytest.approx(float(result[0, 0]), abs=1e-4) == -0.4

    def test_batch_of_translations(self):
        K_old = self._make_K(fx=500, fy=500, cx=320, cy=240)
        K_new = self._make_K(fx=500, fy=500, cx=320, cy=240)
        transl = torch.randn(8, 3)
        result = _align_smpl_translation(transl, K_old, K_new)
        assert result.shape == (8, 3)
        torch.testing.assert_close(result, transl)

    def test_output_shape(self):
        K = self._make_K(fx=600, fy=600, cx=400, cy=300)
        transl = torch.ones(5, 3)
        result = _align_smpl_translation(transl, K, K)
        assert result.shape == (5, 3)


# ---------------------------------------------------------------------------
# SMPLFXFitter._infer_num_frames
# ---------------------------------------------------------------------------

class TestInferNumFrames:
    def test_from_body_pose(self):
        params = {"body_pose": torch.zeros(12, 21, 3, 3)}
        assert SMPLFXFitter._infer_num_frames(params) == 12

    def test_from_transl(self):
        params = {"transl": torch.zeros(7, 3)}
        assert SMPLFXFitter._infer_num_frames(params) == 7

    def test_body_pose_takes_priority(self):
        params = {
            "transl": torch.zeros(5, 3),
            "body_pose": torch.zeros(10, 21, 3, 3),
        }
        # body_pose is checked first in the priority order
        assert SMPLFXFitter._infer_num_frames(params) == 10

    def test_empty_params_returns_zero(self):
        assert SMPLFXFitter._infer_num_frames({}) == 0

    def test_non_tensor_values_skipped(self):
        params = {"body_pose": "not_a_tensor", "transl": torch.zeros(3, 3)}
        assert SMPLFXFitter._infer_num_frames(params) == 3

    def test_0d_tensor_skipped(self):
        params = {"body_pose": torch.tensor(1.0), "transl": torch.zeros(4, 3)}
        assert SMPLFXFitter._infer_num_frames(params) == 4


# ---------------------------------------------------------------------------
# _append_h5_datasets
# ---------------------------------------------------------------------------

class TestAppendH5Datasets:
    def test_creates_dataset_in_existing_file(self, tmp_path):
        p = tmp_path / "test.h5"
        with h5py.File(p, "w") as f:
            f.attrs["fps"] = 25.0

        data = np.arange(12, dtype=np.float32).reshape(3, 4)
        _append_h5_datasets(p, {"my_array": data})

        with h5py.File(p, "r") as f:
            np.testing.assert_array_equal(f["my_array"][:], data)

    def test_overwrites_existing_dataset(self, tmp_path):
        p = tmp_path / "test.h5"
        with h5py.File(p, "w") as f:
            f.create_dataset("arr", data=np.zeros((3,), dtype=np.float32))

        new_data = np.ones((5,), dtype=np.float32)
        _append_h5_datasets(p, {"arr": new_data})

        with h5py.File(p, "r") as f:
            np.testing.assert_array_equal(f["arr"][:], new_data)

    def test_creates_nested_group(self, tmp_path):
        p = tmp_path / "test.h5"
        with h5py.File(p, "w") as f:
            pass

        data = np.ones((4, 3), dtype=np.float32)
        _append_h5_datasets(p, {"smplx/body_pose": data})

        with h5py.File(p, "r") as f:
            assert "smplx" in f
            assert "body_pose" in f["smplx"]
            np.testing.assert_array_equal(f["smplx"]["body_pose"][:], data)

    def test_multiple_datasets(self, tmp_path):
        p = tmp_path / "test.h5"
        with h5py.File(p, "w") as f:
            pass

        datasets = {
            "a": np.zeros((2,), dtype=np.float32),
            "b/c": np.ones((3,), dtype=np.float32),
        }
        _append_h5_datasets(p, datasets)

        with h5py.File(p, "r") as f:
            assert "a" in f
            assert "c" in f["b"]


# ---------------------------------------------------------------------------
# SMPLFXFitter._resolve_weight_paths
# ---------------------------------------------------------------------------

_GWP_TARGET = "sltk.extraction.weights.get_weight_path"


class TestResolveWeightPaths:
    def test_model_path_set_explicitly_not_overridden(self, tmp_path):
        p = tmp_path / "SMPLX_NEUTRAL.npz"
        p.touch()
        cfg = SMPLFXFittingConfig(model_path=str(p))
        fitter = SMPLFXFitter.__new__(SMPLFXFitter)
        fitter.config = cfg
        with patch(_GWP_TARGET, return_value=None) as mock_gwp:
            fitter._resolve_weight_paths()
        calls = [c.args[0] for c in mock_gwp.call_args_list]
        assert "smplfx_model" not in calls

    def test_missing_model_path_queried(self):
        cfg = SMPLFXFittingConfig.__new__(SMPLFXFittingConfig)
        cfg.device = "cpu"
        cfg.model_path = None
        cfg.segmentation_path = "/seg"
        cfg.flame_masks_path = "/masks"
        cfg.flame_corr_path = "/corr"
        fitter = SMPLFXFitter.__new__(SMPLFXFitter)
        fitter.config = cfg
        with patch(_GWP_TARGET, return_value=None) as mock_gwp:
            try:
                fitter._resolve_weight_paths()
            except FileNotFoundError:
                pass
        calls = [c.args[0] for c in mock_gwp.call_args_list]
        assert "smplfx_model" in calls

    def test_segmentation_path_queried_when_none(self):
        cfg = SMPLFXFittingConfig.__new__(SMPLFXFittingConfig)
        cfg.device = "cpu"
        cfg.model_path = "/fake/path"
        cfg.segmentation_path = None
        cfg.flame_masks_path = "/masks"
        cfg.flame_corr_path = "/corr"
        fitter = SMPLFXFitter.__new__(SMPLFXFitter)
        fitter.config = cfg
        with patch(_GWP_TARGET, return_value=None) as mock_gwp:
            fitter._resolve_weight_paths()
        calls = [c.args[0] for c in mock_gwp.call_args_list]
        assert "smplfx_segmentation" in calls

    def test_resolved_path_stored_in_config(self, tmp_path):
        fake_seg = tmp_path / "smplx_vert_segmentation.json"
        fake_seg.touch()
        cfg = SMPLFXFittingConfig.__new__(SMPLFXFittingConfig)
        cfg.device = "cpu"
        cfg.model_path = "/fake/path"
        cfg.segmentation_path = None
        cfg.flame_masks_path = None
        cfg.flame_corr_path = None
        fitter = SMPLFXFitter.__new__(SMPLFXFitter)
        fitter.config = cfg

        def fake_gwp(name):
            return fake_seg if name == "smplfx_segmentation" else None

        with patch(_GWP_TARGET, side_effect=fake_gwp):
            fitter._resolve_weight_paths()
        assert fitter.config.segmentation_path == str(fake_seg)

    def test_init_raises_when_model_weight_unavailable(self):
        """SMPLFXFitter() raises FileNotFoundError when smplfx_model can't be found."""
        with patch(_GWP_TARGET, return_value=None):
            with pytest.raises(FileNotFoundError, match="SMPLX model not found"):
                SMPLFXFitter(SMPLFXFittingConfig(model_path=None))
