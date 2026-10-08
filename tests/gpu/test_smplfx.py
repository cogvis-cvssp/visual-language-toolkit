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
from typing import TYPE_CHECKING
from unittest.mock import MagicMock, patch

import h5py
import numpy as np
import pytest

if TYPE_CHECKING:
    import torch
else:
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
        assert cfg.mesh_intersection_weight == 20.0
        # Hands are gently refined by default (matches the original pipeline).
        assert cfg.optimize_hands is True
        assert cfg.optimize_hands_lr == 1e-5
        assert cfg.hand_constraints is True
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
_WEIGHTS_DIR_TARGET = "sltk.extraction.weights.WEIGHTS_DIR"
_CACHE_DIR_TARGET = "sltk.weights.hub.get_cache_dir"
# _resolve_weight_paths also searches the real default cache dir as a final
# fallback (independent of get_cache_dir), so tests asserting "nothing found"
# must redirect it too — otherwise a model in the developer's real
# ~/.cache/sltk/weights makes the search succeed unexpectedly.
_DEFAULT_CACHE_DIR_TARGET = "sltk.weights.hub._DEFAULT_CACHE_DIR"


def _empty_fitter_cfg(**overrides):
    """Build a bare SMPLFXFittingConfig without triggering __post_init__ weight resolution."""
    cfg = SMPLFXFittingConfig.__new__(SMPLFXFittingConfig)
    cfg.device = "cpu"
    cfg.model_path = None
    cfg.gender = "neutral"
    cfg.segmentation_path = None
    cfg.flame_masks_path = None
    cfg.flame_corr_path = None
    for k, v in overrides.items():
        setattr(cfg, k, v)
    return cfg


class TestResolveWeightPaths:
    def test_model_path_set_explicitly_not_overridden(self, tmp_path, monkeypatch):
        """When model_path is already set the filesystem search is skipped."""
        monkeypatch.delenv("SLTK_SMPLFX_MODEL", raising=False)
        cfg = _empty_fitter_cfg(model_path="/preset/path/")
        fitter = SMPLFXFitter.__new__(SMPLFXFitter)
        fitter.config = cfg
        # No candidate files exist — would raise if the search ran
        with patch(_GWP_TARGET, return_value=None):
            fitter._resolve_weight_paths()
        assert fitter.config.model_path == "/preset/path/"

    def test_env_var_overrides_filesystem_search(self, tmp_path, monkeypatch):
        """SLTK_SMPLFX_MODEL env var is used directly, no filesystem scan."""
        monkeypatch.setenv("SLTK_SMPLFX_MODEL", str(tmp_path))
        cfg = _empty_fitter_cfg()
        fitter = SMPLFXFitter.__new__(SMPLFXFitter)
        fitter.config = cfg
        with patch(_GWP_TARGET, return_value=None):
            fitter._resolve_weight_paths()
        assert fitter.config.model_path == str(tmp_path) + "/"

    @staticmethod
    def _registry_with_stub_model(tmp_path):
        """A get_weight_path stand-in that "finds" a stub SMPLX_NEUTRAL.npz.

        The resolver delegates to the weights registry (``get_weight_path``), which
        would otherwise hit the network. Stubbing it keeps the test offline while
        still exercising the resolver's own logic (deriving ``model_path`` from the
        resolved file, and fetching the FLAME model alongside it).
        """
        model = tmp_path / "body_models" / "smplx" / "SMPLX_NEUTRAL.npz"
        model.parent.mkdir(parents=True)
        model.touch()
        calls = []

        def fake_get_weight_path(name, custom_path=None):
            calls.append(name)
            return model if name == "smplx_model" else None

        return fake_get_weight_path, calls

    def test_neutral_model_resolved_via_registry(self, tmp_path, monkeypatch):
        """model_path is the dir *above* the resolved smplx/ folder, with a trailing
        slash (the vendored SMPLX appends 'smplx/'), and FLAME is fetched too."""
        monkeypatch.delenv("SLTK_SMPLFX_MODEL", raising=False)
        fake, calls = self._registry_with_stub_model(tmp_path)

        fitter = SMPLFXFitter.__new__(SMPLFXFitter)
        fitter.config = _empty_fitter_cfg(gender="neutral")
        with patch(_GWP_TARGET, side_effect=fake):
            fitter._resolve_weight_paths()

        assert fitter.config.model_path == str(tmp_path / "body_models") + "/"
        assert fitter.config.gender == "neutral"
        assert "smplfx_flame_model" in calls

    def test_registry_model_is_neutral_only_gender_not_rewritten(self, tmp_path, monkeypatch):
        """The registry only provides the neutral model (see sltk.extraction.body_models:
        other genders need an explicit model_path). The resolver must not silently
        rewrite the requested gender; asking for a non-neutral gender with only the
        neutral model is the caller's responsibility to resolve via model_path.

        Replaces the pre-#46 test that expected a neutral fallback, which the
        refactor removed deliberately."""
        monkeypatch.delenv("SLTK_SMPLFX_MODEL", raising=False)
        fake, _ = self._registry_with_stub_model(tmp_path)

        fitter = SMPLFXFitter.__new__(SMPLFXFitter)
        fitter.config = _empty_fitter_cfg(gender="female")
        with patch(_GWP_TARGET, side_effect=fake):
            fitter._resolve_weight_paths()

        assert fitter.config.gender == "female"
        assert fitter.config.model_path == str(tmp_path / "body_models") + "/"

    def test_missing_model_raises_file_not_found(self, tmp_path, monkeypatch):
        """FileNotFoundError when no SMPLX file exists anywhere."""
        monkeypatch.setattr(_WEIGHTS_DIR_TARGET, tmp_path)
        monkeypatch.setattr(_CACHE_DIR_TARGET, lambda: tmp_path / "_empty_cache")
        monkeypatch.setattr(_DEFAULT_CACHE_DIR_TARGET, tmp_path / "_empty_default_cache")
        monkeypatch.delenv("SLTK_SMPLFX_MODEL", raising=False)

        cfg = _empty_fitter_cfg(
            segmentation_path="/seg", flame_masks_path="/m", flame_corr_path="/c"
        )
        fitter = SMPLFXFitter.__new__(SMPLFXFitter)
        fitter.config = cfg
        with patch(_GWP_TARGET, return_value=None):
            with pytest.raises(FileNotFoundError, match="SMPLX model not found"):
                fitter._resolve_weight_paths()

    def test_segmentation_path_queried_when_none(self):
        cfg = _empty_fitter_cfg(
            model_path="/fake/path/", flame_masks_path="/m", flame_corr_path="/c"
        )
        fitter = SMPLFXFitter.__new__(SMPLFXFitter)
        fitter.config = cfg
        with patch(_GWP_TARGET, return_value=None) as mock_gwp:
            fitter._resolve_weight_paths()
        calls = [c.args[0] for c in mock_gwp.call_args_list]
        assert "smplfx_segmentation" in calls

    def test_resolved_segmentation_path_stored(self, tmp_path):
        fake_seg = tmp_path / "smplx_vert_segmentation.json"
        fake_seg.touch()
        cfg = _empty_fitter_cfg(model_path="/fake/path/")
        fitter = SMPLFXFitter.__new__(SMPLFXFitter)
        fitter.config = cfg

        def fake_gwp(name):
            return fake_seg if name == "smplfx_segmentation" else None

        with patch(_GWP_TARGET, side_effect=fake_gwp):
            fitter._resolve_weight_paths()
        assert fitter.config.segmentation_path == str(fake_seg)

    def test_init_raises_when_model_weight_unavailable(self, tmp_path, monkeypatch):
        """SMPLFXFitter() raises FileNotFoundError when no SMPLX file is found."""
        monkeypatch.setattr(_WEIGHTS_DIR_TARGET, tmp_path)
        monkeypatch.setattr(_CACHE_DIR_TARGET, lambda: tmp_path / "_empty_cache")
        monkeypatch.setattr(_DEFAULT_CACHE_DIR_TARGET, tmp_path / "_empty_default_cache")
        monkeypatch.delenv("SLTK_SMPLFX_MODEL", raising=False)
        with pytest.raises(FileNotFoundError, match="SMPLX model not found"):
            SMPLFXFitter(SMPLFXFittingConfig(model_path=None))


# ---------------------------------------------------------------------------
# Out-of-frame arm correction  (ported from smplx_opt)
# ---------------------------------------------------------------------------


def _rtmp_mapper():
    from sltk.extraction.smplfx_deps.utils_smplx import SMPLX2DJointMapper

    return SMPLX2DJointMapper(
        with_hips=False,
        with_legs=False,
        with_top_feet=False,
        with_mp_main_face=False,
        with_hand_palm=False,
        with_shoulders=True,
        detector_name="rtmp",
        use_face_contour=False,
        is_full_face=False,
    )


class TestInterpolateTensors:
    """Regression tests for the interpolateTensors broadcast shapes.

    The rotation-matrix path is exercised for the first time by arm correction,
    which slices single joints into ``(F, 1, 3, 3)`` tensors.
    """

    def test_rotation_matrix_slice_shape(self):
        from sltk.extraction.smplfx_deps.utils import interpolateTensors

        a = torch.eye(3).view(1, 3, 3)
        b = torch.eye(3).view(1, 3, 3)
        out = interpolateTensors(a, b, 4, is_rotation_mat=True)
        assert tuple(out.shape) == (4, 1, 3, 3)
        # Interpolating between identical rotations returns identities.
        assert torch.allclose(out, torch.eye(3).expand(4, 1, 3, 3), atol=1e-5)

    def test_vector_interpolation(self):
        from sltk.extraction.smplfx_deps.utils import interpolateTensors

        out = interpolateTensors(torch.zeros(5), torch.ones(5), 3, is_rotation_mat=False)
        assert tuple(out.shape) == (3, 5)
        # Interior samples strictly increase from 0 towards 1.
        assert bool((out[0] < out[-1]).all())


class TestPreserveAnatomicalWrist:
    def test_roll_axis_clamped_euler(self):
        from sltk.extraction.smplfx_deps.utils_smplx import preserveAnatomicalWrist

        euler = torch.tensor([[0.1, 0.2, 3.0]])  # ZYX -> X(roll) at index 2
        out = preserveAnatomicalWrist(euler.clone(), "ZYX")
        assert float(out[0, 2]) == pytest.approx(np.pi / 2, abs=1e-5)
        # Non-roll axes are untouched.
        assert float(out[0, 0]) == pytest.approx(0.1)
        assert float(out[0, 1]) == pytest.approx(0.2)

    def test_matrix_in_matrix_out(self):
        from sltk.extraction.smplfx_deps.utils_smplx import (
            euler_angles_to_matrix,
            preserveAnatomicalWrist,
        )

        mat = euler_angles_to_matrix(torch.tensor([[0.1, 0.2, 3.0]]), "ZYX")
        out = preserveAnatomicalWrist(mat.clone(), "ZYX")
        assert out.shape == mat.shape


class TestCorrectBodyArms:
    def test_shape_and_finiteness_euler(self):
        from sltk.extraction.smplfx_deps.out_of_frame_arm_correction import (
            correctBodyArms,
        )

        mapper = _rtmp_mapper()
        n = 12
        torch.manual_seed(0)
        body_pose = (torch.rand(n, 63) - 0.5) * 0.4
        body_init = (torch.rand(n, 63) - 0.5) * 0.4
        weights = torch.ones(n, 133)
        success_r = torch.ones(n, dtype=torch.bool)
        success_l = torch.ones(n, dtype=torch.bool)
        success_r[4:8] = False  # right hand fails on a middle run
        weights[5:7, mapper.wrist_r] = 0.0  # + 2D wrist fails -> elbow cascade

        out = correctBodyArms(
            mapper,
            weights,
            body_pose.clone(),
            success_r,
            success_l,
            body_pose_init=body_init,
            conv="ZYX",
        )
        assert tuple(out.shape) == (n, 63)
        assert bool(torch.isfinite(out).all())
        # Frames with no failure are left untouched; failed frames change.
        assert torch.allclose(out[0], body_pose[0], atol=1e-5)
        assert not torch.allclose(out[5], body_pose[5], atol=1e-5)

    def test_6d_representation_roundtrip(self):
        from sltk.extraction.smplfx_deps.out_of_frame_arm_correction import (
            correctBodyArms,
        )

        mapper = _rtmp_mapper()
        n = 8
        torch.manual_seed(1)
        body_pose = (torch.rand(n, 126) - 0.5) * 0.4
        weights = torch.ones(n, 133)
        success_r = torch.ones(n, dtype=torch.bool)
        success_l = torch.ones(n, dtype=torch.bool)
        success_l[2:5] = False

        out = correctBodyArms(
            mapper,
            weights,
            body_pose.clone(),
            success_r,
            success_l,
            body_pose_init=None,
        )
        assert tuple(out.shape) == (n, 126)
        assert bool(torch.isfinite(out).all())

    def test_no_failures_is_noop(self):
        from sltk.extraction.smplfx_deps.out_of_frame_arm_correction import (
            correctBodyArms,
        )

        mapper = _rtmp_mapper()
        n = 6
        torch.manual_seed(2)
        body_pose = (torch.rand(n, 63) - 0.5) * 0.4
        weights = torch.ones(n, 133)
        success = torch.ones(n, dtype=torch.bool)

        out = correctBodyArms(
            mapper,
            weights,
            body_pose.clone(),
            success,
            success,
            body_pose_init=body_pose.clone(),
            conv="ZYX",
        )
        # With every hand/keypoint successful the pose is unchanged (up to the
        # euler<->matrix<->euler round-trip precision).
        assert torch.allclose(out, body_pose, atol=1e-4)

    def test_invalid_shape_raises(self):
        from sltk.extraction.smplfx_deps.out_of_frame_arm_correction import (
            correctBodyArms,
        )

        mapper = _rtmp_mapper()
        n = 4
        bad_pose = torch.zeros(n, 40)  # neither 63 nor 126
        weights = torch.ones(n, 133)
        success = torch.ones(n, dtype=torch.bool)
        with pytest.raises(ValueError, match="Unexpected body_pose shape"):
            correctBodyArms(mapper, weights, bad_pose, success, success)


# ---------------------------------------------------------------------------
# Warmup helpers: camera fov <-> intrinsics, single-camera triangulation
# ---------------------------------------------------------------------------


class TestFovIntrinsicsHelpers:
    def test_fov_intrinsics_roundtrip(self):
        from sltk.extraction.smplfx_deps.vision3d import (
            batched_fov_from_intrinsics,
            batched_intrinsics_from_fov,
            intrinsic_matrix_from_field_of_view,
        )

        K = intrinsic_matrix_from_field_of_view(55.0, [1080, 1920], to_torch=True)[None]
        fov = batched_fov_from_intrinsics(K)
        assert float(fov[0]) == pytest.approx(55.0, abs=1e-3)
        K2 = batched_intrinsics_from_fov(fov, K[:, :2, 2])
        assert torch.allclose(K2, K, atol=1e-3)


class TestTriangulateOneCamera:
    """Geometry checks with a mocked SMPL-X depth prior."""

    def _setup(self):
        from sltk.extraction.smplfx_deps.vision3d import (
            intrinsic_matrix_from_field_of_view,
        )

        K = intrinsic_matrix_from_field_of_view(55.0, [1080, 1920], to_torch=True)[None]
        RT = torch.eye(3, 4)[None]
        P = K @ RT  # (1, 3, 4)
        prior = torch.tensor([[[0.1, 0.2, 2.0]]])  # (T=1, N=1, 3) prior joint
        cx, cy = float(K[0, 0, 2]), float(K[0, 1, 2])
        return P, prior, cx, cy

    def test_confident_point_uses_ray_depth_prior(self):
        from sltk.extraction.smplfx_deps import triangulation

        P, prior, cx, cy = self._setup()
        # A confident 2D detection at the principal point back-projects along the
        # optical axis; at the prior depth (2.0) that is (0, 0, 2).
        pts_2d = torch.tensor([[[[cx, cy]]]])  # (T,1,N,2)
        confs = torch.ones(1, 1, 1)  # confident
        with patch.object(triangulation, "getSMPLXOut", return_value=({"joints": prior}, None)):
            out = triangulation.triangulate_one_camera(
                P,
                pts_2d,
                confs,
                thr=0.3,
                smplx_kwargs={},
                smplx_params={},
                smplx_idxs=[0],
                device="cpu",
            )
        assert out.shape == (1, 1, 3)
        assert torch.allclose(out[0, 0], torch.tensor([0.0, 0.0, 2.0]), atol=1e-3)

    def test_low_confidence_keeps_prior(self):
        from sltk.extraction.smplfx_deps import triangulation

        P, prior, cx, cy = self._setup()
        pts_2d = torch.tensor([[[[cx, cy]]]])
        confs = torch.zeros(1, 1, 1)  # below threshold -> keep prior
        with patch.object(triangulation, "getSMPLXOut", return_value=({"joints": prior}, None)):
            out = triangulation.triangulate_one_camera(
                P,
                pts_2d,
                confs,
                thr=0.3,
                smplx_kwargs={},
                smplx_params={},
                smplx_idxs=[0],
                device="cpu",
            )
        assert torch.allclose(out[0, 0], prior[0, 0], atol=1e-6)


class TestMatrixToEulerAllConventions:
    """Regression for the _angle_from_tan fix: utils_smplx.matrix_to_euler_angles
    previously round-tripped correctly only for ZYX/YXZ/XZY and was wrong for the
    even-permutation conventions. It must now match utils.matrix_to_euler_angles
    (the pytorch3d-faithful copy) for all six Tait-Bryan conventions."""

    @pytest.mark.parametrize("conv", ["ZYX", "XYZ", "ZXY", "YXZ", "XZY", "YZX"])
    def test_roundtrip_and_cross_impl(self, conv):
        import sltk.extraction.smplfx_deps.utils as U
        import sltk.extraction.smplfx_deps.utils_smplx as USX

        torch.manual_seed(0)
        e = (torch.rand(64, 3) - 0.5) * 6.0  # wide range, includes |angle| > pi/2
        m = USX.euler_angles_to_matrix(e, conv)
        e2 = USX.matrix_to_euler_angles(m, conv)
        m2 = USX.euler_angles_to_matrix(e2, conv)
        assert torch.allclose(m, m2, atol=1e-4)  # rotation round-trips
        # and matches the reference implementation in utils.py
        assert torch.allclose(
            USX.matrix_to_euler_angles(m, conv), U.matrix_to_euler_angles(m, conv), atol=1e-5
        )


class TestFilterWrist:
    def test_orthonormal_and_smoother(self):
        from sltk.extraction.smplfx_deps.utils_smplx import (
            euler_angles_to_matrix,
            filterWrist,
        )

        torch.manual_seed(0)
        n = 60
        base = euler_angles_to_matrix((torch.rand(n, 3) - 0.5) * 0.5, "ZYX")
        noise = euler_angles_to_matrix((torch.rand(n, 3) - 0.5) * 0.2, "ZYX")
        noisy = base @ noise

        out = filterWrist(noisy, fps=25.0)
        assert out.shape == noisy.shape
        # orthonormal rotation matrices
        eye = out @ out.transpose(-1, -2)
        assert torch.allclose(eye, torch.eye(3).expand_as(eye), atol=1e-5)
        assert torch.allclose(torch.det(out), torch.ones(n), atol=1e-4)
        # temporally smoother than the input
        d_in = (noisy[1:] - noisy[:-1]).abs().mean()
        d_out = (out[1:] - out[:-1]).abs().mean()
        assert d_out < d_in

    def test_short_sequence_passthrough(self):
        from sltk.extraction.smplfx_deps.utils_smplx import (
            euler_angles_to_matrix,
            filterWrist,
        )

        short = euler_angles_to_matrix(torch.zeros(3, 3), "ZYX")  # fewer frames than window
        out = filterWrist(short, fps=25.0)
        assert torch.allclose(out, short)


class TestHandConstraints:
    """getSMPLXhandsConstraints was resynced to the original (206-line version).
    It gates hand refinement (optimize_hands, on by default)."""

    @pytest.mark.parametrize("flat_hand_mean", [True, False])
    @pytest.mark.parametrize("relaxed", [True, False])
    def test_shapes_and_validity(self, flat_hand_mean, relaxed):
        from sltk.extraction.smplfx_deps.utils_smplx import getSMPLXhandsConstraints

        cr, cl = getSMPLXhandsConstraints(
            flat_hand_mean=flat_hand_mean, relaxed=relaxed, device="cpu"
        )
        assert cr.shape == (45, 2) and cl.shape == (45, 2)
        # min <= max for every joint limit
        assert bool((cr[:, 0] <= cr[:, 1]).all())
        assert bool((cl[:, 0] <= cl[:, 1]).all())

    def test_left_is_flipped_from_right(self):
        from sltk.extraction.smplfx_deps.utils_smplx import getSMPLXhandsConstraints

        cr, cl = getSMPLXhandsConstraints(flat_hand_mean=True, relaxed=True, device="cpu")
        # The up/down axis (every 3rd, index 0,3,6,...) is mirrored for the left hand.
        idx = list(range(0, 45, 3))
        assert torch.allclose(cl[idx], -cr[idx][:, [1, 0]])


class TestBodyPoseToEuler:
    """The body pose is optimised in 6D (to avoid Euler gimbal lock) and
    converted back to Euler ZYX. The conversion must preserve rotations beyond
    the ±90° Euler singularity that previously snapped the wrists flat."""

    def test_passthrough_when_already_euler(self):
        bp = torch.zeros(4, 63)
        out = SMPLFXFitter._body_pose_to_euler(bp)
        assert out.shape == (4, 63)
        assert torch.allclose(out, bp)

    def test_6d_converts_and_preserves_large_rotation(self):
        from sltk.extraction.smplfx_deps.maths_utils import euler_to_6d_pytorch3d
        from sltk.extraction.smplfx_deps.utils_smplx import euler_angles_to_matrix

        # Left wrist (joint 19) rotated well past 90° on the Z and X axes.
        bp_euler = torch.zeros(1, 63)
        bp_euler[0, 19 * 3 : 19 * 3 + 3] = torch.tensor([2.6, 1.2, 2.9])
        bp_6d = euler_to_6d_pytorch3d(bp_euler, "ZYX")
        assert bp_6d.shape == (1, 126)

        recovered = SMPLFXFitter._body_pose_to_euler(bp_6d)
        assert recovered.shape == (1, 63)

        # Euler values may differ, but the underlying rotation must be identical.
        M_in = euler_angles_to_matrix(bp_euler.reshape(1, 21, 3), "ZYX")
        M_out = euler_angles_to_matrix(recovered.reshape(1, 21, 3), "ZYX")
        assert torch.allclose(M_in, M_out, atol=1e-4)
