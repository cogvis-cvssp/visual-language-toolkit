"""Tests for sltk.cropping — ROI and lip region cropping."""

from unittest.mock import MagicMock, patch

import numpy as np
import pytest


def _check_torch_available():
    try:
        import torch

        return True
    except ImportError:
        return False


def _check_mediapipe_available():
    try:
        import mediapipe

        return True
    except ImportError:
        return False


requires_torch = pytest.mark.skipif(not _check_torch_available(), reason="torch not installed")


# ---------------------------------------------------------------------------
# ROI utilities
# ---------------------------------------------------------------------------


@requires_torch
class TestLandmarksToBboxes:
    """Tests for landmarks_to_bboxes."""

    def test_basic(self):
        import torch

        from sltk.cropping.roi import landmarks_to_bboxes

        # 2 samples, 3 landmarks each
        lm = torch.tensor(
            [
                [[10.0, 20.0], [30.0, 40.0], [50.0, 60.0]],
                [[5.0, 15.0], [25.0, 35.0], [45.0, 55.0]],
            ]
        )
        bboxes = landmarks_to_bboxes(lm)

        assert bboxes.shape == (2, 4)
        # Sample 0: min=(10,20), max=(50,60)
        np.testing.assert_allclose(bboxes[0].numpy(), [10, 20, 50, 60])
        # Sample 1: min=(5,15), max=(45,55)
        np.testing.assert_allclose(bboxes[1].numpy(), [5, 15, 45, 55])

    def test_single_landmark(self):
        """A single point should produce a zero-area bbox."""
        import torch

        from sltk.cropping.roi import landmarks_to_bboxes

        lm = torch.tensor([[[100.0, 200.0]]])
        bboxes = landmarks_to_bboxes(lm)
        np.testing.assert_allclose(bboxes[0].numpy(), [100, 200, 100, 200])

    def test_invalid_shape_raises(self):
        import torch

        from sltk.cropping.roi import landmarks_to_bboxes

        with pytest.raises(ValueError, match="Expected"):
            landmarks_to_bboxes(torch.zeros(3, 2))  # 2D instead of 3D


@requires_torch
class TestCropROIBatched:
    """Tests for crop_roi_batched."""

    def test_output_shape(self):
        import torch

        from sltk.cropping.roi import crop_roi_batched

        images = torch.rand(4, 3, 480, 640)
        bboxes = torch.tensor(
            [
                [100.0, 100.0, 200.0, 200.0],
                [50.0, 50.0, 300.0, 300.0],
                [0.0, 0.0, 640.0, 480.0],
                [200.0, 200.0, 400.0, 400.0],
            ]
        )
        crops = crop_roi_batched(images, bboxes, output_size=64)
        assert crops.shape == (4, 3, 64, 64)

    def test_empty_batch(self):
        import torch

        from sltk.cropping.roi import crop_roi_batched

        images = torch.empty(0, 3, 480, 640)
        bboxes = torch.empty(0, 4)
        crops = crop_roi_batched(images, bboxes, output_size=96)
        assert crops.shape == (0, 3, 96, 96)

    def test_crop_content(self):
        """Place a red square and verify the crop captures it."""
        import torch

        from sltk.cropping.roi import crop_roi_batched

        # Black image with a red square at (100:200, 100:200)
        img = torch.zeros(1, 3, 400, 400)
        img[0, 0, 100:200, 100:200] = 1.0  # red channel

        bbox = torch.tensor([[100.0, 100.0, 200.0, 200.0]])
        crop = crop_roi_batched(img, bbox, output_size=64, padding_scale=1.0)

        # The centre of the crop should be predominantly red
        centre = crop[0, 0, 16:48, 16:48]
        assert centre.mean().item() > 0.5, "Crop centre should contain the red square"

    def test_padding_scale(self):
        """Larger padding_scale produces crops from a wider source region."""
        import torch

        from sltk.cropping.roi import crop_roi_batched

        img = torch.zeros(1, 3, 400, 400)
        img[0, 0, 150:250, 150:250] = 1.0

        bbox = torch.tensor([[150.0, 150.0, 250.0, 250.0]])
        tight = crop_roi_batched(img, bbox, output_size=64, padding_scale=1.0)
        wide = crop_roi_batched(img, bbox, output_size=64, padding_scale=2.0)

        # Tight crop should have more red (higher mean) than wide crop
        assert tight[0, 0].mean() > wide[0, 0].mean()

    def test_preserves_device_dtype(self):
        import torch

        from sltk.cropping.roi import crop_roi_batched

        images = torch.rand(2, 3, 64, 64, dtype=torch.float32)
        bboxes = torch.tensor([[10.0, 10.0, 50.0, 50.0], [5.0, 5.0, 60.0, 60.0]])
        crops = crop_roi_batched(images, bboxes, output_size=32)

        assert crops.device == images.device
        assert crops.dtype == images.dtype


# ---------------------------------------------------------------------------
# Lip landmark constants and helpers
# ---------------------------------------------------------------------------


@requires_torch
class TestLipIndices:
    """Tests for lip landmark index constants."""

    def test_indices_in_valid_range(self):
        from sltk.cropping.lips import ALL_LIP_INDICES

        for idx in ALL_LIP_INDICES:
            assert 0 <= idx <= 477, f"Index {idx} out of MediaPipe range"

    def test_no_duplicates(self):
        from sltk.cropping.lips import ALL_LIP_INDICES

        assert len(ALL_LIP_INDICES) == len(set(ALL_LIP_INDICES))

    def test_outer_inner_disjoint(self):
        from sltk.cropping.lips import INNER_LIP_INDICES, OUTER_LIP_INDICES

        assert not set(OUTER_LIP_INDICES) & set(INNER_LIP_INDICES)

    def test_all_is_union(self):
        from sltk.cropping.lips import ALL_LIP_INDICES, INNER_LIP_INDICES, OUTER_LIP_INDICES

        assert set(ALL_LIP_INDICES) == set(OUTER_LIP_INDICES) | set(INNER_LIP_INDICES)


@requires_torch
class TestExtractLipLandmarks:
    """Tests for extract_lip_landmarks."""

    @pytest.mark.parametrize(
        "batch, indices_name",
        [
            (5, None),  # default -> ALL_LIP_INDICES
            (3, "OUTER_LIP_INDICES"),
        ],
        ids=["default_all", "custom_outer"],
    )
    def test_output_shape(self, batch, indices_name):
        import torch

        from sltk.cropping import lips as lips_mod
        from sltk.cropping.lips import extract_lip_landmarks

        face_lm = torch.randn(batch, 478, 2)
        if indices_name is None:
            indices = lips_mod.ALL_LIP_INDICES
            lip_lm = extract_lip_landmarks(face_lm)
        else:
            indices = getattr(lips_mod, indices_name)
            lip_lm = extract_lip_landmarks(face_lm, indices=indices)
        assert lip_lm.shape == (batch, len(indices), 2)


# ---------------------------------------------------------------------------
# High-level lip crop
# ---------------------------------------------------------------------------


@requires_torch
class TestCropLipsFromLandmarks:
    """Tests for crop_lips_from_landmarks end-to-end."""

    def test_output_shape(self):
        import torch

        from sltk.cropping.lips import LipCropConfig, crop_lips_from_landmarks

        images = torch.rand(4, 3, 480, 640)
        face_lm = torch.rand(4, 478, 2)
        # Scale landmarks to pixel coords
        face_lm[:, :, 0] *= 640
        face_lm[:, :, 1] *= 480

        cfg = LipCropConfig(output_size=64, padding_scale=1.3)
        crops = crop_lips_from_landmarks(images, face_lm, config=cfg)

        assert crops.shape == (4, 3, 64, 64)

    def test_default_config(self):
        import torch

        from sltk.cropping.lips import crop_lips_from_landmarks

        images = torch.rand(2, 3, 240, 320)
        face_lm = torch.rand(2, 478, 2)
        face_lm[:, :, 0] *= 320
        face_lm[:, :, 1] *= 240

        crops = crop_lips_from_landmarks(images, face_lm)
        assert crops.shape == (2, 3, 96, 96)  # default output_size=96


# ---------------------------------------------------------------------------
# LipCropConfig
# ---------------------------------------------------------------------------


@requires_torch
class TestLipCropConfig:
    """Tests for LipCropConfig dataclass."""

    @pytest.mark.parametrize(
        "kwargs, expected_output_size, expected_padding_scale",
        [
            ({}, 96, 1.5),  # defaults
            ({"output_size": 128, "padding_scale": 2.0}, 128, 2.0),  # custom
        ],
        ids=["defaults", "custom"],
    )
    def test_config_values(self, kwargs, expected_output_size, expected_padding_scale):
        from sltk.cropping.lips import LipCropConfig

        cfg = LipCropConfig(**kwargs)
        assert cfg.output_size == expected_output_size
        assert cfg.padding_scale == expected_padding_scale


# ---------------------------------------------------------------------------
# crop_lips_from_video (integration, mocked MediaPipe)
# ---------------------------------------------------------------------------


@requires_torch
class TestCropLipsFromVideo:
    """Tests for crop_lips_from_video with mocked MediaPipe."""

    def test_file_not_found(self):
        from sltk.cropping.lips import crop_lips_from_video

        with pytest.raises(FileNotFoundError, match="Video not found"):
            crop_lips_from_video("/nonexistent/video.mp4")

    def test_no_face_detected(self, tmp_path):
        """Random-noise frames with no face return empty arrays."""
        import cv2

        from sltk.cropping.lips import crop_lips_from_video

        video_path = tmp_path / "noise.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(video_path), fourcc, 25.0, (320, 240))
        # Write a single frame of solid grey (no face)
        writer.write(np.full((240, 320, 3), 128, dtype=np.uint8))
        writer.release()

        crops, indices, bboxes = crop_lips_from_video(str(video_path))

        assert crops.shape[0] == 0
        assert indices.shape[0] == 0
        assert bboxes.shape[0] == 0

    @pytest.mark.slow
    @pytest.mark.skipif(not _check_mediapipe_available(), reason="mediapipe not installed")
    def test_synthetic_video(self, tmp_path):
        """End-to-end test with a small synthetic video and real MediaPipe."""
        import cv2

        from sltk.cropping.lips import crop_lips_from_video

        video_path = tmp_path / "face.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(video_path), fourcc, 25.0, (320, 240))

        # Write a few frames of random noise (unlikely to detect a face,
        # but the pipeline should handle it gracefully)
        rng = np.random.RandomState(42)
        for _ in range(5):
            frame = rng.randint(0, 255, (240, 320, 3), dtype=np.uint8)
            writer.write(frame)
        writer.release()

        crops, indices, bboxes = crop_lips_from_video(str(video_path))

        # With random noise, detection is unlikely — just verify shapes
        assert crops.ndim == 4
        assert crops.shape[1] == 3
        assert crops.shape[2] == 96
        assert crops.shape[3] == 96
        assert indices.shape[0] == bboxes.shape[0] == crops.shape[0]


# ---------------------------------------------------------------------------
# Package imports
# ---------------------------------------------------------------------------


@requires_torch
class TestPackageImports:
    """Test that the public API is importable."""

    def test_import_roi(self):
        from sltk.cropping import crop_roi_batched, landmarks_to_bboxes

    def test_import_lips(self):
        from sltk.cropping import (
            ALL_LIP_INDICES,
            INNER_LIP_INDICES,
            OUTER_LIP_INDICES,
            LipCropConfig,
            crop_lips_from_landmarks,
            crop_lips_from_video,
            extract_lip_landmarks,
        )

    def test_all_exports(self):
        import sltk.cropping

        assert hasattr(sltk.cropping, "__all__")
        for name in sltk.cropping.__all__:
            assert hasattr(sltk.cropping, name), f"Missing export: {name}"
