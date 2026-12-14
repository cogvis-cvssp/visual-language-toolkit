"""Tests for extraction module."""

from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from vlt.data.core import PoseSequence
from vlt.exceptions import ConfigurationError


def _check_mediapipe_available():
    """Check if MediaPipe is installed."""
    try:
        import mediapipe

        return True
    except ImportError:
        return False


def _check_torch_available():
    """Check if PyTorch is installed."""
    try:
        import torch

        return True
    except ImportError:
        return False


class TestExtractionBase:
    """Tests for base extraction utilities."""

    def test_extraction_config(self):
        """Test ExtractionConfig creation."""
        from vlt.extraction import ExtractionConfig

        config = ExtractionConfig(
            device="cuda:0",
            batch_size=64,
            confidence_threshold=0.3,
        )

        assert config.device == "cuda:0"
        assert config.batch_size == 64
        assert config.confidence_threshold == 0.3

    def test_extraction_result(self):
        """Test ExtractionResult creation."""
        from vlt.extraction import ExtractionResult

        # Successful result
        data = np.random.randn(100, 21, 3).astype(np.float32)
        poses = PoseSequence(data=data, fps=25.0, format="test")

        result = ExtractionResult(
            poses=poses,
            num_frames=100,
            num_detections=100,
            fps=25.0,
        )

        assert result.success
        assert result.poses is not None
        assert result.num_frames == 100

    def test_extraction_result_failure(self):
        """Test ExtractionResult with errors."""
        from vlt.extraction import ExtractionResult

        result = ExtractionResult(
            errors=["Model not found"],
            fps=25.0,
        )

        assert not result.success
        assert result.poses is None
        assert len(result.errors) == 1


class TestMediaPipeExtractor:
    """Tests for MediaPipe extractor."""

    def test_config_creation(self):
        """Test MediaPipeConfig creation."""
        from vlt.extraction.mediapipe import MediaPipeConfig

        config = MediaPipeConfig(
            enable_body=True,
            enable_hands=True,
            enable_face=False,
            model_complexity=1,
        )

        assert config.enable_body
        assert config.enable_hands
        assert not config.enable_face

    def test_extractor_initialization(self):
        """Test MediaPipeExtractor initialization."""
        from vlt.extraction.mediapipe import MediaPipeExtractor

        extractor = MediaPipeExtractor()

        assert extractor.name == "mediapipe"
        assert extractor.output_format == "mediapipe"
        assert not extractor.is_initialized

    @pytest.mark.slow
    @pytest.mark.integration  # downloads MediaPipe .task models
    def test_extractor_load_model(self):
        """Test loading MediaPipe model."""
        from vlt.extraction.mediapipe import MediaPipeExtractor

        extractor = MediaPipeExtractor()
        extractor.load_model()

        assert extractor.is_initialized
        extractor.close()

    @pytest.mark.slow
    @pytest.mark.integration  # downloads MediaPipe .task models
    def test_extract_from_frames(self):
        """Test extraction from numpy frames."""
        from vlt.extraction.mediapipe import MediaPipeConfig, MediaPipeExtractor

        # Create dummy frames
        frames = np.random.randint(0, 255, (10, 480, 640, 3), dtype=np.uint8)

        config = MediaPipeConfig(
            enable_body=True,
            enable_hands=False,  # Faster test
            verbose=False,
        )
        extractor = MediaPipeExtractor(config)

        try:
            result = extractor.extract_from_frames(frames, fps=30.0)

            assert result.poses is not None
            assert result.poses.num_frames == 10
            assert result.fps == 30.0
        finally:
            extractor.close()


class TestWiLoRExtractor:
    """Tests for WiLoR extractor."""

    def test_config_creation(self):
        """Test WiLoRConfig creation."""
        from vlt.extraction.wilor import WiLoRConfig

        config = WiLoRConfig(
            checkpoint_path="/path/to/model.pth",
            rescale_factor=2.0,
            detection_confidence=0.3,
        )

        assert config.checkpoint_path == "/path/to/model.pth"
        assert config.rescale_factor == 2.0

    def test_extractor_initialization(self):
        """Test WiLoRExtractor initialization."""
        from vlt.extraction.wilor import WiLoRExtractor

        extractor = WiLoRExtractor()

        assert extractor.name == "wilor"
        assert extractor.output_format == "wilor"
        assert not extractor.is_initialized

    def test_bundled_weights_resolved(self, tmp_path):
        """Unset checkpoint/detector paths are filled in from the weights registry.

        The registry is stubbed with stub files so this runs without the real
        (large, separately downloaded) weights and without network access.
        """
        from unittest.mock import patch

        from vlt.extraction.wilor import WiLoRConfig

        ckpt, det = tmp_path / "wilor_final.ckpt", tmp_path / "detector.pt"
        ckpt.touch()
        det.touch()
        registry = {"wilor_checkpoint": ckpt, "wilor_detector": det}

        with patch(
            "vlt.extraction.weights.get_weight_path",
            side_effect=lambda name, custom_path=None: registry.get(name),
        ):
            config = WiLoRConfig()

        assert config.checkpoint_path == str(ckpt)
        assert config.detector_path == str(det)

    def test_explicit_checkpoint_path_not_overridden(self, tmp_path):
        from unittest.mock import patch

        from vlt.extraction.wilor import WiLoRConfig

        mine = tmp_path / "mine.ckpt"
        mine.touch()
        with patch("vlt.extraction.weights.get_weight_path", return_value=tmp_path / "other"):
            config = WiLoRConfig(checkpoint_path=str(mine))
        assert config.checkpoint_path == str(mine)

    def test_merge_batch_results_empty_has_full_schema(self):
        """Empty merge must include the mano subgroup and all top-level keys."""
        from vlt.extraction.wilor import WiLoRExtractor

        merged = WiLoRExtractor._merge_batch_results([])
        assert merged["num_detections"] == 0
        for key in ("right", "img_idx", "cam", "kpts_2d", "kpts_3d", "bboxes", "confidence"):
            assert key in merged, f"missing top-level key {key!r}"
        assert "mano" in merged
        for sub in ("global_orient", "hand_pose", "betas"):
            assert sub in merged["mano"], f"missing mano/{sub}"
            assert merged["mano"][sub].shape[0] == 0

    @pytest.mark.gpu
    def test_zero_detections_flagged_as_failure(self, caplog):
        """Zero-detection runs must warn and populate result.errors."""
        import logging

        pytest.importorskip("torch")

        from vlt.extraction.base import ExtractionResult, get_video_info
        from vlt.extraction.wilor import WiLoRConfig, WiLoRExtractor

        ext = WiLoRExtractor(WiLoRConfig())
        ext._processor = MagicMock()
        ext._processor.process_frames.return_value = None
        ext._initialized = True

        fake_frames = np.zeros((8, 64, 64, 3), dtype=np.uint8)
        fake_info = {"fps": 25.0, "num_frames": 8, "width": 64, "height": 64}

        with (
            patch("vlt.extraction.base.decode_video_frames", return_value=fake_frames),
            patch("vlt.extraction.base.get_frame_count", return_value=len(fake_frames)),
            patch("vlt.extraction.wilor.get_video_info", return_value=fake_info),
            patch.object(ext, "_save_wilor_results"),
            caplog.at_level(logging.WARNING, logger="vlt.extraction.wilor"),
        ):
            result = ext.extract_from_video("/tmp/fake.mp4", output_path=None)

        assert isinstance(result, ExtractionResult)
        assert result.num_detections == 0
        assert not result.success, "zero-detection run must not report success"
        assert any("0 hands" in e for e in result.errors)
        assert any("0 hands" in rec.message for rec in caplog.records)

        _ = get_video_info  # re-export used above; keeps import referenced


class TestNLFExtractor:
    """Tests for NLF extractor."""

    def test_config_creation(self):
        """Test NLFConfig creation."""
        from vlt.extraction.nlf import NLFConfig

        config = NLFConfig(
            model_path="/path/to/model.pt",
            smplx_path="/path/to/smplx.npz",
            detection_confidence=0.05,
        )

        assert config.model_path == "/path/to/model.pt"
        assert config.detection_confidence == 0.05

    def test_extractor_initialization(self):
        """Test NLFExtractor initialization."""
        from vlt.extraction.nlf import NLFExtractor

        extractor = NLFExtractor()

        assert extractor.name == "nlf"
        assert extractor.output_format == "smplx"
        assert not extractor.is_initialized

    def test_load_requires_model_path(self):
        """Test that load_model raises ConfigurationError when model_path is None.

        NLFConfig.__post_init__ auto-resolves bundled weights if they exist
        on disk, so we must explicitly set model_path=None after construction
        to simulate missing weights and test the error path.
        """
        from vlt.extraction.nlf import NLFConfig, NLFExtractor

        config = NLFConfig()
        # Override auto-resolved path to simulate missing weights
        config.model_path = None
        extractor = NLFExtractor(config)

        with pytest.raises(ConfigurationError, match="model_path required"):
            extractor.load_model()


class TestPoseUplifter:
    """Tests for 2D to 3D pose uplift."""

    def test_config_creation(self):
        """Test UpliftConfig creation."""
        from vlt.extraction.uplift import UpliftConfig

        config = UpliftConfig(
            method="mlp",
            ik_iterations=100,
        )

        assert config.method == "mlp"
        assert config.ik_iterations == 100

    def test_uplifter_initialization(self):
        """Test PoseUplifter initialization."""
        from vlt.extraction.uplift import PoseUplifter

        uplifter = PoseUplifter()

        assert uplifter.config.method == "mlp"

    def test_triangulation(self):
        """Test multi-view triangulation."""
        from vlt.extraction.uplift import PoseUplifter, UpliftConfig

        # Create simple 2D observations from 2 cameras
        # Camera 1: looking down Z axis
        P1 = np.array(
            [
                [1, 0, 0, 0],
                [0, 1, 0, 0],
                [0, 0, 1, 0],
            ],
            dtype=np.float32,
        )

        # Camera 2: rotated 90 degrees around Y
        P2 = np.array(
            [
                [0, 0, -1, 5],
                [0, 1, 0, 0],
                [1, 0, 0, 0],
            ],
            dtype=np.float32,
        )

        camera_matrices = np.stack([P1, P2])

        # A 3D point at (1, 2, 3)
        point_3d = np.array([1, 2, 3], dtype=np.float32)

        # Project to both cameras
        p1 = P1 @ np.append(point_3d, 1)
        p1 = p1[:2] / p1[2]

        p2 = P2 @ np.append(point_3d, 1)
        p2 = p2[:2] / p2[2]

        points_2d = np.stack([p1, p2])

        # Create uplifter and triangulate
        config = UpliftConfig(
            method="triangulation",
            camera_matrices=camera_matrices,
        )
        uplifter = PoseUplifter(config)

        recovered = uplifter._triangulate_point(points_2d, camera_matrices)

        # Should recover the 3D point
        np.testing.assert_array_almost_equal(recovered, point_3d, decimal=3)

    def test_normalize_poses_2d(self):
        """Test 2D pose normalization."""
        from vlt.extraction.uplift import PoseUplifter

        uplifter = PoseUplifter()

        # Create simple 2D poses
        poses_2d = np.array(
            [
                [[100, 200], [150, 250], [200, 300]],
                [[110, 210], [160, 260], [210, 310]],
            ],
            dtype=np.float32,
        )

        normalized = uplifter._normalize_poses_2d(poses_2d)

        # Check root is centered
        assert normalized.shape == poses_2d.shape
        # Check values are reasonable (normalized)
        assert np.abs(normalized).max() < 10


class TestExtractionIntegration:
    """Integration tests for extraction pipeline."""

    def test_lazy_import(self):
        """Test lazy import of extraction modules."""
        from vlt import extraction

        # These should not raise
        _ = extraction.PoseExtractor
        _ = extraction.ExtractionConfig
        _ = extraction.ExtractionResult

    def test_extraction_result_to_posesequence(self):
        """Test converting ExtractionResult to PoseSequence."""
        from vlt.extraction import ExtractionResult

        data = np.random.randn(50, 33, 3).astype(np.float32)
        poses = PoseSequence(data=data, fps=30.0, format="mediapipe")

        result = ExtractionResult(
            poses=poses,
            num_frames=50,
            fps=30.0,
        )

        # Should be able to access poses directly
        assert result.poses.num_frames == 50
        assert result.poses.fps == 30.0
        assert result.poses.format == "mediapipe"


class TestTeaserExtractor:
    """Tests for TEASER extractor."""

    def test_config_creation(self):
        """Test TeaserConfig creation with explicit paths."""
        from vlt.extraction.teaser import TeaserConfig

        config = TeaserConfig(
            checkpoint_path="/path/to/Teaser.pt",
            input_image_size=224,
            crop_scale=1.4,
        )

        assert config.checkpoint_path == "/path/to/Teaser.pt"
        assert config.input_image_size == 224
        assert config.crop_scale == 1.4

    def test_extractor_initialization(self):
        """Test TeaserExtractor initialization."""
        from vlt.extraction.teaser import TeaserExtractor

        extractor = TeaserExtractor()
        assert extractor.name == "teaser"
        assert extractor.output_format == "flame"
        assert not extractor.is_initialized

    def test_load_requires_checkpoint(self):
        """Test that load_model raises when checkpoint is missing."""
        from vlt.extraction.teaser import TeaserConfig, TeaserExtractor

        config = TeaserConfig()
        config.checkpoint_path = None
        extractor = TeaserExtractor(config)

        with pytest.raises(ConfigurationError, match="TEASER checkpoint"):
            extractor.load_model()

    @pytest.mark.gpu  # needs torch (docs/testing.md)
    def test_load_model_uses_mediapipe(self):
        """Test that load_model creates processor without face_detector_path."""
        from vlt.extraction.teaser import TeaserConfig, TeaserExtractor

        config = TeaserConfig(checkpoint_path="/path/to/Teaser.pt")
        extractor = TeaserExtractor(config)

        # Mock teaser_deps module in sys.modules to avoid importing torch
        mock_cfg_cls = MagicMock()
        mock_proc_cls = MagicMock()
        fake_deps = MagicMock()
        fake_deps.TeaserProcessorConfig = mock_cfg_cls
        fake_deps.TeaserProcessorOptimized = mock_proc_cls

        with (
            patch.dict(
                "sys.modules",
                {"vlt.extraction.teaser_deps": fake_deps},
            ),
            patch("torch.device"),
        ):
            extractor.load_model()

            # Processor config should NOT have face_detector_path
            call_kwargs = mock_cfg_cls.call_args
            assert call_kwargs is not None
            assert "face_detector_path" not in call_kwargs.kwargs

    def test_bundled_weights_resolved(self, tmp_path):
        """An unset checkpoint_path is filled in from the weights registry.

        The registry and the flame-asset downloader are stubbed, so this needs
        neither the real TEASER weights nor network access.
        """
        from unittest.mock import patch

        from vlt.extraction.teaser import TeaserConfig

        ckpt = tmp_path / "teaser.pth"
        ckpt.touch()

        with (
            patch(
                "vlt.extraction.weights.get_weight_path",
                side_effect=lambda name, custom_path=None: (
                    ckpt if name == "teaser_checkpoint" else None
                ),
            ),
            patch("vlt.weights.hub.get_cache_dir", return_value=tmp_path / "cache"),
            patch("vlt.weights.hub.ensure_weights") as ensure,
        ):
            config = TeaserConfig()

        assert config.checkpoint_path == str(ckpt)
        ensure.assert_called_once_with("teaser")  # flame assets fetched alongside


class TestDecodeVideoFramesDecord:
    """decode_video_frames must use decord when it is installed, not fall back."""

    @staticmethod
    def _fake_decord(n_frames: int = 5):
        class _Batch:
            def __init__(self, idx):
                self._idx = idx

            def asnumpy(self):
                return np.stack([np.full((2, 3, 3), i, np.uint8) for i in self._idx])

        class _VideoReader:
            def __init__(self, path, ctx=None):
                pass

            def __len__(self):
                return n_frames

            def get_batch(self, indices):
                # Real decord needs a list of ints; a tqdm wrapper made it raise.
                if not isinstance(indices, list):
                    raise TypeError(f"not {type(indices).__name__}")
                return _Batch(indices)

        return MagicMock(VideoReader=_VideoReader, cpu=lambda i: None)

    def test_decord_path_does_not_fall_back(self, tmp_path):
        from vlt.extraction import base

        video = tmp_path / "v.mp4"
        video.write_bytes(b"")
        with (
            patch.dict("sys.modules", {"decord": self._fake_decord()}),
            patch.object(base, "read_video_array") as fallback,
        ):
            frames = base.decode_video_frames(video, start_frame=1, end_frame=4)
        fallback.assert_not_called()
        assert frames.shape == (3, 2, 3, 3)
        assert frames[:, 0, 0, 0].tolist() == [1, 2, 3]

    def test_missing_decord_falls_back_to_opencv(self, tmp_path):
        from vlt.extraction import base

        video = tmp_path / "v.mp4"
        video.write_bytes(b"")
        sentinel = np.zeros((1, 2, 3, 3), np.uint8)
        with (
            patch.dict("sys.modules", {"decord": None}),
            patch.object(base, "read_video_array", return_value=sentinel) as fallback,
        ):
            assert base.decode_video_frames(video, show_progress=False) is sentinel
        fallback.assert_called_once()
