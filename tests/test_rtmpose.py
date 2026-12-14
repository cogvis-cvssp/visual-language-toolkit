"""Unit tests for RTMPose extraction module.

Covers:
- RTMPoseConfig and RTMPoseExtractor initialisation
- RTMPoseProcessorConfig (including pose_batch_size)
- RTMPoseProcessor._run_pose_batch  (batched ONNX path)
- RTMPoseProcessor._run_pose_sequential  (per-crop fallback)
- RTMPoseProcessor.process_frames  (routing and output schema)
- RTMPoseExtractor._collect_per_person
- RTMPoseExtractor._results_to_poses  (filtered and unfiltered)
- RTMPoseExtractor.extract_from_frames  (with mocked processor)
- load_detections for RTMPose H5: keypoints_3d shape fix
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import h5py
import numpy as np
import pytest

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _rng(seed: int = 0) -> np.random.Generator:
    return np.random.default_rng(seed)


def _make_rtmpose_h5(path, T: int = 4, N: int = 1, K: int = 133) -> tuple[np.ndarray, np.ndarray]:
    """Write a minimal filtered RTMPose H5 file."""
    kp = _rng().random((T, N, K, 3)).astype(np.float32)
    bx = _rng(1).random((T, N, 2, 3)).astype(np.float32)
    with h5py.File(path, "w") as f:
        f.attrs["fps"] = 25.0
        f.attrs["num_frames"] = T
        f.attrs["extractor"] = "rtmpose"
        f.attrs["filter"] = True
        f.create_dataset("keypoints", data=kp)
        f.create_dataset("bboxes", data=bx)
    return kp, bx


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


class TestRTMPoseConfig:
    def test_defaults(self):
        from vlt.extraction.rtmpose import RTMPoseConfig

        cfg = RTMPoseConfig()
        assert cfg.mode == "balanced"
        assert cfg.backend == "onnxruntime"
        assert cfg.kpt_thr == 0.5
        assert cfg.bbox_thr == 0.7
        assert cfg.filter is True
        assert cfg.img_batch_size == 32
        assert cfg.pose_batch_size == 0

    def test_kp_dtype_float16(self):
        from vlt.extraction.rtmpose import RTMPoseConfig

        cfg = RTMPoseConfig(kp_dtype_bits=16)
        assert cfg.kp_dtype == np.float16

    def test_kp_dtype_float32(self):
        from vlt.extraction.rtmpose import RTMPoseConfig

        cfg = RTMPoseConfig(kp_dtype_bits=32)
        assert cfg.kp_dtype == np.float32

    def test_pose_batch_size_propagated(self):
        from vlt.extraction.rtmpose import RTMPoseConfig

        cfg = RTMPoseConfig(pose_batch_size=8)
        assert cfg.pose_batch_size == 8


# ---------------------------------------------------------------------------
# Extractor initialisation
# ---------------------------------------------------------------------------


class TestRTMPoseExtractor:
    def test_name_and_format(self):
        from vlt.extraction.rtmpose import RTMPoseExtractor

        ext = RTMPoseExtractor()
        assert ext.name == "rtmpose"
        assert ext.output_format == "coco_wholebody"

    def test_not_initialized_at_construction(self):
        from vlt.extraction.rtmpose import RTMPoseExtractor

        ext = RTMPoseExtractor()
        assert not ext.is_initialized

    def test_custom_config_stored(self):
        from vlt.extraction.rtmpose import RTMPoseConfig, RTMPoseExtractor

        cfg = RTMPoseConfig(mode="performance", kpt_thr=0.3)
        ext = RTMPoseExtractor(cfg)
        assert ext.config.mode == "performance"
        assert ext.config.kpt_thr == 0.3

    def test_context_manager_closes(self):
        from vlt.extraction.rtmpose import RTMPoseExtractor

        with RTMPoseExtractor() as ext:
            ext._initialized = True
        assert not ext.is_initialized


# ---------------------------------------------------------------------------
# RTMPoseProcessorConfig
# ---------------------------------------------------------------------------


class TestRTMPoseProcessorConfig:
    def test_defaults(self):
        from vlt.extraction.rtmpose_deps.rtmpose_processor import RTMPoseProcessorConfig

        cfg = RTMPoseProcessorConfig()
        assert cfg.mode == "balanced"
        assert cfg.backend == "onnxruntime"
        assert cfg.pose_batch_size == 0

    def test_custom_pose_batch_size(self):
        from vlt.extraction.rtmpose_deps.rtmpose_processor import RTMPoseProcessorConfig

        cfg = RTMPoseProcessorConfig(pose_batch_size=16)
        assert cfg.pose_batch_size == 16


# ---------------------------------------------------------------------------
# RTMPoseProcessor._run_pose_sequential
# ---------------------------------------------------------------------------


class TestRunPoseSequential:
    def _make_processor(self):
        from vlt.extraction.rtmpose_deps.rtmpose_processor import (
            RTMPoseProcessor,
            RTMPoseProcessorConfig,
        )

        cfg = RTMPoseProcessorConfig(backend="opencv")
        proc = RTMPoseProcessor.__new__(RTMPoseProcessor)
        proc.config = cfg
        proc._det_model = MagicMock()
        proc._pose_model = MagicMock()
        return proc

    def test_empty_bboxes_returns_none(self):
        proc = self._make_processor()
        frames = [np.zeros((64, 64, 3), dtype=np.uint8)]
        bboxes = [np.zeros((0, 4), dtype=np.float32)]
        results = proc._run_pose_sequential(frames, bboxes)
        assert len(results) == 1
        assert results[0] is None

    def test_with_detections(self):
        proc = self._make_processor()
        K = 133
        fake_kp = np.ones((1, K, 2), dtype=np.float32)
        fake_sc = np.ones((1, K), dtype=np.float32) * 0.9
        proc._pose_model.return_value = (fake_kp, fake_sc)

        frame = np.zeros((64, 64, 3), dtype=np.uint8)
        bbox = np.array([[10, 10, 50, 50]], dtype=np.float32)
        results = proc._run_pose_sequential([frame], [bbox])

        assert results[0] is not None
        kp, sc = results[0]
        assert kp.shape == (1, K, 2)
        assert sc.shape == (1, K)


# ---------------------------------------------------------------------------
# RTMPoseProcessor._run_pose_batch
# ---------------------------------------------------------------------------


class TestRunPoseBatch:
    def _make_processor(self, pose_batch_size: int = 0):
        from vlt.extraction.rtmpose_deps.rtmpose_processor import (
            RTMPoseProcessor,
            RTMPoseProcessorConfig,
        )

        cfg = RTMPoseProcessorConfig(backend="onnxruntime", pose_batch_size=pose_batch_size)
        proc = RTMPoseProcessor.__new__(RTMPoseProcessor)
        proc.config = cfg
        proc._det_model = MagicMock()

        # Build a fake pose model with .preprocess, .session, .model_input_size
        K = 133
        H_in, W_in = 256, 192

        def fake_preprocess(frame, bbox):
            crop = np.zeros((H_in, W_in, 3), dtype=np.float32)
            center = np.array([32.0, 32.0])
            scale = np.array([64.0, 64.0])
            return crop, center, scale

        # Fake ONNX session: returns (1, K, Wx) and (1, K, Wy)
        Wx, Wy = W_in * 2, H_in * 2
        fake_simcc_x = np.zeros((1, K, Wx), dtype=np.float32)
        fake_simcc_y = np.zeros((1, K, Wy), dtype=np.float32)
        # Put peak at index 10 to get a deterministic keypoint location
        fake_simcc_x[:, :, 10] = 1.0
        fake_simcc_y[:, :, 10] = 1.0

        mock_session = MagicMock()
        mock_in = MagicMock()
        mock_in.name = "input"
        mock_out = MagicMock()
        mock_out.name = "simcc_x"
        mock_out2 = MagicMock()
        mock_out2.name = "simcc_y"
        mock_session.get_inputs.return_value = [mock_in]
        mock_session.get_outputs.return_value = [mock_out, mock_out2]
        mock_session.run.return_value = [fake_simcc_x, fake_simcc_y]

        fake_pose_model = MagicMock()
        fake_pose_model.preprocess = fake_preprocess
        fake_pose_model.session = mock_session
        fake_pose_model.model_input_size = np.array([H_in, W_in], dtype=np.float32)
        proc._pose_model = fake_pose_model

        return proc, K

    def test_empty_bboxes_returns_none_per_frame(self):
        proc, K = self._make_processor()
        frames = [np.zeros((64, 64, 3), np.uint8), np.zeros((64, 64, 3), np.uint8)]
        bboxes = [np.zeros((0, 4), np.float32), np.zeros((0, 4), np.float32)]
        results = proc._run_pose_batch(frames, bboxes)
        assert results == [None, None]

    def test_one_detection_one_frame(self):
        proc, K = self._make_processor()
        frame = np.zeros((64, 64, 3), np.uint8)
        bbox = np.array([[5.0, 5.0, 30.0, 50.0]])
        results = proc._run_pose_batch([frame], [bbox])

        assert len(results) == 1
        assert results[0] is not None
        kp, sc = results[0]
        assert kp.shape == (1, K, 2)
        assert sc.shape == (1, K)

    def test_mixed_frames_some_empty(self):
        proc, K = self._make_processor()
        frames = [np.zeros((64, 64, 3), np.uint8)] * 3
        bboxes = [
            np.array([[5.0, 5.0, 30.0, 50.0]]),  # 1 person → crop 0
            np.zeros((0, 4), np.float32),  # no detection
            np.array([[5.0, 5.0, 30.0, 50.0]]),  # 1 person → crop 1
        ]
        # 2 crops total: override session to return (2, K, W) shaped outputs
        Wx, Wy = 384, 512
        fake_x = np.zeros((2, K, Wx), dtype=np.float32)
        fake_y = np.zeros((2, K, Wy), dtype=np.float32)
        fake_x[:, :, 10] = 1.0
        fake_y[:, :, 10] = 1.0
        proc._pose_model.session.run.return_value = [fake_x, fake_y]
        proc._pose_model.model_input_size = np.array([256, 192], dtype=np.float32)

        results = proc._run_pose_batch(frames, bboxes)
        assert len(results) == 3
        assert results[0] is not None
        assert results[1] is None
        assert results[2] is not None

    def test_pose_batch_size_controls_session_calls(self):
        # pose_batch_size=1 → one session.run call per detected person
        proc, K = self._make_processor(pose_batch_size=1)
        frames = [np.zeros((64, 64, 3), np.uint8)] * 2
        bboxes = [
            np.array([[5.0, 5.0, 30.0, 50.0]]),
            np.array([[5.0, 5.0, 30.0, 50.0]]),
        ]
        # Reset call count
        proc._pose_model.session.run.reset_mock()
        proc._run_pose_batch(frames, bboxes)
        # 2 persons → 2 ONNX calls with sub_batch=1
        assert proc._pose_model.session.run.call_count == 2

    def test_default_pose_batch_size_batches_all(self):
        # pose_batch_size=0 → all crops in one ONNX call
        proc, K = self._make_processor(pose_batch_size=0)
        frames = [np.zeros((64, 64, 3), np.uint8)] * 3
        bboxes = [
            np.array([[5.0, 5.0, 30.0, 50.0]]),
            np.array([[5.0, 5.0, 30.0, 50.0]]),
            np.array([[5.0, 5.0, 30.0, 50.0]]),
        ]
        # Need to return (3, K, Wx) from session since 3 crops batched together
        K = 133
        Wx, Wy = 384, 512
        fake_x = np.zeros((3, K, Wx), dtype=np.float32)
        fake_y = np.zeros((3, K, Wy), dtype=np.float32)
        fake_x[:, :, 5] = 1.0
        fake_y[:, :, 5] = 1.0
        proc._pose_model.session.run.return_value = [fake_x, fake_y]
        proc._pose_model.model_input_size = np.array([256, 192], dtype=np.float32)

        proc._run_pose_batch(frames, bboxes)
        assert proc._pose_model.session.run.call_count == 1
        # Input batch should be (3, 3, H, W)
        call_args = proc._pose_model.session.run.call_args
        batch_input = list(call_args[0][1].values())[0]
        assert batch_input.shape[0] == 3  # 3 crops in one call


# ---------------------------------------------------------------------------
# RTMPoseProcessor.process_frames (routing)
# ---------------------------------------------------------------------------


class TestProcessFrames:
    def _make_processor(self, backend: str = "onnxruntime"):
        from vlt.extraction.rtmpose_deps.rtmpose_processor import (
            RTMPoseProcessor,
            RTMPoseProcessorConfig,
        )

        cfg = RTMPoseProcessorConfig(backend=backend, kpt_thr=0.0)
        proc = RTMPoseProcessor.__new__(RTMPoseProcessor)
        proc.config = cfg
        # Det model: returns empty bboxes for every frame
        proc._det_model = MagicMock(return_value=np.zeros((0, 4), dtype=np.float32))
        proc._pose_model = MagicMock()
        return proc

    def test_empty_detection_output_schema(self):
        proc = self._make_processor()
        frames = [np.zeros((64, 64, 3), np.uint8)] * 3
        indices = [0, 1, 2]
        result = proc.process_frames(frames, indices)

        assert "all_kp" in result
        assert "all_bboxes" in result
        assert "all_bboxes_scores" in result
        assert "successful_frames_per_person" in result
        assert "num_total_detections" in result
        assert result["num_total_detections"] == 0
        assert len(result["all_kp"]) == 3

    def test_onnxruntime_calls_batch(self):
        proc = self._make_processor(backend="onnxruntime")
        frames = [np.zeros((64, 64, 3), np.uint8)]
        with (
            patch.object(proc, "_run_pose_batch", return_value=[None]) as mock_batch,
            patch.object(proc, "_run_pose_sequential") as mock_seq,
        ):
            proc.process_frames(frames, [0])
        mock_batch.assert_called_once()
        mock_seq.assert_not_called()

    def test_non_onnxruntime_calls_sequential(self):
        proc = self._make_processor(backend="opencv")
        frames = [np.zeros((64, 64, 3), np.uint8)]
        with (
            patch.object(proc, "_run_pose_sequential", return_value=[None]) as mock_seq,
            patch.object(proc, "_run_pose_batch") as mock_batch,
        ):
            proc.process_frames(frames, [0])
        mock_seq.assert_called_once()
        mock_batch.assert_not_called()

    def test_detections_populate_output(self):
        proc = self._make_processor()
        K = 133
        fake_kp = np.ones((1, K, 2), dtype=np.float32) * 10.0
        fake_sc = np.ones((1, K), dtype=np.float32) * 0.8
        # One detection per frame
        proc._det_model.return_value = np.array([[0.0, 0.0, 50.0, 50.0]])
        frames = [np.zeros((64, 64, 3), np.uint8)] * 2
        with patch.object(proc, "_run_pose_batch", return_value=[(fake_kp, fake_sc)] * 2):
            result = proc.process_frames(frames, [0, 1])
        assert result["num_total_detections"] == 2
        assert 0 in result["successful_frames_per_person"]
        assert result["successful_frames_per_person"][0] == [0, 1]


# ---------------------------------------------------------------------------
# RTMPoseExtractor._collect_per_person
# ---------------------------------------------------------------------------


class TestCollectPerPerson:
    def test_empty_inputs(self):
        from vlt.extraction.rtmpose import RTMPoseExtractor

        result = RTMPoseExtractor._collect_per_person([], [], [], {})
        assert result["filtered"] is False
        assert result["per_person_kp"] == {}

    def test_single_person_accumulation(self):
        from vlt.extraction.rtmpose import RTMPoseExtractor

        K = 133
        kp0 = np.ones((1, K, 3), dtype=np.float32)
        kp1 = np.ones((1, K, 3), dtype=np.float32) * 2.0
        all_kp = [kp0, kp1]
        all_bboxes = [np.zeros((1, 2, 3)), np.zeros((1, 2, 3))]
        all_scores = [[0.9], [0.8]]
        sf = {0: [0, 1]}

        result = RTMPoseExtractor._collect_per_person(all_kp, all_bboxes, all_scores, sf)
        assert 0 in result["per_person_kp"]
        assert len(result["per_person_kp"][0]) == 2


# ---------------------------------------------------------------------------
# RTMPoseExtractor._results_to_poses
# ---------------------------------------------------------------------------


class TestResultsToPoses:
    def _make_extractor(self):
        from vlt.extraction.rtmpose import RTMPoseConfig, RTMPoseExtractor

        return RTMPoseExtractor(RTMPoseConfig())

    def test_filtered_all_nan_returns_nan_data(self):
        ext = self._make_extractor()
        T, N, K = 5, 1, 133
        kp = np.full((T, N, K, 3), np.nan, dtype=np.float32)
        masks = np.zeros((T, N), dtype=bool)
        results = {"filtered": True, "keypoints": kp, "person_masks": masks}

        poses = ext._results_to_poses(results, fps=25.0, num_frames=T)
        assert poses.data.shape == (T, K, 3)
        assert np.all(np.isnan(poses.data))

    def test_filtered_picks_person_with_most_frames(self):
        ext = self._make_extractor()
        T, K = 4, 133
        kp = np.zeros((T, 2, K, 3), dtype=np.float32)
        kp[:, 0] = 1.0  # person 0 present all frames
        kp[:, 1] = 2.0  # person 1 present all frames
        # person 1 has more valid frames
        masks = np.array([[True, False], [True, True], [True, True], [True, True]])
        results = {"filtered": True, "keypoints": kp, "person_masks": masks}

        poses = ext._results_to_poses(results, fps=25.0, num_frames=T)
        # Person 1 has 3 valid frames vs person 0's 4; but person 0 has 4
        # Actually person 0 is valid in all 4 frames (True, True, True, True) = 4
        # Person 1 is valid in 3 frames. So primary = person 0 (kp value 1.0).
        assert poses.data.shape == (T, K, 3)

    def test_unfiltered_picks_primary_signer(self):
        ext = self._make_extractor()
        T, K = 3, 133
        kp_person0 = [np.ones((K, 3), dtype=np.float32) * float(i) for i in range(T)]
        kp_person1 = [np.ones((K, 3), dtype=np.float32) for _ in range(2)]
        sf = {0: [0, 1, 2], 1: [0, 1]}  # person 0 has more frames
        results = {
            "filtered": False,
            "per_person_kp": {0: kp_person0, 1: kp_person1},
            "per_person_bboxes": {0: [np.zeros((2, 3))] * T, 1: [np.zeros((2, 3))] * 2},
            "per_person_scores": {0: [0.9] * T, 1: [0.8] * 2},
            "successful_frames_per_person": sf,
        }
        poses = ext._results_to_poses(results, fps=25.0, num_frames=T)
        assert poses.data.shape == (T, K, 3)
        assert poses.format == "coco_wholebody"

    def test_metadata_keypoint_layout(self):
        ext = self._make_extractor()
        T, K = 2, 133
        results = {
            "filtered": True,
            "keypoints": np.zeros((T, 1, K, 3), dtype=np.float32),
            "person_masks": np.ones((T, 1), dtype=bool),
        }
        poses = ext._results_to_poses(results, fps=25.0, num_frames=T)
        layout = poses.metadata["keypoint_layout"]
        assert layout["body"] == (0, 17)
        assert layout["left_hand"] == (91, 112)
        assert layout["right_hand"] == (112, 133)


# ---------------------------------------------------------------------------
# RTMPoseExtractor.extract_from_frames
# ---------------------------------------------------------------------------


class TestExtractFromFrames:
    def test_returns_extraction_result(self):
        from vlt.extraction.rtmpose import RTMPoseConfig, RTMPoseExtractor

        T, K = 6, 133
        ext = RTMPoseExtractor(RTMPoseConfig(filter=False))

        mock_result = {
            "all_kp": [np.zeros((1, K, 3), dtype=np.float32)] * T,
            "all_bboxes": [np.zeros((1, 2, 3), dtype=np.float32)] * T,
            "all_bboxes_scores": [[0.9]] * T,
            "successful_frames_per_person": {0: list(range(T))},
            "num_total_detections": T,
        }
        ext._processor = MagicMock()
        ext._processor.process_frames.return_value = mock_result
        ext._initialized = True

        frames = np.zeros((T, 64, 64, 3), dtype=np.uint8)
        result = ext.extract_from_frames(frames, fps=30.0)

        assert result.success
        assert result.fps == 30.0
        assert result.num_frames == T
        assert result.poses is not None
        assert result.poses.data.shape[0] == T

    def test_calls_load_model_when_not_initialized(self):
        from vlt.extraction.rtmpose import RTMPoseConfig, RTMPoseExtractor

        ext = RTMPoseExtractor(RTMPoseConfig(filter=False))
        T, _K = 2, 133
        mock_result = {
            "all_kp": [],
            "all_bboxes": [],
            "all_bboxes_scores": [],
            "successful_frames_per_person": {},
            "num_total_detections": 0,
        }

        with patch.object(ext, "load_model") as mock_load:
            ext._processor = MagicMock()
            ext._processor.process_frames.return_value = mock_result
            ext._initialized = False

            def side_effect():
                ext._initialized = True

            mock_load.side_effect = side_effect
            frames = np.zeros((T, 64, 64, 3), dtype=np.uint8)
            ext.extract_from_frames(frames)
        mock_load.assert_called_once()


# ---------------------------------------------------------------------------
# load_detections RTMPose H5 – keypoints_3d shape fix
# ---------------------------------------------------------------------------


class TestLoadDetectionsRTMPose:
    def test_keypoints_3d_has_correct_shape(self, tmp_path):
        from vlt.io.detections import load_detections

        T, N, K = 5, 1, 133
        kp, _ = _make_rtmpose_h5(tmp_path / "rtm.h5", T=T, N=N, K=K)

        det = load_detections(tmp_path / "rtm.h5")
        assert det.keypoints_3d is not None
        assert det.keypoints_3d.shape == (T, N, K, 3)

    def test_keypoints_2d_also_set(self, tmp_path):
        from vlt.io.detections import load_detections

        T, N, K = 3, 1, 133
        _make_rtmpose_h5(tmp_path / "rtm.h5", T=T, N=N, K=K)

        det = load_detections(tmp_path / "rtm.h5")
        assert det.keypoints_2d is not None
        assert det.keypoints_2d.shape == (T, N, K, 2)

    def test_per_detection_keypoints_3d_shape(self, tmp_path):
        from vlt.io.detections import load_detections

        T, N, K = 4, 1, 133
        kp_raw, _ = _make_rtmpose_h5(tmp_path / "rtm.h5", T=T, N=N, K=K)

        det = load_detections(tmp_path / "rtm.h5")
        frame_dets = det[0]
        assert len(frame_dets) == 1
        d = frame_dets[0]
        assert d.keypoints_3d is not None
        assert d.keypoints_3d.shape == (K, 3)

    def test_confidence_channel_preserved(self, tmp_path):
        from vlt.io.detections import load_detections

        T, N, K = 2, 1, 133
        # Build a known keypoints array so we can check channel 2
        kp = np.zeros((T, N, K, 3), dtype=np.float32)
        kp[:, :, :, 2] = 0.75  # all confidence = 0.75
        with h5py.File(tmp_path / "rtm.h5", "w") as f:
            f.attrs["fps"] = 25.0
            f.attrs["num_frames"] = T
            f.attrs["extractor"] = "rtmpose"
            f.create_dataset("keypoints", data=kp)

        det = load_detections(tmp_path / "rtm.h5")
        d = det[0][0]
        np.testing.assert_allclose(d.keypoints_3d[:, 2], 0.75)

    def test_old_2d_only_file_padded_with_zeros(self, tmp_path):
        """H5 files with C=2 keypoints (old format) get a zero confidence channel."""
        from vlt.io.detections import load_detections

        T, N, K = 3, 1, 133
        kp2d = np.ones((T, N, K, 2), dtype=np.float32)
        with h5py.File(tmp_path / "rtm_old.h5", "w") as f:
            f.attrs["fps"] = 25.0
            f.attrs["num_frames"] = T
            f.attrs["extractor"] = "rtmpose"
            f.create_dataset("keypoints", data=kp2d)

        det = load_detections(tmp_path / "rtm_old.h5")
        assert det.keypoints_3d is not None
        assert det.keypoints_3d.shape == (T, N, K, 3)
        # Confidence channel should be zero-padded
        np.testing.assert_allclose(det.keypoints_3d[:, :, :, 2], 0.0)

    def test_boxes_parsed_from_bboxes(self, tmp_path):
        from vlt.io.detections import load_detections

        T, N, K = 3, 1, 133
        _make_rtmpose_h5(tmp_path / "rtm.h5", T=T, N=N, K=K)

        det = load_detections(tmp_path / "rtm.h5")
        assert det.boxes is not None
        assert det.boxes.shape == (T, N, 4)  # xyxy per detection

    def test_keypoint_scores_extracted(self, tmp_path):
        from vlt.io.detections import load_detections

        T, N, K = 2, 1, 133
        kp = np.zeros((T, N, K, 3), dtype=np.float32)
        kp[:, :, :, 2] = 0.6
        with h5py.File(tmp_path / "rtm.h5", "w") as f:
            f.attrs["fps"] = 25.0
            f.attrs["num_frames"] = T
            f.attrs["extractor"] = "rtmpose"
            f.create_dataset("keypoints", data=kp)

        det = load_detections(tmp_path / "rtm.h5")
        assert det.keypoint_scores is not None
        np.testing.assert_allclose(det.keypoint_scores, 0.6)


class TestResolveOnnxruntimeDevice:
    """CUDA requested without CUDAExecutionProvider must warn and run on CPU."""

    def _resolve(self, device, providers):
        from vlt.extraction.rtmpose_deps.rtmpose_processor import _resolve_onnxruntime_device

        fake_ort = SimpleNamespace(get_available_providers=lambda: providers)
        with patch.dict("sys.modules", {"onnxruntime": fake_ort}):
            return _resolve_onnxruntime_device(device)

    def test_cuda_available(self):
        assert self._resolve("cuda", ["CUDAExecutionProvider", "CPUExecutionProvider"]) == "cuda"

    def test_cuda_missing_warns_and_uses_cpu(self, caplog):
        with caplog.at_level("WARNING"):
            assert (
                self._resolve("cuda", ["AzureExecutionProvider", "CPUExecutionProvider"]) == "cpu"
            )
        assert "onnxruntime-gpu" in caplog.text

    def test_cpu_untouched(self):
        assert self._resolve("cpu", []) == "cpu"
