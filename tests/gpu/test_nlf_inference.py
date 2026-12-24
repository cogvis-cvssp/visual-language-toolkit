"""NLF inference failures must fail extraction, not look like a video with nobody in it.

In the gpu tier (everything under tests/gpu/ is) because the NLF processor imports torch,
which CI does not install. No CUDA is used: the model is a stub.
"""

from unittest.mock import MagicMock

import pytest
import torch


class TestNLFInferenceFailures:
    """A broken environment must fail NLF extraction, not look like a video with nobody in it."""

    @staticmethod
    def _processor(detect):
        from vlt.extraction.nlf_deps.nlf_processor import NLFProcessorOptimized

        # no model download: only nlf_model is used
        processor = object.__new__(NLFProcessorOptimized)
        processor.nlf_model = MagicMock()
        processor.nlf_model.detect_smpl_batched.side_effect = detect
        return processor

    def test_every_batch_failing_raises(self):
        # e.g. Triton compiling a kernel with no C compiler installed
        processor = self._processor(RuntimeError("Failed to find C compiler"))
        frames = torch.zeros((40, 8, 8, 3), dtype=torch.uint8)  # two batches of up to 32
        with pytest.raises(RuntimeError, match="NLF inference failed on all 2 batches.*C compiler"):
            processor.process_frames(frames)

    def test_some_batches_failing_is_logged_not_raised(self, caplog):
        processor = self._processor([RuntimeError("out of memory"), {"boxes": []}])
        frames = torch.zeros((40, 8, 8, 3), dtype=torch.uint8)
        assert processor.process_frames(frames) is None  # the other batch found nobody
        assert "failed on 1 of 2 batches" in caplog.text


class TestNLFBoxFormat:
    def test_boxes_are_converted_from_xywh_to_xyxy(self):
        from vlt.extraction.nlf_deps.nlf_processor import NLFProcessorOptimized

        # NLF's detector returns [x, y, w, h, conf] per person, one list entry per frame.
        preds = {
            "boxes": [torch.tensor([[10.0, 20.0, 30.0, 40.0, 0.9]])],
            "joints3d": [torch.zeros((1, 55, 3))],
            "joints2d": [torch.zeros((1, 55, 2))],
            "joint_uncertainties": [torch.zeros((1, 55))],
            "pose": [torch.zeros((1, 165))],
            "betas": [torch.zeros((1, 10))],
            "trans": [torch.zeros((1, 3))],
        }
        processor = object.__new__(NLFProcessorOptimized)
        processor.nlf_model = MagicMock()
        processor.nlf_model.detect_smpl_batched.return_value = preds

        out = processor.process_frames(torch.zeros((1, 8, 8, 3), dtype=torch.uint8))
        assert out["boxes"][0].tolist() == pytest.approx([10.0, 20.0, 40.0, 60.0, 0.9])
