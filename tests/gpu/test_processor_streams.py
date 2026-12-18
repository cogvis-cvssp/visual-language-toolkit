"""The WiLoR and NLF models must run on the CUDA stream that prepared their input.

vlt-internal#27: YOLO ran on a side stream with no ``wait_stream``, read its input
before the letterbox kernels had written it, and silently returned no hands for
whole batches. Each test stubs the model, records the stream it is called on, and
checks it is the caller's stream. No weights are loaded.

The last test runs the real WiLoR detector, so it is also in the integration tier.
"""

import sys
from pathlib import Path

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
WILOR_DEPS = REPO_ROOT / "vlt" / "extraction" / "wilor_deps"


class _Called(Exception):
    pass


def _record_stream(seen):
    def stub(*args, **kwargs):
        seen.append(torch.cuda.current_stream())
        raise _Called

    return stub


@pytest.fixture
def wilor_module(monkeypatch):
    # wilor.py imports the processor this way, with its sibling modules on sys.path
    monkeypatch.syspath_prepend(str(WILOR_DEPS))
    import wilor_processor

    return wilor_processor


def _bare(cls, config):
    processor = object.__new__(cls)  # skip __init__: no weights
    processor.config = config
    processor.device = torch.device("cuda:0")
    return processor


def _frames(n=4):
    return torch.randint(0, 256, (n, 1080, 1920, 3), dtype=torch.uint8, device="cuda:0")


def _detections(n=4):
    boxes = torch.tensor([[100.0, 100.0, 300.0, 300.0]] * n, device="cuda:0")
    ones = torch.ones(n, device="cuda:0")
    idx = torch.arange(n, device="cuda:0")
    return boxes, ones, idx, ones


class TestWiLoRStreams:
    def test_detector_runs_on_the_callers_stream(self, wilor_module):
        seen = []
        processor = _bare(wilor_module.WiLORProcessorOptimized, wilor_module.WiLORConfig())
        processor.detector = _record_stream(seen)
        with pytest.raises(_Called):
            processor.detect_hands(_frames())
        assert seen == [torch.cuda.current_stream()]

    def test_pose_model_runs_on_the_callers_stream(self, wilor_module):
        seen = []
        processor = _bare(wilor_module.WiLORProcessorOptimized, wilor_module.WiLORConfig())
        processor.vitdet = lambda *args, **kwargs: {}
        processor.model = _record_stream(seen)
        with pytest.raises(_Called):
            processor.process_detections(_frames(), *_detections())
        assert seen == [torch.cuda.current_stream()]


class TestNLFStreams:
    @staticmethod
    def _processor():
        from vlt.extraction.nlf_deps.nlf_processor import NLFConfig, NLFProcessorOptimized

        return _bare(NLFProcessorOptimized, NLFConfig())

    def test_detector_runs_on_the_callers_stream(self):
        seen = []
        processor = self._processor()
        processor.detector = _record_stream(seen)
        with pytest.raises(_Called):
            processor.detect_persons(_frames())
        assert seen == [torch.cuda.current_stream()]

    def test_pose_model_runs_on_the_callers_stream(self):
        seen = []
        processor = self._processor()
        n = 4
        processor.person_preprocessor = lambda *args: {
            "img": torch.zeros((n, 3, 8, 8), device="cuda:0"),
            "img_idx": torch.arange(n, device="cuda:0"),
        }
        processor.nlf_model = type("Stub", (), {"detect_smpl_batched": _record_stream(seen)})()
        with pytest.raises(RuntimeError, match="NLF inference failed"):
            processor.process_detections(_frames(n), *_detections(n))
        assert seen == [torch.cuda.current_stream()]


@pytest.mark.integration
def test_wilor_finds_the_same_hands_on_every_call():
    """The issue's reproduction, on the sample clip scaled to 1080p.

    Before the fix, with ultralytics >= 8.4.240, calls alternated between finding
    every hand and finding none.
    """
    import torch.nn.functional as F

    from vlt.extraction.base import decode_video_frames
    from vlt.extraction.wilor import WiLoRConfig, WiLoRExtractor

    extractor = WiLoRExtractor(WiLoRConfig(device="cuda:0"))
    extractor.load_model()
    try:
        frames = decode_video_frames(
            REPO_ROOT / "sample-data" / "example.mp4", 0, 32, show_progress=False
        )
        frames = torch.from_numpy(frames).to("cuda:0").permute(0, 3, 1, 2).float()
        frames = F.interpolate(frames, size=(1080, 1920), mode="bilinear")
        frames = frames.round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1).contiguous()

        counts = []
        for _ in range(5):
            boxes, *_ = extractor._processor.detect_hands(frames)
            counts.append(0 if boxes is None else len(boxes))
        assert counts[0] > 0
        assert counts == [counts[0]] * 5
    finally:
        extractor.close()
