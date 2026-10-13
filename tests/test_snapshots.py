"""Snapshot tests for SLTK's deterministic writers.

Each test writes a fixed input and compares the file byte-for-byte (after
normalising volatile values like dates and temp paths) with ``tests/snapshots/``.
Any change to the output format, ordering, rounding or tier layout shows up as
a diff. If a change is intended, run ``pytest --update-snapshots`` and review the
snapshot diff as part of the PR.
"""

from types import SimpleNamespace

import pytest

from sltk.data.core import Segment, SegmentList
from tests import _nms_synthetic as synth
from tests._snapshot import (
    EAF_DATE,
    JSON_TIMESTAMP,
    MEDIA_URL,
    h5_header,
    replace_path,
    round_floats,
)

SEGMENTS = SegmentList(
    [
        Segment(start=0.0, end=1.0, label="HELLO", tier="gloss-rh"),
        Segment(start=0.5, end=1.5, label="WAVE", tier="gloss-lh"),
        Segment(start=1.5, end=2.5, label="WORLD", tier="gloss-rh"),
        Segment(start=0.0, end=3.0, label="Hello there", tier="translation"),
    ]
)


def _extractor_results(name: str) -> dict:
    """Minimal in-memory results dict in each extractor's real (pre-save) layout:
    4 frames, with frame 2 empty and frame 0 holding two detections."""
    import numpy as np

    img_idx = np.array([0, 0, 1, 3], dtype=np.int32)
    M = len(img_idx)
    if name == "wilor":
        return {
            "num_detections": M,
            "img_idx": img_idx,
            "right": np.array([True, False, True, True]),
            "cam": np.zeros((M, 3), dtype=np.float16),
            "mano": {
                "global_orient": np.zeros((M, 1, 3, 3), dtype=np.float16),
                "hand_pose": np.zeros((M, 15, 3, 3), dtype=np.float16),
                "betas": np.zeros((M, 10), dtype=np.float16),
            },
            "kpts_2d": np.zeros((M, 21, 2), dtype=np.float32),
            "kpts_3d": np.zeros((M, 21, 3), dtype=np.float16),
            "bboxes": np.zeros((M, 2, 2), dtype=np.float32),
            "confidence": np.ones(M, dtype=np.float32),
        }
    if name == "nlf":
        return {
            "img_idx": img_idx,
            "joints3d": np.zeros((M, 55, 3), dtype=np.float32),
            "boxes": np.zeros((M, 5), dtype=np.float32),
            "smplx": {"betas": np.zeros((M, 10), dtype=np.float32)},
        }
    return {  # teaser
        "successful_frames": img_idx,
        "flame": {
            "jaw_pose": np.zeros((M, 3), dtype=np.float32),
            "expression": np.zeros((M, 50), dtype=np.float32),
        },
        "pose_params": np.zeros((M, 3), dtype=np.float16),
        "boxes": np.zeros((M, 4), dtype=np.float16),
        "boxes_scores": np.ones(M, dtype=np.float16),
    }


class TestExtractorH5Writers:
    """Snapshot the H5 header each extractor writes. Pins the root attrs —
    ``resolution`` in particular, which v0.2.0-v0.3.1 silently dropped — and
    the dataset layout of the canonical schema."""

    @pytest.mark.parametrize("name", ["wilor", "nlf", "teaser"])
    def test_save_results(self, snapshot, tmp_path, name):
        import importlib

        module = importlib.import_module(f"sltk.extraction.{name}")
        cls = {"wilor": "WiLoRExtractor", "nlf": "NLFExtractor", "teaser": "TeaserExtractor"}
        extractor = getattr(module, cls[name])()  # no weights loaded
        video_info = {"fps": 25.0, "num_frames": 4, "width": 1920, "height": 1080}
        out = tmp_path / f"{name}.h5"
        getattr(extractor, f"_save_{name}_results")(
            _extractor_results(name), out, video_info, video_path="clip.mp4"
        )
        snapshot.check(h5_header(out), f"extraction/{name}_header.txt")


class TestElanWriters:
    def test_write_eaf_multi_tier(self, snapshot, tmp_path):
        from sltk.io.elan import write_eaf

        path = write_eaf(SEGMENTS, tmp_path / "out.eaf", video_path="video.mp4")
        snapshot.check(
            path.read_text(encoding="utf-8"),
            "elan/multi_tier.eaf",
            normalize=[EAF_DATE, MEDIA_URL, replace_path(tmp_path)],
        )

    def test_write_spotting_eaf(self, snapshot, tmp_path):
        from sltk.io.elan import write_spotting_eaf

        segments = [
            SimpleNamespace(
                start_ms=0,
                end_ms=800,
                segment_id=0,
                top_glosses=[
                    {"rank": 1, "gloss": "HELLO", "similarity": 0.91},
                    {"rank": 2, "gloss": "HI", "similarity": 0.77},
                ],
            ),
            SimpleNamespace(
                start_ms=1200,
                end_ms=2000,
                segment_id=1,
                top_glosses=[
                    {"rank": 1, "gloss": "WORLD", "similarity": 0.66},
                    {"rank": 2, "gloss": "EARTH", "similarity": 0.52},
                ],
            ),
        ]
        path = write_spotting_eaf(tmp_path / "spot.eaf", segments, top_k=2, media_path="v.mp4")
        snapshot.check(
            path.read_text(encoding="utf-8"),
            "elan/spotting_top2.eaf",
            normalize=[EAF_DATE, MEDIA_URL, replace_path(tmp_path)],
        )


class TestUnifiedAnnotationWriters:
    def test_write_unified_annotation(self, snapshot, tmp_path, sample_sample):
        from sltk.io.annotations import write_unified_annotation

        path = write_unified_annotation(
            sample_sample,
            tmp_path / "sample.json",
            source_format="elan",
            duration_sec=3.0,
            fps=25.0,
        )
        snapshot.check(
            path.read_text(encoding="utf-8"),
            "annotations/unified_sample.json",
            normalize=[JSON_TIMESTAMP, replace_path(tmp_path)],
        )

    def test_write_manifest(self, snapshot, tmp_path):
        from sltk.io.annotations import write_manifest

        path = write_manifest(
            "test_dataset",
            [
                {"sample_id": "a", "split": "train", "num_segments": 2},
                {"sample_id": "b", "split": "test", "num_segments": 1},
            ],
            tmp_path / "manifest.json",
            source_format="elan",
            tier_mapping={"RH-IDgloss": "gloss"},
        )
        snapshot.check(
            path.read_text(encoding="utf-8"),
            "annotations/manifest.json",
            normalize=[JSON_TIMESTAMP, replace_path(tmp_path)],
        )


@pytest.fixture(scope="module")
def nms_detection(tmp_path_factory):
    from sltk.nms import NMSConfig, get_nms_detector

    d = tmp_path_factory.mktemp("nms_snapshot")
    h5 = d / "clip.h5"
    synth.write_teaser_h5(h5)
    det = get_nms_detector("teaser", config=NMSConfig(detectors={"all"}))
    return det, det.detect(str(h5)), h5


class TestNMSExporters:
    """Snapshot NMS exports on the synthetic clip: pins the detectors *and* the
    export formats (timing conversion, tier names, CSV columns)."""

    @pytest.mark.parametrize(
        "fmt, snapshot_name",
        [("json", "nms/clip.json"), ("csv", "nms/clip.csv"), ("elan", "nms/clip.eaf")],
    )
    def test_export(self, snapshot, tmp_path, nms_detection, fmt, snapshot_name):
        det, result, h5 = nms_detection
        paths = det.export(result, h5, output_dir=str(tmp_path), formats=[fmt], participant_id="P1")
        text = open(paths[fmt], encoding="utf-8").read()
        snapshot.check(
            text,
            snapshot_name,
            normalize=[
                EAF_DATE,
                JSON_TIMESTAMP,
                MEDIA_URL,
                round_floats(),
                replace_path(h5.parent),
                replace_path(tmp_path),
            ],
        )


@pytest.mark.xfail(
    strict=True,
    reason="Known defect: timestamps are written as '...+00:00Z' (invalid ISO 8601). "
    "When this passes, remove this xfail.",
)
class TestTimestampFormat:
    """Written timestamps must be valid ISO 8601 (the snapshots normalise them away)."""

    def test_unified_annotation_timestamp_is_valid_iso8601(self, tmp_path, sample_sample):
        import json
        from datetime import datetime

        from sltk.io.annotations import write_unified_annotation

        path = write_unified_annotation(sample_sample, tmp_path / "s.json", source_format="elan")
        data = json.loads(path.read_text(encoding="utf-8"))
        stamps = _find_keys(data, {"converted_at", "created_at"})
        assert stamps, "expected a conversion timestamp in the output"
        for value in stamps:
            datetime.fromisoformat(value.replace("Z", "+00:00"))  # raises if malformed

    def test_manifest_timestamp_is_valid_iso8601(self, tmp_path):
        """A UTC timestamp ends in "Z" or "+00:00", never both."""
        import json
        from datetime import datetime

        from sltk.io.annotations import write_manifest

        path = write_manifest("d", [], tmp_path / "manifest.json")
        value = json.loads(path.read_text(encoding="utf-8"))["created_at"]
        assert value.endswith("Z") and "+00:00" not in value
        datetime.fromisoformat(value.replace("Z", "+00:00"))


def _find_keys(obj, keys):
    found = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in keys and isinstance(v, str):
                found.append(v)
            found.extend(_find_keys(v, keys))
    elif isinstance(obj, list):
        for v in obj:
            found.extend(_find_keys(v, keys))
    return found
