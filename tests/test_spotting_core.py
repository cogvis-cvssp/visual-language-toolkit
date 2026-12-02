"""Torch-free tests for the spotting primitives shared by SignRep and SignMatch."""

from __future__ import annotations

import json

import numpy as np
import pytest

from vlt.embedding.spotting_core import (
    ContinuousResult,
    DictionaryResult,
    SegmentMatch,
    SpottingResult,
    find_overlapping_windows,
    frame_to_ms,
    load_segments,
    parse_gloss_name,
    segments_for_video,
)
from vlt.exceptions import FormatError


def _segments_json(tmp_path, payload):
    path = tmp_path / "segments.json"
    path.write_text(json.dumps(payload))
    return path


def _match(segment_id=0):
    return SegmentMatch(
        segment_id=segment_id,
        video_id="v",
        start_frame=0,
        end_frame=10,
        start_ms=0,
        end_ms=400,
        start_timestamp="00:00:00.000",
        end_timestamp="00:00:00.400",
        num_windows=2,
        top_glosses=[{"gloss": "HELLO", "score": 0.9}],
    )


def test_parse_gloss_name_strips_numeric_suffix():
    assert parse_gloss_name("ADDRESS2-5675") == "ADDRESS2"
    assert parse_gloss_name("HELLO") == "HELLO"
    assert parse_gloss_name("A-B-12") == "A-B"


def test_frame_to_ms_rounds():
    assert frame_to_ms(25, 25.0) == 1000
    assert frame_to_ms(1, 30.0) == 33


def test_find_overlapping_windows_includes_final_frame():
    starts = np.array([0, 16, 32, 48])
    # Windows are [start, start + 32); the segment end is inclusive.
    assert find_overlapping_windows(starts, 32, 20, 32).tolist() == [0, 1, 2]
    assert find_overlapping_windows(starts, 32, 48, 48).tolist() == [2, 3]
    assert find_overlapping_windows(starts, 32, 200, 300).tolist() == []


def test_load_segments_formats(tmp_path):
    flat = _segments_json(
        tmp_path,
        [
            {"original_video_id": "a", "segment_id": 1, "start_frame": 5, "end_frame": 9},
            {"original_video_id": "a", "segment_id": 0, "start_frame": 0, "end_frame": 4},
        ],
    )
    assert [s["segment_id"] for s in load_segments(flat)["a"]] == [0, 1]

    nested = _segments_json(tmp_path, {"a": {"fps": 25, "segments": [{"start_frame": 0}]}})
    seg = load_segments(nested)["a"][0]
    assert (seg["original_video_id"], seg["segment_id"]) == ("a", 0)

    listed = _segments_json(tmp_path, {"a": [{"start_frame": 0}, {"start_frame": 3}]})
    assert [s["segment_id"] for s in load_segments(listed)["a"]] == [0, 1]


def test_load_segments_rejects_bad_shapes(tmp_path):
    with pytest.raises(FormatError):
        load_segments(_segments_json(tmp_path, {"a": 3}))
    with pytest.raises(FormatError):
        load_segments(_segments_json(tmp_path, 3))


def test_load_segments_applies_start_frame_offset(tmp_path):
    """`vlt segment --start N` counts frames from N; spotting needs whole-video frames."""
    path = _segments_json(
        tmp_path,
        {
            "a": {
                "fps": 25,
                "start_frame_offset": 100,
                "segments": [
                    {"start_frame": 0, "end_frame": 9},
                    {"start_frame": 20, "end_frame": 29},
                ],
            }
        },
    )
    spans = [(s["start_frame"], s["end_frame"]) for s in segments_for_video(path, "a.mp4")]
    assert spans == [(100, 109), (120, 129)]


def test_load_segments_recovers_offset_from_start_sec(tmp_path):
    """Older files carry only start_sec = (start_frame + offset) / fps."""
    path = _segments_json(
        tmp_path,
        {"a": {"fps": 25, "segments": [{"start_frame": 0, "end_frame": 9, "start_sec": 4.0}]}},
    )
    seg = load_segments(path)["a"][0]
    assert (seg["start_frame"], seg["end_frame"]) == (100, 109)


def test_load_segments_without_offset_leaves_frames_alone(tmp_path):
    path = _segments_json(
        tmp_path,
        {
            "a": {
                "fps": 25,
                "start_frame_offset": 0,
                "segments": [{"start_frame": 3, "end_frame": 7}],
            }
        },
    )
    seg = load_segments(path)["a"][0]
    assert (seg["start_frame"], seg["end_frame"]) == (3, 7)


def test_segments_for_video_prefers_matching_stem(tmp_path):
    path = _segments_json(
        tmp_path,
        {"a": [{"start_frame": 0, "end_frame": 1}], "b": [{"start_frame": 2, "end_frame": 3}]},
    )
    assert [s["start_frame"] for s in segments_for_video(path, "dir/b.mp4")] == [2]
    # No entry for this video: the JSON is taken to describe it alone.
    assert [s["start_frame"] for s in segments_for_video(path, "other.mp4")] == [0, 2]


def test_dictionary_and_continuous_results_record_the_embedder(tmp_path):
    dictionary = DictionaryResult(
        feature=np.zeros(4, dtype=np.float32),
        all_features=np.zeros((1, 4), dtype=np.float32),
        active_probs=np.ones(1, dtype=np.float32),
        frame_indices=np.array([0]),
        fps=25.0,
        total_frames=10,
        pooling_method="middle",
        source_path="x.mp4",
        segment_length=32,
        embedder="signmatch",
    )
    dictionary.save_npz(tmp_path / "d.npz")
    saved = np.load(tmp_path / "d.npz")
    assert str(saved["embedder"]) == "signmatch"
    assert int(saved["segment_length"]) == 32

    continuous = ContinuousResult(
        features=np.zeros((1, 4), dtype=np.float32),
        active_probs=np.ones(1, dtype=np.float32),
        frame_indices=np.array([0]),
        fps=25.0,
        total_frames=10,
        stride=4,
    )
    continuous.save_npz(tmp_path / "c.npz")
    saved = np.load(tmp_path / "c.npz")
    assert str(saved["embedder"]) == ""
    assert str(saved["mode"]) == "continuous"


def test_spotting_result_serialises(tmp_path):
    result = SpottingResult(segments=[_match(0), _match(1)], metadata={"top_k": 1})
    assert result.to_dict()["segments"][1]["segment_id"] == 1

    out = tmp_path / "nested" / "result.json"
    result.save_json(out)
    saved = json.loads(out.read_text())
    assert saved["metadata"] == {"top_k": 1}
    assert saved["segments"][0]["top_glosses"][0]["gloss"] == "HELLO"
