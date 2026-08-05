"""Tests for sltk.utils.time_spec — frame/time spec resolution."""

import pytest

from sltk.utils.time_spec import _parse_timecode, resolve_frame_range, resolve_frame_spec


class TestParseTimecode:
    def test_mm_ss(self):
        assert _parse_timecode("1:30") == pytest.approx(90.0)

    def test_mm_ss_fractional(self):
        assert _parse_timecode("0:30.5") == pytest.approx(30.5)

    def test_hh_mm_ss(self):
        assert _parse_timecode("1:02:03") == pytest.approx(3723.0)

    def test_hh_mm_ss_fractional(self):
        assert _parse_timecode("0:00:01.5") == pytest.approx(1.5)

    def test_invalid_raises(self):
        with pytest.raises(ValueError, match="Invalid time code"):
            _parse_timecode("1")


class TestResolveFrameSpec:
    def test_integer_string(self):
        assert resolve_frame_spec("100", fps=25.0) == 100

    def test_float_seconds(self):
        assert resolve_frame_spec("2.0", fps=25.0) == 50

    def test_mm_ss_timecode(self):
        assert resolve_frame_spec("0:02", fps=25.0) == 50  # 2s × 25fps

    def test_hh_mm_ss_timecode(self):
        assert resolve_frame_spec("0:00:04", fps=50.0) == 200  # 4s × 50fps

    def test_strips_whitespace(self):
        assert resolve_frame_spec("  42  ", fps=30.0) == 42


class TestResolveFrameRange:
    def test_defaults_to_full_range(self):
        start, end = resolve_frame_range(None, None, fps=25.0, num_frames=100)
        assert (start, end) == (0, 100)

    def test_start_only(self):
        start, end = resolve_frame_range("10", None, fps=25.0, num_frames=100)
        assert (start, end) == (10, 100)

    def test_end_only(self):
        start, end = resolve_frame_range(None, "50", fps=25.0, num_frames=100)
        assert (start, end) == (0, 50)

    def test_both_bounds(self):
        start, end = resolve_frame_range("10", "50", fps=25.0, num_frames=100)
        assert (start, end) == (10, 50)

    def test_clamped_to_num_frames(self):
        start, end = resolve_frame_range("0", "200", fps=25.0, num_frames=100)
        assert (start, end) == (0, 100)

    def test_inverted_range_raises(self):
        with pytest.raises(ValueError, match="Empty range"):
            resolve_frame_range("50", "10", fps=25.0, num_frames=100)

    def test_equal_bounds_raises(self):
        with pytest.raises(ValueError, match="Empty range"):
            resolve_frame_range("50", "50", fps=25.0, num_frames=100)

    def test_timecode_start(self):
        start, end = resolve_frame_range("0:02", None, fps=25.0, num_frames=200)
        assert start == 50  # 2s at 25fps
