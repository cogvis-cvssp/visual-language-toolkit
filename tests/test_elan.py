"""Tests for ELAN I/O module."""

import tempfile
from pathlib import Path

from vltk.data.core import Segment, SegmentList
from vltk.io.elan import get_eaf_metadata, get_eaf_tiers, read_eaf, write_eaf


class TestELANWriteRead:
    """Tests for ELAN write and read roundtrip."""

    def test_write_read_roundtrip(self):
        """Test that segments survive write/read cycle."""
        segments = SegmentList(
            [
                Segment(start=0.0, end=1.5, label="HELLO", tier="Gloss"),
                Segment(start=1.5, end=3.0, label="WORLD", tier="Gloss"),
                Segment(start=0.0, end=3.0, label="Hello world", tier="Translation"),
            ]
        )

        with tempfile.NamedTemporaryFile(suffix=".eaf", delete=False) as f:
            output_path = Path(f.name)

        try:
            # Write
            write_eaf(segments, output_path, author="TestAuthor")

            # Read back
            loaded = read_eaf(output_path)

            # Verify
            assert len(loaded) == 3
            assert set(loaded.tiers) == {"Gloss", "Translation"}

            gloss_segs = loaded.filter_by_tier("Gloss")
            assert len(gloss_segs) == 2
            assert gloss_segs[0].label in ["HELLO", "WORLD"]

        finally:
            output_path.unlink(missing_ok=True)

    def test_write_with_video_link(self):
        """Test writing EAF with video link."""
        segments = SegmentList(
            [
                Segment(start=0.0, end=1.0, label="TEST", tier="default"),
            ]
        )

        with tempfile.NamedTemporaryFile(suffix=".eaf", delete=False) as f:
            output_path = Path(f.name)

        try:
            # Write with video path (doesn't need to exist)
            write_eaf(segments, output_path, video_path="test_video.mp4")

            # Read metadata
            meta = get_eaf_metadata(output_path)

            assert len(meta["media_files"]) == 1
            assert "test_video.mp4" in meta["media_files"][0]["relative_url"]

        finally:
            output_path.unlink(missing_ok=True)

    def test_read_specific_tiers(self):
        """Test reading only specific tiers."""
        segments = SegmentList(
            [
                Segment(start=0.0, end=1.0, label="A", tier="Tier1"),
                Segment(start=0.0, end=1.0, label="B", tier="Tier2"),
                Segment(start=0.0, end=1.0, label="C", tier="Tier3"),
            ]
        )

        with tempfile.NamedTemporaryFile(suffix=".eaf", delete=False) as f:
            output_path = Path(f.name)

        try:
            write_eaf(segments, output_path)

            # Read only Tier1 and Tier2
            loaded = read_eaf(output_path, tiers=["Tier1", "Tier2"])

            assert len(loaded) == 2
            assert set(loaded.tiers) == {"Tier1", "Tier2"}

        finally:
            output_path.unlink(missing_ok=True)

    def test_get_tiers(self):
        """Test getting tier names without loading all data."""
        segments = SegmentList(
            [
                Segment(start=0.0, end=1.0, label="A", tier="Gloss"),
                Segment(start=0.0, end=1.0, label="B", tier="Translation"),
            ]
        )

        with tempfile.NamedTemporaryFile(suffix=".eaf", delete=False) as f:
            output_path = Path(f.name)

        try:
            write_eaf(segments, output_path)

            tiers = get_eaf_tiers(output_path)
            assert set(tiers) == {"Gloss", "Translation"}

        finally:
            output_path.unlink(missing_ok=True)

    def test_time_precision(self):
        """Test that time values maintain precision."""
        segments = SegmentList(
            [
                Segment(start=0.123, end=0.456, label="TEST", tier="default"),
            ]
        )

        with tempfile.NamedTemporaryFile(suffix=".eaf", delete=False) as f:
            output_path = Path(f.name)

        try:
            write_eaf(segments, output_path)
            loaded = read_eaf(output_path)

            # ELAN uses milliseconds, so precision is to 3 decimal places
            assert abs(loaded[0].start - 0.123) < 0.001
            assert abs(loaded[0].end - 0.456) < 0.001

        finally:
            output_path.unlink(missing_ok=True)

    def test_empty_labels(self):
        """Test handling of empty labels."""
        segments = SegmentList(
            [
                Segment(start=0.0, end=1.0, label=None, tier="default"),
                Segment(start=1.0, end=2.0, label="", tier="default"),
            ]
        )

        with tempfile.NamedTemporaryFile(suffix=".eaf", delete=False) as f:
            output_path = Path(f.name)

        try:
            write_eaf(segments, output_path)

            # By default, empty labels are excluded
            loaded = read_eaf(output_path, include_empty=False)
            assert len(loaded) == 0

            # But can be included
            loaded_all = read_eaf(output_path, include_empty=True)
            assert len(loaded_all) == 2

        finally:
            output_path.unlink(missing_ok=True)
