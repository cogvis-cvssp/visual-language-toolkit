"""Tests for dataset loaders, run against tiny dummy datasets in the real layouts.

The real corpora (BSLCP, BOBSL, ASLDict) are only exercised by the ``integration``
suite in ``tests/integration/``; everything here runs anywhere and asserts exact
values, so a parsing regression fails loudly instead of "len(dataset) > 0".
"""

import pytest

from sltk.data.core import Sample
from sltk.data.datasets.base import BaseDataset
from sltk.exceptions import DatasetNotFoundError, SampleNotFoundError
from tests import _dummy_datasets as dummy


class TestBSLCPDataset:
    @pytest.fixture
    def root(self, tmp_path):
        return dummy.make_bslcp(tmp_path / "bslcp")

    def test_index_lists_every_eaf_session(self, root):
        from sltk.data.datasets import BSLCPDataset

        ds = BSLCPDataset(root=root)
        assert ds.NAME == "bslcp"
        assert ds.sample_ids == ["BF01c", "BF01n", "CM02n"]
        assert len(ds) == 3

    def test_sample_contents(self, root):
        from sltk.data.datasets import BSLCPDataset

        sample = BSLCPDataset(root=root).get_by_id("BF01n")

        assert isinstance(sample, Sample)
        assert sample.dataset == "bslcp"
        assert sample.signer_id == "BF"
        assert sample.metadata["session_type"] == "narrative"
        assert sample.metadata["eaf_parse_error"] is None
        assert sample.glosses == ["HELLO", "WORLD", "WAVE"]
        got = [(s.start, s.end, s.label, s.tier) for s in sample.segments]
        assert got == [
            (0.0, 1.0, "HELLO", "RH-IDgloss"),
            (1.5, 2.5, "WORLD", "RH-IDgloss"),
            (0.5, 1.2, "WAVE", "LH-IDgloss"),
        ]

    def test_video_resolved_only_when_present(self, root):
        from sltk.data.datasets import BSLCPDataset

        ds = BSLCPDataset(root=root)
        assert ds.get_by_id("BF01n").video_path == root / "BF01n.mov"
        assert ds.get_by_id("BF01c").video_path is None

    def test_signers_and_filters(self, root):
        from sltk.data.datasets import BSLCPDataset

        ds = BSLCPDataset(root=root)
        assert ds.get_signers() == ["BF", "CM"]
        assert ds.filter_by_signer("BF") == ["BF01c", "BF01n"]
        assert BSLCPDataset(root=root, signer_filter=["CM"]).sample_ids == ["CM02n"]

    def test_vocabulary_is_sorted_union(self, root):
        from sltk.data.datasets import BSLCPDataset

        assert BSLCPDataset(root=root).get_vocabulary() == ["GOODBYE", "HELLO", "WAVE", "WORLD"]

    def test_corrupt_eaf_is_flagged_not_silent(self, root):
        from sltk.data.datasets import BSLCPDataset

        (root / "BF01c.eaf").write_text("<not valid xml", encoding="utf-8")
        sample = BSLCPDataset(root=root).get_by_id("BF01c")
        assert len(sample.segments) == 0
        assert sample.metadata["eaf_parse_error"]

    def test_missing_root_raises(self, tmp_path):
        from sltk.data.datasets import BSLCPDataset

        with pytest.raises(DatasetNotFoundError):
            BSLCPDataset(root=tmp_path / "nope")


class TestBOBSLDataset:
    @pytest.fixture
    def root(self, tmp_path):
        return dummy.make_bobsl(tmp_path / "bobsl")

    def test_word_index(self, root):
        from sltk.data.datasets import BOBSLDataset

        ds = BOBSLDataset(root=root, split="train", annotation_type="mouthings")
        assert ds.NAME == "bobsl"
        assert ds.sample_ids == ["hello", "world"]

    def test_word_sample_centres_segments_on_spotted_time(self, root):
        from sltk.data.datasets import BOBSLDataset

        ds = BOBSLDataset(root=root, split="train", annotation_type="mouthings")
        sample = ds.get_by_id("hello")
        half = ds.MOUTHING_DURATION / 2
        assert [(s.start, s.end, s.confidence) for s in sample.segments] == [
            (10.0 - half, 10.0 + half, 0.9),
            (20.0 - half, 20.0 + half, 0.5),
            (30.0 - half, 30.0 + half, 0.2),
        ]
        assert sample.metadata["num_occurrences"] == 3
        assert sorted(sample.metadata["videos"]) == ["v1", "v2"]

    def test_video_index_groups_and_sorts_mouthings(self, root):
        from sltk.data.datasets import BOBSLDataset

        ds = BOBSLDataset(root=root, split="train", annotation_type="mouthings", index_by="video")
        assert ds.sample_ids == ["v1", "v2"]
        sample = ds.get_by_id("v2")
        assert [(s.label, s.confidence) for s in sample.segments] == [
            ("world", 0.8),
            ("hello", 0.5),
        ]
        assert [s.start for s in sample.segments] == sorted(s.start for s in sample.segments)
        assert sample.glosses == ["hello", "world"]

    def test_min_probability_filters_occurrences(self, root):
        from sltk.data.datasets import BOBSLDataset

        ds = BOBSLDataset(
            root=root, split="train", annotation_type="mouthings", min_probability=0.6
        )
        assert len(ds.get_by_id("hello").segments) == 1  # only the 0.9 occurrence
        assert ds.get_split_stats()["total_occurrences"] == 2

    def test_min_probability_drops_words_with_no_occurrence(self, root):
        from sltk.data.datasets import BOBSLDataset

        ds = BOBSLDataset(
            root=root, split="train", annotation_type="mouthings", min_probability=0.85
        )
        assert ds.sample_ids == ["hello"]

    def test_splits_are_separate(self, root):
        from sltk.data.datasets import BOBSLDataset

        assert BOBSLDataset(root=root, split="val").sample_ids == ["hello"]

    def test_vocabulary_min_count(self, root):
        from sltk.data.datasets import BOBSLDataset

        ds = BOBSLDataset(root=root, split="train", annotation_type="mouthings")
        assert ds.get_vocabulary() == ["hello", "world"]
        assert ds.get_vocabulary(min_count=2) == ["hello"]

    def test_split_stats(self, root):
        from sltk.data.datasets import BOBSLDataset

        ds = BOBSLDataset(root=root, split="train", annotation_type="mouthings")
        assert ds.get_split_stats() == {
            "num_words": 2,
            "num_videos": 2,
            "total_occurrences": 4,
            "index_by": "word",
            "num_samples": 2,
        }

    def test_subtitles_parsed_with_multiline_cues(self, root):
        from sltk.data.datasets import BOBSLDataset

        ds = BOBSLDataset(root=root, split="train", annotation_type="subtitles")
        assert ds.sample_ids == ["v1", "v2"]
        sample = ds.get_by_id("v1")
        assert [(s.start, s.end, s.label) for s in sample.segments] == [
            (1.0, 3.5, "Good evening"),
            (60.25, 62.0, "Welcome to the programme"),
        ]
        assert sample.video_path == root / "videos" / "v1.mp4"
        assert ds.get_by_id("v2").video_path is None


class TestASLDictDataset:
    @pytest.fixture
    def root(self, tmp_path):
        return dummy.make_asldict(tmp_path / "asldict")

    def test_every_entry_is_a_sample(self, root):
        from sltk.data.datasets import ASLDictDataset

        ds = ASLDictDataset(root=root)
        assert ds.NAME == "asldict"
        assert len(ds) == sum(len(v) for v in dummy.ASLDICT_WORDS.values())

    def test_sample_fields(self, root):
        from sltk.data.datasets import ASLDictDataset

        ds = ASLDictDataset(root=root)
        sample = ds.get_by_id(ds.filter_by_word("book")[0])
        assert sample.dataset == "asldict"
        assert sample.glosses == ["book"]
        assert sample.metadata["source"] == "aslpro"
        assert sample.metadata["entry_id"] == "1"

    def test_ids_are_unique_and_stable(self, root):
        from sltk.data.datasets import ASLDictDataset

        a = ASLDictDataset(root=root).sample_ids
        b = ASLDictDataset(root=root).sample_ids
        assert a == b
        assert len(set(a)) == len(a)

    def test_vocabulary_sources_and_counts(self, root):
        from sltk.data.datasets import ASLDictDataset

        ds = ASLDictDataset(root=root)
        assert ds.get_vocabulary() == ["apple", "book", "car"]
        assert ds.get_sources() == ["aslpro", "handspeak", "signingsavvy"]
        assert ds.get_word_counts() == {"apple": 2, "book": 1, "car": 3}

    def test_filter_by_word_matches_counts(self, root):
        from sltk.data.datasets import ASLDictDataset

        ds = ASLDictDataset(root=root)
        for word, n in ds.get_word_counts().items():
            assert len(ds.filter_by_word(word)) == n
        assert len(ds.filter_by_word("CAR")) == 3  # case-insensitive
        assert ds.filter_by_word("missing") == []

    def test_filter_by_source(self, root):
        from sltk.data.datasets import ASLDictDataset

        assert len(ASLDictDataset(root=root).filter_by_source("aslpro")) == 3

    def test_constructor_filters(self, root):
        from sltk.data.datasets import ASLDictDataset

        assert len(ASLDictDataset(root=root, source_filter=["handspeak"])) == 1
        assert len(ASLDictDataset(root=root, word_filter=["Apple", "book"])) == 3

    def test_video_resolved_only_when_file_exists(self, root):
        from sltk.data.datasets import ASLDictDataset

        ds = ASLDictDataset(root=root)
        apple = ds.get_by_id(ds.filter_by_word("apple")[0])
        assert apple.video_path == root / "videos" / "apple_1.mp4"
        assert ds.get_by_id(ds.filter_by_word("book")[0]).video_path is None

    def test_unknown_id_raises(self, root):
        from sltk.data.datasets import ASLDictDataset

        with pytest.raises(SampleNotFoundError):
            ASLDictDataset(root=root).get_by_id("nope")


class TestDatasetInterface:
    def test_base_dataset_interface(self):
        from sltk.data.datasets import ASLDictDataset, BOBSLDataset, BSLCPDataset

        for ds_class in (BSLCPDataset, BOBSLDataset, ASLDictDataset):
            assert hasattr(ds_class, "NAME")
            assert hasattr(ds_class, "TASKS")
            assert hasattr(ds_class, "LANGUAGES")
            assert issubclass(ds_class, BaseDataset)

    def test_samples_follow_unified_format(self, tmp_path):
        from sltk.data.datasets import ASLDictDataset, BOBSLDataset, BSLCPDataset

        datasets = [
            BSLCPDataset(root=dummy.make_bslcp(tmp_path / "c")),
            BOBSLDataset(root=dummy.make_bobsl(tmp_path / "b"), split="train"),
            ASLDictDataset(root=dummy.make_asldict(tmp_path / "a")),
        ]
        attrs = ("id", "video_path", "poses", "segments", "glosses", "dataset", "metadata")
        for ds in datasets:
            sample = ds[0]
            assert isinstance(sample, Sample)
            assert sample.dataset == ds.NAME
            for attr in attrs:
                assert hasattr(sample, attr), f"{ds.NAME} sample missing {attr}"

    def test_index_out_of_range(self, tmp_path):
        from sltk.data.datasets import ASLDictDataset

        ds = ASLDictDataset(root=dummy.make_asldict(tmp_path / "a"))
        with pytest.raises(IndexError):
            ds[len(ds)]


# =============================================================================
# Mock-based tests (don't require real data)
# =============================================================================

import csv
import json


class TestDatasetRegistry:
    """Tests for dataset registry functionality."""

    def test_list_datasets(self):
        """Test listing available datasets."""
        from sltk.data.datasets import list_datasets

        datasets = list_datasets()
        assert isinstance(datasets, list)
        assert len(datasets) > 0
        assert "wlasl" in datasets
        assert "bslcp" in datasets
        assert "phoenix2014t" in datasets

    @pytest.mark.parametrize(
        "language, expected_members",
        [
            ("asl", ["wlasl", "asldict"]),
            ("bsl", ["bslcp"]),
        ],
        ids=["asl", "bsl"],
    )
    def test_list_datasets_for_language(self, language, expected_members):
        """Test listing datasets for specific languages."""
        from sltk.data.datasets import list_datasets_for_language

        datasets = list_datasets_for_language(language)
        for name in expected_members:
            assert name in datasets

    def test_unknown_dataset(self):
        """Test error for unknown dataset."""
        from sltk.data.datasets import get_dataset

        with pytest.raises(DatasetNotFoundError):
            get_dataset("nonexistent_dataset", root="/tmp")


class TestWLASLDatasetMock:
    """Tests for WLASL dataset loader with mock data."""

    @pytest.fixture
    def mock_wlasl_dir(self, tmp_path):
        """Create a mock WLASL directory structure."""
        annotations = [
            {
                "gloss": "book",
                "instances": [
                    {
                        "video_id": "video1",
                        "split": "train",
                        "frame_start": 0,
                        "frame_end": 30,
                        "fps": 30,
                    },
                    {
                        "video_id": "video2",
                        "split": "val",
                        "frame_start": 0,
                        "frame_end": 25,
                        "fps": 25,
                    },
                ],
            },
            {
                "gloss": "drink",
                "instances": [
                    {
                        "video_id": "video3",
                        "split": "train",
                        "frame_start": 10,
                        "frame_end": 50,
                        "fps": 30,
                    },
                ],
            },
        ]

        with open(tmp_path / "WLASL_v0.3.json", "w") as f:
            json.dump(annotations, f)

        (tmp_path / "videos").mkdir()
        return tmp_path

    def test_wlasl_loading(self, mock_wlasl_dir):
        """Test WLASL dataset loading."""
        from sltk.data.datasets import WLASLDataset

        dataset = WLASLDataset(
            root=mock_wlasl_dir,
            split="train",
            num_classes=100,
        )

        assert len(dataset) == 2
        assert dataset.NAME == "wlasl"

    def test_wlasl_vocabulary(self, mock_wlasl_dir):
        """Test WLASL vocabulary extraction."""
        from sltk.data.datasets import WLASLDataset

        dataset = WLASLDataset(root=mock_wlasl_dir, split="all", num_classes=2)
        vocab = dataset.get_vocabulary()

        assert "book" in vocab
        assert "drink" in vocab


class TestPhoenix2014TDatasetMock:
    """Tests for Phoenix-2014T dataset loader with mock data."""

    @pytest.fixture
    def mock_phoenix_dir(self, tmp_path):
        """Create a mock Phoenix directory structure."""
        anno_dir = tmp_path / "annotations" / "manual"
        anno_dir.mkdir(parents=True)

        with open(anno_dir / "train.corpus.csv", "w") as f:
            f.write("name|video|annotation|translation|speaker\n")
            f.write("sample1|folder1|WOLKEN REGEN|Es wird regnen|speaker1\n")
            f.write("sample2|folder2|SONNE WARM|Die Sonne scheint|speaker2\n")

        return tmp_path

    def test_phoenix_loading(self, mock_phoenix_dir):
        """Test Phoenix-2014T dataset loading."""
        from sltk.data.datasets import Phoenix2014TDataset

        dataset = Phoenix2014TDataset(root=mock_phoenix_dir, split="train")

        assert len(dataset) == 2
        assert dataset.NAME == "phoenix2014t"
        assert "dgs" in dataset.LANGUAGES


class TestYTSL25DatasetMock:
    """Tests for YTSL-25 dataset loader with mock data."""

    @pytest.fixture
    def mock_ytsl_dir(self, tmp_path):
        """Create a mock YTSL-25 directory structure."""
        (tmp_path / "captions").mkdir()

        with open(tmp_path / "captions" / "video1.tsv", "w") as f:
            writer = csv.writer(f, delimiter="\t")
            writer.writerow(["video_id", "start", "end", "text", "language"])
            writer.writerow(["video1", "0.0", "2.0", "Hello world", "asl"])
            writer.writerow(["video1", "2.0", "4.0", "How are you", "asl"])

        metadata = {"video1": {"split": "train", "duration": 10.0}}
        with open(tmp_path / "metadata.json", "w") as f:
            json.dump(metadata, f)

        return tmp_path

    def test_ytsl_loading(self, mock_ytsl_dir):
        """Test YTSL-25 dataset loading."""
        from sltk.data.datasets import YTSL25Dataset

        dataset = YTSL25Dataset(root=mock_ytsl_dir, split="train", language="asl")

        assert dataset.NAME == "ytsl25"
        assert dataset.language == "asl"
        assert "caption_based_recognition" in dataset.TASKS

    def test_ytsl_annotation_type(self, mock_ytsl_dir):
        """Test YTSL-25 uses captions not glosses."""
        from sltk.data.datasets import YTSL25Dataset

        dataset = YTSL25Dataset(root=mock_ytsl_dir, split="all", language="asl")
        summary = dataset.summary()

        assert summary.get("annotation_type") == "caption"

    @pytest.mark.parametrize(
        "timecode, expected",
        [
            ("00:01:02.5", 62.5),
            ("01:02.25", 62.25),
            ("00:00:01.123456", 1.123456),
            ("00:00:02", 2.0),  # no fraction
        ],
        ids=["one_digit_frac", "mmss_frac", "six_digit_frac", "no_fraction"],
    )
    def test_parse_time_fractional_precision(self, mock_ytsl_dir, timecode, expected):
        """Fractional seconds must scale by digit count, not assume 3-digit ms.

        Regression: '.5' previously parsed as 0.005s instead of 0.5s.
        """
        from sltk.data.datasets import YTSL25Dataset

        ds = YTSL25Dataset(root=mock_ytsl_dir, split="all", language="asl")
        assert ds._parse_time(timecode) == pytest.approx(expected)


class TestYTASLDatasetMock:
    """Tests for YT-ASL dataset loader with mock data."""

    @pytest.fixture
    def mock_ytasl_dir(self, tmp_path):
        """Create a mock YT-ASL directory structure."""
        (tmp_path / "subtitles").mkdir()

        vtt_content = """WEBVTT

00:00:00.500 --> 00:00:02.000
Hello everyone

00:00:02.500 --> 00:00:04.000
Welcome to the show
"""
        with open(tmp_path / "subtitles" / "video1.vtt", "w") as f:
            f.write(vtt_content)

        manifest = [{"video_id": "video1", "split": "train"}]
        with open(tmp_path / "manifest.json", "w") as f:
            json.dump(manifest, f)

        return tmp_path

    def test_ytasl_loading(self, mock_ytasl_dir):
        """Test YT-ASL dataset loading."""
        from sltk.data.datasets import YTASLDataset

        dataset = YTASLDataset(root=mock_ytasl_dir, split="train")

        assert dataset.NAME == "yt_asl"
        assert "asl" in dataset.LANGUAGES

    def test_ytasl_vtt_parsing(self, mock_ytasl_dir):
        """Test VTT subtitle parsing."""
        from sltk.data.datasets import YTASLDataset

        dataset = YTASLDataset(root=mock_ytasl_dir, split="all")

        assert "video1" in dataset._subtitles
        subs = dataset._subtitles["video1"]
        assert len(subs) == 2
        assert subs[0]["text"] == "Hello everyone"


class TestAllDatasetsInterface:
    """Tests for all dataset common interface."""

    def test_all_datasets_have_required_attributes(self):
        """Test that all datasets have required class attributes."""
        from sltk.data.datasets import DATASETS

        for name, ds_class in DATASETS.items():
            assert hasattr(ds_class, "NAME"), f"{name} missing NAME"
            assert hasattr(ds_class, "TASKS"), f"{name} missing TASKS"
            assert hasattr(ds_class, "LANGUAGES"), f"{name} missing LANGUAGES"
            assert hasattr(ds_class, "CITATION"), f"{name} missing CITATION"
            assert issubclass(ds_class, BaseDataset), f"{name} not subclass of BaseDataset"
