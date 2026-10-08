"""Real-corpus checks for the dataset loaders (``pytest -m integration``).

The loaders' logic is tested exactly against dummy datasets in
``tests/test_datasets.py``. These tests answer the one question the dummies
cannot: do the *real* files still look like the layout the loaders (and the
dummies) assume? Each class has a layout-contract test plus a load smoke test.
"""

import json

import pytest

from sltk.data.core import Sample

pytestmark = pytest.mark.integration


class TestRealBSLCP:
    def test_layout_contract(self, bslcp_root):
        from sltk.data.datasets import BSLCPDataset
        from sltk.io.elan import get_eaf_tiers

        eafs = sorted(bslcp_root.glob("*.eaf"))
        assert eafs, f"no .eaf files in {bslcp_root}"
        tiers = set(get_eaf_tiers(eafs[0]))
        assert tiers & set(
            BSLCPDataset.GLOSS_TIERS
        ), f"{eafs[0].name} has none of the expected gloss tiers; found {sorted(tiers)}"

    def test_loads_and_segments_are_well_formed(self, bslcp_root):
        from sltk.data.datasets import BSLCPDataset

        ds = BSLCPDataset(root=bslcp_root)
        assert len(ds) > 0
        sample = ds[0]
        assert isinstance(sample, Sample)
        assert sample.dataset == "bslcp"
        assert sample.metadata["eaf_parse_error"] is None
        assert len(sample.segments) > 0
        for seg in sample.segments:
            assert seg.start >= 0
            assert seg.end >= seg.start
            assert seg.tier

    def test_signers(self, bslcp_root):
        from sltk.data.datasets import BSLCPDataset

        assert len(BSLCPDataset(root=bslcp_root).get_signers()) > 0

    def test_poses_load(self, bslcp_root, bslcp_features):
        from sltk.data.datasets import BSLCPDataset

        ds = BSLCPDataset(
            root=bslcp_root, feature_root=bslcp_features, load_poses=True, pose_format="wilor"
        )
        with_poses = [s for s in (ds[i] for i in range(min(5, len(ds)))) if s.poses is not None]
        assert with_poses, "none of the first 5 samples had WiLoR poses"
        assert with_poses[0].poses.num_frames > 0


class TestRealBOBSL:
    def test_layout_contract(self, bobsl_root):
        data = json.loads((bobsl_root / "spottings" / "mouthings.json").read_text())
        assert {"train", "val"} <= set(data)
        word, ann = next(iter(data["train"].items()))
        assert {"names", "global_times", "probs"} <= set(ann), f"unexpected keys for '{word}'"
        assert len(ann["names"]) == len(ann["global_times"]) == len(ann["probs"])
        assert any((bobsl_root / "subtitles" / "audio-aligned").glob("*.vtt"))

    def test_mouthings(self, bobsl_root):
        from sltk.data.datasets import BOBSLDataset

        ds = BOBSLDataset(root=bobsl_root, split="train", annotation_type="mouthings")
        assert len(ds) > 0
        sample = ds[0]
        assert sample.dataset == "bobsl"
        assert len(sample.segments) > 0
        assert all(0.0 <= s.confidence <= 1.0 for s in sample.segments)

    def test_subtitles(self, bobsl_root):
        from sltk.data.datasets import BOBSLDataset

        ds = BOBSLDataset(root=bobsl_root, split="train", annotation_type="subtitles")
        assert len(ds) > 0
        segs = ds[0].segments
        assert len(segs) > 0
        assert all(s.end >= s.start >= 0 for s in segs)

    def test_vocabulary_and_stats(self, bobsl_root):
        from sltk.data.datasets import BOBSLDataset

        ds = BOBSLDataset(root=bobsl_root, split="train", annotation_type="mouthings")
        vocab = ds.get_vocabulary(min_count=10)
        assert len(vocab) > 0
        assert all(isinstance(w, str) for w in vocab)
        assert ds.get_split_stats()["num_samples"] == len(ds)


class TestRealASLDict:
    def test_layout_contract(self, asldict_root):
        meta = json.loads((asldict_root / "metadata.json").read_text(encoding="utf-8"))
        assert meta
        assert {"word", "entries"} <= set(meta[0])
        assert {"entry_id", "entry_source", "entry_video_link"} <= set(meta[0]["entries"][0])

    def test_loads(self, asldict_root):
        from sltk.data.datasets import ASLDictDataset

        ds = ASLDictDataset(root=asldict_root)
        assert len(ds) > 0
        sample = ds[0]
        assert sample.dataset == "asldict"
        assert len(sample.glosses) == 1
        assert len(ds.get_vocabulary()) > 0

    def test_filter_by_word_matches_counts(self, asldict_root):
        from sltk.data.datasets import ASLDictDataset

        ds = ASLDictDataset(root=asldict_root)
        counts = ds.get_word_counts()
        word = next(w for w, c in counts.items() if c > 1)
        assert len(ds.filter_by_word(word)) == counts[word]
