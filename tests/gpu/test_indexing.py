"""Tests for sltk.indexing that need torch (Index Proposal Network port + SLTK
integration). The torch-free tests live in tests/test_indexing_loader.py.

Run with:
    pytest tests/test_indexing.py -v
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")
if not hasattr(torch.backends.cuda.matmul, "fp32_precision"):
    pytest.skip("sltk.indexing needs torch >= 2.9", allow_module_level=True)

from tests._indexing_h5 import write_nlf_h5, write_wilor_h5  # noqa: E402

FIXTURE_PATH = Path(__file__).parents[1] / "fixtures" / "ipn_reference.npz"


# ===========================================================================
# Reference-output parity (ported code vs. the original ipn package)
# ===========================================================================


class TestReferenceParity:
    """Random init + forward pass must match the original ``ipn`` package bit-for-bit.

    ``scripts/make_ipn_reference.py`` generated the fixture using the ORIGINAL
    package. Here we rebuild the same architecture through the port
    (``sltk.indexing``) with the same ``torch.manual_seed(0)`` construction and
    check it reproduces the saved probabilities / preprocessed tensors.
    """

    @pytest.fixture()
    def reference(self):
        if not FIXTURE_PATH.exists():
            pytest.skip(f"reference fixture missing: {FIXTURE_PATH}")
        return np.load(FIXTURE_PATH)

    @pytest.fixture()
    def detector(self):
        from sltk.indexing.detector import IndexDetector
        from sltk.indexing.model import IndexProposalNetwork, IPNConfig

        torch.manual_seed(int(np.load(FIXTURE_PATH)["torch_seed"]))
        model = IndexProposalNetwork(IPNConfig())
        model.eval()
        return IndexDetector(model, device="cpu")

    def _segments(self, reference):
        n = len(reference["segment_lengths"])
        return [
            (reference[f"body_{i}"], reference[f"right_{i}"], reference[f"left_{i}"])
            for i in range(n)
        ]

    def test_probabilities_match(self, reference, detector):
        segments = self._segments(reference)
        probs = detector.predict_proba_batch(segments, batch_size=4)
        np.testing.assert_allclose(probs, reference["probs"], atol=1e-5)

    def test_probabilities_match_batch_size_one(self, reference, detector):
        """batch_size must not change the result (full-FP32 forward pass)."""
        segments = self._segments(reference)
        probs = detector.predict_proba_batch(segments, batch_size=1)
        np.testing.assert_allclose(probs, reference["probs"], atol=1e-5)

    def test_preprocessed_tensors_match(self, reference, detector):
        i = 0
        while f"preprocessed_{i}" in reference:
            body, right, left = (
                reference[f"body_{i}"],
                reference[f"right_{i}"],
                reference[f"left_{i}"],
            )
            pose = detector.preprocess(body, right, left).numpy()
            np.testing.assert_allclose(pose, reference[f"preprocessed_{i}"], atol=1e-5)
            i += 1
        assert i > 0, "fixture has no saved preprocessed tensors"

    def test_random_init_is_deterministic_across_processes(self):
        """torch.manual_seed(0) + IndexProposalNetwork() must be reproducible
        on CPU (verified once by comparing against the original package when
        the fixture was generated; this checks the port alone is at least
        internally deterministic)."""
        from sltk.indexing.model import IndexProposalNetwork, IPNConfig

        torch.manual_seed(0)
        sd1 = IndexProposalNetwork(IPNConfig()).state_dict()
        torch.manual_seed(0)
        sd2 = IndexProposalNetwork(IPNConfig()).state_dict()
        assert sd1.keys() == sd2.keys()
        for k in sd1:
            assert torch.equal(sd1[k], sd2[k]), f"non-deterministic init for {k}"


# ===========================================================================
# Behaviour tests
# ===========================================================================


@pytest.fixture
def tiny_detector():
    """A random-init detector; fast enough for behaviour tests."""
    from sltk.indexing.detector import IndexDetector
    from sltk.indexing.model import IndexProposalNetwork, IPNConfig

    torch.manual_seed(0)
    model = IndexProposalNetwork(IPNConfig(trained_on="unit-test"))
    return IndexDetector(model, device="cpu")


def _segment(t=20, seed=0):
    rng = np.random.default_rng(seed)
    body = rng.normal(size=(t, 55, 3)).astype(np.float32)
    right = rng.normal(size=(t, 21, 3)).astype(np.float32)
    left = rng.normal(size=(t, 21, 3)).astype(np.float32)
    return body, right, left


class TestShapeValidation:
    def test_bad_body_shape_raises(self, tiny_detector):
        body, right, left = _segment()
        with pytest.raises(ValueError):
            tiny_detector.predict(body[:, :10], right, left)

    def test_bad_hand_shape_raises(self, tiny_detector):
        body, right, left = _segment()
        with pytest.raises(ValueError):
            tiny_detector.predict(body, right[:, :5], left)

    def test_empty_segment_raises(self, tiny_detector):
        body, right, left = _segment(t=0)
        with pytest.raises(ValueError):
            tiny_detector.predict(body, right, left)

    def test_hands_shorter_than_body_raises(self, tiny_detector):
        body, right, left = _segment(t=20)
        with pytest.raises(ValueError):
            tiny_detector.predict(body, right[:10], left[:10])


class TestBatchEqualsSingle:
    def test_predict_proba_batch_matches_single(self, tiny_detector):
        segments = [_segment(t=15, seed=i) for i in range(5)]
        batched = tiny_detector.predict_proba_batch(segments, batch_size=3)
        singles = [tiny_detector.predict_proba(*s) for s in segments]
        np.testing.assert_allclose(batched, singles, atol=1e-5)

    def test_dict_segments_accepted(self, tiny_detector):
        body, right, left = _segment()
        as_tuple = tiny_detector.predict_proba(body, right, left)
        as_dict = tiny_detector.predict_proba_batch([{"body": body, "right": right, "left": left}])[
            0
        ]
        assert as_tuple == pytest.approx(as_dict, abs=1e-6)


class TestShortSegmentPadding:
    def test_short_segment_runs(self, tiny_detector):
        """A segment shorter than num_frames=12 is zero-padded, not rejected."""
        body, right, left = _segment(t=3)
        pred = tiny_detector.predict(body, right, left)
        assert pred.label in ("index", "lexical")

    def test_preprocess_pads_to_num_frames(self, tiny_detector):
        body, right, left = _segment(t=5)
        pose = tiny_detector.preprocess(body, right, left)
        assert pose.shape == (12, 50, 3)


class TestThreshold:
    def test_custom_threshold_changes_label(self, tiny_detector):
        body, right, left = _segment()
        p = tiny_detector.predict_proba(body, right, left)
        low = tiny_detector.predict(body, right, left, threshold=-1.0)
        high = tiny_detector.predict(body, right, left, threshold=2.0)
        assert low.label == "index"
        assert high.label == "lexical"
        assert low.threshold == -1.0
        assert high.threshold == 2.0
        assert p == pytest.approx(low.probability, abs=1e-6)

    def test_default_threshold_from_config(self, tiny_detector):
        assert tiny_detector.threshold == 0.5


class TestSaveLoadRoundTrip:
    def test_save_pretrained_from_pretrained(self, tmp_path, tiny_detector):
        from sltk.indexing.detector import IndexDetector

        tiny_detector.model.save_pretrained(tmp_path)
        assert (tmp_path / "config.json").exists()
        assert (tmp_path / "model.safetensors").exists()

        loaded = IndexDetector.from_pretrained(tmp_path, device="cpu")
        assert loaded.trained_on == "unit-test"

        body, right, left = _segment()
        p1 = tiny_detector.predict_proba(body, right, left)
        p2 = loaded.predict_proba(body, right, left)
        assert p1 == pytest.approx(p2, abs=1e-6)

    def test_trained_on_roundtrips(self, tmp_path):
        from sltk.indexing.model import IndexProposalNetwork, IPNConfig

        torch.manual_seed(1)
        net = IndexProposalNetwork(IPNConfig(trained_on="MDGS (German Sign Language)"))
        net.save_pretrained(tmp_path)
        data = json.loads((tmp_path / "config.json").read_text())
        assert data["trained_on"] == "MDGS (German Sign Language)"


# ===========================================================================
# TF32 fix
# ===========================================================================


class TestTF32Fix:
    def test_new_api_no_runtime_error_and_restores(self, tiny_detector):
        torch.backends.cuda.matmul.fp32_precision = "tf32"
        try:
            body, right, left = _segment()
            pred = tiny_detector.predict(body, right, left)  # must not raise RuntimeError
            assert pred.label in ("index", "lexical")
            assert torch.backends.cuda.matmul.fp32_precision == "tf32"  # restored
        finally:
            torch.backends.cuda.matmul.fp32_precision = "ieee"

    def test_results_match_reference_with_tf32_enabled(self, tiny_detector):
        """The forward pass runs in full FP32 regardless of the caller's TF32 setting."""
        body, right, left = _segment()
        baseline = tiny_detector.predict_proba(body, right, left)

        torch.backends.cuda.matmul.fp32_precision = "tf32"
        try:
            with_tf32 = tiny_detector.predict_proba(body, right, left)
        finally:
            torch.backends.cuda.matmul.fp32_precision = "ieee"
        assert baseline == pytest.approx(with_tf32, abs=1e-5)


# ===========================================================================
# predict_segments (H5 files in, predictions out)
# ===========================================================================


class TestPredictSegmentsEndToEnd:
    def test_matches_direct_array_call(self, tmp_path, tiny_detector):
        nlf = tmp_path / "v_nlf.h5"
        wilor = tmp_path / "v_wilor.h5"
        write_nlf_h5(nlf, num_frames=40)
        write_wilor_h5(wilor, num_frames=40)

        from sltk.indexing.h5_loader import load_segment

        segments = [(0, 10), (15, 39)]
        preds = tiny_detector.predict_segments(nlf, wilor, segments)

        expected = [tiny_detector.predict(*load_segment(nlf, wilor, s, e)) for s, e in segments]
        assert preds == expected

    def test_segment_objects_convert_via_fps(self, tmp_path, tiny_detector):
        from sltk.data.core import Segment

        nlf = tmp_path / "v_nlf.h5"
        wilor = tmp_path / "v_wilor.h5"
        write_nlf_h5(nlf, num_frames=40)  # fps=25.0
        write_wilor_h5(wilor, num_frames=40)

        seg = Segment(start=0.0, end=11 / 25.0)  # -> frames [0, 10] inclusive
        preds_from_segment = tiny_detector.predict_segments(nlf, wilor, [seg])
        preds_from_tuple = tiny_detector.predict_segments(nlf, wilor, [(0, 10)])
        assert preds_from_segment == preds_from_tuple


# ===========================================================================
# CLI (sltk index) end to end with a real model (more CLI tests in
# tests/test_indexing_loader.py)
# ===========================================================================


class TestIndexCLI:
    def test_index_command_json_and_eaf(self, tmp_path, monkeypatch):
        from click.testing import CliRunner

        from sltk.cli.commands.index import index
        from sltk.indexing.model import IndexProposalNetwork, IPNConfig

        nlf = tmp_path / "v_nlf.h5"
        wilor = tmp_path / "v_wilor.h5"
        write_nlf_h5(nlf, num_frames=40)
        write_wilor_h5(wilor, num_frames=40)

        weights_root = tmp_path / "weights"
        torch.manual_seed(0)
        IndexProposalNetwork(IPNConfig(trained_on="BSLCP")).save_pretrained(weights_root / "ipn-b")
        monkeypatch.setenv("SLTK_IPN_DIR", str(weights_root))

        segments_json = tmp_path / "segments.json"
        segments_json.write_text(json.dumps([{"start_frame": 0, "end_frame": 10}]))
        out_json = tmp_path / "out.json"

        runner = CliRunner()
        result = runner.invoke(
            index,
            [str(nlf), str(wilor), "-s", str(segments_json), "-l", "bsl", "-o", str(out_json)],
        )
        assert result.exit_code == 0, result.output
        data = json.loads(out_json.read_text())
        assert len(data) == 1
        assert data[0]["start_frame"] == 0
        assert data[0]["end_frame"] == 10
        assert data[0]["label"] in ("index", "lexical")
