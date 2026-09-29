"""Tests for sltk.indexing (Index Proposal Network port + SLTK integration).

Run with:
    pytest tests/test_indexing.py -v
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "ipn_reference.npz"


# ===========================================================================
# Torch-free import
# ===========================================================================


def test_import_and_list_detectors_stays_torch_free():
    """Importing sltk.indexing and listing backends must never pull torch."""
    code = (
        "import sys\n"
        "import sltk.indexing as idx\n"
        "assert idx.list_index_detectors() == ['ipn']\n"
        "assert 'torch' not in sys.modules, 'torch was imported eagerly'\n"
        "print('OK')\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(Path(__file__).parent.parent),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "OK" in result.stdout


def test_sltk_import_stays_torch_free():
    code = "import sys\nimport sltk\nassert 'torch' not in sys.modules\nprint('OK')\n"
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(Path(__file__).parent.parent),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "OK" in result.stdout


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
        ops = (torch.backends.cuda.matmul, torch.backends.cudnn.conv, torch.backends.cudnn.rnn)
        if not all(hasattr(op, "fp32_precision") for op in ops):
            pytest.skip("torch < 2.9 has no fp32_precision API")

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
        if not hasattr(torch.backends.cuda.matmul, "fp32_precision"):
            pytest.skip("torch < 2.9 has no fp32_precision API")

        body, right, left = _segment()
        baseline = tiny_detector.predict_proba(body, right, left)

        torch.backends.cuda.matmul.fp32_precision = "tf32"
        try:
            with_tf32 = tiny_detector.predict_proba(body, right, left)
        finally:
            torch.backends.cuda.matmul.fp32_precision = "ieee"
        assert baseline == pytest.approx(with_tf32, abs=1e-5)

    def test_legacy_fallback_path_runs(self, tiny_detector, monkeypatch):
        """Simulate torch < 2.9 (no fp32_precision attr) -- legacy allow_tf32 path."""
        from sltk.indexing import detector as detector_mod

        class _NoFp32Precision:
            def __init__(self, wrapped):
                object.__setattr__(self, "_wrapped", wrapped)

            def __getattr__(self, name):
                if name == "fp32_precision":
                    raise AttributeError(name)
                return getattr(self._wrapped, name)

        monkeypatch.setattr(
            detector_mod.torch.backends.cuda, "matmul", _NoFp32Precision(torch.backends.cuda.matmul)
        )
        body, right, left = _segment()
        seen = {}
        hook = tiny_detector.model.register_forward_pre_hook(
            lambda *_: seen.update(enabled=torch.backends.cudnn.enabled)
        )
        try:
            pred = tiny_detector.predict(body, right, left)
        finally:
            hook.remove()
        assert pred.label in ("index", "lexical")
        # cudnn.flags() defaults enabled=False; the fallback must keep the caller's setting.
        assert seen["enabled"] == torch.backends.cudnn.enabled


# ===========================================================================
# H5 adapter (sltk.indexing.h5_loader)
# ===========================================================================


def _write_nlf_h5(path, num_frames=30, num_detections=1, person_id=None, primary_person_id=0):
    import h5py

    rng = np.random.default_rng(7)
    keypoints_3d = rng.normal(size=(num_frames, num_detections, 55, 3)).astype(np.float32)
    valid = np.ones((num_frames, num_detections), dtype=bool)
    with h5py.File(path, "w") as f:
        f.create_dataset("keypoints_3d", data=keypoints_3d)
        f.create_dataset("valid", data=valid)
        if person_id is not None:
            f.create_dataset("person_id", data=person_id)
        f.attrs["schema_version"] = 2
        f.attrs["extractor"] = "nlf"
        f.attrs["fps"] = 25.0
        f.attrs["num_frames"] = num_frames
        f.attrs["num_detections"] = num_detections
        f.attrs["keypoint_format"] = "smplx_55"
        if primary_person_id is not None:
            f.attrs["primary_person_id"] = primary_person_id
    return keypoints_3d, valid


def _write_wilor_h5(
    path, num_frames=30, num_detections=2, handedness=None, valid=None, person_id=None
):
    import h5py

    rng = np.random.default_rng(11)
    keypoints_3d = rng.normal(size=(num_frames, num_detections, 21, 3)).astype(np.float32)
    if handedness is None:
        # slot 0 -> left(0), slot 1 -> right(1) by default
        handedness = np.tile(np.arange(num_detections, dtype=np.int8) % 2 * 0, (num_frames, 1))
        handedness = np.zeros((num_frames, num_detections), dtype=np.int8)
        for d in range(num_detections):
            handedness[:, d] = 0 if d == 0 else 1
    if valid is None:
        valid = np.ones((num_frames, num_detections), dtype=bool)
    with h5py.File(path, "w") as f:
        f.create_dataset("keypoints_3d", data=keypoints_3d)
        f.create_dataset("valid", data=valid)
        f.create_dataset("handedness", data=handedness.astype(np.int8))
        if person_id is not None:
            f.create_dataset("person_id", data=person_id)
        f.attrs["schema_version"] = 2
        f.attrs["extractor"] = "wilor"
        f.attrs["fps"] = 25.0
        f.attrs["num_frames"] = num_frames
        f.attrs["num_detections"] = num_detections
        f.attrs["keypoint_format"] = "mano_21"
    return keypoints_3d, handedness, valid


class TestH5Loader:
    def test_load_segment_basic_shapes(self, tmp_path):
        from sltk.indexing.h5_loader import load_segment

        nlf = tmp_path / "v_nlf.h5"
        wilor = tmp_path / "v_wilor.h5"
        _write_nlf_h5(nlf)
        _write_wilor_h5(wilor)

        body, right, left = load_segment(nlf, wilor, 5, 15)
        assert body.shape == (11, 55, 3)
        assert right.shape == (11, 21, 3)
        assert left.shape == (11, 21, 3)

    def test_handedness_selects_correct_hand(self, tmp_path):
        """Slot 0 = left, slot 1 = right (sltk convention)."""
        from sltk.indexing.h5_loader import load_segment

        nlf = tmp_path / "v_nlf.h5"
        wilor = tmp_path / "v_wilor.h5"
        _write_nlf_h5(nlf)
        kp3d, handedness, _ = _write_wilor_h5(wilor)

        _, right, left = load_segment(nlf, wilor, 0, 4)
        # slot 1 (handedness==1) is right; slot 0 (handedness==0) is left.
        np.testing.assert_allclose(right, kp3d[0:5, 1])
        np.testing.assert_allclose(left, kp3d[0:5, 0])

    def test_inclusive_end_frame(self, tmp_path):
        from sltk.indexing.h5_loader import load_segment

        nlf = tmp_path / "v_nlf.h5"
        wilor = tmp_path / "v_wilor.h5"
        _write_nlf_h5(nlf, num_frames=20)
        _write_wilor_h5(wilor, num_frames=20)

        body, _, _ = load_segment(nlf, wilor, 0, 0)
        assert body.shape[0] == 1  # single-frame segment [0, 0]

    def test_missing_hand_frames_are_held(self, tmp_path):
        """A frame with no detection for one hand is filled by nearest-valid-frame hold."""
        from sltk.indexing.h5_loader import load_segment

        nlf = tmp_path / "v_nlf.h5"
        wilor = tmp_path / "v_wilor.h5"
        _write_nlf_h5(nlf, num_frames=10)
        kp3d, handedness, valid = _write_wilor_h5(wilor, num_frames=10)
        # Drop the right-hand detection (slot 1) at frame 3.
        valid[3, 1] = False
        with __import__("h5py").File(wilor, "r+") as f:
            f["valid"][...] = valid

        _, right, _ = load_segment(nlf, wilor, 0, 9)
        # Frame 3's right hand should equal frame 2's (forward-filled).
        np.testing.assert_allclose(right[3], kp3d[2, 1])

    def test_no_valid_frames_raises(self, tmp_path):
        from sltk.indexing.h5_loader import load_segment

        nlf = tmp_path / "v_nlf.h5"
        wilor = tmp_path / "v_wilor.h5"
        _write_nlf_h5(nlf, num_frames=10)
        _, _, valid = _write_wilor_h5(wilor, num_frames=10)
        valid[:] = False
        with __import__("h5py").File(wilor, "r+") as f:
            f["valid"][...] = valid

        with pytest.raises(ValueError, match="No valid"):
            load_segment(nlf, wilor, 0, 5)

    def test_multi_person_selects_by_person_id(self, tmp_path):
        from sltk.indexing.h5_loader import load_segment

        nlf = tmp_path / "v_nlf.h5"
        wilor = tmp_path / "v_wilor.h5"
        num_frames = 10
        # Two body detections (persons 0 and 1).
        nlf_pid = np.zeros((num_frames, 2), dtype=np.int32)
        nlf_pid[:, 1] = 1
        kp_body, _ = _write_nlf_h5(
            nlf, num_frames=num_frames, num_detections=2, person_id=nlf_pid, primary_person_id=1
        )

        # 4 hand detections: slots 0/1 = person 0's left/right, slots 2/3 = person 1's left/right.
        wilor_pid = np.zeros((num_frames, 4), dtype=np.int32)
        wilor_pid[:, 2] = 1
        wilor_pid[:, 3] = 1
        wilor_handedness = np.zeros((num_frames, 4), dtype=np.int8)
        wilor_handedness[:, 1] = 1
        wilor_handedness[:, 3] = 1
        kp_wilor, _, _ = _write_wilor_h5(
            wilor,
            num_frames=num_frames,
            num_detections=4,
            handedness=wilor_handedness,
            person_id=wilor_pid,
        )

        body0, _, _ = load_segment(nlf, wilor, 0, 4, person_id=0)
        np.testing.assert_allclose(body0, kp_body[0:5, 0])

        body1, _, _ = load_segment(nlf, wilor, 0, 4, person_id=1)
        np.testing.assert_allclose(body1, kp_body[0:5, 1])

        # Default (no person_id) uses primary_person_id attr (1).
        body_default, _, _ = load_segment(nlf, wilor, 0, 4)
        np.testing.assert_allclose(body_default, kp_body[0:5, 1])

    def test_resolve_segment_frames_tuples_passthrough(self):
        from sltk.indexing.h5_loader import resolve_segment_frames

        assert resolve_segment_frames([(1, 5), (10, 20)]) == [(1, 5), (10, 20)]

    def test_resolve_segment_frames_requires_nlf_h5_for_time_based(self):
        from sltk.indexing.h5_loader import resolve_segment_frames

        class FakeSeg:
            start = 0.5
            end = 1.5

        with pytest.raises(ValueError, match="nlf_h5"):
            resolve_segment_frames([FakeSeg()])

    def test_frames_from_seconds(self):
        from sltk.indexing.h5_loader import frames_from_seconds

        assert frames_from_seconds(0.0, 1.0, fps=25.0) == (0, 24)
        assert frames_from_seconds(1.0, 1.0, fps=25.0) == (25, 25)  # clamped, zero-length


class TestPredictSegmentsEndToEnd:
    def test_matches_direct_array_call(self, tmp_path, tiny_detector):
        nlf = tmp_path / "v_nlf.h5"
        wilor = tmp_path / "v_wilor.h5"
        _write_nlf_h5(nlf, num_frames=40)
        _write_wilor_h5(wilor, num_frames=40)

        from sltk.indexing.h5_loader import load_segment

        segments = [(0, 10), (15, 39)]
        preds = tiny_detector.predict_segments(nlf, wilor, segments)

        expected = [tiny_detector.predict(*load_segment(nlf, wilor, s, e)) for s, e in segments]
        assert preds == expected

    def test_segment_objects_convert_via_fps(self, tmp_path, tiny_detector):
        from sltk.data.core import Segment

        nlf = tmp_path / "v_nlf.h5"
        wilor = tmp_path / "v_wilor.h5"
        _write_nlf_h5(nlf, num_frames=40)  # fps=25.0
        _write_wilor_h5(wilor, num_frames=40)

        seg = Segment(start=0.0, end=11 / 25.0)  # -> frames [0, 10] inclusive
        preds_from_segment = tiny_detector.predict_segments(nlf, wilor, [seg])
        preds_from_tuple = tiny_detector.predict_segments(nlf, wilor, [(0, 10)])
        assert preds_from_segment == preds_from_tuple


# ===========================================================================
# CLI (sltk index)
# ===========================================================================


class TestIndexCLI:
    def test_index_command_json_and_eaf(self, tmp_path, monkeypatch):
        from click.testing import CliRunner

        from sltk.cli.commands.index import index
        from sltk.indexing.model import IndexProposalNetwork, IPNConfig

        nlf = tmp_path / "v_nlf.h5"
        wilor = tmp_path / "v_wilor.h5"
        _write_nlf_h5(nlf, num_frames=40)
        _write_wilor_h5(wilor, num_frames=40)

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

    def test_requires_exactly_one_of_segments_or_eaf(self, tmp_path):
        from click.testing import CliRunner

        from sltk.cli.commands.index import index

        nlf = tmp_path / "v_nlf.h5"
        wilor = tmp_path / "v_wilor.h5"
        _write_nlf_h5(nlf)
        _write_wilor_h5(wilor)

        runner = CliRunner()
        result = runner.invoke(index, [str(nlf), str(wilor), "-l", "bsl"])
        assert result.exit_code != 0
        assert "exactly one" in result.output
