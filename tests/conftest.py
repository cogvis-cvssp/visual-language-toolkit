"""
Shared pytest fixtures for SLTK tests.

Provides common test data and utilities used across multiple test modules.
"""

import json
import tempfile
from pathlib import Path

import numpy as np
import pytest


def pytest_addoption(parser):
    parser.addoption(
        "--allow-skips",
        action="store_true",
        default=False,
        help="Report skipped tests as skipped instead of failed (local triage only). "
        "See docs/testing.md.",
    )
    parser.addoption(
        "--update-snapshots",
        action="store_true",
        default=False,
        help="Rewrite tests/snapshots/ expected files from the current output instead of "
        "comparing against them. Review the resulting diff before committing.",
    )


@pytest.fixture
def snapshot(request):
    """Compare text output against ``tests/snapshots/<name>`` (see tests/_snapshot.py)."""
    from tests._snapshot import Snapshot

    return Snapshot(update=request.config.getoption("--update-snapshots"))


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()
    if (
        report.skipped
        and not hasattr(report, "wasxfail")
        and not item.config.getoption("--allow-skips")
    ):
        reason = report.longrepr[2] if isinstance(report.longrepr, tuple) else report.longrepr
        report.outcome = "failed"
        report.longrepr = f"Skipped tests are failures (use --allow-skips to override): {reason}"


@pytest.hookimpl(hookwrapper=True)
def pytest_make_collect_report(collector):
    """Module-level skips (``importorskip`` / ``allow_module_level``) happen at collection."""
    outcome = yield
    report = outcome.get_result()
    if report.skipped and not collector.config.getoption("--allow-skips"):
        reason = report.longrepr[2] if isinstance(report.longrepr, tuple) else report.longrepr
        report.outcome = "failed"
        report.longrepr = f"Skipped tests are failures (use --allow-skips to override): {reason}"


@pytest.fixture(autouse=True)
def _seed_global_rngs():
    """Seed the global RNGs before every test, so tests that still use
    ``np.random.*`` / ``random.*`` are reproducible and order-independent.
    New tests should use ``np.random.default_rng(seed)`` (see docs/testing.md)."""
    import random
    import sys

    random.seed(0)
    np.random.seed(0)
    # Seed torch only if a test module already imported it: importing it here
    # would mask lazy-import bugs for every in-process test.
    torch = sys.modules.get("torch")
    if torch is not None:
        torch.manual_seed(0)


# Tiers excluded from a plain ``pytest`` run (see docs/testing.md).
OPT_IN_TIERS = ("integration", "gpu")


GPU_DIR = Path(__file__).parent / "gpu"


def pytest_ignore_collect(collection_path, config):
    """Don't even import ``tests/gpu/`` unless the gpu tier is selected: its modules
    import torch at module level, and CI does not install torch."""
    if "gpu" in (config.getoption("markexpr") or ""):
        return None
    if collection_path == GPU_DIR or GPU_DIR in collection_path.parents:
        return True
    return None


def pytest_collection_modifyitems(config, items):
    """Deselect opt-in tiers unless the -m expression names them.

    ``integration`` (real datasets/weights) and ``gpu`` (CUDA) tests must not run in
    the default tier, and must not show up as skips either. Select them with
    ``-m integration`` / ``-m gpu``; inside those runs a missing requirement fails.

    Everything under ``tests/gpu/`` is marked ``gpu`` (those modules import torch at
    module level; see ``pytest_ignore_collect``).
    """
    for item in items:
        if GPU_DIR in item.path.parents:
            item.add_marker(pytest.mark.gpu)

    markexpr = config.getoption("markexpr") or ""
    excluded = [tier for tier in OPT_IN_TIERS if tier not in markexpr]
    if not excluded:
        return
    kept, dropped = [], []
    for item in items:
        (dropped if any(t in item.keywords for t in excluded) else kept).append(item)
    if dropped:
        config.hook.pytest_deselected(items=dropped)
        items[:] = kept


def pytest_runtest_setup(item):
    """A selected ``gpu`` test without CUDA fails with a clear message."""
    if "gpu" not in item.keywords:
        return
    try:
        import torch
    except ImportError:
        pytest.fail("gpu test requires torch with CUDA; torch is not installed", pytrace=False)
    if not torch.cuda.is_available():
        pytest.fail("gpu test requires a CUDA device; none is available", pytrace=False)


@pytest.fixture(autouse=True)
def _isolated_weights_cache(request, monkeypatch):
    """Give every test an empty, throwaway weights cache.

    The weight resolver falls back to ``~/.cache/sltk/weights`` and honours the
    per-weight ``SLTK_*`` overrides, so without this a test's outcome depends on
    what the developer has downloaded or exported. The directory is deleted when
    the test ends, and auto-download is off so tests never touch the network.
    Tests marked ``gpu`` / ``integration`` need the real weights and are left alone.
    """
    if request.node.get_closest_marker("gpu") or request.node.get_closest_marker("integration"):
        yield
        return

    from sltk.extraction.weights import ENV_OVERRIDES

    for env_var in set(ENV_OVERRIDES.values()):
        monkeypatch.delenv(env_var, raising=False)
    with tempfile.TemporaryDirectory(prefix="sltk-test-weights-") as cache:
        monkeypatch.setenv("SLTK_WEIGHTS_DIR", cache)
        monkeypatch.setenv("SLTK_AUTO_DOWNLOAD", "0")
        monkeypatch.setattr("sltk.weights.hub._DEFAULT_CACHE_DIR", Path(cache))
        yield


@pytest.fixture
def sample_poses():
    """Generate random pose data for testing (T, N, C format)."""
    return np.random.default_rng(42).standard_normal((100, 21, 3)).astype(np.float32)


@pytest.fixture
def sample_poses_large():
    """Generate larger pose data for performance testing."""
    return np.random.default_rng(42).standard_normal((1000, 33, 3)).astype(np.float32)


@pytest.fixture
def sample_poses_with_nan():
    """Generate pose data with some NaN values for edge case testing."""
    data = np.random.default_rng(42).standard_normal((100, 21, 3)).astype(np.float32)
    data[10:15] = np.nan  # NaN frames
    return data


@pytest.fixture
def sample_poses_with_zeros():
    """Generate pose data with zero frames (missing detections)."""
    data = np.random.default_rng(42).standard_normal((100, 21, 3)).astype(np.float32)
    data[20:30] = 0  # Gap of 10 frames
    return data


@pytest.fixture
def sample_segments():
    """Create test segments."""
    from sltk.data.core import Segment, SegmentList

    return SegmentList(
        [
            Segment(start=0.0, end=1.0, label="HELLO", tier="gloss"),
            Segment(start=1.5, end=2.5, label="WORLD", tier="gloss"),
            Segment(start=3.0, end=4.0, label="TEST", tier="gloss"),
        ]
    )


@pytest.fixture
def sample_segments_multi_tier():
    """Create test segments with multiple tiers."""
    from sltk.data.core import Segment, SegmentList

    return SegmentList(
        [
            Segment(start=0.0, end=1.0, label="HELLO", tier="gloss-rh"),
            Segment(start=0.5, end=1.5, label="WAVE", tier="gloss-lh"),
            Segment(start=0.0, end=3.0, label="Hello there", tier="translation"),
            Segment(start=1.5, end=2.5, label="WORLD", tier="gloss-rh"),
        ]
    )


@pytest.fixture
def temp_h5_file(tmp_path, sample_poses):
    """Create a temporary H5 file with pose data for testing."""
    import h5py

    path = tmp_path / "test_poses.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("poses", data=sample_poses)
        f.attrs["fps"] = 25.0
        f.attrs["format"] = "test"
        f.attrs["num_frames"] = sample_poses.shape[0]
        f.attrs["num_keypoints"] = sample_poses.shape[1]
        f.attrs["num_coords"] = sample_poses.shape[2]

        # Create frame_idx for compatibility
        num_frames = sample_poses.shape[0]
        frame_idx = np.stack(
            [
                np.arange(num_frames),
                np.ones(num_frames, dtype=np.int32),
            ],
            axis=1,
        )
        f.create_dataset("frame_idx", data=frame_idx)

    return path


@pytest.fixture
def temp_elan_file(tmp_path, sample_segments):
    """Create a temporary ELAN .eaf file for testing."""
    from sltk.io.elan import write_eaf

    path = tmp_path / "test.eaf"
    write_eaf(sample_segments, path)
    return path


@pytest.fixture
def temp_json_segments(tmp_path):
    """Create a temporary JSON file with segments for CLI testing."""
    path = tmp_path / "segments.json"
    data = [
        {"start": 0.0, "end": 1.0, "label": "HELLO"},
        {"start": 1.5, "end": 2.5, "label": "WORLD"},
    ]
    with open(path, "w") as f:
        json.dump(data, f)
    return path


@pytest.fixture
def temp_predictions_file(tmp_path):
    """Create a temporary predictions text file."""
    path = tmp_path / "predictions.txt"
    content = "hello world\nhow are you\nthis is a test\n"
    path.write_text(content)
    return path


@pytest.fixture
def temp_references_file(tmp_path):
    """Create a temporary references text file."""
    path = tmp_path / "references.txt"
    content = "hello there\nhow are you doing\nthis is a test\n"
    path.write_text(content)
    return path


@pytest.fixture
def sample_body_poses():
    """Generate random body pose data for feature computation."""
    # MediaPipe body has 33 keypoints
    return np.random.default_rng(42).standard_normal((100, 33, 3)).astype(np.float32)


@pytest.fixture
def sample_hand_poses():
    """Generate random hand pose data for feature computation."""
    # 21 keypoints per hand
    return np.random.default_rng(42).standard_normal((100, 21, 3)).astype(np.float32)


@pytest.fixture
def sample_mano_params():
    """Generate random MANO hand pose parameters."""
    return {
        "hand_pose": np.random.default_rng(42).standard_normal((100, 15, 3, 3)).astype(np.float32),
        "global_orient": np.random.default_rng(42)
        .standard_normal((100, 1, 3, 3))
        .astype(np.float32),
    }


@pytest.fixture
def sample_unified_annotation():
    """Create a sample unified annotation dict."""
    return {
        "schema_version": "1.0.0",
        "sample_id": "test_sample_001",
        "dataset": "test_dataset",
        "split": "train",
        "signer_id": "signer_01",
        "segments": [
            {"start": 0.0, "end": 1.0, "label": "HELLO", "tier": "gloss"},
            {"start": 1.5, "end": 2.5, "label": "WORLD", "tier": "gloss"},
        ],
        "glosses": ["HELLO", "WORLD"],
        "text": "Hello world",
        "duration_sec": 3.0,
        "fps": 25.0,
    }


@pytest.fixture
def temp_unified_annotation_file(tmp_path, sample_unified_annotation):
    """Create a temporary unified annotation JSON file."""
    path = tmp_path / "test_sample_001.json"
    with open(path, "w") as f:
        json.dump(sample_unified_annotation, f, indent=2)
    return path


@pytest.fixture
def temp_wlasl_json(tmp_path):
    """Create a temporary WLASL-style JSON file."""
    path = tmp_path / "wlasl.json"
    data = [
        {
            "gloss": "HELLO",
            "instances": [
                {
                    "video_id": "001",
                    "split": "train",
                    "frame_start": 0,
                    "frame_end": 25,
                    "fps": 25,
                    "signer_id": "signer_01",
                },
                {
                    "video_id": "002",
                    "split": "test",
                    "frame_start": 10,
                    "frame_end": 50,
                    "fps": 30,
                    "signer_id": "signer_02",
                },
            ],
        },
        {
            "gloss": "WORLD",
            "instances": [
                {
                    "video_id": "003",
                    "split": "train",
                    "frame_start": 5,
                    "frame_end": 30,
                    "fps": 25,
                },
            ],
        },
    ]
    with open(path, "w") as f:
        json.dump(data, f)
    return path


@pytest.fixture
def temp_how2sign_csv(tmp_path):
    """Create a temporary How2Sign-style CSV file."""
    path = tmp_path / "how2sign_train.csv"
    header = "VIDEO_ID\tVIDEO_NAME\tSENTENCE_ID\tSENTENCE_NAME"
    header += "\tSTART_REALIGNED\tEND_REALIGNED\tSENTENCE"
    content = f"""{header}
vid001\tvideo_001\tsent001\tsentence_001\t0.0\t2.5\tHello world
vid002\tvideo_002\tsent002\tsentence_002\t1.0\t3.5\tHow are you
"""
    path.write_text(content)
    return path


@pytest.fixture
def temp_vtt_file(tmp_path):
    """Create a temporary VTT subtitle file."""
    path = tmp_path / "test.vtt"
    content = """WEBVTT

00:00:00.000 --> 00:00:02.500
Hello world

00:00:03.000 --> 00:00:05.000
How are you

00:00:06.000 --> 00:00:08.000
This is a test
"""
    path.write_text(content)
    return path


@pytest.fixture
def sample_pose_sequence():
    """Create a PoseSequence instance for testing."""
    from sltk.data.core import PoseSequence

    data = np.random.default_rng(42).standard_normal((100, 21, 3)).astype(np.float32)
    return PoseSequence(data=data, fps=25.0, format="test")


@pytest.fixture
def sample_sample():
    """Create a Sample instance for testing."""
    from sltk.data.core import PoseSequence, Sample, Segment, SegmentList

    data = np.random.default_rng(42).standard_normal((100, 21, 3)).astype(np.float32)
    poses = PoseSequence(data=data, fps=25.0, format="test")
    segments = SegmentList(
        [
            Segment(start=0.0, end=1.0, label="HELLO"),
            Segment(start=1.5, end=2.5, label="WORLD"),
        ]
    )

    return Sample(
        id="test_001",
        poses=poses,
        segments=segments,
        glosses=["HELLO", "WORLD"],
        text="Hello world",
        signer_id="signer_01",
        dataset="test",
        split="train",
    )
