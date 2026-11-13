"""Importing the package must not look for, prompt for or download model weights."""

import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_importing_embedding_does_not_touch_weights(tmp_path):
    env = {**os.environ, "HOME": str(tmp_path), "PYTHONPATH": str(REPO_ROOT)}
    env.pop("VLT_AUTO_DOWNLOAD", None)
    r = subprocess.run(
        [sys.executable, "-c", "import vlt, vlt.embedding, vlt.extraction"],
        capture_output=True,
        text=True,
        env=env,
        cwd=tmp_path,
    )
    assert r.returncode == 0, r.stderr
    assert "weights not found" not in r.stdout + r.stderr
    assert "Download" not in r.stdout + r.stderr


def test_toolkit_works_without_the_bundled_wilor_and_teaser_code():
    """The WiLoR and TEASER copies must stay removable in a single commit."""
    code = """
import sys
sys.modules["vlt.extraction.wilor_deps"] = None
sys.modules["vlt.extraction.teaser_deps"] = None
import vlt, vlt.io, vlt.data, vlt.extraction, vlt.nms, vlt.segmentation, vlt.embedding, vlt.metrics
import vlt.cli.main
from vlt.extraction import list_extractors
assert "mediapipe" in list_extractors()
print("ok")
"""
    r = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": str(REPO_ROOT)},
        cwd=REPO_ROOT,
    )
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip().endswith("ok")
