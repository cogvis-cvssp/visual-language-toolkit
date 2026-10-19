"""Import hygiene for ``vlt.embedding`` (torch-free, runs without torch on CI)."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap

import pytest


def _run(code: str, tmp_path) -> subprocess.CompletedProcess:
    env = {"VLT_WEIGHTS_DIR": str(tmp_path / "empty_cache"), "VLT_AUTO_DOWNLOAD": "0"}
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        capture_output=True,
        text=True,
        env={**os.environ, **env},
        timeout=120,
    )


@pytest.mark.parametrize("module", ["vlt", "vlt.embedding"])
def test_import_is_torch_free(module, tmp_path):
    proc = _run(
        f"""
        import sys
        import {module}
        assert "torch" not in sys.modules, "importing {module} pulled in torch"
        """,
        tmp_path,
    )
    assert proc.returncode == 0, proc.stderr


def test_import_embedding_does_not_resolve_weights(tmp_path):
    """Importing vlt.embedding must not look up (or download) any weights."""
    proc = _run(
        """
        import vlt.extraction.weights as w

        def boom(*args, **kwargs):
            raise AssertionError(f"get_weight_path called at import: {args}")

        w.get_weight_path = boom
        import vlt.embedding
        from vlt.embedding import SignRepConfig

        assert SignRepConfig().checkpoint_path is None
        """,
        tmp_path,
    )
    assert proc.returncode == 0, proc.stderr
    assert not (tmp_path / "empty_cache").exists(), "import touched the weights cache"
