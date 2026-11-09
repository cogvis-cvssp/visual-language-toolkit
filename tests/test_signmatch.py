"""Torch-free tests for the SignMatch backend's registration and config.

The model, windowing and matcher are covered in ``tests/gpu/test_signmatch.py``.
"""

from __future__ import annotations

import subprocess
import sys


def test_registered_under_signmatch():
    from sltk.embedding import EMBEDDERS, SPOTTERS, list_embedders, list_spotters

    assert "signmatch" in list_embedders()
    assert "signmatch" in list_spotters()
    assert EMBEDDERS["signmatch"].module == "sltk.embedding.signmatch.embedder"
    assert SPOTTERS["signmatch"].spotter_class == "SignMatchSpotter"


def test_package_import_stays_torch_free():
    code = (
        "import sys\n"
        "from sltk.embedding.signmatch import SignMatchConfig\n"
        "import sltk.embedding\n"
        "SignMatchConfig(device='cpu')\n"
        "assert 'torch' not in sys.modules, 'torch imported'\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_config_defaults_follow_the_paper():
    from sltk.embedding.signmatch import SignMatchConfig
    from sltk.embedding.signmatch.config import MAX_DICTIONARY_FRAMES, STRIDE, WINDOW

    config = SignMatchConfig(device="cpu")
    assert (WINDOW, STRIDE, MAX_DICTIONARY_FRAMES) == (32, 16, 80)
    assert config.amp is False
    assert config.trim_dictionary is False
    assert config.checkpoint_path is None  # resolved when the model loads


def test_weights_registered():
    from sltk.extraction.weights import ENV_OVERRIDES, WEIGHT_PATHS_RELATIVE
    from sltk.weights.hub import MODEL_FILES, WEIGHT_TO_MODEL

    assert ENV_OVERRIDES["signmatch_checkpoint"] == "SLTK_SIGNMATCH_CHECKPOINT"
    path = WEIGHT_PATHS_RELATIVE["signmatch_checkpoint"]
    assert path in MODEL_FILES[WEIGHT_TO_MODEL["signmatch_checkpoint"]]


def test_get_spotter_default_embedder(monkeypatch):
    """The embedder defaults to the spotter's own name, else to ``signrep``."""
    from sltk.embedding import registry

    requested: list[str] = []

    class FakeEmbedder:
        name = "fake"

    class FakeSpotter:
        def __init__(self, embedder, config):
            self.embedder = embedder

    def fake_get_embedder(name, **kwargs):
        requested.append(name)
        return FakeEmbedder()

    monkeypatch.setattr(registry, "get_embedder", fake_get_embedder)
    monkeypatch.setattr(registry, "get_spotter_class", lambda name: FakeSpotter)
    monkeypatch.setattr(registry, "_spotter_cache", {})

    registry.get_spotter("signmatch")
    registry.get_spotter("unpaired-spotter")
    registry.get_spotter("unpaired-spotter", embedder="signmatch")
    assert requested == ["signmatch", "signrep", "signmatch"]
