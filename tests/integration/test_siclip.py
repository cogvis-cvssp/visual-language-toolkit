"""SiCLIP retrieval on the public weights (``VLT_SICLIP_ROOT``; ``production-eval`` extra).

``synthetic`` checks ``tests/fixtures/siclip_reference.json``. ``gt_recalls`` (about 2 min per
dataset, CPU) also needs data that is not distributed: ``VLT_TEST_SICLIP_GT`` (``<dataset>.npz``
with texts, lengths, motion) and ``VLT_TEST_EVAL_BT_ROOT`` (``vlt_refs/siclip_gt_recalls.json``).
"""

from __future__ import annotations

import json
import runpy
from pathlib import Path

import numpy as np
import pytest

from vlt.metrics import siclip

pytestmark = [pytest.mark.integration, pytest.mark.gpu]
SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "make_siclip_reference.py"


@pytest.fixture(scope="module")
def model(siclip_root):
    return siclip.build_model(siclip_root)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_siclip_synthetic(device, siclip_root, monkeypatch):
    monkeypatch.setenv("VLT_SICLIP_ROOT", str(siclip_root))
    script = runpy.run_path(str(SCRIPT))
    script["check_similarities"](script["compute_similarities"](device))


@pytest.mark.parametrize("dataset", ["how2sign", "csl", "phoenix"])
def test_siclip_gt_recalls(dataset, model, siclip_root, siclip_gt, eval_bt_root):
    expected = json.loads((eval_bt_root / "vlt_refs" / "siclip_gt_recalls.json").read_text())
    data = np.load(siclip_gt / f"{dataset}.npz")
    stats = siclip.load_stats(siclip_root)
    raw = np.split(data["motion"], np.cumsum(data["lengths"])[:-1])
    motions = [siclip.prepare_motion(m, *stats) for m in raw]
    sims = siclip.batch_similarities(model, list(data["texts"]), motions)
    recalls = siclip.retrieval_recalls(siclip.retrieval_ranks(sims))
    assert list(recalls.values()) == pytest.approx(expected[dataset], abs=1e-9)
