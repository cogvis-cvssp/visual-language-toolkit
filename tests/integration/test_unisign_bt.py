"""Uni-Sign BT end to end against a stored reference run (every hypothesis and score).

Needs a CUDA GPU, upstream Uni-Sign's requirements, VLT_UNISIGN_ROOT, VLT_SMPLFX_ASSETS and
VLT_TEST_EVAL_BT_ROOT: vlt_kit/<lang>/ (load_kit) and vlt_refs/unisign_bt_integration.json, which names
the run: ``pose_set`` (poses/<pose_set>/<lang>/*.npy, scores/local/<pose_set>/<lang>/{summary.json,
<lang>_<pose_set>.jsonl}) and ``checkpoint`` (relative to the root, with ``{lang}``). About 3 min on an RTX 5090.
The stored run needs transformers 4.46.3 and tokenizers 0.20.3, not Uni-Sign's pins; 4.51.3 gives other
hypotheses.
"""

import json

import numpy as np
import pytest

pytestmark = [pytest.mark.integration, pytest.mark.gpu]


@pytest.mark.parametrize("lang", ["dgs", "csl", "asl"])
def test_unisign_bt_reproduces_stored_run(lang, eval_bt_root, unisign_root):
    from vlt.metrics.backtranslation import unisign

    run = json.loads((eval_bt_root / "vlt_refs" / "unisign_bt_integration.json").read_text())
    files = sorted((eval_bt_root / "poses" / run["pose_set"] / lang).glob("*.npy"))
    checkpoint = eval_bt_root / run["checkpoint"].format(lang=lang)
    translator = unisign.UniSignBackTranslator(checkpoint, lang, unisign_root)
    kit = unisign.load_kit(lang, eval_bt_root / "vlt_kit")
    results = unisign.back_translate({f.stem: np.load(f) for f in files}, kit, translator)
    stored_dir = eval_bt_root / "scores" / "local" / run["pose_set"] / lang
    stored = json.loads((stored_dir / "summary.json").read_text())[f"{lang}/{run['pose_set']}"]
    jsonl = (stored_dir / f"{lang}_{run['pose_set']}.jsonl").read_text("utf-8")
    rows = [json.loads(line) for line in jsonl.splitlines()]
    assert [results[r["id"]]["hyp"] for r in rows] == [r["hyp"] for r in rows]
    ours = unisign.score_back_translations(results, lang)
    keys = ("bleu1", "bleu2", "bleu3", "bleu4", "chrf")
    assert {k: round(ours[k], 2) for k in keys} == {k: stored[k] for k in keys}
