"""SLT (SignSparK) BT against the upstream package and SOKE's BT path (CPU, about 5 min).

All tests need the public weights (VLT_TEST_SLT_BT_MODELS). The SOKE test also needs
VLT_TEST_EVAL_BT_ROOT: vlt_refs/slt_bt_reference.json and vlt_slt_ref/<lang>/<id>_{gen,gt,gt6d}.npy.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from tests._slt_synthetic import STORES, synthetic_features, text_hash

pytestmark = [pytest.mark.integration, pytest.mark.gpu]
PUBLIC = Path(__file__).parent.parent / "fixtures" / "slt_bt_public_reference.json"


@pytest.mark.parametrize("lang", STORES)
def test_slt_bt_matches_soke(lang, eval_bt_root, slt_bt_models):
    from vlt.metrics.backtranslation.slt import SLTBackTranslator, evaluate_slt

    entry = json.loads((eval_bt_root / "vlt_refs" / "slt_bt_reference.json").read_text())[lang]
    soke, ids = entry["models"]["body"], entry["ids"]

    def clips(kind: str) -> dict[str, np.ndarray]:
        return {i: np.load(eval_bt_root / "vlt_slt_ref" / lang / f"{i}_{kind}.npy") for i in ids}

    translator = SLTBackTranslator(slt_bt_models / STORES[lang], device="cpu")
    scores, texts = evaluate_slt(
        translator,
        generated=clips("gen"),
        reference=clips("gt6d"),
        texts=entry["texts"],
        native_fps=entry["fps"] if lang == "asl" else None,  # the others are whole 25 fps videos
    )
    for ours, theirs in (("reference", "references"), ("rst", "rst"), ("ref", "ref")):
        assert [texts[i][ours] for i in ids] == soke[theirs]
    for tag in ("rst", "ref"):
        for column, value in soke[f"scores_{tag}"].items():
            assert scores[f"{column.lower()}_{tag}"] == pytest.approx(value, abs=1e-9), column
    if lang != "asl":  # orthonormal stored 6D: (T, 184) references give the same ceiling
        poses = [translator.features(f) for f in clips("gt").values()]
        assert translator.translate(poses) == soke["ref"]


@pytest.mark.parametrize("lang", STORES)
def test_public_weights_match_upstream_package(lang, slt_bt_models):
    from vlt.metrics.backtranslation.slt import SLTBackTranslator

    entry = json.loads(PUBLIC.read_text())["languages"][lang]
    model_dir = slt_bt_models / STORES[lang]
    checkpoint = hashlib.sha256((model_dir / "best.ckpt").read_bytes()).hexdigest()
    assert checkpoint == entry["checkpoint_sha256"]
    translator = SLTBackTranslator(model_dir, device="cpu")
    clips = synthetic_features(seed=list(STORES).index(lang))
    hyps = translator.translate([translator.features(f) for f in clips.values()])
    assert {i: text_hash(h) for i, h in zip(clips, hyps)} == entry["hypotheses"]
