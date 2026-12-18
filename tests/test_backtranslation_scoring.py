"""vlt.metrics.backtranslation.scoring against public scorers (scripts/make_bt_scoring_reference.py).

``synthetic``: invented sentences. ``real`` (integration): stored back-translations of real clips
(``$VLT_TEST_EVAL_BT_ROOT``, not distributed), scores rounded to 2 decimals and without coco ROUGE-L.
"""

import json
from pathlib import Path

import numpy as np
import pytest
from sacrebleu.metrics import BLEU

from vlt.metrics.backtranslation import (
    DEFAULT_BLEU,
    SLT_BLEU,
    bt_scores,
    macro_bootstrap,
    paired_bootstrap,
    sentence_bleu_stats,
)

FIXTURES = Path(__file__).parent / "fixtures"
SOURCES = ["synthetic", pytest.param("real", marks=pytest.mark.integration)]
CODES = {"English": "en", "Chinese": "zh", "German": "de"}
SYNTHETIC = json.loads((FIXTURES / "bt_scoring_reference.json").read_text())


def _load(source: str, synthetic: str, real: str) -> dict:
    if source == "synthetic":
        return json.loads((FIXTURES / synthetic).read_text())
    from tests.integration.conftest import require_dataset

    return json.loads((require_dataset("eval_bt") / "vlt_refs" / real).read_text())


def _set(entry: dict, name: str) -> tuple[list[str], list[str], str]:
    return entry["sets"][name]["hyps"], entry["sets"][name]["refs"], CODES[entry["spoken"]]


@pytest.mark.parametrize("source", SOURCES)
def test_default_protocol_matches_reference(source):
    reference = _load(source, "bt_scoring_reference.json", "unisign_bt_reference.json")
    for entry in reference["languages"].values():
        for name, data in entry["sets"].items():
            ours = bt_scores(*_set(entry, name))
            if source == "synthetic":
                assert ours == pytest.approx(data["scores"], abs=1e-9)
            else:  # the original scorer's ROUGE is not coco
                for key in ("bleu1", "bleu2", "bleu3", "bleu4", "chrf"):
                    assert round(ours[key], 2) == data["scores"][key], (name, key)

    def label(r) -> str:
        star = "*" if r.low > 0 or r.high < 0 else ""
        return f"{r.delta:+.2f} [{r.low:+.2f}, {r.high:+.2f}]{star}"

    for case in reference["bootstrap"]:
        sides = [
            [[sentence_bleu_stats(*_set(entry, n)) for n in case[side]] for side in ("a", "b")]
            for entry in reference["languages"].values()
        ]
        results, macro = macro_bootstrap(sides)
        assert all((r.p_value < 0.05) == (r.low > 0 or r.high < 0) for r in [*results, macro])
        assert " | ".join([*map(label, results), f"**{label(macro)}**"]) == case["expected"]


@pytest.mark.parametrize("source", SOURCES)
def test_slt_protocol_matches_reference(source):
    reference = _load(source, "slt_bt_scoring_reference.json", "slt_bt_reference.json")
    for lang, entry in reference.items():
        body = entry["models"]["body"]
        for tag in ("rst", "ref"):
            code = "zh" if lang == "csl" else "other"
            ours = bt_scores(body[tag], body["references"], code, SLT_BLEU)
            for key, value in body[f"scores_{tag}"].items():
                assert ours[key.lower()] == pytest.approx(value, abs=1e-9), (lang, tag, key)


@pytest.mark.parametrize("protocol", [DEFAULT_BLEU, SLT_BLEU])
@pytest.mark.parametrize("lang", ["asl", "csl", "dgs"])
def test_bootstrap_point_equals_bt_scores_difference(protocol, lang):
    """Also guards the private sacrebleu calls: summed statistics give the public corpus BLEU-4."""
    sets = [_set(SYNTHETIC["languages"][lang], name) for name in ("system_a", "system_b")]
    stats = [[sentence_bleu_stats(*s, protocol)] for s in sets]
    bleu_a, bleu_b = (bt_scores(*s, protocol)["bleu4"] for s in sets)
    result = paired_bootstrap(*stats, num_draws=5, protocol=protocol)
    assert result.delta == pytest.approx(bleu_a - bleu_b, abs=1e-9)
    if lang != "csl":
        public = BLEU(tokenize=protocol.tokenize, smooth_method=protocol.smooth_method)
        assert bleu_a == public.corpus_score(sets[0][0], [sets[0][1]]).score


def test_smoothing_only_matters_without_4gram_matches():
    hyps, refs = ["a b c d", "e f g h"], ["a b c x", "e f x h"]
    assert bt_scores(hyps, refs, "en", SLT_BLEU)["bleu4"] == 0.0
    assert bt_scores(hyps, refs, "en", DEFAULT_BLEU)["bleu4"] > 0.0


def test_identical_sets_have_zero_delta_and_p_value_one():
    stats = sentence_bleu_stats(*_set(SYNTHETIC["languages"]["dgs"], "system_a"))
    result = paired_bootstrap([stats], [stats], num_draws=50)
    assert result[:4] == (0, 0, 0, 1) and not np.any(result.draws)


def test_chinese_is_scored_per_character():
    spaced, plain = bt_scores(["我 要，喝茶？"], ["我要,喝 茶?"], "zh"), bt_scores(
        ["我"], ["我"], "zh"
    )
    assert spaced["bleu4"] == 100 and spaced["rouge"] == plain["rouge"] == 100


def test_empty_hypothesis_or_reference_scores_zero_rouge():
    assert bt_scores(["a b", "d", ""], ["a b", "", "x"], "en")["rouge"] == pytest.approx(100 / 3)


def test_mismatched_inputs_are_rejected():
    with pytest.raises(ValueError, match="one hypothesis per reference"):
        bt_scores(["a b", "c"], ["a b"], "en")
    stats = np.ones((4, 10))
    for groups in (([stats], []), (stats, [stats]), ([stats], [stats[:3]])):
        with pytest.raises(ValueError, match="lists of"):
            paired_bootstrap(*groups)
    with pytest.raises(ValueError, match="one language"):
        macro_bootstrap([])
