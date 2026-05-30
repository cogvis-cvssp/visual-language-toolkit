"""Golden reference tests for the metrics package.

These tests lock the metrics to their AUTHORITATIVE reference implementations
(sacreBLEU, jiwer) and pin the multilingual invariants that a sign-language
translation evaluation depends on. They exist to make the metrics *foolproof*:
if a future change silently reintroduces a known bug (e.g. "Chinese BLEU is 0
for a perfect translation"), one of these tests fails loudly.

Every assertion documents WHY it is here so it is not "fixed" back into a bug.
"""

import math

import numpy as np
import pytest

from sltk.data.core import Segment, SegmentList
from sltk.metrics import (
    bleu_score,
    chrf_score,
    comprehensive_segmentation_metrics,
    segmentation_metrics,
    ter_score,
    translation_metrics,
    wer,
)
from sltk.metrics.registry import METRIC_INFO, get_metric_info

sacrebleu = pytest.importorskip("sacrebleu")


# ---------------------------------------------------------------------------
# 1. Translation metrics agree with raw sacreBLEU (the reference)
# ---------------------------------------------------------------------------

EN_PREDS = ["the cat sat on the mat", "a quick brown fox jumps"]
EN_REFS = ["the cat sat on the mat", "the quick brown fox jumped over"]


def test_bleu4_matches_raw_sacrebleu_default():
    """BLEU-4 must equal sacreBLEU's standard corpus BLEU (tokenize=13a, lowercased)."""
    from sacrebleu.metrics import BLEU

    ours = bleu_score(EN_PREDS, EN_REFS, n=4)
    ref = BLEU(lowercase=True).corpus_score(EN_PREDS, [EN_REFS]).score
    assert ours == pytest.approx(ref, abs=1e-9)


def test_chrf_matches_raw_sacrebleu():
    ours = chrf_score(EN_PREDS, EN_REFS)  # chrF++ (word_order=2)
    ref = sacrebleu.corpus_chrf(EN_PREDS, [EN_REFS], char_order=6, word_order=2, beta=2).score
    assert ours == pytest.approx(ref, abs=1e-9)


def test_ter_matches_raw_sacrebleu():
    ours = ter_score(EN_PREDS, EN_REFS)
    ref = sacrebleu.corpus_ter(EN_PREDS, [EN_REFS], normalized=False, case_sensitive=False).score
    assert ours == pytest.approx(ref, abs=1e-9)


def test_wer_matches_jiwer_english():
    """English word-level WER must equal jiwer's corpus WER exactly."""
    jiwer = pytest.importorskip("jiwer")
    preds = ["the cat sat", "hello there world"]
    refs = ["the cat sat down", "hello world"]
    ours = wer(preds, refs)
    ref = jiwer.wer([r.lower() for r in refs], [p.lower() for p in preds])
    assert ours == pytest.approx(ref, abs=1e-12)


# ---------------------------------------------------------------------------
# 2. MULTILINGUAL INVARIANT (career-critical): a *perfect* translation must
#    score perfectly in every language — never silently 0.
# ---------------------------------------------------------------------------

IDENTICAL_BY_LANG = {
    "en": ["the meeting starts at noon"],
    "de": ["die Besprechung beginnt um Mittag"],
    "fr": ["la réunion commence à midi"],
    "zh": ["会议中午开始进行讨论"],  # no spaces — the case that used to break
    "ja": ["会議は正午に始まります"],
    "ar": ["يبدأ الاجتماع عند الظهر"],
}


@pytest.mark.parametrize("lang", list(IDENTICAL_BY_LANG))
def test_identical_translation_scores_perfect(lang):
    """pred == ref must give ~perfect scores in EVERY language.

    Regression lock for the bug where Chinese/Japanese BLEU/ROUGE/WER collapsed
    to 0 (or TER to 100) for an identical sentence because of English-only
    whitespace/13a tokenization.
    """
    text = IDENTICAL_BY_LANG[lang]
    # chrF is character-based and is the safe cross-lingual sanity anchor.
    assert chrf_score(text, text, lang=lang) == pytest.approx(100.0, abs=1e-6)
    # TER of an identical translation is 0 in every language.
    assert ter_score(text, text, lang=lang) == pytest.approx(0.0, abs=1e-9)
    # WER of an identical translation is 0 in every language.
    assert wer(text, text, lang=lang) == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("lang", ["zh"])  # ja/ko need the metrics-cjk extra
def test_identical_cjk_bleu_is_perfect_not_zero(lang):
    """The headline regression: identical Chinese BLEU-4 must be ~100, not 0."""
    text = ["会议中午开始进行讨论"]
    assert bleu_score(text, text, n=4, lang=lang) == pytest.approx(100.0, abs=1e-6)


def test_english_default_tokenizer_is_wrong_for_chinese_documented():
    """Documents the trap: the English default (lang='en'/13a) DOES mis-score
    Chinese, which is exactly why callers MUST pass lang='zh'. If this ever
    starts returning ~100 the default changed and the multilingual docs/notebook
    must be revisited."""
    text = ["会议中午开始进行讨论"]
    assert bleu_score(text, text, n=4, lang="en") < 1.0  # broken-by-design default
    assert bleu_score(text, text, n=4, lang="zh") == pytest.approx(100.0, abs=1e-6)


def test_wer_cjk_char_level_matches_jiwer():
    """Chinese WER must be character-level and match jiwer over characters."""
    jiwer = pytest.importorskip("jiwer")
    ref = ["我今天去学校"]
    pred = ["我明天去学校"]  # 1 of 6 characters differs
    ours = wer(pred, ref, lang="zh")
    ref_chars = " ".join(list(ref[0]))
    pred_chars = " ".join(list(pred[0]))
    assert ours == pytest.approx(jiwer.wer(ref_chars, pred_chars), abs=1e-12)
    assert ours == pytest.approx(1 / 6, abs=1e-12)


# ---------------------------------------------------------------------------
# 3. English backward-compatibility: frozen golden values (must never drift)
# ---------------------------------------------------------------------------


def test_english_translation_metrics_frozen():
    """A frozen English corpus → exact expected dict. Guards against any
    accidental change to default tokenization/aggregation."""
    scores = translation_metrics(EN_PREDS, EN_REFS)
    assert set(scores) == {"bleu1", "bleu2", "bleu3", "bleu4", "rouge_l"}
    # Values recomputed from the live (verified-correct) implementation; this is
    # a CHANGE-DETECTOR, not an independent oracle.
    assert scores["bleu4"] == pytest.approx(65.98585158, abs=1e-6)
    assert scores["rouge_l"] == pytest.approx(0.86363636, abs=1e-6)


# ---------------------------------------------------------------------------
# 4. Scale metadata is consistent with reality (the 0-100 vs 0-1 footgun)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name,expected_scale,higher_better",
    [
        ("bleu4", "0-100", True),
        ("chrf", "0-100", True),
        ("ter", "0-100", False),
        ("rouge_l", "0-1", True),
        ("meteor", "0-1", True),
        ("wer", "0-inf", False),
    ],
)
def test_metric_info_scale_and_direction(name, expected_scale, higher_better):
    info = get_metric_info(name)
    assert info["scale"] == expected_scale
    assert info["higher_is_better"] is higher_better


def test_metric_info_covers_all_translation_metrics():
    for name in ("bleu1", "bleu2", "bleu3", "bleu4", "rouge_l", "chrf", "ter", "meteor", "wer"):
        assert name in METRIC_INFO


# ---------------------------------------------------------------------------
# 5. Edge cases: empty input never crashes; unknown metric is rejected
# ---------------------------------------------------------------------------


def test_empty_input_returns_zeros_not_crash():
    assert bleu_score([], []) == 0.0
    assert chrf_score([], []) == 0.0
    assert ter_score([], []) == 0.0
    assert wer([], []) == 0.0
    out = translation_metrics([], [])
    assert all(v == 0.0 for v in out.values())


def test_unknown_metric_name_raises():
    with pytest.raises(ValueError):
        translation_metrics(EN_PREDS, EN_REFS, metrics=["not_a_real_metric"])


def test_length_mismatch_raises():
    with pytest.raises(ValueError):
        translation_metrics(["a", "b"], ["a"])


# ---------------------------------------------------------------------------
# 6. Segmentation: the two mean-IoU code paths share ONE greedy algorithm
# ---------------------------------------------------------------------------
# Note: `segmentation_metrics()['mean_iou']` is label-agnostic geometric overlap,
# whereas `comprehensive_segmentation_metrics().mean_iou` defaults to
# match_labels=True + iou_threshold=0.3 — a DIFFERENT (label-aware) quantity by
# design. The historical bug was that they used two DIFFERENT greedy *algorithms*
# even for the same definition; this test pins that, under equivalent parameters,
# they now compute bit-identically (one shared matcher).


def test_segmentation_mean_iou_single_algorithm():
    rng = np.random.default_rng(0)
    for _ in range(5):

        def rand_segments():
            segs = []
            t = 0.0
            for _ in range(rng.integers(2, 6)):
                start = t + rng.uniform(0, 0.5)
                end = start + rng.uniform(0.2, 1.0)
                segs.append(Segment(start=start, end=end, label=str(rng.choice(["A", "B", "C"]))))
                t = end
            return SegmentList(segs)

        pred, ref = rand_segments(), rand_segments()
        a = segmentation_metrics(pred, ref)["mean_iou"]
        # Same algorithm + same parameters (label-agnostic, no IoU floor) ⇒ identical.
        b = comprehensive_segmentation_metrics(
            pred, ref, iou_threshold=0.0, match_labels=False
        ).mean_iou
        assert a == pytest.approx(b, abs=1e-12)


def test_segmentation_empty_vs_empty_is_perfect():
    empty = SegmentList([])
    assert segmentation_metrics(empty, empty)["mean_iou"] == 1.0
    assert segmentation_metrics(empty, empty)["boundary_f1"] == 1.0


def test_no_metric_value_is_nan():
    """Sanity: a normal English call never produces NaN (which would silently
    poison a corpus average)."""
    for v in translation_metrics(
        EN_PREDS, EN_REFS, metrics=["bleu4", "rouge_l", "chrf", "ter"]
    ).values():
        assert not math.isnan(v)
