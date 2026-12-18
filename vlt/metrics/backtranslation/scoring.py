"""Back-translation text scores and the paired clip bootstrap (docs/tutorials/metrics.md)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import numpy as np

from vlt.metrics.translation import chrf_score


class BleuProtocol(NamedTuple):
    """sacrebleu BLEU settings of a back-translation protocol."""

    tokenize: str
    smooth_method: str


DEFAULT_BLEU = BleuProtocol("13a", "exp")  # sacrebleu defaults; the Uni-Sign evaluation
SLT_BLEU = BleuProtocol("none", "none")  # whitespace tokens as given; SignSparK BT and SOKE


class BootstrapResult(NamedTuple):
    """Paired bootstrap of ΔBLEU-4 (A - B): estimate, 95% percentile interval, two-sided p-value."""

    delta: float
    low: float
    high: float
    p_value: float  # conservative with ties: draws equal to 0 count on both sides, capped at 1
    draws: np.ndarray  # (num_draws,) resampled deltas


def _bleu(protocol: BleuProtocol, order: int = 4):
    from sacrebleu.metrics import BLEU

    return BLEU(max_ngram_order=order, **protocol._asdict())


def _prepare_texts(
    hyps: Sequence[str], refs: Sequence[str], language: str
) -> tuple[list[str], list[str]]:
    """Scoring text: Chinese (``zh``) as one token per character, else unchanged."""
    if len(hyps) != len(refs) or not hyps:
        raise ValueError("need one hypothesis per reference, at least one clip")
    if language != "zh":
        return list(hyps), list(refs)
    table = str.maketrans({"，": ",", "？": "?", " ": None, "\n": None})
    return [" ".join(h.translate(table)) for h in hyps], [
        " ".join(r.translate(table)) for r in refs
    ]


def _coco_rouge_l(hyp: list[str], ref: list[str], beta: float = 1.2) -> float:
    """coco-caption ROUGE-L of one sentence pair: LCS-based F-measure with recall weight ``beta``."""
    prev = [0] * (len(ref) + 1)
    for token in hyp:  # longest common subsequence, one row at a time
        cur = [0]
        for j, ref_token in enumerate(ref):
            cur.append(prev[j] + 1 if token == ref_token else max(prev[j + 1], cur[j]))
        prev = cur
    if not prev[-1]:
        return 0.0
    precision, recall = prev[-1] / len(hyp), prev[-1] / len(ref)
    return (1 + beta**2) * precision * recall / (recall + beta**2 * precision)


def bt_scores(
    hyps: Sequence[str], refs: Sequence[str], language: str, protocol: BleuProtocol = DEFAULT_BLEU
) -> dict[str, float]:
    """Corpus ``bleu1..4``, ``chrf`` and coco ROUGE-L (``rouge``) of back-translations, all on 0-100.

    ``language`` ``"zh"`` is scored one token per character, any other as given.
    """
    hyps, refs = _prepare_texts(hyps, refs, language)
    out = {
        f"bleu{n}": min(_bleu(protocol, n).corpus_score(hyps, [refs]).score, 100.0)
        for n in range(1, 5)
    }
    out["chrf"] = chrf_score(hyps, refs, word_order=0)
    rouge = [_coco_rouge_l(h.split(), r.split()) for h, r in zip(hyps, refs)]
    out["rouge"] = 100 * float(np.mean(rouge))
    return out


def sentence_bleu_stats(
    hyps: Sequence[str], refs: Sequence[str], language: str, protocol: BleuProtocol = DEFAULT_BLEU
) -> np.ndarray:
    """(N, 10) per-clip BLEU-4 sufficient statistics; a resample's corpus BLEU is that of their sum."""
    hyps, refs = _prepare_texts(hyps, refs, language)
    return np.array(_bleu(protocol)._extract_corpus_statistics(hyps, [refs]), dtype=float)


def _summarise(point: float, deltas: np.ndarray) -> BootstrapResult:
    low, high = np.percentile(deltas, [2.5, 97.5])
    p_value = min(1.0, 2 * min((deltas <= 0).mean(), (deltas >= 0).mean()))
    return BootstrapResult(float(point), float(low), float(high), float(p_value), deltas)


def paired_bootstrap(
    group_a: Sequence[np.ndarray],
    group_b: Sequence[np.ndarray],
    num_draws: int = 2000,
    rng: np.random.Generator | int = 0,
    protocol: BleuProtocol = DEFAULT_BLEU,
) -> BootstrapResult:
    """Paired clip bootstrap of ΔBLEU-4 between two groups of sets scored on the same clips.

    Args:
        group_a: List of :func:`sentence_bleu_stats` arrays of side A (e.g. one per seed), rows
            aligned on the same clips; the group's score on a draw is the mean over its sets.
        group_b: Same for side B.
        num_draws: Bootstrap draws.
        rng: Generator or seed.
        protocol: BLEU protocol the statistics were extracted with.
    """
    shapes = {np.shape(s) for s in (*group_a, *group_b)}
    if not len(group_a) or not len(group_b) or len(shapes) > 1 or len(shapes.pop()) != 2:
        raise ValueError("groups are non-empty lists of (N, 10) statistics of the same clips")
    rng, bleu, num_clips = np.random.default_rng(rng), _bleu(protocol), len(group_a[0])

    def score(group: Sequence[np.ndarray], clips: np.ndarray) -> float:
        totals = [s[clips].sum(0).tolist() for s in group]
        return float(np.mean([bleu._compute_score_from_stats(t).score for t in totals]))

    draws = [np.arange(num_clips)]  # the observed clips, then the resamples
    draws += [rng.integers(0, num_clips, num_clips) for _ in range(num_draws)]
    deltas = np.array([score(group_a, d) - score(group_b, d) for d in draws])
    return _summarise(deltas[0], deltas[1:])


def macro_bootstrap(
    per_language: Sequence[tuple[Sequence[np.ndarray], Sequence[np.ndarray]]],
    num_draws: int = 2000,
    seed: int = 0,
    protocol: BleuProtocol = DEFAULT_BLEU,
) -> tuple[list[BootstrapResult], BootstrapResult]:
    """:func:`paired_bootstrap` per language (resampled independently) and the result for their mean."""
    if not per_language:
        raise ValueError("need at least one language")
    rng = np.random.default_rng(seed)  # shared, consumed language by language
    results = [paired_bootstrap(a, b, num_draws, rng, protocol) for a, b in per_language]
    point = float(np.mean([r.delta for r in results]))
    return results, _summarise(point, np.mean([r.draws for r in results], axis=0))
