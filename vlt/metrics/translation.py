"""
Translation metrics for sign language to text evaluation.

Supports BLEU, ROUGE, BLEURT, and other standard MT metrics.

Multilingual support
--------------------
Every public translation metric accepts a ``lang`` convenience parameter (and,
where relevant, explicit per-metric overrides). ``lang="en"`` reproduces the
historical English behaviour *byte-for-byte* -- the defaults are chosen so that
no English number moves. Non-English languages opt in to the appropriate
tokenizer / character handling so that, for example, an identical Chinese
sentence scores BLEU-4 100.0 (the English ``13a`` tokenizer strips CJK
characters and would score 0.0).
"""

import logging
import warnings

import numpy as np

from vlt.exceptions import MetricsError
from vlt.metrics.registry import TRANSLATION_METRICS, register_metric

logger = logging.getLogger(__name__)

# Canonical emission order for ``translation_metrics``. Each scalar metric maps
# to its registered name; ``bleu1..bleu4`` are produced together by
# ``_compute_bleu`` and so are handled separately as the leading block. This
# table preserves the exact insertion order the previous if-chain produced
# (bleu*, rouge_l, bleurt, chrf, ter, meteor, bertscore).
_TRANSLATION_DISPATCH_ORDER: tuple[str, ...] = (
    "rouge_l",
    "bleurt",
    "chrf",
    "ter",
    "meteor",
    "bertscore",
)

# Languages whose words are not space-delimited and therefore need
# character-level handling (ROUGE/WER) or sacrebleu's "asian" normalization
# (TER). Japanese/Korean are included because, without their (optional) mecab
# tokenizers, character handling is still the correct fallback.
_CJK_LANGS: frozenset[str] = frozenset({"zh", "ja", "ko", "th"})

# Remembers which (lang) fallbacks we have already warned about so a corpus of
# thousands of sentences does not emit thousands of identical warnings.
_WARNED_TOKENIZER_FALLBACK: set[str] = set()


def _bleu_tokenizer_available(name: str) -> bool:
    """Return True if sacrebleu can actually construct tokenizer ``name``.

    The ``ja-mecab`` / ``ko-mecab`` tokenizers are importable only when the
    corresponding optional mecab dependency is installed; sacrebleu raises at
    *construction* time (not import time) otherwise, so we probe by building one.
    """
    try:
        from sacrebleu.metrics import BLEU

        BLEU(tokenize=name).corpus_score(["x"], [["x"]])
        return True
    except Exception:
        return False


def _resolve_bleu_tokenize(tokenize: str | None, lang: str) -> str:
    """Resolve the sacrebleu tokenizer name for a BLEU computation.

    Precedence: an explicit ``tokenize`` always wins. Otherwise the language
    selects a sensible default, with ``en`` mapping to sacrebleu's own ``13a``
    default so English scores are numerically unchanged.
    """
    if tokenize is not None:
        return tokenize
    if lang == "en":
        return "13a"  # sacrebleu default -- English values UNCHANGED.
    if lang == "zh":
        return "zh"
    if lang == "ja":
        if _bleu_tokenizer_available("ja-mecab"):
            return "ja-mecab"
        if lang not in _WARNED_TOKENIZER_FALLBACK:
            _WARNED_TOKENIZER_FALLBACK.add(lang)
            warnings.warn(
                "BLEU lang='ja' requested but the 'ja-mecab' tokenizer is "
                "unavailable (install sacrebleu[ja]); falling back to the "
                "character tokenizer ('char').",
                stacklevel=2,
            )
        return "char"
    if lang == "ko":
        if _bleu_tokenizer_available("ko-mecab"):
            return "ko-mecab"
        if lang not in _WARNED_TOKENIZER_FALLBACK:
            _WARNED_TOKENIZER_FALLBACK.add(lang)
            warnings.warn(
                "BLEU lang='ko' requested but the 'ko-mecab' tokenizer is "
                "unavailable (install sacrebleu[ko]); falling back to the "
                "character tokenizer ('char').",
                stacklevel=2,
            )
        return "char"
    return "intl"


class _CJKCharTokenizer:
    """Character-level tokenizer for ``rouge_score.RougeScorer``.

    ``RougeScorer`` accepts any object exposing ``tokenize(text) -> list[str]``.
    For non-space-delimited scripts the meaningful unit is the character, so we
    return the list of non-whitespace characters. This makes an identical
    Chinese sentence score ROUGE-L ~1.0 instead of 0.0 (the default tokenizer
    splits on whitespace and yields a single token covering the whole string).
    """

    def tokenize(self, text: str) -> list[str]:
        return [c for c in text if not c.isspace()]


# Scalar registry metrics that accept a string ``lang`` kwarg with an
# English-preserving default of "en". Metrics not listed here are called
# without ``lang``. ``bertscore`` is handled specially below because its
# English path is keyed on ``lang=None`` (not "en").
_LANG_AWARE_DISPATCH: frozenset[str] = frozenset({"rouge_l", "chrf", "ter", "meteor"})

# The full set of names ``translation_metrics`` knows how to emit. ``bleu1..4``
# come from ``_compute_bleu``; the rest are registry-dispatched.
_VALID_TRANSLATION_METRICS: frozenset[str] = frozenset(
    {"bleu1", "bleu2", "bleu3", "bleu4"} | set(_TRANSLATION_DISPATCH_ORDER)
)


def translation_metrics(
    predictions: list[str],
    references: list[str],
    metrics: list[str] | None = None,
    lang: str = "en",
) -> dict[str, float]:
    """
    Compute translation metrics.

    Args:
        predictions: Model outputs (translated text)
        references: Ground truth translations
        metrics: Which metrics to compute. Default: bleu1-4 + rouge_l.
                 Options: 'bleu1', 'bleu2', 'bleu3', 'bleu4', 'rouge_l',
                 'bleurt', 'chrf', 'ter', 'meteor', 'bertscore'.
                 Unknown names raise ``ValueError``.
        lang: Language code threaded through to every metric that supports it
            (BLEU, ROUGE-L, chrF, TER, METEOR, BERTScore). ``"en"`` (default)
            reproduces the historical English behaviour exactly. Use ``"zh"``,
            ``"ja"``, ``"ko"``, ``"th"`` etc. for non-English corpora.

    Returns:
        Dictionary of metric names to scores. Empty input returns a dict of
        ``0.0`` for each requested metric instead of raising.

    Example:
        >>> preds = ["hello world", "how are you"]
        >>> refs = ["hello there", "how are you doing"]
        >>> scores = translation_metrics(preds, refs)
        >>> print(f"BLEU-4: {scores['bleu4']:.2f}")
    """
    if len(predictions) != len(references):
        raise MetricsError(
            f"Length mismatch: {len(predictions)} predictions vs {len(references)} references"
        )

    if metrics is None:
        metrics = ["bleu1", "bleu2", "bleu3", "bleu4", "rouge_l"]

    # Validate metric names up front: previously an unknown name silently
    # no-opped (it matched neither the bleu* block nor the dispatch order),
    # hiding typos. Now we fail loudly with the list of valid names.
    unknown = [m for m in metrics if m not in _VALID_TRANSLATION_METRICS]
    if unknown:
        raise MetricsError(
            f"Unknown translation metric(s) {unknown}; "
            f"valid names: {sorted(_VALID_TRANSLATION_METRICS)}"
        )

    # Empty input: return a zeroed dict in the requested order rather than
    # letting downstream (e.g. sacrebleu / np.mean) raise IndexError / NaN.
    if not predictions:
        results: dict[str, float] = {}
        for m in metrics:
            if m.startswith("bleu"):
                results[m] = 0.0
        for name in _TRANSLATION_DISPATCH_ORDER:
            if name in metrics:
                results[name] = 0.0
        return results

    results = {}

    # BLEU scores: the four cumulative BLEU-n values are computed together, then
    # filtered to the requested bleu* names (preserving _compute_bleu's order).
    bleu_metrics = [m for m in metrics if m.startswith("bleu")]
    if bleu_metrics:
        bleu_scores = _compute_bleu(predictions, references, lang=lang)
        for m in bleu_metrics:
            if m in bleu_scores:
                results[m] = bleu_scores[m]

    # Remaining scalar metrics, emitted in the fixed canonical order and looked
    # up in the registry rather than via a per-metric if-branch. ``lang`` is
    # forwarded to every metric that accepts it; metrics that do not (e.g.
    # bleurt) keep their existing signature.
    for name in _TRANSLATION_DISPATCH_ORDER:
        if name in metrics:
            fn = TRANSLATION_METRICS[name]
            if name in _LANG_AWARE_DISPATCH:
                results[name] = fn(predictions, references, lang=lang)
            elif name == "bertscore":
                # bertscore's English path is lang=None (model_type default);
                # only forward a non-English language so "en" stays unchanged.
                bs_lang = None if lang == "en" else lang
                results[name] = fn(predictions, references, lang=bs_lang)
            else:
                results[name] = fn(predictions, references)

    return results


def bleu_score(
    predictions: list[str],
    references: list[str],
    n: int = 4,
    lowercase: bool = True,
    tokenize: str | None = None,
    lang: str = "en",
) -> float:
    """
    Compute cumulative BLEU-n score.

    Returns the cumulative BLEU-n (geometric mean of the modified 1..n-gram
    precisions, with brevity penalty) for every n, matching the conventional
    BLEU-n reported in SLT papers. Previously n=1..3 returned the raw per-order
    n-gram precision while only n=4 was cumulative.

    Args:
        predictions: Model outputs
        references: Ground truth
        n: N-gram order (1-4)
        lowercase: Whether to lowercase before comparison
        tokenize: Explicit sacrebleu tokenizer name (e.g. "13a", "zh", "intl",
            "char"). Overrides ``lang`` when given.
        lang: Language code used to pick a default tokenizer when ``tokenize``
            is None. ``"en"`` -> ``"13a"`` (sacrebleu default, English values
            UNCHANGED); ``"zh"`` -> ``"zh"``; ``"ja"`` -> ``"ja-mecab"`` if
            available else ``"char"``; ``"ko"`` -> ``"ko-mecab"`` if available
            else ``"char"``; any other language -> ``"intl"``.

    Returns:
        Cumulative BLEU-n score (0-100, clamped to <= 100.0). The clamp removes
        a float-epsilon overshoot sacrebleu can produce on a perfect match
        (e.g. an identical sentence scoring 100.00000000000004).
    """
    try:
        from sacrebleu.metrics import BLEU
    except ImportError:
        raise ImportError("sacrebleu required: pip install visual-language-toolkit[metrics]")

    if not 1 <= n <= 4:
        raise MetricsError(f"Invalid n-gram order: {n}")

    if not predictions:
        return 0.0

    if lowercase:
        predictions = [p.lower() for p in predictions]
        references = [r.lower() for r in references]

    tok = _resolve_bleu_tokenize(tokenize, lang)

    # SacreBLEU expects references as list of reference documents
    # Each document is a list of all references for each sentence position
    # For single reference per sentence: [references] where references = [ref1, ref2, ...]
    # max_ngram_order=n yields cumulative BLEU-n (BP-adjusted) for each order.
    bleu = BLEU(max_ngram_order=n, smooth_method="exp", smooth_value=0.0, tokenize=tok)
    return min(bleu.corpus_score(predictions, [references]).score, 100.0)


@register_metric("rouge_l", kind="translation")
def rouge_score(
    predictions: list[str],
    references: list[str],
    variant: str = "rougeL",
    lang: str = "en",
    use_stemmer: bool | None = None,
) -> float:
    """
    Compute ROUGE score.

    Args:
        predictions: Model outputs
        references: Ground truth
        variant: ROUGE variant ('rouge1', 'rouge2', 'rougeL')
        lang: Language code. Controls the stemmer default and, for CJK / Thai
            languages, switches to a character-level tokenizer. ``"en"``
            (default) keeps ``use_stemmer=True`` and the default whitespace
            tokenizer so English values are UNCHANGED.
        use_stemmer: Whether to apply the Porter stemmer. When ``None`` it
            defaults to ``True`` for English and ``False`` otherwise (the Porter
            stemmer is English-specific). Pass an explicit bool to override.

    Returns:
        ROUGE F1 score (0-1). Returns 0.0 for empty input (consistent with
        ``wer``), avoiding a NaN from ``np.mean([])`` that would corrupt
        aggregated corpus scores. For CJK/Thai languages a character-level
        tokenizer is used so an identical sentence scores ~1.0 (the default
        whitespace tokenizer treats a non-space-delimited sentence as a single
        token and would mis-score it).
    """
    try:
        from rouge_score import rouge_scorer
    except ImportError:
        raise ImportError("rouge-score required: pip install visual-language-toolkit[metrics]")

    if not predictions:
        return 0.0

    # English keeps the historical stemmer; other languages default it off.
    if use_stemmer is None:
        use_stemmer = lang == "en"

    # CJK/Thai: meaningful unit is the character, so supply a char tokenizer.
    tokenizer = _CJKCharTokenizer() if lang in _CJK_LANGS else None

    scorer = rouge_scorer.RougeScorer([variant], use_stemmer=use_stemmer, tokenizer=tokenizer)

    scores = []
    for pred, ref in zip(predictions, references):
        score = scorer.score(ref, pred)
        scores.append(score[variant].fmeasure)

    return float(np.mean(scores))


@register_metric("bleurt", kind="translation")
def bleurt_score(
    predictions: list[str],
    references: list[str],
    checkpoint: str = "lucadiliello/BLEURT-20-D12",
    batch_size: int = 16,
) -> float:
    """
    Compute BLEURT score using a learned metric.

    BLEURT is a learned evaluation metric based on BERT that correlates
    better with human judgments than n-gram metrics like BLEU. The model
    is downloaded automatically from HuggingFace Hub on first use.

    Args:
        predictions: Model outputs
        references: Ground truth
        checkpoint: HuggingFace model checkpoint. Options:
            - 'lucadiliello/BLEURT-20-D12' (default, distilled, ~3.5x smaller)
            - 'lucadiliello/BLEURT-20' (full model, more accurate)
        batch_size: Batch size for inference

    Returns:
        Mean BLEURT score across all pairs (roughly 0-1, higher is better).
        Returns 0.0 for empty input (consistent with ``wer``), avoiding a NaN
        from ``np.mean([])``.
    """
    try:
        import torch
        from bleurt_pytorch import BleurtForSequenceClassification, BleurtTokenizer
    except ImportError:
        # bleurt-pytorch is declared in the metrics-neural extra, not metrics.
        raise ImportError(
            "bleurt-pytorch required: pip install visual-language-toolkit[metrics-neural]"
        )

    if not predictions:
        return 0.0

    tokenizer = BleurtTokenizer.from_pretrained(checkpoint)
    model = BleurtForSequenceClassification.from_pretrained(checkpoint)
    model.eval()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    all_scores = []
    for i in range(0, len(predictions), batch_size):
        batch_refs = references[i : i + batch_size]
        batch_preds = predictions[i : i + batch_size]
        inputs = tokenizer(batch_refs, batch_preds, padding="longest", return_tensors="pt").to(
            device
        )
        with torch.no_grad():
            scores = model(**inputs).logits.flatten().tolist()
        all_scores.extend(scores)

    return float(np.mean(all_scores))


@register_metric("chrf", kind="translation")
def chrf_score(
    predictions: list[str],
    references: list[str],
    char_order: int = 6,
    word_order: int = 2,
    beta: int = 2,
    lang: str = "en",
) -> float:
    """
    Compute chrF/chrF++ score.

    Args:
        predictions: Model outputs
        references: Ground truth
        char_order: Character n-gram order (default 6)
        word_order: Word n-gram order (0 for chrF, 2 for chrF++)
        beta: Recall weight (default 2)
        lang: Accepted for a uniform signature and ignored. chrF is already
            character-based and language-agnostic, so it needs no per-language
            tokenizer adjustment.

    Returns:
        chrF score (0-100). Returns 0.0 for empty input (consistent with the
        other metrics).
    """
    try:
        import sacrebleu
    except ImportError:
        raise ImportError("sacrebleu required: pip install visual-language-toolkit[metrics]")

    if not predictions:
        return 0.0

    result = sacrebleu.corpus_chrf(
        predictions,
        [references],
        char_order=char_order,
        word_order=word_order,
        beta=beta,
    )
    return result.score


@register_metric("ter", kind="translation")
def ter_score(
    predictions: list[str],
    references: list[str],
    normalized: bool = False,
    case_sensitive: bool = False,
    asian_support: bool = False,
    lang: str = "en",
) -> float:
    """
    Compute Translation Edit Rate (TER).

    Args:
        predictions: Model outputs
        references: Ground truth
        normalized: Whether to apply normalization
        case_sensitive: Whether comparison is case-sensitive
        asian_support: Enable sacrebleu's Asian-language character handling.
            sacrebleu only runs its Asian normalization when ``normalized`` is
            also True, so this function enables both together.
        lang: Language code. For CJK/Thai languages (or when ``asian_support``
            is requested) Asian support + normalization are auto-enabled so a
            non-space-delimited language is scored at the character level.
            ``"en"`` (default) leaves both off, so English values are UNCHANGED.

    Returns:
        TER score (0-100, lower is better). Returns 0.0 for empty input.
    """
    try:
        import sacrebleu
    except ImportError:
        raise ImportError("sacrebleu required: pip install visual-language-toolkit[metrics]")

    if not predictions:
        return 0.0

    # Auto-enable Asian handling for CJK/Thai (or on explicit request). The
    # asian normalization in sacrebleu only fires when normalized=True, so we
    # turn on both. English stays normalized=asian_support=False -> UNCHANGED.
    if lang in _CJK_LANGS or asian_support:
        asian_support = True
        normalized = True

    result = sacrebleu.corpus_ter(
        predictions,
        [references],
        normalized=normalized,
        asian_support=asian_support,
        case_sensitive=case_sensitive,
    )
    return result.score


@register_metric("meteor", kind="translation")
def meteor_score(
    predictions: list[str],
    references: list[str],
    lang: str = "en",
) -> float:
    """
    Compute METEOR score (stemmed unigram alignment).

    METEOR aligns prediction and reference unigrams using exact matches and
    Porter-stemmed matches, then combines unigram precision/recall (recall
    weighted) with a fragmentation penalty. Note: ``nltk`` 3.9.2's
    ``single_meteor_score`` does NOT consult WordNet for synonym matches -- only
    exact and Porter-stem matches contribute -- so this is stemmed unigram
    alignment, not synonym-aware matching. (WordNet is still required as an nltk
    data dependency by the import path, hence the availability check below.)

    Args:
        predictions: Model outputs
        references: Ground truth
        lang: Language code. METEOR here is English-centric (Porter stemmer,
            whitespace tokenization); for non-English input a warning is logged
            recommending chrF or BLEU with the appropriate ``lang``. The
            computed value is left unchanged regardless of ``lang``.

    Returns:
        METEOR score (0-1). Returns 0.0 for empty input (consistent with
        ``wer``), avoiding a NaN from ``np.mean([])``.
    """
    try:
        from nltk.translate.meteor_score import single_meteor_score
    except ImportError:
        raise ImportError("nltk required: pip install nltk")

    if lang != "en":
        logger.warning(
            "METEOR is English-centric (Porter stemmer + whitespace "
            "tokenization) and does not adapt to lang=%r; consider chrF or "
            "BLEU(lang=%r) for non-English evaluation.",
            lang,
            lang,
        )

    if not predictions:
        return 0.0

    # Check for WordNet data
    try:
        from nltk.corpus import wordnet

        wordnet.synsets("test")
    except LookupError:
        raise ImportError("METEOR requires WordNet: python -m nltk.downloader wordnet omw-1.4")

    scores = []
    for pred, ref in zip(predictions, references):
        score = single_meteor_score(ref.split(), pred.split())
        scores.append(score)

    return float(np.mean(scores))


@register_metric("bertscore", kind="translation")
def bert_score_metric(
    predictions: list[str],
    references: list[str],
    model_type: str = "microsoft/deberta-xlarge-mnli",
    batch_size: int = 64,
    lang: str | None = None,
) -> float:
    """
    Compute BERTScore (contextual embedding similarity).

    Args:
        predictions: Model outputs
        references: Ground truth
        model_type: HuggingFace model checkpoint. Used only when ``lang`` is
            None (the historical English path).
        batch_size: Batch size for inference
        lang: Language code. When given, it is forwarded to
            ``bert_score.score(lang=...)`` which auto-selects a per-language
            model, and the hardcoded English ``model_type`` is NOT passed
            (``bert_score`` requires exactly one of ``lang`` / ``model_type``).
            When None (default) the English ``model_type`` path is used,
            UNCHANGED.

    Returns:
        Corpus-level F1 as single float (0-1). Returns 0.0 for empty input
        (consistent with the other metrics; avoids a NaN from an empty tensor
        ``.mean()``).
    """
    try:
        from bert_score import score as bert_score_fn
    except ImportError:
        raise ImportError(
            "bert-score required: pip install visual-language-toolkit[metrics-neural]"
        )

    if not predictions:
        return 0.0

    # bert_score.score accepts EITHER lang (auto-selects a per-language model)
    # OR model_type, not both. Forward lang when set; otherwise keep the English
    # model_type path exactly as before.
    if lang is not None:
        P, R, F1 = bert_score_fn(
            predictions,
            references,
            lang=lang,
            batch_size=batch_size,
            verbose=False,
        )
    else:
        P, R, F1 = bert_score_fn(
            predictions,
            references,
            model_type=model_type,
            batch_size=batch_size,
            verbose=False,
        )
    return float(F1.mean().item())


def _compute_bleu(
    predictions: list[str],
    references: list[str],
    tokenize: str | None = None,
    lang: str = "en",
) -> dict[str, float]:
    """Compute cumulative BLEU-n scores for n=1..4.

    Every ``bleuN`` value is the cumulative BLEU-N score (geometric mean of the
    modified 1..N-gram precisions, with brevity penalty) as conventionally
    reported in SLT papers -- NOT raw per-order n-gram precision. This keeps all
    four keys the same kind of quantity; previously ``bleu1..bleu3`` held raw
    precisions while only ``bleu4`` was cumulative.

    Args:
        predictions: Model outputs
        references: Ground truth
        tokenize: Explicit sacrebleu tokenizer name. Overrides ``lang``.
        lang: Language code selecting the default tokenizer (see ``bleu_score``).
            ``"en"`` keeps the historical ``13a`` tokenizer so values are
            UNCHANGED. Empty input returns ``{"bleuN": 0.0}`` (consistent with
            the other metrics) instead of letting sacrebleu raise.
    """
    try:
        from sacrebleu.metrics import BLEU
    except ImportError:
        raise ImportError("sacrebleu required: pip install visual-language-toolkit[metrics]")

    if not predictions:
        return {f"bleu{n}": 0.0 for n in range(1, 5)}

    tok = _resolve_bleu_tokenize(tokenize, lang)

    # SacreBLEU expects references as list of reference documents.
    # Each document is a list of all references for each sentence position.
    # For single reference per sentence: [references] where references = [ref1, ref2, ...]
    lowered_preds = [p.lower() for p in predictions]
    lowered_refs = [[r.lower() for r in references]]

    results = {}
    for n in range(1, 5):
        # max_ngram_order=n yields cumulative BLEU-n (BP-adjusted) for each order.
        bleu = BLEU(max_ngram_order=n, smooth_method="exp", smooth_value=0.0, tokenize=tok)
        # Clamp removes the float-epsilon overshoot (>100) sacrebleu can emit on
        # a perfect match (e.g. identical Chinese sentence scoring 100.0000...4).
        results[f"bleu{n}"] = min(bleu.corpus_score(lowered_preds, lowered_refs).score, 100.0)

    return results


def wer(
    predictions: list[str],
    references: list[str],
    lang: str = "en",
    char_level: bool | None = None,
) -> float:
    """
    Compute Word Error Rate.

    Args:
        predictions: Model outputs
        references: Ground truth
        lang: Language code. Selects the ``char_level`` default: CJK/Thai
            languages (``zh``/``ja``/``ko``/``th``) tokenize by character;
            all others (including English) tokenize by whitespace word.
        char_level: When True, each string is tokenized into characters
            (whitespace stripped) before the edit distance; when False, into
            lowercased whitespace-separated words (the historical English
            behaviour, UNCHANGED). When None it is derived from ``lang``.

    Returns:
        WER as ``sum(edits) / sum(reference tokens)``. This is >= 0 and can
        exceed 1.0 (e.g. when a prediction is much longer than its reference,
        so insertions outnumber the reference tokens). Lower is better.
    """
    if char_level is None:
        char_level = lang in _CJK_LANGS

    total_words = 0
    total_errors = 0

    for pred, ref in zip(predictions, references):
        if char_level:
            # Character-level: meaningful unit for non-space-delimited scripts.
            # Strip whitespace so spacing differences are not counted as edits.
            pred_words = list(pred.replace(" ", ""))
            ref_words = list(ref.replace(" ", ""))
        else:
            pred_words = pred.lower().split()
            ref_words = ref.lower().split()

        # Simple Levenshtein distance
        errors = _levenshtein_distance(pred_words, ref_words)
        total_errors += errors
        total_words += len(ref_words)

    return total_errors / max(total_words, 1)


def _levenshtein_distance(s1: list[str], s2: list[str]) -> int:
    """Compute Levenshtein distance between two sequences."""
    if len(s1) < len(s2):
        return _levenshtein_distance(s2, s1)

    if len(s2) == 0:
        return len(s1)

    previous_row: list[int] = list(range(len(s2) + 1))
    for i, c1 in enumerate(s1):
        current_row = [i + 1]
        for j, c2 in enumerate(s2):
            insertions = previous_row[j + 1] + 1
            deletions = current_row[j] + 1
            substitutions = previous_row[j] + (c1 != c2)
            current_row.append(min(insertions, deletions, substitutions))
        previous_row = current_row

    return previous_row[-1]
