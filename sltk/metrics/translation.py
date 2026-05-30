"""
Translation metrics for sign language to text evaluation.

Supports BLEU, ROUGE, BLEURT, and other standard MT metrics.
"""

import numpy as np


def translation_metrics(
    predictions: list[str],
    references: list[str],
    metrics: list[str] | None = None,
) -> dict[str, float]:
    """
    Compute translation metrics.

    Args:
        predictions: Model outputs (translated text)
        references: Ground truth translations
        metrics: Which metrics to compute. Default: all available.
                 Options: 'bleu1', 'bleu2', 'bleu3', 'bleu4', 'rouge_l', 'bleurt'

    Returns:
        Dictionary of metric names to scores

    Example:
        >>> preds = ["hello world", "how are you"]
        >>> refs = ["hello there", "how are you doing"]
        >>> scores = translation_metrics(preds, refs)
        >>> print(f"BLEU-4: {scores['bleu4']:.2f}")
    """
    if len(predictions) != len(references):
        raise ValueError(
            f"Length mismatch: {len(predictions)} predictions vs {len(references)} references"
        )

    if metrics is None:
        metrics = ["bleu1", "bleu2", "bleu3", "bleu4", "rouge_l"]

    results = {}

    # BLEU scores
    bleu_metrics = [m for m in metrics if m.startswith("bleu")]
    if bleu_metrics:
        bleu_scores = _compute_bleu(predictions, references)
        for m in bleu_metrics:
            if m in bleu_scores:
                results[m] = bleu_scores[m]

    # ROUGE
    if "rouge_l" in metrics:
        results["rouge_l"] = rouge_score(predictions, references)

    # BLEURT
    if "bleurt" in metrics:
        results["bleurt"] = bleurt_score(predictions, references)

    # chrF / chrF++
    if "chrf" in metrics:
        results["chrf"] = chrf_score(predictions, references)

    # TER
    if "ter" in metrics:
        results["ter"] = ter_score(predictions, references)

    # METEOR
    if "meteor" in metrics:
        results["meteor"] = meteor_score(predictions, references)

    # BERTScore
    if "bertscore" in metrics:
        results["bertscore"] = bert_score_metric(predictions, references)

    return results


def bleu_score(
    predictions: list[str],
    references: list[str],
    n: int = 4,
    lowercase: bool = True,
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

    Returns:
        Cumulative BLEU-n score (0-100)
    """
    try:
        from sacrebleu.metrics import BLEU
    except ImportError:
        raise ImportError("sacrebleu required: pip install sltk[metrics]")

    if not 1 <= n <= 4:
        raise ValueError(f"Invalid n-gram order: {n}")

    if lowercase:
        predictions = [p.lower() for p in predictions]
        references = [r.lower() for r in references]

    # SacreBLEU expects references as list of reference documents
    # Each document is a list of all references for each sentence position
    # For single reference per sentence: [references] where references = [ref1, ref2, ...]
    # max_ngram_order=n yields cumulative BLEU-n (BP-adjusted) for each order.
    bleu = BLEU(max_ngram_order=n, smooth_method="exp", smooth_value=0.0)
    return bleu.corpus_score(predictions, [references]).score


def rouge_score(
    predictions: list[str],
    references: list[str],
    variant: str = "rougeL",
) -> float:
    """
    Compute ROUGE score.

    Args:
        predictions: Model outputs
        references: Ground truth
        variant: ROUGE variant ('rouge1', 'rouge2', 'rougeL')

    Returns:
        ROUGE F1 score (0-1). Returns 0.0 for empty input (consistent with
        ``wer``), avoiding a NaN from ``np.mean([])`` that would corrupt
        aggregated corpus scores.
    """
    try:
        from rouge_score import rouge_scorer
    except ImportError:
        raise ImportError("rouge-score required: pip install sltk[metrics]")

    if not predictions:
        return 0.0

    scorer = rouge_scorer.RougeScorer([variant], use_stemmer=True)

    scores = []
    for pred, ref in zip(predictions, references):
        score = scorer.score(ref, pred)
        scores.append(score[variant].fmeasure)

    return float(np.mean(scores))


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
        raise ImportError("bleurt-pytorch required: pip install sltk[metrics-neural]")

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


def chrf_score(
    predictions: list[str],
    references: list[str],
    char_order: int = 6,
    word_order: int = 2,
    beta: int = 2,
) -> float:
    """
    Compute chrF/chrF++ score.

    Args:
        predictions: Model outputs
        references: Ground truth
        char_order: Character n-gram order (default 6)
        word_order: Word n-gram order (0 for chrF, 2 for chrF++)
        beta: Recall weight (default 2)

    Returns:
        chrF score (0-100)
    """
    try:
        import sacrebleu
    except ImportError:
        raise ImportError("sacrebleu required: pip install sltk[metrics]")

    result = sacrebleu.corpus_chrf(
        predictions,
        [references],
        char_order=char_order,
        word_order=word_order,
        beta=beta,
    )
    return result.score


def ter_score(
    predictions: list[str],
    references: list[str],
    normalized: bool = False,
    case_sensitive: bool = False,
) -> float:
    """
    Compute Translation Edit Rate (TER).

    Args:
        predictions: Model outputs
        references: Ground truth
        normalized: Whether to apply normalization
        case_sensitive: Whether comparison is case-sensitive

    Returns:
        TER score (0-100, lower is better)
    """
    try:
        import sacrebleu
    except ImportError:
        raise ImportError("sacrebleu required: pip install sltk[metrics]")

    result = sacrebleu.corpus_ter(
        predictions,
        [references],
        normalized=normalized,
        case_sensitive=case_sensitive,
    )
    return result.score


def meteor_score(
    predictions: list[str],
    references: list[str],
) -> float:
    """
    Compute METEOR score (synonym-aware unigram matching).

    Args:
        predictions: Model outputs
        references: Ground truth

    Returns:
        METEOR score (0-1). Returns 0.0 for empty input (consistent with
        ``wer``), avoiding a NaN from ``np.mean([])``.
    """
    try:
        from nltk.translate.meteor_score import single_meteor_score
    except ImportError:
        raise ImportError("nltk required: pip install nltk")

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


def bert_score_metric(
    predictions: list[str],
    references: list[str],
    model_type: str = "microsoft/deberta-xlarge-mnli",
    batch_size: int = 64,
) -> float:
    """
    Compute BERTScore (contextual embedding similarity).

    Args:
        predictions: Model outputs
        references: Ground truth
        model_type: HuggingFace model checkpoint
        batch_size: Batch size for inference

    Returns:
        Corpus-level F1 as single float (0-1)
    """
    try:
        from bert_score import score as bert_score_fn
    except ImportError:
        raise ImportError("bert-score required: pip install sltk[metrics-neural]")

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
) -> dict[str, float]:
    """Compute cumulative BLEU-n scores for n=1..4.

    Every ``bleuN`` value is the cumulative BLEU-N score (geometric mean of the
    modified 1..N-gram precisions, with brevity penalty) as conventionally
    reported in SLT papers -- NOT raw per-order n-gram precision. This keeps all
    four keys the same kind of quantity; previously ``bleu1..bleu3`` held raw
    precisions while only ``bleu4`` was cumulative.
    """
    try:
        from sacrebleu.metrics import BLEU
    except ImportError:
        raise ImportError("sacrebleu required: pip install sltk[metrics]")

    # SacreBLEU expects references as list of reference documents.
    # Each document is a list of all references for each sentence position.
    # For single reference per sentence: [references] where references = [ref1, ref2, ...]
    lowered_preds = [p.lower() for p in predictions]
    lowered_refs = [[r.lower() for r in references]]

    results = {}
    for n in range(1, 5):
        # max_ngram_order=n yields cumulative BLEU-n (BP-adjusted) for each order.
        bleu = BLEU(max_ngram_order=n, smooth_method="exp", smooth_value=0.0)
        results[f"bleu{n}"] = bleu.corpus_score(lowered_preds, lowered_refs).score

    return results


def wer(predictions: list[str], references: list[str]) -> float:
    """
    Compute Word Error Rate.

    Args:
        predictions: Model outputs
        references: Ground truth

    Returns:
        WER score (0-1, lower is better)
    """
    total_words = 0
    total_errors = 0

    for pred, ref in zip(predictions, references):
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
