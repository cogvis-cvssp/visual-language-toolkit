"""Recompute the expected values of the back-translation scoring fixtures with public scorers.

The inputs (seeded random draws from small word lists, no dataset text) stay as they are in
tests/fixtures/{bt,slt_bt}_scoring_reference.json. BLEU and chrF come from sacrebleu's public
``corpus_score``, ROUGE-L from pycocoevalcap; every bootstrap draw re-scores its sentences.

Usage (--check compares instead of writing)::

    pip install "sacrebleu>=2.4" numpy && pip install --no-deps pycocoevalcap
    python scripts/make_bt_scoring_reference.py [--check]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from pycocoevalcap.rouge.rouge import Rouge
from sacrebleu.metrics import BLEU, CHRF

FIXTURES = Path(__file__).resolve().parent.parent / "tests" / "fixtures"


def per_character(texts: list[str]) -> list[str]:
    return [" ".join(t.replace("，", ",").replace("？", "?").replace(" ", "")) for t in texts]


def scores(hyps: list[str], refs: list[str], **bleu: str) -> dict[str, float]:
    out = {
        f"bleu{n}": BLEU(max_ngram_order=n, **bleu).corpus_score(hyps, [refs]).score
        for n in range(1, 5)
    }
    out["chrf"] = CHRF(word_order=0).corpus_score(hyps, [refs]).score
    rouge = [Rouge().calc_score([h], [r]) if h and r else 0.0 for h, r in zip(hyps, refs)]
    return out | {"rouge": 100 * float(np.mean(rouge))}


def format_ci(deltas: np.ndarray) -> str:
    """Point estimate (first entry) [95% CI of the draws], starred if it excludes 0."""
    low, high = np.percentile(deltas[1:], [2.5, 97.5])
    return f"{deltas[0]:+.2f} [{low:+.2f}, {high:+.2f}]{'*' if low > 0 or high < 0 else ''}"


def bootstrap(texts: list[dict], side_a: list[str], side_b: list[str]) -> str:
    """Per-language and macro ΔBLEU-4 of side A - side B (2000 draws)."""
    rng = np.random.default_rng(0)  # shared across languages, consumed in order
    deltas = []
    for sets in texts:

        def score(names: list[str], clips: np.ndarray) -> float:
            picked = [[[side[i] for i in clips] for side in sets[name]] for name in names]
            return float(np.mean([BLEU().corpus_score(h, [r]).score for h, r in picked]))

        num = len(sets[side_a[0]][0])
        draws = [np.arange(num)] + [rng.integers(0, num, num) for _ in range(2000)]
        deltas.append(np.array([score(side_a, d) - score(side_b, d) for d in draws]))
    return " | ".join(map(format_ci, deltas)) + f" | **{format_ci(np.mean(deltas, axis=0))}**"


def rescore_default(data: dict) -> None:
    texts = []
    for entry in data["languages"].values():
        prepare = per_character if entry["spoken"] == "Chinese" else list
        texts.append(
            {k: (prepare(s["hyps"]), prepare(s["refs"])) for k, s in entry["sets"].items()}
        )
        for name, pair in texts[-1].items():
            entry["sets"][name]["scores"] = scores(*pair)
    for case in data["bootstrap"]:
        case["expected"] = bootstrap(texts, case["a"], case["b"])


def rescore_slt(data: dict) -> None:
    for lang, entry in data.items():
        body, prepare = entry["models"]["body"], per_character if lang == "csl" else list
        for tag in ("rst", "ref"):
            pair = prepare(body[tag]), prepare(body["references"])
            values = scores(*pair, tokenize="none", smooth_method="none")
            body[f"scores_{tag}"] = {
                k.upper(): values[k] for k in ("bleu1", "bleu4", "chrf", "rouge")
            }


def rounded(text: str) -> dict:
    return json.loads(text, parse_float=lambda value: round(float(value), 9))


if __name__ == "__main__":
    differs = False
    for name, rescore in (("bt", rescore_default), ("slt_bt", rescore_slt)):
        path = FIXTURES / f"{name}_scoring_reference.json"
        old = path.read_text()
        data = json.loads(old)
        rescore(data)
        new = json.dumps(data, ensure_ascii=False, indent=0) + "\n"
        if "--check" not in sys.argv:
            path.write_text(new)
        elif rounded(old) != rounded(new):
            differs = True
            print(f"{path.name} DIFFERS")
    sys.exit(differs)
