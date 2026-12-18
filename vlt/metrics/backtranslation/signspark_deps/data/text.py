# coding: utf-8
# Modified for VLT from SignSparK BT @ 8dd7cdf (Apache-2.0, see NOTICE.md): new file; additions marked "VLT:".
"""Feature size and text normalisation, from signspark_bt/data/lmdb_dataset.py.

VLT: only these definitions are kept (copied, with the jieba install hint changed); the LMDB
dataset is not vendored.
"""
from __future__ import annotations

from typing import Callable, List

FEATURE_SIZE = 240


def build_tokenizer(level: str = "word", tokenizer: str = "whitespace") -> Callable[[str], List[str]]:
    """Return a text tokenizer. jieba is needed for Chinese."""
    if level == "char":
        return list

    if tokenizer == "jieba":
        try:
            import jieba
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ImportError(
                # VLT: point at VLT's extra, not signspark-bt's
                "tokenizer: jieba is needed for Chinese -- pip install 'visual-language-toolkit[production-eval]'"
            ) from exc
        return lambda text: [t for t in jieba.cut(text) if t.strip()]

    if tokenizer != "whitespace":
        raise ValueError(f"Unknown tokenizer: {tokenizer!r}")
    return str.split


def normalize_text(
    text: str,
    tokenize_txt: Callable[[str], List[str]],
    txt_lowercase: bool = True,
    normalize_punctuation: bool = True,
) -> List[str]:
    """Turn a raw translation into the token list the model is trained on.

    `normalize_punctuation` detaches the sentence-final period: in Latin script
    it is glued to the last word, so whitespace tokenization would yield
    "world." as one token. Chinese needs none of this.
    """
    if normalize_punctuation:
        text = text.replace(".", "").replace(",", "") + " ."
    if txt_lowercase:
        text = text.lower()
    return tokenize_txt(text.strip())
