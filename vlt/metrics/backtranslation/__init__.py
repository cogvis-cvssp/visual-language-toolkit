"""Back-translation (BT) evaluation: text scores in :mod:`.scoring`, the SignSparK SLT model in :mod:`.slt` (torch)."""

from vlt.metrics.backtranslation.scoring import (
    DEFAULT_BLEU,
    SLT_BLEU,
    BleuProtocol,
    BootstrapResult,
    bt_scores,
    macro_bootstrap,
    paired_bootstrap,
    sentence_bleu_stats,
)

__all__ = [
    "DEFAULT_BLEU",
    "SLT_BLEU",
    "BleuProtocol",
    "BootstrapResult",
    "bt_scores",
    "macro_bootstrap",
    "paired_bootstrap",
    "sentence_bleu_stats",
]
