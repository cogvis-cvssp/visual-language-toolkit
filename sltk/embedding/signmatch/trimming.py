"""Trim a dictionary clip to its signing with SignRep's activity head.

SignMatch's dictionary branch was trained on clips cut to the signing, using the
rule its ``prepare_aslcitizen.py`` applies: score every 16-frame window at
stride 1, spread each score over its frames, and keep the first to last frame
whose mean score passes 0.5.

The score is SignMatch's, kept as is so trimmed clips match the paper's: the
larger of the two activity logits (bf16, 4 windows per batch on CUDA), not the
softmax probability of "active" that :class:`SignRepVideoEmbedder` reports.
"""

from __future__ import annotations

import torch

ACTIVE_WINDOW = 16
ACTIVE_THRESHOLD = 0.5
# bf16 scores shift with the batch size, enough to move a span edge: 4 reproduces
# SignMatch's trimmed clips.
ACTIVE_BATCH = 4


def kept_span(window_scores, num_frames: int) -> tuple[int, int]:
    """``(first, last)`` frame to keep, inclusive, from one score per stride-1 window."""
    total = torch.zeros(num_frames)
    count = torch.zeros(num_frames)
    for start, score in enumerate(window_scores):
        total[start : start + ACTIVE_WINDOW] += score
        count[start : start + ACTIVE_WINDOW] += 1
    active = torch.nonzero(total / count > ACTIVE_THRESHOLD).flatten()
    if len(active) == 0:
        return 0, num_frames - 1
    return int(active[0]), int(active[-1])


@torch.no_grad()
def window_scores(signrep_model, frames: torch.Tensor, device) -> torch.Tensor:
    """One activity score per 16-frame window of ``(T, 3, 224, 224)`` frames."""
    if len(frames) < ACTIVE_WINDOW:
        return torch.empty(0)
    device = torch.device(device)
    windows = frames.unfold(0, ACTIVE_WINDOW, 1).permute(0, 1, 4, 2, 3)
    autocast = torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")
    scores = []
    with autocast:
        for batch in windows.split(ACTIVE_BATCH):
            logits = signrep_model.inference_forward(
                batch.contiguous().to(device), need_active=True
            )["cls_active"]
            scores.append(logits.max(dim=-1).values.float().cpu())
    return torch.cat(scores)


def active_span(signrep_embedder, frames: torch.Tensor) -> tuple[int, int]:
    """The signing span of a clip, ``(first, last)`` inclusive.

    Args:
        signrep_embedder: A loaded :class:`~sltk.embedding.pipeline.SignRepVideoEmbedder`
            whose checkpoint has a trained activity head.
        frames: The whole clip, ``(T, 3, 224, 224)`` model input.
    """
    if not signrep_embedder.supports_active_probs:
        raise RuntimeError(
            "Trimming needs a SignRep checkpoint with a trained activity head, and this "
            "one has none. Set trim_checkpoint to ckpt.pt from the SignRep v0.0.1 release."
        )
    scores = window_scores(signrep_embedder.model, frames, signrep_embedder.device)
    return kept_span(scores, len(frames))
