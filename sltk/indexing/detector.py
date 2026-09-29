"""Inference API: sign segments in, index/lexical labels out.

Ported from the ``ipn`` package (index-model repo), plus two SLTK-specific
additions kept out of the original public surface:

* :func:`_full_fp32` also supports torch < 2.9 (the legacy
  ``allow_tf32`` flags), see its docstring.
* :meth:`IndexDetector.predict_segments` reads segments directly out of SLTK's
  per-video NLF/WiLoR H5 files via :mod:`sltk.indexing.h5_loader`.

The forward pass runs in full FP32 (TF32 off for its duration), so a segment
gets the same result alone or in a batch, on CPU or GPU (to ~1e-5).
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import torch

# Re-exported so sltk.indexing.registry.IndexDetectorSpec.resolve() can find
# both the detector and its config class in this module (see registry.py).
from sltk.indexing.base import IndexDetectorConfig
from sltk.indexing.graph import BODY_JOINTS, HAND_JOINTS
from sltk.indexing.model import IndexProposalNetwork
from sltk.indexing.preprocessing import preprocess_segment

if TYPE_CHECKING:  # pragma: no cover - typing only
    from sltk.data.core import Segment as SltkSegment

INDEX = "index"
LEXICAL = "lexical"

Segment = Sequence | Mapping  # (body, right, left) or {"body": ..., "right": ..., "left": ...}


@dataclass(frozen=True)
class IndexPrediction:
    label: str  # "index" or "lexical"
    probability: float  # p(index)
    threshold: float

    @property
    def is_index(self) -> bool:
        return self.label == INDEX


class IndexDetector:
    """Classifies gloss-level sign segments as index (pointing) or lexical.

    >>> detector = IndexDetector.from_pretrained("<hf-repo-id or local folder>")
    >>> detector.predict(body, right, left).label          # one segment
    >>> detector.predict_batch(segments, batch_size=64)     # many segments
    """

    def __init__(
        self,
        model: IndexProposalNetwork,
        device: str | torch.device | None = None,
        threshold: float | None = None,
    ) -> None:
        self.device = (
            torch.device(device) if device is not None else next(model.parameters()).device
        )
        self.model = model.to(self.device).eval()
        self.threshold = float(model.config.threshold if threshold is None else threshold)

    @classmethod
    def from_pretrained(
        cls,
        name_or_path: str | Path,
        *,
        device: str | torch.device | None = None,
        threshold: float | None = None,
        revision: str | None = None,
        cache_dir: str | Path | None = None,
    ) -> IndexDetector:
        """Load from a local folder or Hub repo id. ``device`` defaults to CUDA
        if available, ``threshold`` to the value stored with the weights (0.5)."""
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        model = IndexProposalNetwork.from_pretrained(
            name_or_path, revision=revision, cache_dir=cache_dir, map_location=device
        )
        return cls(model, device=device, threshold=threshold)

    @property
    def trained_on(self) -> str:
        """Training corpus of the loaded weights."""
        return self.model.config.trained_on

    def predict(self, body, right, left, threshold: float | None = None) -> IndexPrediction:
        """Label one segment: body (T, 55, 3) SMPL-X joints3d, right/left
        (T, 21, 3) WiLoR keypoints (numpy or torch)."""
        return self._label(self.predict_proba(body, right, left), threshold)

    def predict_proba(self, body, right, left) -> float:
        """Index probability of one segment."""
        return self.predict_proba_batch([(body, right, left)])[0]

    def predict_batch(
        self, segments: Iterable[Segment], batch_size: int = 1, threshold: float | None = None
    ) -> list[IndexPrediction]:
        """Label many segments (tuples or dicts, list or generator), in input order."""
        return [self._label(p, threshold) for p in self.predict_proba_batch(segments, batch_size)]

    def predict_proba_batch(self, segments: Iterable[Segment], batch_size: int = 1) -> list[float]:
        """Index probabilities of many segments, run ``batch_size`` at a time."""
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        probs: list[float] = []
        for chunk in _chunks((self.preprocess(*_unpack(s)) for s in segments), batch_size):
            probs.extend(self._forward(torch.stack(chunk)).tolist())
        return probs

    def preprocess(self, body, right, left) -> torch.Tensor:
        """Validate one segment and return its normalised ``(12, 50, 3)`` pose."""
        _validate(body, right, left)
        pose = preprocess_segment(body, right, left, num_frames=self.model.config.num_frames)
        if not torch.isfinite(pose).all():
            raise ValueError("Non-finite values after preprocessing; check the input keypoints.")
        return pose

    def predict_segments(
        self,
        nlf_h5: str | Path,
        wilor_h5: str | Path,
        segments: Iterable[tuple[int, int] | SltkSegment],
        *,
        person_id: int | None = None,
        batch_size: int = 1,
        threshold: float | None = None,
    ) -> list[IndexPrediction]:
        """Label segments read directly from SLTK's per-video H5 files.

        Args:
            nlf_h5: NLF body H5 path (``keypoints_3d`` in the SMPL-X 55-joint
                layout).
            wilor_h5: WiLoR hand H5 path (``keypoints_3d`` in the 21-point
                WiLoR/MANO layout, per-detection ``handedness``).
            segments: Each item is either an ``(start_frame, end_frame)`` tuple
                with an **inclusive** end (matching
                :func:`sltk.segmentation.postprocess.extract_segments` and the
                ``start_frame``/``end_frame`` fields of the JSON written by
                ``sltk segment``), or a :class:`sltk.data.core.Segment`
                (time in seconds; converted to an inclusive frame range using
                the NLF file's ``fps`` attribute).
            person_id: Forwarded to :func:`sltk.indexing.h5_loader.load_segment`
                to select a specific signer in a multi-person recording.
            batch_size: Forwarded to :meth:`predict_batch`.
            threshold: Forwarded to :meth:`predict_batch`.

        Returns:
            One :class:`IndexPrediction` per segment, in input order.
        """
        from sltk.indexing.h5_loader import load_segment, resolve_segment_frames

        frame_segments = resolve_segment_frames(segments, nlf_h5)
        triples = (
            load_segment(nlf_h5, wilor_h5, start, end, person_id=person_id)
            for start, end in frame_segments
        )
        return self.predict_batch(triples, batch_size=batch_size, threshold=threshold)

    @torch.no_grad()
    def _forward(self, poses: torch.Tensor) -> torch.Tensor:
        with _full_fp32():
            logits = self.model(poses.to(self.device))
        return torch.softmax(logits.float(), dim=-1)[:, self.model.config.index_class].cpu()

    def _label(self, p: float, threshold: float | None) -> IndexPrediction:
        t = self.threshold if threshold is None else float(threshold)
        return IndexPrediction(
            label=INDEX if p >= t else LEXICAL, probability=float(p), threshold=t
        )


def _validate(body, right, left) -> None:
    min_body = max(BODY_JOINTS) + 1
    for name, arr, joints in (
        ("body", body, None),
        ("right", right, HAND_JOINTS),
        ("left", left, HAND_JOINTS),
    ):
        s = tuple(arr.shape)
        if (
            len(s) != 3
            or s[0] < 1
            or s[2] != 3
            or (joints and s[1] != joints)
            or (not joints and s[1] < min_body)
        ):
            raise ValueError(f"{name}: expected shape (T, {joints or 55}, 3) with T >= 1, got {s}")
    if min(len(right), len(left)) < len(body):
        raise ValueError(
            f"hand streams ({len(right)}, {len(left)} frames) are shorter than the body stream "
            f"({len(body)} frames)"
        )


def _unpack(segment: Segment):
    if isinstance(segment, Mapping):
        return segment["body"], segment["right"], segment["left"]
    if len(segment) != 3:
        raise ValueError("A segment is (body, right, left) or a dict with those keys.")
    return segment


def _chunks(items: Iterable, size: int) -> Iterator[list]:
    chunk = []
    for item in items:
        chunk.append(item)
        if len(chunk) == size:
            yield chunk
            chunk = []
    if chunk:
        yield chunk


@contextmanager
def _full_fp32():
    """Disable TF32 for cuDNN and CUDA matmuls, restoring the caller's settings.

    Two code paths, chosen at call time:

    * **torch >= 2.9** (per-op ``fp32_precision`` API present): op-level
      ``"ieee"`` overrides any backend- or global-level TF32 setting for the
      three affected ops (cuda matmul, cudnn conv, cudnn rnn). The legacy
      ``allow_tf32`` flags are deliberately not touched here: torch 2.9
      deprecates them, and once a caller has used the new API, writing the
      legacy flags raises
      ``RuntimeError: ... mix of the legacy and new APIs`` -- reproducible even
      on CPU, since the check is unconditional.
    * **older torch** (no ``fp32_precision`` attribute): fall back to the
      legacy ``torch.backends.cuda.matmul.allow_tf32`` / ``cudnn.flags``.

    Either way the contract is the same: full FP32 during the call, the
    caller's settings restored after.
    """
    ops = (torch.backends.cuda.matmul, torch.backends.cudnn.conv, torch.backends.cudnn.rnn)
    if all(hasattr(op, "fp32_precision") for op in ops):
        saved = [op.fp32_precision for op in ops]
        try:
            for op in ops:
                op.fp32_precision = "ieee"
            yield
        finally:
            for op, precision in zip(ops, saved):
                op.fp32_precision = precision
        return

    saved_matmul = torch.backends.cuda.matmul.allow_tf32
    cudnn = torch.backends.cudnn
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        # cudnn.flags() resets every argument not passed (enabled defaults to False),
        # so pass the caller's current settings through and override only allow_tf32.
        with cudnn.flags(
            enabled=cudnn.enabled,
            benchmark=cudnn.benchmark,
            deterministic=cudnn.deterministic,
            allow_tf32=False,
        ):
            yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = saved_matmul


__all__ = ["IndexDetector", "IndexDetectorConfig", "IndexPrediction", "INDEX", "LEXICAL"]
