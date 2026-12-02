"""Backend-independent spotting primitives.

The result dataclasses, pooling registries, and helper functions used by *any*
spotter — independent of the embedding model. Kept torch-free at module scope
(torch is imported lazily inside the one pooling fn that needs it) so the
registry / ``list_spotters`` stay importable without torch.
"""

from __future__ import annotations

import json
import logging
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from vlt.exceptions import FormatError
from vlt.segmentation.segments_json import _frame_offset

if TYPE_CHECKING:  # pragma: no cover - typing only
    import torch

logger = logging.getLogger(__name__)

# Canonical sliding-window length (frames). Backends may expose their own via
# BaseVideoEmbedder.segment_length; this is the default recorded in saved metadata.
SEGMENT_LENGTH = 16
FEATURE_DIM = 768
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


# ---------------------------------------------------------------------------
# Result dataclasses
# ---------------------------------------------------------------------------


@dataclass
class DictionaryResult:
    """Result of dictionary feature extraction for a single video."""

    feature: np.ndarray  # (D,) pooled feature vector
    all_features: np.ndarray  # (N_windows, D) all window features
    active_probs: np.ndarray  # (N_windows,) activity probabilities
    frame_indices: np.ndarray  # (N_windows,) start frame per window
    fps: float
    total_frames: int
    pooling_method: str
    source_path: str
    segment_length: int = SEGMENT_LENGTH
    embedder: str = ""

    def save_npz(self, path: str | Path):
        """Save in backward-compatible .npz format."""
        np.savez(
            str(path),
            features=self.all_features,
            best_feature=self.feature,
            best_latent=self.feature,
            active_probs=self.active_probs,
            frame_indices=self.frame_indices,
            fps=np.float32(self.fps),
            total_frames=np.int32(self.total_frames),
            segment_length=np.int32(self.segment_length),
            mode="dictionary",
            pooling_method=self.pooling_method,
            embedder=self.embedder,
        )


@dataclass
class ContinuousResult:
    """Result of continuous feature extraction for a single video."""

    features: np.ndarray  # (N_windows, D) L2-normalized
    active_probs: np.ndarray  # (N_windows,)
    frame_indices: np.ndarray  # (N_windows,)
    fps: float
    total_frames: int
    stride: int
    segment_length: int = SEGMENT_LENGTH
    embedder: str = ""

    def save_npz(self, path: str | Path):
        """Save in backward-compatible .npz format."""
        np.savez(
            str(path),
            features=self.features,
            latents=self.features,
            active_probs=self.active_probs,
            frame_indices=self.frame_indices,
            fps=np.float32(self.fps),
            total_frames=np.int32(self.total_frames),
            stride=np.int32(self.stride),
            segment_length=np.int32(self.segment_length),
            mode="continuous",
            embedder=self.embedder,
        )


@dataclass
class DictionaryIndex:
    """A loaded dictionary ready for retrieval."""

    features: torch.Tensor  # (N_dict, D) L2-normalized
    glosses: list[str]
    filenames: list[str]
    source_dirs: list[str]
    file_paths: list[str]

    def to(self, device):
        self.features = self.features.to(device)
        return self

    def __len__(self):
        return len(self.glosses)


@dataclass
class SegmentMatch:
    """Top-K matches for a single segment."""

    segment_id: int
    video_id: str
    start_frame: int
    end_frame: int
    start_ms: int
    end_ms: int
    start_timestamp: str
    end_timestamp: str
    num_windows: int
    top_glosses: list[dict]

    def to_dict(self):
        return {
            "video_id": self.video_id,
            "segment_id": self.segment_id,
            "start_frame": self.start_frame,
            "end_frame": self.end_frame,
            "start_ms": self.start_ms,
            "end_ms": self.end_ms,
            "start_timestamp": self.start_timestamp,
            "end_timestamp": self.end_timestamp,
            "num_windows": self.num_windows,
            "top_glosses": self.top_glosses,
        }


@dataclass
class SpottingResult:
    """Complete spotting results."""

    segments: list[SegmentMatch]
    metadata: dict[str, Any]

    def save_json(self, path: str | Path):
        """Save results to JSON."""
        output = {
            "metadata": self.metadata,
            "segments": [s.to_dict() for s in self.segments],
        }
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(output, f, indent=2)

    def to_dict(self):
        return {
            "metadata": self.metadata,
            "segments": [s.to_dict() for s in self.segments],
        }

    def save_eaf(
        self,
        path: str | Path,
        media_path: str | Path | None = None,
    ) -> Path:
        """Save spotting results as an ELAN EAF file (Rank-1..K + Score-1..K tiers)."""
        from vlt.io.elan import write_spotting_eaf

        top_k = self.metadata.get("top_k", 0)
        if self.segments and self.segments[0].top_glosses:
            top_k = len(self.segments[0].top_glosses)

        return write_spotting_eaf(
            path,
            self.segments,
            top_k=top_k,
            media_path=media_path,
        )


# ---------------------------------------------------------------------------
# Dictionary pooling strategies (pool a clip's windows into one vector)
# ---------------------------------------------------------------------------


def pool_middle(features, active_probs=None, **kwargs):
    """Take the feature from the center window."""
    mid_idx = len(features) // 2
    return features[mid_idx]


def pool_max(features, active_probs=None, **kwargs):
    """Element-wise max across all windows."""
    return features.max(dim=0).values


def pool_mean(features, active_probs=None, **kwargs):
    """Simple average across all windows."""
    return features.mean(dim=0)


POOLING_METHODS = {
    "middle": pool_middle,
    "max_pool": pool_max,
    "mean_pool": pool_mean,
}


# ---------------------------------------------------------------------------
# Segment pooling strategies (pool per-window similarities into one score)
# ---------------------------------------------------------------------------


def segment_pool_max(sims):
    """Max similarity across windows per dictionary entry."""
    return sims.max(dim=0).values


def segment_pool_mean(sims):
    """Mean similarity across windows per dictionary entry."""
    return sims.mean(dim=0)


def segment_pool_softmax(sims, temperature=0.1):
    """Softmax-weighted similarity across windows."""
    import torch

    weights = torch.softmax(sims / temperature, dim=0)
    return (sims * weights).sum(dim=0)


SEGMENT_POOLING = {
    "max": segment_pool_max,
    "mean": segment_pool_mean,
    "softmax_weighted": segment_pool_softmax,
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def parse_gloss_name(filename_stem):
    """Strip numeric ID suffix: ADDRESS2-5675 -> ADDRESS2."""
    match = re.match(r"^(.+)-\d+$", filename_stem)
    return match.group(1) if match else filename_stem


def find_overlapping_windows(frame_indices, segment_length, seg_start, seg_end):
    """Find window indices overlapping the inclusive segment [seg_start, seg_end].

    Windows are [start, start + segment_length). seg_end is inclusive, so a
    window touching only the final frame (start == seg_end) still overlaps.
    Vectorized.
    """
    starts = frame_indices
    ends = starts + segment_length
    mask = (starts <= seg_end) & (ends > seg_start)
    return np.where(mask)[0]


def frame_to_ms(frame_idx, fps):
    """Convert frame index to milliseconds."""
    return int(round(frame_idx / fps * 1000))


def load_segments(json_path):
    """Load segments JSON grouped by original_video_id.

    Accepts three formats produced by different parts of the pipeline:

    1. **Flat list** — ``[{"original_video_id": "...", "segment_id": 0,
       "start_frame": ..., "end_frame": ...}, ...]`` (spotting/batch format).
    2. **Per-video dict with metadata** — ``{"<video_stem>": {"fps": ...,
       "segments": [{"start_frame": ..., "end_frame": ...}, ...]}}`` (the
       output of a segmenter's ``run_h5`` saved as JSON).
    3. **Per-video dict of lists** — ``{"<video_stem>": [{"start_frame": ...,
       "end_frame": ...}, ...]}`` (the simpler dict variant).

    Missing ``segment_id`` is auto-assigned by position; missing
    ``original_video_id`` is filled from the dict key.
    """
    with open(json_path) as f:
        raw = json.load(f)

    video_segments = defaultdict(list)

    if isinstance(raw, list):
        for seg in raw:
            video_segments[seg["original_video_id"]].append(seg)
    elif isinstance(raw, dict):
        for video_id, entry in raw.items():
            if isinstance(entry, dict) and "segments" in entry:
                segs = entry["segments"]
            elif isinstance(entry, list):
                segs = entry
            else:
                raise FormatError(
                    f"Unsupported segments JSON shape for video {video_id!r}: "
                    f"expected list or dict with 'segments' key, got {type(entry).__name__}"
                )
            # Frames count from the first segmented frame; ``vlt segment --start``
            # records where that was, so shift them into the whole video.
            offset = (
                _frame_offset(entry, segs, float(entry["fps"]) if entry.get("fps") else None)
                if isinstance(entry, dict)
                else 0
            )
            for i, seg in enumerate(segs):
                seg = {**seg, "original_video_id": video_id, "segment_id": seg.get("segment_id", i)}
                if offset:
                    seg["start_frame"] = int(seg["start_frame"]) + offset
                    seg["end_frame"] = int(seg["end_frame"]) + offset
                video_segments[video_id].append(seg)
    else:
        raise FormatError(f"Unsupported segments JSON root type: {type(raw).__name__}")

    for vid in video_segments:
        video_segments[vid].sort(key=lambda s: s["segment_id"])

    return video_segments


def segments_for_video(segments_json, video_path):
    """The segments of ``video_path`` from a segments JSON.

    Picks the entry keyed by the video's stem; a JSON without one is taken to
    describe this video alone, and all its segments are returned.
    """
    all_video_segments = load_segments(segments_json)
    video_stem = Path(video_path).stem
    if video_stem in all_video_segments:
        return all_video_segments[video_stem]
    return [seg for segs in all_video_segments.values() for seg in segs]


def locate_entries(scores, window_starts, top_k, per_entry=1, gap=32, floor=-1.0):
    """Greedily pick the best ``(window, entry, score)`` triples from a score matrix.

    The search behind :meth:`~vlt.embedding.signmatch.SignMatcher.find`, ported
    from SignMatch: walk the highest window-to-entry scores in order, keeping at
    most ``per_entry`` hits per dictionary entry, and never two hits of one entry
    whose windows start fewer than ``gap`` frames apart.

    Args:
        scores: ``(N_windows, N_entries)`` similarity tensor.
        window_starts: Start frame of each window, ``(N_windows,)``.
        top_k: Most hits to return.
        per_entry: Most hits per dictionary entry.
        gap: Minimum frames between the starts of two hits of one entry.
        floor: Stop once scores drop below this.

    Returns:
        A list of ``(window_index, entry_index, score)``, best first.
    """
    import torch

    if top_k <= 0:
        return []
    flat = scores.flatten()
    num_entries = scores.shape[1]
    # Only the best scores can be chosen, so start with a slice of them. If the
    # per-entry and gap rules skip the whole slice (a few entries dominating many
    # neighbouring windows), widen it until top_k hits are found or the scores run out.
    depth = min(flat.numel(), max(top_k * 200, 10_000))
    while True:
        values, order = torch.topk(flat, depth)
        chosen: list[tuple[int, int, float]] = []
        counts: dict[int, int] = {}
        finished = False
        for score, k in zip(values.tolist(), order.tolist()):
            if score < floor:
                finished = True
                break
            window, entry = divmod(k, num_entries)
            if counts.get(entry, 0) >= per_entry:
                continue
            if any(
                taken_entry == entry and abs(window_starts[window] - window_starts[taken]) < gap
                for taken, taken_entry, _ in chosen
            ):
                continue
            chosen.append((window, entry, score))
            counts[entry] = counts.get(entry, 0) + 1
            if len(chosen) == top_k:
                finished = True
                break
        if finished or depth == flat.numel():
            return chosen
        depth = min(flat.numel(), depth * 4)
