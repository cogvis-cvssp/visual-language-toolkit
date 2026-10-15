"""SignSeek: embed an isolated sign clip of 2D RTMPose whole-body keypoints.

Ported from `SignSeek <https://github.com/sobhanasasi/SignSeek>`_. A clip of RTMPose
COCO-WholeBody-133 keypoints (x, y, confidence) becomes a 128-d vector; L2-normalised vectors are compared by cosine similarity.

Example:
    from sltk.embedding import get_embedder

    embedder = get_embedder("signseek")        # needs SLTK_SIGNSEEK_DIR or hub weights
    vec = embedder.embed_poses(keypoints)      # (T, 133, 3) x, y, confidence -> (128,)

The package root is torch-free; the model symbols below are imported lazily.
"""

from sltk.embedding.signseek.preprocessing import (
    CONF_THRESHOLD,
    MAX_FRAMES,
    has_enough_body_points,
    preprocess_clip,
    sample_frames,
    split_keypoints,
)


def __getattr__(name):
    """Lazily import torch-dependent symbols so ``import sltk`` stays torch-free."""
    if name in ("SignSeekConfig", "SignSeekEncoder"):
        from sltk.embedding.signseek.model import SignSeekConfig, SignSeekEncoder

        return locals()[name]

    if name in ("SignSeekEmbedder", "SignSeekEmbedderConfig"):
        from sltk.embedding.signseek.embedder import SignSeekEmbedder, SignSeekEmbedderConfig

        return locals()[name]

    if name == "resolve_signseek_weights_dir":
        from sltk.embedding.signseek.weights import resolve_signseek_weights_dir

        return resolve_signseek_weights_dir

    if name in (
        "SignRetriever",
        "GlossMatch",
        "SegmentGlosses",
        "VideoGlosses",
        "rank_glosses",
        "entries_for_file",
        "build_dictionary",
        "load_dictionary_store",
        "find_pose_files",
    ):
        from sltk.embedding.signseek import retrieval

        return getattr(retrieval, name)

    if name == "PoseClips":
        from sltk.embedding.signseek.h5_loader import PoseClips

        return PoseClips

    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "CONF_THRESHOLD",
    "MAX_FRAMES",
    "has_enough_body_points",
    "preprocess_clip",
    "sample_frames",
    "split_keypoints",
    # H5 adapter (lazy; numpy + h5py only)
    "PoseClips",
    "SignSeekEmbedder",
    "SignSeekEmbedderConfig",
    "resolve_signseek_weights_dir",
    # Dictionary + ranking (lazy; numpy + h5py only)
    "SignRetriever",
    "GlossMatch",
    "SegmentGlosses",
    "VideoGlosses",
    "rank_glosses",
    "entries_for_file",
    "build_dictionary",
    "load_dictionary_store",
    "find_pose_files",
    # Lazy (pull torch)
    "SignSeekConfig",
    "SignSeekEncoder",
]
