"""SignMatch: match dictionary signs to continuous sign language video.

SignMatch (Wong et al., BMVC 2026) embeds isolated dictionary clips and windows
of continuous signing into one 512-d space, so a dictionary sign can be ranked
against a clip, a segment, or every window of a video. Its Hiera-B backbone
started from SignRep's weights, with a 32-frame patch embedding, and was trained
further, so its vectors are not comparable with SignRep's.

Licence: the SignMatch Non-Commercial License, in ``LICENSE`` next to this file.

The quickest way in is :class:`SignMatcher`:

    from sltk.embedding.signmatch import SignMatcher

    matcher = SignMatcher.from_videos(["dictionary/"])
    matcher.lookup("clip.mp4", k=5)                          # -> [GlossMatch]
    matcher.find("signing.mp4", glosses=["HOUSE"])           # -> [SignHit]
    matcher.gloss_segments("signing.mp4", "segments.json")   # -> SpottingResult

The backends are also registered as ``get_embedder("signmatch")`` and
``get_spotter("signmatch")``.
"""

from sltk.embedding.signmatch.config import SignMatchConfig

__all__ = [
    "SignMatchConfig",
    "SignMatcher",
    "GlossMatch",
    "SignHit",
    "SignMatchVideoEmbedder",
    "SignMatchSpotter",
]


def __getattr__(name):
    """Lazily import torch-dependent symbols so the package stays torch-free."""
    if name in ("GlossMatch", "SignHit", "SignMatcher"):
        from sltk.embedding.signmatch.matcher import GlossMatch, SignHit, SignMatcher

        return locals()[name]
    if name in ("SignMatchSpotter", "SignMatchVideoEmbedder"):
        from sltk.embedding.signmatch.embedder import SignMatchSpotter, SignMatchVideoEmbedder

        return locals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
