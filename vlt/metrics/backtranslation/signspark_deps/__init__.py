# Modified for VLT from SignSparK BT @ 8dd7cdf (Apache-2.0, see NOTICE.md): unused code removed; additions marked "VLT:".
"""Vendored, modified inference subset of SignSparK BT (signspark_bt).

Apache-2.0: see NOTICE.md and LICENSES/Apache-2.0.txt (VLT's PolyForm licence does not apply here).

    from vlt.metrics.backtranslation.signspark_deps import make_back_translation_model, back_translate
"""
from .version import __version__

__all__ = ["__version__", "make_back_translation_model", "back_translate", "pad_features"]


def __getattr__(name):
    # Lazy so importing the package does not pull in torch.
    if name in ("make_back_translation_model", "back_translate"):
        from . import inference

        return getattr(inference, name)
    if name == "pad_features":  # VLT: public name for the batch padding used by the FID embedding
        from .inference import _pad_features

        return _pad_features
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
