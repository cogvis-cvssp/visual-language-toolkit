# Modified for VLT from SignSparK BT @ 8dd7cdf (Apache-2.0, see NOTICE.md): unused code removed; additions marked "VLT:".
"""The sign language transformer and its decoding utilities."""
from .model import SignModel, build_model

__all__ = ["SignModel", "build_model"]
