"""
Bundled SignSegmentor model for sign language video segmentation.

This is a bundled version of the SignSegmentor repository for use within VLTK.
The original repository can be found at: https://github.com/your-repo/SignSegmentor

Bundled components:
- Transformer-based encoder model for frame-level sign segmentation
- HaMeR + angle feature processing
- Prediction post-processing

Usage:
    # For inference (recommended):
    from vltk.segmentation._signsegmentor.inference import SignSegmentorInference
    model = SignSegmentorInference.from_checkpoint("/path/to/checkpoint.ckpt")
    predictions = model.inference_hamer(angles, hamer_features)

    # For training:
    from vltk.segmentation._signsegmentor.models import Transformer_Encoder
"""

from vltk.segmentation._signsegmentor.inference import SignSegmentorInference
from vltk.segmentation._signsegmentor.constants import OUT_SIGN_TOKEN, IN_SIGN_TOKEN, BEGIN_TOKEN

# Lazy import for training model (requires full dependencies)
def get_training_model():
    from vltk.segmentation._signsegmentor.models import Transformer_Encoder
    return Transformer_Encoder

__all__ = [
    "SignSegmentorInference",
    "get_training_model",
    "OUT_SIGN_TOKEN",
    "IN_SIGN_TOKEN",
    "BEGIN_TOKEN",
]
