"""SignMatch configuration and constants.

Importable without torch (a test checks this); the model itself needs PyTorch.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

#: Frames per window. The inflated patch embedding (temporal stride 4) maps 32
#: frames to the same 8-step token grid SignRep gets from 16 (SignMatch's backbone
#: started from SignRep's weights but is trained further, so its vectors are not
#: SignRep's).
WINDOW = 32
#: Frames between consecutive windows, for both branches. The paper's retrieval
#: used a stride of 2 for continuous video; 16 is much faster for inference.
#: Dictionary windows should stay at 16.
STRIDE = 16
#: Dictionary clips keep every second frame, at most this many.
MAX_DICTIONARY_FRAMES = 80
#: The frame rate SignMatch was trained on.
FPS = 25.0

FEATURE_DIM = 768
EMBED_DIM = 512


@dataclass
class SignMatchConfig:
    """Configuration for the SignMatch embedder.

    Attributes:
        checkpoint_path: SignMatch weights file. ``None`` resolves
            ``signmatch_checkpoint`` (``SLTK_SIGNMATCH_CHECKPOINT``, the weights
            cache, then a download) when the model loads.
        device: Torch device, or ``"auto"``.
        frame_stride: Continuous video only: keep every n-th frame.
        batch_size: Windows per backbone pass.
        block_frames: Continuous video only: frames decoded at a time, so a long
            video streams instead of being held in memory.
        amp: Run the backbone under bf16 autocast on CUDA. Off by default:
            SignMatch's reported numbers are fp32.
        trim_dictionary: Trim each dictionary clip to its signing with SignRep's
            activity head before embedding, as SignMatch does for ASL-Citizen.
            Loads the SignRep model as well.
        trim_checkpoint: SignRep checkpoint for trimming. It needs a trained
            activity head, which SLTK's default SignRep checkpoint lacks: use
            ``ckpt.pt`` from the SignRep ``v0.0.1`` release.
    """

    checkpoint_path: str | Path | None = None
    device: str = "auto"
    frame_stride: int = 1
    batch_size: int = 16
    block_frames: int = 1024
    amp: bool = False
    trim_dictionary: bool = False
    trim_checkpoint: str | Path | None = None

    def __post_init__(self) -> None:
        from sltk.utils.device import resolve_device

        self.device = resolve_device(self.device)
