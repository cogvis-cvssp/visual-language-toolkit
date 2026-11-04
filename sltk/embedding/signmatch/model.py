"""The SignMatch model, built on SLTK's vendored Hiera.

SignMatch uses a Hiera-B backbone initialised from SignRep's weights and then
trained further (so its vectors are not SignRep's), with one architecture change: the patch embedding reads 32-frame windows (kernel
``(5, 7, 7)``, stride ``(4, 4, 4)``) instead of 16. Two heads share the 512-d
space:

* the **clip head** (``backbone.fc``) gives one vector per continuous window;
* the **dictionary head** (``projection_dict``, an LSTM or BiLSTM) reads all of a
  dictionary clip's windows and gives one vector per clip.

Module names follow the SignMatch repository, so its weights files load strictly
without remapping.
"""

from __future__ import annotations

import logging
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_sequence

from sltk.embedding.signmatch.config import EMBED_DIM, FEATURE_DIM

logger = logging.getLogger(__name__)


class HieraEncoder(nn.Module):
    """Hiera-B with the 32-frame patch embedding; windows -> ``(N, 768)``."""

    def __init__(self):
        super().__init__()
        from sltk.embedding.signrep_models.backbones.hiera_nodec_mae import (
            mae_hiera_base_16x224,
        )

        self.backbone = mae_hiera_base_16x224(num_classes=400, pretrained=False)
        self.backbone.patch_embed.proj = nn.Conv3d(
            3, 96, kernel_size=(5, 7, 7), stride=(4, 4, 4), padding=(2, 3, 3)
        )

    def forward(self, windows):
        # The unmasked path: the same mean-pooled latent as mask_ratio=0.0, minus
        # the per-stage intermediates.
        return self.backbone(windows, mask_ratio=0.0, eval=True)


class ClipEncoder(nn.Module):
    """The backbone plus the clip head that projects a window into the shared space."""

    def __init__(self):
        super().__init__()
        self.backbone = HieraEncoder()
        self.fc = nn.Sequential(nn.Dropout(0.0), nn.Linear(FEATURE_DIM, EMBED_DIM))

    def forward(self, windows):
        return self.backbone(windows)


class ProjectionDict(nn.Module):
    """BiLSTM dictionary head (the released ``signmatch_rgb_v1`` weights)."""

    def __init__(self, hidden_size=512, num_layers=2, dropout=0.1):
        super().__init__()
        self.lin = nn.Linear(FEATURE_DIM, hidden_size)
        self.projection_dict = nn.LSTM(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
            bidirectional=True,
            batch_first=True,
        )
        self.proj = nn.Linear(2 * hidden_size, EMBED_DIM)

    def forward(self, features, lengths):
        sequences = torch.split(self.lin(features), lengths.tolist())
        packed = pack_sequence(sequences, enforce_sorted=False)
        _, (h_n, _) = self.projection_dict(packed)
        last_layer = torch.cat((h_n[-2], h_n[-1]), dim=1)
        return F.normalize(self.proj(last_layer), dim=-1)


class LSTMProjectionDict(nn.Module):
    """Unidirectional LSTM dictionary head."""

    def __init__(self, hidden_size=EMBED_DIM, num_layers=2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=FEATURE_DIM,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=0.0,
            bidirectional=False,
            batch_first=True,
        )

    def forward(self, features, lengths):
        sequences = torch.split(features, lengths.tolist())
        packed = pack_sequence(sequences, enforce_sorted=False)
        _, (h_n, _) = self.lstm(packed)
        return F.normalize(h_n[-1], dim=-1)


DICTIONARY_HEADS = {"bilstm": ProjectionDict, "lstm": LSTMProjectionDict}


def dictionary_head_of(state_dict) -> str:
    """Which dictionary head a weights file holds."""
    if any(key.startswith("projection_dict.lin.") for key in state_dict):
        return "bilstm"
    return "lstm"


class SignMatchModel(nn.Module):
    """SignMatch inference model: backbone, clip head and dictionary head.

    Args:
        dictionary_head: ``"bilstm"`` or ``"lstm"``.
        batch_size: Windows per backbone pass.
    """

    def __init__(self, dictionary_head: str = "bilstm", batch_size: int = 16):
        super().__init__()
        if dictionary_head not in DICTIONARY_HEADS:
            raise ValueError(
                f"dictionary_head {dictionary_head!r}: expected one of {sorted(DICTIONARY_HEADS)}"
            )
        self.batch_size = batch_size
        self.backbone = ClipEncoder()
        self.projection_dict = DICTIONARY_HEADS[dictionary_head]()

    @torch.no_grad()
    def encode(self, windows):
        """``(N, 3, 32, 224, 224)`` windows -> ``(N, 768)`` backbone features."""
        return torch.cat([self.backbone(chunk) for chunk in windows.split(self.batch_size)])

    @torch.no_grad()
    def embed_clips(self, features):
        """Backbone features -> ``(N, 512)`` L2-normalised window embeddings."""
        return F.normalize(self.backbone.fc(features.float()), dim=-1)

    @torch.no_grad()
    def embed_dictionary(self, features, lengths):
        """Every clip's backbone features, concatenated -> ``(len(lengths), 512)``."""
        return self.projection_dict(features.float(), lengths)


def load_signmatch(checkpoint_path: str | Path, device, batch_size: int = 16) -> SignMatchModel:
    """Load a SignMatch weights file (bare, or under ``model``) strictly.

    Training checkpoints are not weights files: export them first with the
    SignMatch repository's ``scripts/export_weights.py``.
    """
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    state = state.get("model", state)
    head = dictionary_head_of(state)
    model = SignMatchModel(dictionary_head=head, batch_size=batch_size)
    model.load_state_dict(state, strict=True)
    logger.info("SignMatch loaded from %s (%s dictionary head)", checkpoint_path, head)
    return model.to(device).eval()
