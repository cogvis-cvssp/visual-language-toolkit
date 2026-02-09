# coding: utf-8
"""
Inference-only model for sign segmentation.

This module provides a lightweight inference wrapper that doesn't require
the full training infrastructure of the original Transformer_Encoder.
"""

import pathlib

import torch
import torch.nn as nn
import numpy as np

from vltk.segmentation._signsegmentor.transformer.encoder import TransformerEncoder
from vltk.segmentation._signsegmentor.transformer.transformer_layers import PositionalEncoding
from vltk.segmentation._signsegmentor.constants import output_classes
from vltk.segmentation._signsegmentor.helpers import batch_data


class SignSegmentorInference(nn.Module):
    """
    Inference-only sign segmentation model.

    This is a lightweight version of Transformer_Encoder that only includes
    the components needed for inference, without training infrastructure.
    """

    def __init__(
        self,
        hidden_size: int = 512,
        ff_size: int = 1024,
        num_heads: int = 4,
        num_layers: int = 4,
        dropout: float = 0.2,
        input_size: int = 104,
        hamer_input_size: int = 288,
        adapter_size: int = 512,
    ):
        """
        Initialize inference model.

        Args:
            hidden_size: Transformer hidden dimension
            ff_size: Feed-forward layer size
            num_heads: Number of attention heads
            num_layers: Number of transformer layers
            dropout: Dropout rate
            input_size: Angle feature input size (default 104 for body+hands)
            hamer_input_size: HaMeR feature input size (default 288)
            adapter_size: Size of adapter layers (default 512)
        """
        super().__init__()

        self.input_size = input_size
        self.hamer_input_size = hamer_input_size
        self.adapter_size = adapter_size
        self.hidden_size = hidden_size

        # Build encoder — layer_norm="pre" is critical: all training configs use
        # pre-norm, and without it encoder.layer_norm is None so those checkpoint
        # weights are silently dropped, producing un-normalized output.
        self.encoder = TransformerEncoder(
            hidden_size=hidden_size,
            ff_size=ff_size,
            num_heads=num_heads,
            num_layers=num_layers,
            dropout=dropout,
            emb_dropout=dropout,
            layer_norm="pre",
        )

        # Input projection layers
        self.input_layer = nn.Sequential(
            nn.Linear(adapter_size * 2, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
        )

        self.pose_input_layer = nn.Sequential(
            nn.Linear(input_size, adapter_size),
            nn.ReLU(),
            nn.Linear(adapter_size, adapter_size),
            nn.ReLU(),
            nn.Linear(adapter_size, adapter_size),
            nn.ReLU(),
        )

        self.hamer_input_layer = nn.Sequential(
            nn.Linear(hamer_input_size, adapter_size),
            nn.ReLU(),
            nn.Linear(adapter_size, adapter_size),
            nn.ReLU(),
            nn.Linear(adapter_size, adapter_size),
            nn.ReLU(),
        )

        self.pe = PositionalEncoding(adapter_size)

        # Output layers
        self.sign_layer = nn.Linear(hidden_size, len(output_classes))
        self.sentence_layer = nn.Linear(hidden_size, len(output_classes))

    def forward(self, angles: torch.Tensor, hamer: torch.Tensor) -> tuple:
        """
        Forward pass combining angle and HaMeR features.

        Args:
            angles: Angle features (B, T, input_size)
            hamer: HaMeR features (B, T, hamer_input_size)

        Returns:
            Tuple of (sign_predictions, sentence_predictions)
        """
        # Project inputs
        x = self.pose_input_layer(angles)
        y = self.hamer_input_layer(hamer)

        # Concatenate and project
        concatenated = torch.cat((x, y), dim=-1)
        src = self.input_layer(concatenated)

        # Create mask
        src_length = torch.tensor([src.shape[1]] * src.shape[0], device=src.device)
        src_mask = torch.ones(
            (src.shape[0], src.shape[1], src.shape[1]),
            dtype=torch.bool,
            device=src.device,
        )

        # Encode
        encoder_output = self.encoder(src, src_length, src_mask)

        # Get predictions
        sign_pred = self.sign_layer(encoder_output)
        sentence_pred = self.sentence_layer(encoder_output)

        return sign_pred, sentence_pred

    def inference_hamer(
        self,
        angles: torch.Tensor,
        hamer_features: torch.Tensor,
        window_size: int = 50,
        subsample: int = 2,
        return_logits: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """
        Run inference on angle and HaMeR features.

        Args:
            angles: Angle features tensor (T, input_size)
            hamer_features: HaMeR features tensor (T, hamer_input_size)
            window_size: Processing window size
            subsample: Subsampling factor (not applied here, handled externally)
            return_logits: If True, also return raw logits for confidence computation

        Returns:
            If return_logits=False: Frame-level sign predictions (T,)
            If return_logits=True: Tuple of (predictions (T,), logits (T, num_classes))
        """
        device = next(self.parameters()).device

        # Ensure tensors are on the right device
        if not isinstance(angles, torch.Tensor):
            angles = torch.tensor(angles, dtype=torch.float32)
        if not isinstance(hamer_features, torch.Tensor):
            hamer_features = torch.tensor(hamer_features, dtype=torch.float32)

        angles = angles.to(device)
        hamer_features = hamer_features.to(device)

        # Get remainder for padding
        original_length = angles.shape[0]
        a_overlap = original_length % window_size

        # Pad if necessary
        if a_overlap != 0:
            pad_size = window_size - a_overlap
            angles = torch.cat(
                (angles, angles[-1:].repeat(pad_size, 1)), dim=0
            )
            hamer_features = torch.cat(
                (hamer_features, hamer_features[-1:].repeat(pad_size, 1)), dim=0
            )

        # Batch data into windows
        a = batch_data(angles, window_size, window_size)
        ham = batch_data(hamer_features, window_size, window_size)

        # Run forward pass
        sign_level, sentence_level = self.forward(a, ham)

        # Flatten and crop to original length
        if a_overlap != 0:
            sign_crop = sign_level[-1, -a_overlap:]
            sign_level = sign_level[:-1].flatten(0, 1)
            sign_level = torch.cat((sign_level, sign_crop), dim=0)
        else:
            sign_level = sign_level.flatten(0, 1)

        # Crop to original length
        sign_level = sign_level[:original_length]

        # Get predictions
        _, sign_predictions = torch.max(sign_level, dim=-1)

        if return_logits:
            return sign_predictions, sign_level
        return sign_predictions

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str,
        device: str = "cuda",
        config: dict | None = None,
    ) -> "SignSegmentorInference":
        """
        Load model from a training checkpoint.

        Args:
            checkpoint_path: Path to .ckpt file
            device: Device to load model on
            config: Optional config dict to override defaults.
                If None, config is extracted from the checkpoint's
                hyper_parameters (falling back to sensible defaults).

        Returns:
            Loaded inference model
        """
        # Lightning checkpoints contain complex Python types (pathlib, argparse,
        # callback states) that require full pickle. This is acceptable because
        # the checkpoint is a bundled model, not user-provided content.
        checkpoint = torch.load(
            checkpoint_path, map_location=device, weights_only=False
        )

        # Resolve model config: explicit config > checkpoint hyper_parameters > defaults
        if config is not None:
            model_cfg = config.get("model", config)
        else:
            hp = checkpoint.get("hyper_parameters", {})
            hp_model = hp.get("model_config", {})
            hp_encoder = hp_model.get("encoder", {})
            model_cfg = hp_encoder if hp_encoder else {
                "hidden_size": 512,
                "ff_size": 1024,
                "num_heads": 4,
                "num_layers": 4,
                "dropout": 0.2,
            }

        model = cls(
            hidden_size=model_cfg.get("hidden_size", 512),
            ff_size=model_cfg.get("ff_size", 1024),
            num_heads=model_cfg.get("num_heads", 4),
            num_layers=model_cfg.get("num_layers", 4),
            dropout=model_cfg.get("dropout", 0.2),
        )

        # Get state dict - handle different checkpoint formats
        if "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
        else:
            state_dict = checkpoint

        # Load weights (strict=False to allow missing training-only layers
        # like mixer and gloss_layer which aren't needed for inference)
        model.load_state_dict(state_dict, strict=False)
        model.to(device)
        model.eval()

        return model
