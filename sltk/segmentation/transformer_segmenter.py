"""Transformer segmenter backend (the default ``"transformer"`` segmenter).

Wraps the two-stream ``Transformer_Encoder`` (:mod:`sltk.segmentation.model`):
loads a Lightning checkpoint and runs windowed BIO inference on 192-dim WiLoR
hand features. This is the only segmentation module that imports torch / the
model architecture; the registry, base class, and downstream layer stay
torch-free.

Adapted from the former ``sltk.segmentation.runner.InferenceRunner``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import torch
from torch.nn.utils.rnn import pad_sequence

from sltk.segmentation.base import BaseSegmenter, InputSpec, SegmenterConfig
from sltk.segmentation.postprocess import label_fixes, merge_begin_tags

logger = logging.getLogger(__name__)


@dataclass
class TransformerSegmenterConfig(SegmenterConfig):
    """Configuration for :class:`TransformerSegmenter`.

    Attributes:
        weight_name: Key into :func:`sltk.extraction.weights.get_weight_path` used
            to resolve a bundled/HF checkpoint when ``checkpoint_path`` is ``None``.
        window_size: Inference window length; ``None`` detects it from the
            checkpoint hyperparameters (default 25).
    """

    weight_name: str = "segmentor"
    window_size: int | None = None

    def __post_init__(self) -> None:
        super().__post_init__()  # resolve device
        if self.checkpoint_path is None:
            from sltk.extraction.weights import get_weight_path

            resolved = get_weight_path(self.weight_name)
            if resolved is not None:
                self.checkpoint_path = str(resolved)


class TransformerSegmenter(BaseSegmenter):
    """BIO sign-boundary segmenter built on the two-stream Transformer encoder."""

    config: TransformerSegmenterConfig

    def __init__(self, config: TransformerSegmenterConfig | None = None):
        super().__init__(config or TransformerSegmenterConfig())

    @property
    def name(self) -> str:
        return "transformer"

    @property
    def input_spec(self) -> InputSpec:
        return InputSpec(
            feature_dim=192,
            source_format="wilor",
            fps=50.0,
            description="WiLoR two-hand 6D rotations (global_orient + 15 joints, per hand)",
        )

    @property
    def device(self):
        """The torch device the model runs on (loads the model if needed)."""
        if not self._initialized:
            self.load_model()
        return self._device

    def load_model(self, **kwargs) -> None:
        """Load the checkpoint and build the ``Transformer_Encoder``."""
        from pathlib import Path

        if self.config.checkpoint_path is None:
            from sltk.weights.hub import ensure_weights

            paths = ensure_weights("segmenter")
            ckpt_key = "segmenter/segmentor_v2.ckpt"
            if ckpt_key in paths:
                self.config.checkpoint_path = str(paths[ckpt_key])

        if self.config.checkpoint_path is None:
            raise FileNotFoundError(
                "Segmentation checkpoint not found. Set SLTK_SEGMENTER_CHECKPOINT "
                "or place segmenter_v2.ckpt in sltk/weights/segmenter/."
            )
        checkpoint_path = Path(self.config.checkpoint_path)
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        self._device = torch.device(self.config.device)

        # NOTE: weights_only=False is required because Lightning checkpoints store
        # rich metadata (nested hyper_parameters dicts and PosixPath objects) that
        # the restricted unpickler cannot handle. This deserializes arbitrary
        # pickled objects, so it is an arbitrary-code-execution boundary: only load
        # checkpoints from a trusted source (the bundled weights dir or a
        # SLTK_SEGMENTOR_CHECKPOINT path you control).
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        hp = ckpt["hyper_parameters"]
        model_config = hp["model_config"]

        # Window size: config override > checkpoint metadata > default 25.
        self.temp_conv_kernel = model_config["encoder"].get("temp_conv_kernel", 3)
        if self.config.window_size is not None:
            self.window_size = self.config.window_size
        else:
            self.window_size = self._detect_window_size(ckpt)

        from sltk.segmentation.model import DEFAULT_GLOSS_VOCAB_SIZE, Transformer_Encoder

        # The gloss head is irrelevant to BIO inference but its size must match the
        # checkpoint or strict load_state_dict fails. Derive it from the checkpoint.
        gloss_weight = ckpt["state_dict"].get("gloss_layer.weight")
        gloss_vocab_size = (
            int(gloss_weight.shape[0]) if gloss_weight is not None else DEFAULT_GLOSS_VOCAB_SIZE
        )

        dummy_dataset = self._make_dummy_dataset(gloss_vocab_size)
        self._model = Transformer_Encoder(
            model_config=model_config,
            train_batch_size=hp.get("train_batch_size", 64),
            val_batch_size=hp.get("val_batch_size", 64),
            dataset=dummy_dataset,
            model_dir="",
            fps=hp.get("fps", 50),
        )
        self._model.load_state_dict(ckpt["state_dict"], strict=True)
        self._model.to(self._device)
        self._model.eval()
        self._initialized = True

        logger.info(
            "Transformer segmenter loaded on %s (window_size=%d, temp_conv_kernel=%d)",
            self._device,
            self.window_size,
            self.temp_conv_kernel,
        )

    def _detect_window_size(self, ckpt: dict) -> int:
        """Detect window_size from checkpoint metadata, else default to 25."""
        hp = ckpt.get("hyper_parameters", {})
        dataset_cfg = hp.get("dataset", {})
        if isinstance(dataset_cfg, dict) and "window_size" in dataset_cfg:
            return int(dataset_cfg["window_size"])
        return 25

    def _make_dummy_dataset(self, gloss_vocab_size: int):
        """Minimal dummy dataset so the checkpoint loads under ``strict=True``.

        ``gloss_vocab_size`` sizes the (inference-irrelevant) gloss head; the input
        size is driven by :attr:`input_spec` rather than a hardcoded constant.
        """
        feature_dim = self.input_spec.feature_dim

        class DummyTrain:
            input_size = feature_dim
            gloss_vocab = list(range(gloss_vocab_size))
            fps = 50
            subsample_pose = 1

            def get_class_weight(self, weight_type, converge_value):
                return torch.tensor([1.0, 1.0, 1.0])

        class DummyDataset:
            train = DummyTrain()

        return DummyDataset()

    @torch.no_grad()
    def predict(
        self,
        features: torch.Tensor,
        include_begin: bool | None = None,
    ) -> torch.Tensor:
        if not self._initialized:
            self.load_model()
        if include_begin is None:
            include_begin = self.config.include_begin
        if features.shape[-1] != self.input_spec.feature_dim:
            raise ValueError(
                f"{self.name} expects features of dim {self.input_spec.feature_dim}, "
                f"got {tuple(features.shape)}."
            )

        features = features.to(self._device)
        temp_pad = (self.temp_conv_kernel - 1) // 2
        window = self.window_size
        num_frames = features.shape[0]

        # Split into windows.
        a_overlap = num_frames % window
        overlap_feature = features[-a_overlap:] if a_overlap > 0 else None

        chunks = []
        for start in range(0, num_frames - (a_overlap if a_overlap > 0 else 0), window):
            end = start + window
            if end <= num_frames:
                chunks.append(features[start:end])

        if overlap_feature is not None:
            chunks.append(overlap_feature)

        if not chunks:
            chunks = [features]

        src_len = torch.tensor([c.shape[0] for c in chunks], device=self._device)

        # Pad for temporal convolution.
        src_padded_list = []
        for src in chunks:
            left = src[0:1, :].expand(temp_pad, -1)
            right = src[-1:, :].expand(temp_pad, -1)
            src_padded = torch.cat([left, src, right], dim=0)
            src_padded_list.append(src_padded)

        src = pad_sequence(src_padded_list, batch_first=True, padding_value=0.0).to(torch.float32)
        src = src.to(self._device)

        max_src_len = src.shape[1] - 2 * temp_pad
        src_mask = (
            (torch.arange(max_src_len, device=self._device).unsqueeze(0) < src_len.unsqueeze(1))
            .bool()
            .unsqueeze(1)
        )

        batch = {"src": src, "src_length": src_len, "src_mask": src_mask}

        sign_level, _ = self._model.model_forward(**batch)

        # Stitch: all full windows + the remainder crop. The remainder window was
        # right-padded with zeros to the full window length, so the temporal conv
        # + src_mask place its real predictions at the FRONT [0:a_overlap]; the
        # tail [a_overlap:] is zero-padded garbage. Slice the valid prefix.
        if a_overlap > 0 and len(chunks) > 1:
            sign_crop = sign_level[-1, :a_overlap]
            sign_level = sign_level[:-1].flatten(0, 1)
            sign_level = torch.cat((sign_level, sign_crop), dim=0)
        else:
            sign_level = sign_level.flatten(0, 1)[:num_frames]

        sign_level = sign_level.detach().cpu()
        _, labels = torch.max(sign_level, dim=-1)

        # Post-process.
        labels = label_fixes(labels)
        if not include_begin:
            labels = merge_begin_tags(labels)

        return labels
