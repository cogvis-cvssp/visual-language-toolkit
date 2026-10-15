# Ported from SignSeek (https://github.com/sobhanasasi/SignSeek, commit e5b5151):
# models/agcn/model.py (PoseBackbone and its modules) and models/net/encoder.py
# (build_encoder, the projection-head wrap of ``fc``).
"""SignSeek pose encoder: articulator-wise adaptive-graph-conv + Conformer.

Inference-only port of the released ``agcn`` / ``rtm`` encoder. Parameter and
buffer names are unchanged from the original, so the released weights load with
``strict=True``. Training-only branches (activity gate / ASGM, SMPL-X hand
padding, random modality masking, mask tokens, ``return_*`` options, gradient
checkpointing, the masked ``SEBlock.forward_new``) are removed; the arithmetic
of what remains is the original's.

Always run the model in ``eval()`` mode (``from_pretrained`` does). Squeeze-and-
excitation pooling is *not* masked (as in the original), so zero-padding a clip
to a longer length changes its embedding: embed clips of equal length together,
or one at a time (see :class:`sltk.embedding.signseek.SignSeekEmbedder`).
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

CONFIG_NAME = "config.json"
WEIGHTS_NAME = "model.safetensors"


@dataclass
class SignSeekConfig:
    """Architecture of the released ``agcn`` / ``rtm`` encoder (what
    ``build_encoder`` sets; the ``PoseBackbone`` defaults differ).

    ``trained_on`` and ``source_sha256`` are provenance only (sha256 of the
    original ``.pth`` checkpoint the weights were converted from).
    """

    num_face_joints: int = 18
    num_body_joints: int = 9
    num_hand_joints: int = 21  # per hand; one encoder is shared by both hands
    input_dim: int = 3  # x, y, confidence
    c_in: int = 64
    c_out: int = 256  # Conformer width
    feature_dim: int = 128  # embedding size
    num_conformer_blocks: int = 2
    num_heads: int = 4
    dropout: float = 0.1
    trained_on: str = ""
    source_sha256: str = ""

    @classmethod
    def from_dict(cls, data: dict) -> SignSeekConfig:
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})


# =============================================================================
# Squeeze-and-Excitation Block
# =============================================================================
class SEBlock(nn.Module):
    """Squeeze-and-Excitation block for channel-wise recalibration.

    The pooling is over every position (padded frames included), as in the
    original's ``forward``.
    """

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        self.squeeze = nn.AdaptiveAvgPool1d(1)
        self.excitation = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, C, N) -> recalibrated features of the same shape."""
        b, c, _ = x.shape
        y = self.squeeze(x).view(b, c)
        y = self.excitation(y).view(b, c, 1)
        return x * y


# =============================================================================
# Adaptive Graph Convolution
# =============================================================================
class AdaptiveGraphConv(nn.Module):
    """Adaptive graph convolution with a fully learned adjacency
    (``A = softmax(PA + A_alpha + A_beta)``; the released model uses no
    skeleton prior)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_joints: int,
        num_subsets: int = 3,
    ):
        super().__init__()
        self.num_subsets = num_subsets
        self.in_channels = in_channels
        self.out_channels = out_channels

        self.PA = nn.Parameter(torch.zeros(num_subsets, num_joints, num_joints))
        nn.init.uniform_(self.PA, -1e-6, 1e-6)
        self.A_alpha = nn.Parameter(torch.zeros(num_subsets, num_joints, num_joints))
        self.A_beta = nn.Parameter(torch.zeros(num_subsets, num_joints, num_joints))

        self.convs = nn.ModuleList(
            [nn.Conv1d(in_channels, out_channels, kernel_size=1) for _ in range(num_subsets)]
        )
        self.bn = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(inplace=True)

        if in_channels != out_channels:
            self.residual: nn.Module = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1),
                nn.BatchNorm1d(out_channels),
            )
        else:
            self.residual = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, C, N) -> (B, C_out, N)."""
        res = self.residual(x)

        A = self.PA + self.A_alpha + self.A_beta
        A = F.softmax(A, dim=-1)  # (K, N, N)

        # Single batched graph convolution instead of K separate ones
        z = torch.einsum("bcn,knm->kbcm", x, A)  # (K, B, C, N)
        out = sum(self.convs[k](z[k]) for k in range(self.num_subsets))

        out = self.bn(out)
        out = self.relu(out + res)
        return out


# =============================================================================
# AGCN Block (Graph Conv + temporal conv + SE)
# =============================================================================
class AGCNBlock(nn.Module):
    """Spatial graph conv over joints, temporal Conv1d over frames, then SE.
    Operates on ``(B, C, F, J)``."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_joints: int,
        temporal_kernel_size: int = 7,
        se_reduction: int = 16,
    ):
        super().__init__()
        self.gcn = AdaptiveGraphConv(in_channels, out_channels, num_joints)

        temporal_padding = (temporal_kernel_size - 1) // 2
        self.tcn = nn.Sequential(
            nn.Conv1d(
                out_channels,
                out_channels,
                kernel_size=temporal_kernel_size,
                padding=temporal_padding,
            ),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True),
        )

        self.se = SEBlock(out_channels, reduction=se_reduction)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, F, J = x.shape

        # Spatial GCN, per frame: (B*F, C, J)
        x = x.permute(0, 2, 1, 3).reshape(B * F, C, J)
        x = self.gcn(x)
        C_out = x.shape[1]
        x = x.reshape(B, F, C_out, J).permute(0, 2, 1, 3)

        # Temporal conv, per joint: (B*J, C_out, F)
        x = x.permute(0, 3, 1, 2).reshape(B * J, C_out, F)
        x = self.tcn(x)
        x = x.reshape(B, J, C_out, F).permute(0, 2, 3, 1)

        # SE over (frames x joints): (B, C_out, F*J)
        x = x.reshape(B, C_out, F * J)
        x = self.se(x)
        return x.reshape(B, C_out, F, J)


# =============================================================================
# Articulator Encoder
# =============================================================================
class ArticulatorEncoder(nn.Module):
    """Encoder of one articulator (face, body or hand): linear projection, four
    AGCN blocks (channels c_in -> 2c -> 2c -> 3c -> 6c), then a linear joint
    aggregation ``(J * C) -> C`` per frame."""

    def __init__(
        self,
        num_joints: int,
        input_dim: int = 3,
        c_in: int = 64,
        temporal_kernel_size: int = 7,
        se_reduction: int = 16,
    ):
        super().__init__()
        self.num_joints = num_joints
        self.c_in = c_in

        self.channel_dims = [c_in, 2 * c_in, 2 * c_in, 3 * c_in, 6 * c_in]

        self.input_proj = nn.Linear(input_dim, c_in)

        self.agcn_layers = nn.ModuleList(
            [
                AGCNBlock(
                    self.channel_dims[i],
                    self.channel_dims[i + 1],
                    num_joints,
                    temporal_kernel_size,
                    se_reduction,
                )
                for i in range(4)
            ]
        )

        final_c = self.channel_dims[-1]
        self.joint_aggregation = nn.Linear(num_joints * final_c, final_c)

    def forward(self, x: torch.Tensor, frame_mask: torch.Tensor) -> torch.Tensor:
        """x: (B, F, J, 3), frame_mask: (B, F) bool -> (B, F, 6 * c_in)."""
        B, F, _, _ = x.shape

        x = self.input_proj(x)  # (B, F, J, c_in)
        x = x.permute(0, 3, 1, 2)  # (B, c_in, F, J)
        x = x * frame_mask.unsqueeze(1).unsqueeze(-1).to(x.dtype)

        for layer in self.agcn_layers:
            x = layer(x)

        x = x.permute(0, 2, 3, 1)  # (B, F, J, C)
        x = x.reshape(B, F, -1)
        return self.joint_aggregation(x)


# =============================================================================
# Conformer Components
# =============================================================================
class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding. The released ``pe`` buffer is stored in
    bf16 and must be loaded from the checkpoint, not recomputed (the two differ
    by ~8e-6)."""

    pe: torch.Tensor

    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)


class ConvolutionModule(nn.Module):
    """Conformer convolution module."""

    def __init__(self, d_model: int, kernel_size: int = 31, dropout: float = 0.1):
        super().__init__()
        self.layer_norm = nn.LayerNorm(d_model)
        self.pointwise_conv1 = nn.Conv1d(d_model, 2 * d_model, kernel_size=1)
        self.glu = nn.GLU(dim=1)
        self.depthwise_conv = nn.Conv1d(
            d_model,
            d_model,
            kernel_size=kernel_size,
            padding=(kernel_size - 1) // 2,
            groups=d_model,
        )
        self.batch_norm = nn.BatchNorm1d(d_model)
        self.activation = nn.SiLU()
        self.pointwise_conv2 = nn.Conv1d(d_model, d_model, kernel_size=1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """x: (B, T, C), mask: (B, T) bool (True = valid)."""
        x = self.layer_norm(x)
        x = x.transpose(1, 2)  # (B, C, T)
        x = self.pointwise_conv1(x)
        x = self.glu(x)
        x = x * mask.unsqueeze(1).to(x.dtype)
        x = self.depthwise_conv(x)
        x = x * mask.unsqueeze(1).to(x.dtype)
        x = self.batch_norm(x)
        x = self.activation(x)
        x = self.pointwise_conv2(x)
        x = self.dropout(x)
        return x.transpose(1, 2)  # (B, T, C)


class FeedForwardModule(nn.Module):
    """Conformer feed-forward module."""

    def __init__(self, d_model: int, expansion_factor: int = 4, dropout: float = 0.1):
        super().__init__()
        self.layer_norm = nn.LayerNorm(d_model)
        self.linear1 = nn.Linear(d_model, d_model * expansion_factor)
        self.activation = nn.SiLU()
        self.dropout1 = nn.Dropout(dropout)
        self.linear2 = nn.Linear(d_model * expansion_factor, d_model)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.layer_norm(x)
        x = self.linear1(x)
        x = self.activation(x)
        x = self.dropout1(x)
        x = self.linear2(x)
        x = self.dropout2(x)
        return x


class MultiHeadSelfAttention(nn.Module):
    """Multi-head self attention; also returns the (head-averaged) attention weights."""

    def __init__(self, d_model: int, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.layer_norm = nn.LayerNorm(d_model)
        self.attention = nn.MultiheadAttention(
            d_model, num_heads, dropout=dropout, batch_first=True
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x_norm = self.layer_norm(x)
        # key_padding_mask: True = position to IGNORE, so invert the validity mask
        attn_out, attn_weights = self.attention(
            x_norm, x_norm, x_norm, key_padding_mask=~mask, need_weights=True
        )
        assert attn_weights is not None  # need_weights=True
        return self.dropout(attn_out), attn_weights


class ConformerBlock(nn.Module):
    """Conformer block: FFN -> MHSA -> Conv -> FFN."""

    def __init__(
        self,
        d_model: int,
        num_heads: int = 8,
        conv_kernel_size: int = 5,
        ff_expansion: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.ffn1 = FeedForwardModule(d_model, ff_expansion, dropout)
        self.mhsa = MultiHeadSelfAttention(d_model, num_heads, dropout)
        self.conv = ConvolutionModule(d_model, conv_kernel_size, dropout)
        self.ffn2 = FeedForwardModule(d_model, ff_expansion, dropout)
        self.layer_norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = x + 0.5 * self.ffn1(x)
        attn_out, attn_weights = self.mhsa(x, mask=mask)
        x = x + attn_out
        x = x * mask.unsqueeze(-1).to(x.dtype)
        x = x + self.conv(x, mask=mask)
        x = x + 0.5 * self.ffn2(x)
        x = self.layer_norm(x)
        x = x * mask.unsqueeze(-1).to(x.dtype)
        return x, attn_weights


class AttentivePooling(nn.Module):
    """Mean attention over all blocks weights the last block's output before a
    masked temporal average."""

    def forward(
        self, x: torch.Tensor, attention_maps: list[torch.Tensor], mask: torch.Tensor
    ) -> torch.Tensor:
        """x: (B, T, C), attention_maps: per-block (B, T, T), mask: (B, T) bool."""
        attn_stack = torch.stack(attention_maps, dim=0)
        mean_attn = attn_stack.mean(dim=0)  # (B, T, T)
        # Zero attention to padded keys, then renormalise rows
        mean_attn = mean_attn * mask.unsqueeze(1).to(mean_attn.dtype)
        mean_attn = mean_attn / mean_attn.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        weighted = torch.bmm(mean_attn, x)  # (B, T, C)

        valid = mask.unsqueeze(-1).to(weighted.dtype)  # (B, T, 1)
        return (weighted * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1.0)


class Conformer(nn.Module):
    """Conformer encoder with attentive pooling."""

    def __init__(
        self,
        d_model: int,
        num_blocks: int = 4,
        num_heads: int = 8,
        conv_kernel_size: int = 5,
        ff_expansion: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.pos_encoding = PositionalEncoding(d_model, dropout=dropout)

        self.blocks = nn.ModuleList(
            [
                ConformerBlock(d_model, num_heads, conv_kernel_size, ff_expansion, dropout)
                for _ in range(num_blocks)
            ]
        )

        self.attentive_pool = AttentivePooling()

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """x: (B, F, C), mask: (B, F) bool -> pooled (B, C)."""
        x = self.pos_encoding(x)
        x = x * mask.unsqueeze(-1).to(x.dtype)

        attention_maps = []
        for block in self.blocks:
            x, attn = block(x, mask=mask)
            attention_maps.append(attn)

        return self.attentive_pool(x, attention_maps, mask=mask)


# =============================================================================
# Pose encoder
# =============================================================================
class SignSeekEncoder(nn.Module):
    """The released pose encoder: ``PoseBackbone`` plus its projection head.

    ``forward`` takes the four preprocessed articulator arrays (see
    :func:`sltk.embedding.signseek.preprocess_clip`) as batched tensors and a
    validity mask, and returns ``(B, feature_dim)`` embeddings (not yet
    L2-normalised).

    Both hands go through one shared encoder; the right hand is mirrored by
    negating x first.
    """

    def __init__(self, config: SignSeekConfig | None = None) -> None:
        super().__init__()
        self.config = config or SignSeekConfig()
        cfg = self.config

        # 6 * c_in channels per articulator after the AGCN blocks
        self.feature_dim = 6 * cfg.c_in

        self.face_encoder = ArticulatorEncoder(
            num_joints=cfg.num_face_joints, input_dim=cfg.input_dim, c_in=cfg.c_in
        )
        self.body_encoder = ArticulatorEncoder(
            num_joints=cfg.num_body_joints, input_dim=cfg.input_dim, c_in=cfg.c_in
        )
        self.hand_encoder = ArticulatorEncoder(
            num_joints=cfg.num_hand_joints, input_dim=cfg.input_dim, c_in=cfg.c_in
        )

        # face + body + left + right
        self.feature_proj = nn.Linear(4 * self.feature_dim, cfg.c_out)

        self.conformer = Conformer(
            d_model=cfg.c_out,
            num_blocks=cfg.num_conformer_blocks,
            num_heads=cfg.num_heads,
            dropout=cfg.dropout,
        )

        # Projection head (build_encoder's ``mlp=True`` wrap of ``fc``): the
        # checkpoint stores it as fc.0.* and fc.2.*
        self.fc = nn.Sequential(
            nn.Linear(cfg.c_out, cfg.c_out),
            nn.GELU(),
            nn.Linear(cfg.c_out, cfg.feature_dim),
        )

    @staticmethod
    def flip_right_hand(hand_keypoints: torch.Tensor) -> torch.Tensor:
        """Negate x of ``(B, F, J_hand, D)`` right-hand keypoints so the right
        hand matches the left hand's graph structure."""
        flipped = hand_keypoints.clone()
        flipped[..., 0] = -flipped[..., 0]
        return flipped

    def forward(self, keypoints: dict[str, torch.Tensor], mask: torch.Tensor) -> torch.Tensor:
        """
        Args:
            keypoints: ``'face_all'`` (B, F, 18, 3), ``'body'`` (B, F, 9, 3),
                ``'left'`` / ``'right'`` (B, F, 21, 3).
            mask: (B, F) bool, True = valid frame.
        """
        face = self.face_encoder(keypoints["face_all"], frame_mask=mask)  # (B, F, C)
        body = self.body_encoder(keypoints["body"], frame_mask=mask)
        left = self.hand_encoder(keypoints["left"], frame_mask=mask)
        right = self.hand_encoder(self.flip_right_hand(keypoints["right"]), frame_mask=mask)

        concat = torch.cat([face, body, left, right], dim=-1)  # (B, F, 4C)
        projected = self.feature_proj(concat.to(self.feature_proj.weight.dtype))
        return self.fc(self.conformer(projected, mask=mask))

    # -- persistence ---------------------------------------------------------
    def save_pretrained(self, save_directory: str | Path) -> Path:
        from safetensors.torch import save_file

        out = Path(save_directory)
        out.mkdir(parents=True, exist_ok=True)
        (out / CONFIG_NAME).write_text(json.dumps(asdict(self.config), indent=2) + "\n")
        save_file(
            {k: v.detach().cpu().contiguous() for k, v in self.state_dict().items()},
            str(out / WEIGHTS_NAME),
            metadata={"format": "pt"},
        )
        return out

    @classmethod
    def from_pretrained(
        cls,
        name_or_path: str | Path,
        *,
        revision: str | None = None,
        cache_dir: str | Path | None = None,
        map_location: str | torch.device = "cpu",
    ) -> SignSeekEncoder:
        """Load ``config.json`` + ``model.safetensors`` from a local folder or a
        Hugging Face Hub repo id, into an fp32 model (bf16 weights are cast on
        load). Returns the model in eval mode.

        The load is strict: any missing or unexpected key raises, so a renamed
        attribute can never silently stay at its random initialisation.
        """
        from safetensors.torch import load_file

        local = Path(name_or_path)
        if local.is_dir():
            config_path, weights_path = local / CONFIG_NAME, local / WEIGHTS_NAME
        else:
            from huggingface_hub import hf_hub_download

            config_path, weights_path = (
                Path(hf_hub_download(str(name_or_path), f, revision=revision, cache_dir=cache_dir))
                for f in (CONFIG_NAME, WEIGHTS_NAME)
            )
        model = cls(SignSeekConfig.from_dict(json.loads(config_path.read_text())))
        model.load_state_dict(load_file(str(weights_path), device=str(map_location)), strict=True)
        return model.to(map_location).eval()
