"""Index Proposal Network (IPN): SL-GCN encoder + linear index/lexical head.

Ported from the ``ipn`` package (index-model repo). Parameter and buffer names
are unchanged from the original, so the released ``ipn-b`` / ``ipn-m`` weights
load with ``strict=True``.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import torch
import torch.nn as nn

from sltk.indexing.preprocessing import NUM_FRAMES
from sltk.indexing.slgcn import SLGCN

CONFIG_NAME = "config.json"
WEIGHTS_NAME = "model.safetensors"
FEATURE_DIM = 256


@dataclass
class IPNConfig:
    num_classes: int = 2
    num_frames: int = NUM_FRAMES
    dropout: float = 0.1
    index_class: int = 1
    threshold: float = 0.5
    trained_on: str = ""  # training corpus, e.g. "BSLCP (British Sign Language)"

    @classmethod
    def from_dict(cls, data: dict) -> IPNConfig:
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})


class PoseBackbone(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = SLGCN()

    def forward(self, poses: torch.Tensor) -> torch.Tensor:
        if poses.dim() != 4 or poses.shape[-1] != 3:
            raise ValueError(f"Expected poses of shape (B, T, V, 3), got {tuple(poses.shape)}")
        return self.encoder(
            poses.float().permute(0, 3, 1, 2).contiguous().unsqueeze(-1)
        )  # (B, 3, T, V, 1)


class IndexProposalNetwork(nn.Module):
    """``forward``: normalised poses ``(B, T, 50, 3)`` (see
    :func:`sltk.indexing.preprocess_segment`) -> logits ``(B, 2)``; class 1 is
    index. For raw keypoints use :class:`sltk.indexing.IndexDetector`."""

    def __init__(self, config: IPNConfig | None = None) -> None:
        super().__init__()
        self.config = config or IPNConfig()
        self.backbone = PoseBackbone()
        self.feat_norm = nn.LayerNorm(FEATURE_DIM)
        self.dropout_feat = nn.Dropout(self.config.dropout)
        self.dropout_head = nn.Dropout(self.config.dropout)
        self.classifier = nn.Linear(FEATURE_DIM, self.config.num_classes)

    def embed(self, poses: torch.Tensor) -> torch.Tensor:
        """Segment embedding ``(B, 256)`` fed to the classifier."""
        return self.dropout_feat(self.feat_norm(self.backbone(poses)))

    def forward(self, poses: torch.Tensor, return_embedding: bool = False):
        emb = self.embed(poses)
        logits = self.classifier(self.dropout_head(emb))
        return (logits, emb) if return_embedding else logits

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
    ) -> IndexProposalNetwork:
        """Load ``config.json`` + ``model.safetensors`` from a local folder or a
        Hugging Face Hub repo id. Returns the model in eval mode."""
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
        model = cls(IPNConfig.from_dict(json.loads(config_path.read_text())))
        model.load_state_dict(load_file(str(weights_path), device=str(map_location)), strict=True)
        return model.to(map_location).eval()
