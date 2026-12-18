"""SiCLIP text-to-motion retrieval: a re-implementation of the MaDiS / SEEL evaluator.

Download, protocol and a full example: docs/tutorials/production_eval.md. Only the model
functions need torch and transformers.
"""

from __future__ import annotations

import os
import pickle
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path

import numpy as np

from vlt.metrics.sign_production import soke_length_rule
from vlt.metrics.smplfx_features import FEATURE_SLICES, NUM_FEATURES

BATCH_SIZE = 45
QWEN_DIR = "Qwen3-0.6B-Base-en-zh-de"
# SiCLIP input: the (T, 184) features up to the 10th expression coefficient, hands minus the MANO mean.
SOKE133_DIMS = 133
_HANDS = slice(FEATURE_SLICES["lhand"].start, FEATURE_SLICES["rhand"].stop)
_HAND_MEAN = slice(75, 165)  # both hands in the SMPL-X pose_mean


def resolve_siclip_root(root: str | Path | None = None) -> Path:
    """SiCLIP weights folder: argument, then ``VLT_SICLIP_ROOT``, else an error."""
    path = root or os.environ.get("VLT_SICLIP_ROOT")
    if not path:
        raise FileNotFoundError(
            f"SiCLIP weights not found: download siclip.ckpt, mean.pt, std.pt and {QWEN_DIR}.zip from "
            "huggingface.co/2000zrl/MaDiS, unzip the archive, and pass root or set VLT_SICLIP_ROOT"
        )
    return Path(path)


def smplx_hand_mean(model_dir: str | Path | None = None) -> np.ndarray:
    """(90,) MANO hand mean (left, right) of the neutral SMPL-X model."""
    from vlt.metrics.body_adapters import resolve_smplx_dir, smplx_layer

    layer = smplx_layer(resolve_smplx_dir(model_dir), "cpu")
    return layer.pose_mean[_HAND_MEAN].detach().cpu().numpy().copy()


def features_to_soke133(features: np.ndarray, hand_mean: np.ndarray) -> np.ndarray:
    """(T, 184) features -> (T, 133) SOKE layout; ``hand_mean`` is :func:`smplx_hand_mean`."""
    if features.ndim != 2 or features.shape[1] != NUM_FEATURES:
        raise ValueError(f"expected (T, {NUM_FEATURES}) features, got {features.shape}")
    motion = features[:, :SOKE133_DIMS].copy()
    motion[:, _HANDS] -= hand_mean
    return motion.astype(np.float32)


def resample_to_24fps(motion: np.ndarray, fps: float) -> np.ndarray:
    """MaDiS's How2Sign rule: linspace frames down to 24 fps (not SOKE's floor rule)."""
    if fps <= 24 or not len(motion):
        return motion
    count = max(1, int(24 * len(motion) / fps))
    return motion[np.linspace(0, len(motion) - 1, count, dtype=int)]


def prepare_motion(raw133: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """Raw (T, 133) -> normalised model input, after SOKE's 40..400 / multiple-of-4 length rule."""
    return ((raw133 - mean) / (std + 1e-10))[soke_length_rule(np.arange(len(raw133)))]


def load_stats(root: str | Path | None = None) -> tuple[np.ndarray, np.ndarray]:
    """MaDiS's (133,) mean and std: the 179-d SMPL-X stats without root, lower body and shape."""
    import torch

    folder = resolve_siclip_root(root)
    keep = np.r_[36:159, 169:179]
    mean = torch.load(folder / "mean.pt", map_location="cpu", weights_only=True).numpy()[keep]
    std = torch.load(folder / "std.pt", map_location="cpu", weights_only=True).numpy()[keep]
    return mean, std


class _Inert:
    """Stands in for every non-tensor class of the checkpoint, so none of its code runs."""

    def __init__(self, *args) -> None:
        pass

    def __setstate__(self, state) -> None:
        pass


def _load_state_dict(path: Path) -> dict:
    import torch
    from torch.serialization import get_unsafe_globals_in_checkpoint, safe_globals

    with safe_globals([(_Inert, name) for name in get_unsafe_globals_in_checkpoint(path)]):
        return torch.load(path, map_location="cpu", mmap=True, weights_only=True)["state_dict"]


class _IntDict(pickle.Unpickler):
    def find_class(self, module: str, name: str):
        raise pickle.UnpicklingError(f"map_ids.pkl must be a plain dict, found {module}.{name}")


def build_model(root: str | Path | None = None, device: str = "cpu"):
    """The SiCLIP evaluator with ``siclip.ckpt`` loaded, in eval mode on ``device``."""
    from collections import OrderedDict

    import torch
    from torch import nn
    from transformers import AutoConfig, AutoTokenizer, Qwen3ForCausalLM

    weights = resolve_siclip_root(root)
    qwen = weights / QWEN_DIR
    if not qwen.is_dir():
        raise FileNotFoundError(f"{qwen} not found: unzip {QWEN_DIR}.zip into {weights}")

    class ResBlock(nn.Module):
        def __init__(self, dilation: int) -> None:
            super().__init__()
            self.conv1 = nn.Conv1d(512, 512, 3, padding=dilation, dilation=dilation)
            self.conv2 = nn.Conv1d(512, 512, 1)

        def forward(self, x):
            return x + self.conv2(self.conv1(x.relu()).relu())

    def named(**modules: nn.Module) -> nn.Sequential:
        return nn.Sequential(OrderedDict(modules))

    def downsample() -> nn.Sequential:
        blocks = named(model=nn.Sequential(*(ResBlock(d) for d in (9, 3, 1))))
        return nn.Sequential(nn.Conv1d(512, 512, 4, 2, 1), blocks)

    def encoder(num_feats: int) -> nn.Sequential:  # (B, num_feats, T) -> (B, 512, T / 4)
        head, tail = nn.Conv1d(num_feats, 512, 3, 1, 1), nn.Conv1d(512, 512, 3, 1, 1)
        layers = nn.Sequential(head, nn.ReLU(), downsample(), downsample(), tail)
        return named(encoder=named(model=layers))

    def projection(dim: int) -> nn.Sequential:
        return named(linear1=nn.Linear(dim, 3072), act=nn.SiLU(), linear2=nn.Linear(3072, 512))

    # Attribute names are the checkpoint's keys.
    model = nn.Module()
    model.lm = Qwen3ForCausalLM(AutoConfig.from_pretrained(qwen, num_hidden_layers=14))
    model.vae, model.hand_vae, model.rhand_vae = encoder(43), encoder(45), encoder(45)
    model.text_proj, model.pose_proj = projection(1024), projection(512 * 3)
    model.logit_scale = nn.Parameter(torch.zeros(1))
    state = _load_state_dict(weights / "siclip.ckpt")
    model.load_state_dict({key: state[key] for key in model.state_dict()})

    model.tokenizer = AutoTokenizer.from_pretrained(qwen)
    with open(qwen / "map_ids.pkl", "rb") as handle:
        model.map_ids = _IntDict(handle).load()
    return model.to(device).eval()


def _encode_text(model, texts: list[str], device):
    """Unit token features (B, L, 512) and their attention mask (B, L)."""
    from torch.nn.functional import normalize

    tokens = model.tokenizer(
        texts, padding="longest", max_length=256, truncation=True, return_tensors="pt"
    )
    pad = model.map_ids[model.tokenizer.pad_token_id]
    ids = tokens.input_ids.apply_(lambda i: model.map_ids.get(i, pad)).to(device)
    mask = tokens.attention_mask.to(device)
    hidden = model.lm.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
    return normalize(model.text_proj(hidden), dim=-1), mask


def _encode_motion(model, motion):
    """(B, T, 133) normalised, zero padded -> (B, T / 4, 512) unit features."""
    import torch

    body_face = torch.cat([motion[..., : _HANDS.start], motion[..., _HANDS.stop :]], dim=-1)
    hands = (motion[..., FEATURE_SLICES[side]] for side in ("lhand", "rhand"))
    encoders = (model.vae, model.hand_vae, model.rhand_vae)
    parts = [enc(x.mT).mT for enc, x in zip(encoders, (body_face, *hands), strict=True)]
    return torch.nn.functional.normalize(model.pose_proj(torch.cat(parts, dim=-1)), dim=-1)


def _similarity(model, texts: list[str], motions: Sequence[np.ndarray]) -> np.ndarray:
    """(B, B) text-to-pose similarity of one batch (the release's logits_per_pose / scale)."""
    import torch

    device = model.logit_scale.device
    frames = [torch.as_tensor(m, dtype=torch.float32) for m in motions]
    motion = torch.nn.utils.rnn.pad_sequence(frames, batch_first=True).to(device)  # (B, T, 133)
    steps = torch.tensor([len(m) // 4 for m in motions], device=device)
    pose_mask = torch.arange(motion.shape[1] // 4, device=device) < steps[:, None]  # (B, T / 4)

    text, text_mask = _encode_text(model, texts, device)
    scale = model.logit_scale.exp()
    token_sim = text[:, None] @ _encode_motion(model, motion).mT[None] * scale  # (Bt, Bp, L, T / 4)
    masked = token_sim.masked_fill(
        text_mask[:, None, :, None] * pose_mask[None, :, None] == 0, -1e6
    )
    per_pose = (masked.softmax(dim=-2) * token_sim).sum(dim=-2)  # (Bt, Bp, T / 4)
    # ⚠ The release averages every candidate pose over the length of the querying text's own clip.
    valid = pose_mask[:, None]
    return ((per_pose * valid).sum(dim=-1) / valid.sum(dim=-1) / scale).cpu().numpy()


def batch_similarities(
    model, texts: Sequence[str], motions: Sequence[np.ndarray]
) -> Iterator[np.ndarray]:
    """(B, B) text-to-pose similarity of each batch of 45 :func:`prepare_motion` outputs.

    ⚠ Scores depend on the batch, so keep the dataset order. The last batch holds the remainder:
    fewer candidates, so slightly higher recall, as in the reference protocol.
    """
    import torch

    if len(texts) != len(motions):
        raise ValueError(f"{len(texts)} texts but {len(motions)} motions")
    for start in range(0, len(texts), BATCH_SIZE):
        batch = slice(start, start + BATCH_SIZE)
        with torch.no_grad():
            yield _similarity(model, list(texts[batch]), motions[batch])


def retrieval_ranks(similarities: Iterable[np.ndarray]) -> np.ndarray:
    """Rank (0 = top) of each text's own motion within its batch, from :func:`batch_similarities`.

    ⚠ Compare only with a ground-truth row from the same clips in the same order: the last,
    smaller batch is easier.
    """
    ranks = []
    for sim in similarities:
        order = np.argsort(-sim, axis=1, kind="stable")
        ranks.append((order == np.arange(len(sim))[:, None]).argmax(axis=1))
    return np.concatenate(ranks)


def retrieval_recalls(ranks: np.ndarray) -> dict[str, float]:
    """R@1 / R@5 / R@10 in percent."""
    return {f"R@{k}": float(100 * (ranks < k).mean()) for k in (1, 5, 10)}
