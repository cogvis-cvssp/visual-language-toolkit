"""Video Depth Anything extraction wrapper for VLTK.

Extracts per-keypoint relative depth values from video frames using
Video Depth Anything and RTMPose 2D keypoint locations.  Outputs an H5 file
consumed by the SMPLFX fitter for depth-correlation supervision.
"""

from __future__ import annotations

import logging
import sys
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import torch
from tqdm import tqdm

logger = logging.getLogger(__name__)


def _to_numpy_batch(batch: object) -> np.ndarray:
    """Convert a decord/torch batch object to a numpy array."""
    if hasattr(batch, "asnumpy"):
        return batch.asnumpy()  # type: ignore[no-any-return]
    if hasattr(batch, "detach"):
        return batch.detach().cpu().numpy()  # type: ignore[no-any-return]
    if hasattr(batch, "numpy"):
        return batch.numpy()  # type: ignore[no-any-return]
    return np.asarray(batch)


@dataclass
class DepthExtractionConfig:
    """Configuration for Video Depth Anything extraction."""

    device: str = "cuda:0"
    encoder: str = "vitl"  # 'vits', 'vitb', or 'vitl'
    checkpoint_path: str | None = None  # auto-resolved if None
    input_size: int = 518
    fp32: bool = False


# Model architecture configs (from Video-Depth-Anything)
_MODEL_CONFIGS = {
    "vits": {"encoder": "vits", "features": 64, "out_channels": [48, 96, 192, 384]},
    "vitb": {"encoder": "vitb", "features": 128, "out_channels": [96, 192, 384, 768]},
    "vitl": {"encoder": "vitl", "features": 256, "out_channels": [256, 512, 1024, 1024]},
}


def _sample_2d_depth(
    depths: np.ndarray,
    points_2d: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample depth values at 2D keypoint locations.

    Args:
        depths: Depth maps of shape ``(B, H, W)``.
        points_2d: Keypoint coordinates ``(B, N, 2)`` in ``(x, y)`` order.

    Returns:
        Tuple of ``(sampled_depths, valid_mask)`` each ``(B, N)``.
    """
    b, h, w = depths.shape
    assert points_2d.shape[0] == b
    assert points_2d.ndim == 3 and points_2d.shape[2] == 2

    x = points_2d[..., 0]
    y = points_2d[..., 1]

    valid_mask = (
        (x >= 0) & (x < w - 0.5) & (y >= 0) & (y < h - 0.5)
    ).astype(np.float32)

    x_clamped = np.clip(np.rint(x), 0, w - 1).astype(int)
    y_clamped = np.clip(np.rint(y), 0, h - 1).astype(int)

    sampled = depths[np.arange(b)[:, None], y_clamped, x_clamped]
    return sampled, valid_mask


class DepthExtractor:
    """Extract per-keypoint depth from video using Video Depth Anything."""

    name = "depth_anything"

    def __init__(self, config: DepthExtractionConfig | None = None) -> None:
        self.config = config or DepthExtractionConfig()
        self._model = None
        self._resolve_checkpoint()

    def _resolve_checkpoint(self) -> None:
        """Auto-resolve checkpoint path from VLTK weights dir."""
        if self.config.checkpoint_path is not None:
            return

        from vltk.extraction.weights import get_weight_path

        key = f"depth_anything_{self.config.encoder}"
        resolved = get_weight_path(key)
        if resolved is not None:
            self.config.checkpoint_path = str(resolved)
        else:
            raise FileNotFoundError(
                f"Depth Anything checkpoint not found for encoder={self.config.encoder}. "
                f"Download it and place at vltk/weights/smplfx/depth_anything/"
            )

    def load_model(self) -> None:
        """Load the Video Depth Anything model."""
        cfg = self.config

        # Add depth_anything_deps to sys.path so its internal imports work
        deps_dir = str(Path(__file__).parent / "depth_anything_deps")
        if deps_dir not in sys.path:
            sys.path.insert(0, deps_dir)

        from video_depth_anything.video_depth import VideoDepthAnything

        model_cfg = _MODEL_CONFIGS[cfg.encoder]
        self._model = VideoDepthAnything(**model_cfg, metric=False)
        state = torch.load(cfg.checkpoint_path, map_location="cpu")
        self._model.load_state_dict(state, strict=True)
        self._model = self._model.to(cfg.device).eval()
        logger.info("Loaded Video Depth Anything (%s) on %s", cfg.encoder, cfg.device)

    def extract(
        self,
        video_path: str | Path,
        rtm_h5: str | Path,
        output_path: str | Path,
    ) -> Path:
        """Extract per-keypoint depth and write an H5 file.

        Args:
            video_path: Path to the source video.
            rtm_h5: Path to RTMPose H5 with keypoint detections.
            output_path: Where to write the depth H5.

        Returns:
            Path to the written H5 file.
        """
        if self._model is None:
            self.load_model()

        cfg = self.config
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # -- Load RTM keypoints --
        from .smplfx_deps.h5_adapters import load_rtm_for_fitting

        data_kpts = load_rtm_for_fitting(rtm_h5, zero_weights_out_frame=False)

        # -- Read video with decord --
        from decord import VideoReader, cpu

        vid = VideoReader(str(video_path), ctx=cpu(0))
        original_h, original_w = vid.get_batch([0]).shape[1:3]

        # Re-open at native resolution
        vid = VideoReader(
            str(video_path), ctx=cpu(0), width=original_w, height=original_h
        )
        fps = vid.get_avg_fps()
        total_frames = len(vid)
        frames_idx = list(range(total_frames))
        target_fps = fps

        # VideoDepthAnything processes in temporal chunks
        frame_step = 2 * 22  # from VideoDepthAnything default

        # -- Build per-person frame mapping --
        person_inv_map: dict[str, dict[int, int]] = {}
        for pid in data_kpts["people"]:
            sf = data_kpts["people"][pid]["successful_frames"]
            person_inv_map[pid] = {int(fi): oi for oi, fi in enumerate(sf)}

        depths_per_person: dict[str, list] = {
            k: [] for k in data_kpts["people"]
        }
        masks_per_person: dict[str, list] = {
            k: [] for k in data_kpts["people"]
        }

        logger.info(
            "Extracting depth for %d frames (step=%d)...",
            len(frames_idx),
            frame_step,
        )

        for i in tqdm(
            range(0, len(frames_idx), frame_step),
            desc="Depth chunks",
            disable=not cfg.device.startswith("cuda"),
        ):
            chunk_idxs = frames_idx[i : i + frame_step]
            frames = _to_numpy_batch(vid.get_batch(chunk_idxs))

            depth_maps = self._model.infer_video_depth(
                frames,
                target_fps,
                input_size=cfg.input_size,
                device=cfg.device,
                fp32=cfg.fp32,
            )[0]  # (T_chunk, H, W)

            for pid in data_kpts["people"]:
                kp_idxs, depth_idxs = [], []
                for ii, fi in enumerate(chunk_idxs):
                    if fi in person_inv_map[pid]:
                        kp_idxs.append(person_inv_map[pid][fi])
                        depth_idxs.append(ii)

                if kp_idxs:
                    kp_xy = data_kpts["people"][pid]["keypoints"][kp_idxs, :, :2]
                    sampled, mask = _sample_2d_depth(
                        depth_maps[depth_idxs], kp_xy
                    )
                    depths_per_person[pid].append(sampled)
                    masks_per_person[pid].append(mask)

        # -- Concatenate and write --
        with h5py.File(str(output_path), "w") as hf:
            hf.attrs["video_path"] = str(video_path)
            hf.attrs["h5_keypoints"] = str(rtm_h5)
            hf.attrs["encoder"] = cfg.encoder

            for pid in depths_per_person:
                if not depths_per_person[pid]:
                    continue
                d = np.concatenate(depths_per_person[pid]).astype(np.float32)
                m = np.concatenate(masks_per_person[pid]).astype(np.float32)

                grp = hf.create_group(pid)
                grp.create_dataset(
                    "depths", data=d, compression="gzip", compression_opts=4
                )
                grp.create_dataset(
                    "depths_mask", data=m, compression="gzip", compression_opts=4
                )
                grp.create_dataset(
                    "successful_frames",
                    data=np.array(
                        data_kpts["people"][pid]["successful_frames"],
                        dtype=np.int32,
                    ),
                    compression="gzip",
                    compression_opts=4,
                )

        logger.info("Depth H5 saved to %s", output_path)
        return output_path

    def close(self) -> None:
        """Release GPU resources."""
        self._model = None
        torch.cuda.empty_cache()
