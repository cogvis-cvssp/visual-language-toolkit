"""TEASER face processor: MediaPipe detection + crop/warp + TeaserEncoder.

Analogous to ``wilor_deps/wilor_processor.py`` — bundles detection,
pre-processing, and encoding into a single ``process_frames`` call.

Ported from TEASER ``demo_video.py``.  Uses MediaPipe FaceLandmarker for
face detection with multi-face tracking support.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


@dataclass
class TeaserProcessorConfig:
    """Configuration for :class:`TeaserProcessorOptimized`."""

    checkpoint_path: str = ""
    input_image_size: int = 224
    crop_scale: float = 1.4
    detection_confidence: float = 0.5
    use_amp: bool = True
    max_faces: int = 10
    iou_match_threshold: float = 0.3
    max_missed_frames: int = 5


# ---------------------------------------------------------------------------
# Batched crop / warp helpers  (GPU, no loops)
# ---------------------------------------------------------------------------


def crop_face_batched(
    landmarks: torch.Tensor,
    scale: float = 1.0,
    image_size: int = 224,
) -> torch.Tensor:
    """Compute similarity-transform matrices from landmark bounding boxes.

    Args:
        landmarks: ``(B, N, 2)`` — face landmarks or 2-corner
            bounding boxes ``(B, 2, 2)`` reshaped.
        scale: Padding scale factor (1.4 is standard for TEASER).
        image_size: Output crop size.

    Returns:
        ``(B, 3, 3)`` forward transformation matrices (src → dst).
    """
    B = landmarks.shape[0]
    device = landmarks.device

    min_xy, _ = torch.min(landmarks, dim=1)  # (B, 2)
    max_xy, _ = torch.max(landmarks, dim=1)  # (B, 2)

    left = min_xy[:, 0]
    right = max_xy[:, 0]
    top = min_xy[:, 1]
    bottom = max_xy[:, 1]

    old_size = (right - left + bottom - top) / 2.0
    center_x = right - (right - left) / 2.0
    center_y = bottom - (bottom - top) / 2.0
    size = (old_size * scale).long()

    dst_width = float(image_size - 1)
    s = dst_width / size.float()

    src_origin_x = center_x - (size / 2.0)
    src_origin_y = center_y - (size / 2.0)

    tx = -s * src_origin_x
    ty = -s * src_origin_y

    tform = torch.eye(3, device=device).repeat(B, 1, 1)
    tform[:, 0, 0] = s
    tform[:, 1, 1] = s
    tform[:, 0, 2] = tx
    tform[:, 1, 2] = ty

    return tform


def warp_batched(
    images: torch.Tensor,
    tforms: torch.Tensor,
    output_size: tuple[int, int] = (224, 224),
) -> torch.Tensor:
    """Batched affine warp via ``F.affine_grid`` / ``F.grid_sample``.

    Equivalent to ``skimage.transform.warp(img, tform.inverse, ...)``.

    Args:
        images: ``(B, 3, H, W)`` float tensor.
        tforms: ``(B, 3, 3)`` forward transform matrices.
        output_size: ``(H_out, W_out)``.

    Returns:
        ``(B, 3, H_out, W_out)`` warped images.
    """
    H_out, W_out = output_size
    device = images.device
    B, C, H_in, W_in = images.shape

    M_inv = torch.inverse(tforms)

    # Normalisation matrices: pixel coords ↔ [-1, 1]
    N_dst = torch.eye(3, device=device).repeat(B, 1, 1)
    N_dst[:, 0, 0] = (W_out - 1) / 2.0
    N_dst[:, 0, 2] = (W_out - 1) / 2.0
    N_dst[:, 1, 1] = (H_out - 1) / 2.0
    N_dst[:, 1, 2] = (H_out - 1) / 2.0

    N_src = torch.eye(3, device=device).repeat(B, 1, 1)
    N_src[:, 0, 0] = 2.0 / (W_in - 1)
    N_src[:, 0, 2] = -1.0
    N_src[:, 1, 1] = 2.0 / (H_in - 1)
    N_src[:, 1, 2] = -1.0

    theta_mat = torch.bmm(N_src, torch.bmm(M_inv, N_dst))
    theta = theta_mat[:, :2, :]  # (B, 2, 3)

    grid = F.affine_grid(theta, torch.Size((B, C, H_out, W_out)), align_corners=True)
    return F.grid_sample(images, grid, align_corners=True, padding_mode="zeros")


# ---------------------------------------------------------------------------
# IoU helper
# ---------------------------------------------------------------------------


def _box_iou(box_a: torch.Tensor, box_b: torch.Tensor) -> float:
    """Compute IoU between two ``(4,)`` xyxy boxes on CPU."""
    x1 = max(float(box_a[0]), float(box_b[0]))
    y1 = max(float(box_a[1]), float(box_b[1]))
    x2 = min(float(box_a[2]), float(box_b[2]))
    y2 = min(float(box_a[3]), float(box_b[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = float(box_a[2] - box_a[0]) * float(box_a[3] - box_a[1])
    area_b = float(box_b[2] - box_b[0]) * float(box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


# ---------------------------------------------------------------------------
# MediaPipe face detector (tasks API, mediapipe >= 0.10.20)
# ---------------------------------------------------------------------------

_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_detector/blaze_face_short_range/float16/latest/"
    "blaze_face_short_range.tflite"
)


def _init_mediapipe_detector(confidence: float = 0.5):
    """Create a MediaPipe tasks API ``FaceDetector``.

    Uses the short-range BlazeFace model.  Distant faces (> 2 m) are
    handled at detection time by ``_detect_faces_mediapipe`` which applies
    multi-scale centre-crop detection (see that function's docstring).
    """
    from pathlib import Path

    import mediapipe as mp

    cache_dir = Path.home() / ".cache" / "sltk" / "mediapipe"
    model_path = cache_dir / "blaze_face_short_range.tflite"
    if not model_path.exists():
        import urllib.request

        cache_dir.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(_MODEL_URL, str(model_path))

    base_options = mp.tasks.BaseOptions(model_asset_path=str(model_path))
    options = mp.tasks.vision.FaceDetectorOptions(
        base_options=base_options,
        min_detection_confidence=confidence,
    )
    return mp.tasks.vision.FaceDetector.create_from_options(options)


def _detect_faces_mediapipe(
    detector,
    frame_rgb: np.ndarray,
) -> tuple[list[np.ndarray], list[float]] | None:
    """Run MediaPipe face detection with multi-scale centre-crop fallback.

    The short-range BlazeFace model only reliably detects faces within
    ~2 m.  For sign-language video where the signer is typically 1-4 m
    away, a single detection pass misses most frames.  When the full
    frame yields no detection, this function retries on a 60 % centre
    crop (effectively 1.7× zoom) which brings distant faces into range.

    Args:
        detector: ``mp.tasks.vision.FaceDetector`` instance.
        frame_rgb: ``(H, W, 3)`` uint8 RGB.

    Returns:
        ``(boxes, scores)`` where ``boxes`` is a list of ``(2, 2)`` arrays
        ``[[x_min, y_min], [x_max, y_max]]``, or ``None`` if no face found.
    """
    import mediapipe as mp

    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
    result = detector.detect(mp_img)

    boxes: list[np.ndarray] = []
    scores: list[float] = []

    if result.detections:
        for det in result.detections:
            bb = det.bounding_box
            boxes.append(
                np.array(
                    [[bb.origin_x, bb.origin_y],
                     [bb.origin_x + bb.width, bb.origin_y + bb.height]],
                    dtype=np.float32,
                )
            )
            scores.append(det.categories[0].score)
        return boxes, scores

    # Multi-scale fallback: 60 % centre crop ≈ 1.7× zoom
    h, w = frame_rgb.shape[:2]
    crop_ratio = 0.6
    ch, cw = int(h * crop_ratio), int(w * crop_ratio)
    y_off = (h - ch) // 2
    x_off = (w - cw) // 2
    crop = frame_rgb[y_off : y_off + ch, x_off : x_off + cw].copy()

    mp_crop = mp.Image(image_format=mp.ImageFormat.SRGB, data=crop)
    result = detector.detect(mp_crop)

    if not result.detections:
        return None

    # Map crop-space coordinates back to original frame
    for det in result.detections:
        bb = det.bounding_box
        boxes.append(
            np.array(
                [[bb.origin_x + x_off, bb.origin_y + y_off],
                 [bb.origin_x + bb.width + x_off, bb.origin_y + bb.height + y_off]],
                dtype=np.float32,
            )
        )
        scores.append(det.categories[0].score)
    return boxes, scores


# ---------------------------------------------------------------------------
# Multi-face tracker state
# ---------------------------------------------------------------------------


@dataclass
class _Track:
    prev_box: torch.Tensor
    missed: int = 0


# ---------------------------------------------------------------------------
# Processor
# ---------------------------------------------------------------------------


class TeaserProcessorOptimized:
    """Bundles MediaPipe face detection and TeaserEncoder inference.

    Supports multiple faces per frame via greedy IoU tracking.
    ``frame_idx[fid] = [start, count]`` maps each absolute frame index
    to its slice in the flat detection arrays.

    Usage::

        cfg = TeaserProcessorConfig(checkpoint_path=...)
        proc = TeaserProcessorOptimized(cfg, torch.device("cuda:0"))
        results = proc.process_frames(frames_list, frame_indices)
    """

    def __init__(self, config: TeaserProcessorConfig, device: torch.device) -> None:
        self.config = config
        self.device = device

        self.detector = _init_mediapipe_detector(config.detection_confidence)

        from sltk.extraction.teaser_deps.teaser_encoder import TeaserEncoder

        self.model = TeaserEncoder().to(device)
        checkpoint = torch.load(config.checkpoint_path, map_location=device, weights_only=False)
        encoder_state = {
            k.replace("teaser_encoder.", ""): v
            for k, v in checkpoint.items()
            if "teaser_encoder" in k
        }
        self.model.load_state_dict(encoder_state)
        self.model.eval()
        logger.info(
            "TEASER encoder loaded (%d params)", sum(p.numel() for p in self.model.parameters())
        )

    # -----------------------------------------------------------------------
    # Main entry point
    # -----------------------------------------------------------------------

    def process_frames(
        self,
        frames: list[np.ndarray],
        frame_indices: list[int],
    ) -> dict[str, Any]:
        """Run detection + tracking + encoding on a list of BGR uint8 frames.

        Supports multiple faces per frame.  Detections are stored flat across
        all frames; ``frame_idx[fid] = [start, count]`` gives the slice for
        frame ``fid``.

        Args:
            frames: List of ``(H, W, 3)`` BGR uint8 numpy arrays.
            frame_indices: Corresponding absolute frame indices (non-decreasing).

        Returns:
            Results dict ready for H5 serialisation.
        """
        total_frames = len(frames)

        from tqdm import tqdm

        tracks: list[_Track] = []

        # flat accumulators — one entry per accepted detection
        enc_img_idx: list[int] = []         # index into `frames`
        enc_boxes: list[torch.Tensor] = []
        enc_scores: list[torch.Tensor] = []
        enc_fid: list[int] = []             # absolute frame index

        for i, frame_bgr in tqdm(enumerate(frames), total=total_frames, desc="Face detection"):
            frame_rgb = frame_bgr[:, :, ::-1].copy()  # BGR → RGB
            detection = _detect_faces_mediapipe(self.detector, frame_rgb)

            if detection is None:
                for t in tracks:
                    t.missed += 1
                tracks = [t for t in tracks if t.missed < self.config.max_missed_frames]
                continue

            bboxes, scores = detection
            det_boxes = [
                torch.tensor(
                    [b[0, 0], b[0, 1], b[1, 0], b[1, 1]], dtype=torch.float32
                )
                for b in bboxes
            ]
            n_d = len(det_boxes)

            if not tracks:
                for box in det_boxes[: self.config.max_faces]:
                    tracks.append(_Track(prev_box=box))
                accepted_dets: list[int] = list(range(min(n_d, self.config.max_faces)))
            else:
                n_t = len(tracks)
                iou_mat = np.zeros((n_t, n_d))
                for ti, track in enumerate(tracks):
                    for di, det_box in enumerate(det_boxes):
                        iou_mat[ti, di] = _box_iou(track.prev_box, det_box)

                matched_t2d: dict[int, int] = {}
                accepted_set: set[int] = set()
                working = iou_mat.copy()
                for _ in range(min(n_t, n_d)):
                    if working.max() < self.config.iou_match_threshold:
                        break
                    flat = int(np.argmax(working))
                    ti, di = divmod(flat, n_d)
                    matched_t2d[ti] = di
                    accepted_set.add(di)
                    working[ti, :] = -1.0
                    working[:, di] = -1.0

                for ti, track in enumerate(tracks):
                    if ti in matched_t2d:
                        track.prev_box = det_boxes[matched_t2d[ti]]
                        track.missed = 0
                    else:
                        track.missed += 1

                # Spawn new tracks for unmatched detections within capacity
                for di in range(n_d):
                    if di not in accepted_set and len(tracks) < self.config.max_faces:
                        tracks.append(_Track(prev_box=det_boxes[di]))
                        accepted_set.add(di)

                tracks = [t for t in tracks if t.missed < self.config.max_missed_frames]
                accepted_dets = sorted(accepted_set)

            fid = frame_indices[i]
            for di in accepted_dets:
                enc_img_idx.append(i)
                enc_boxes.append(det_boxes[di])
                enc_scores.append(torch.tensor(scores[di], dtype=torch.float32))
                enc_fid.append(fid)

        if not enc_boxes:
            return self._empty_results(total_frames)

        # --- Crop & warp using bounding boxes ---
        boxes_tensor = torch.stack(enc_boxes).reshape(-1, 2, 2).to(self.device)
        tforms = crop_face_batched(
            boxes_tensor,
            scale=self.config.crop_scale,
            image_size=self.config.input_image_size,
        )

        images_tensor = (
            torch.from_numpy(np.stack([frames[idx] for idx in enc_img_idx]))
            .permute(0, 3, 1, 2)
            .to(torch.float32)
            .to(self.device)[:, [2, 1, 0]]  # BGR → RGB
            / 255.0
        )
        size = self.config.input_image_size
        cropped = warp_batched(images_tensor, tforms, output_size=(size, size))

        # --- Encode ---
        with torch.no_grad():
            if self.config.use_amp and self.device.type != "mps":
                with torch.autocast(device_type=self.device.type):
                    outputs = self.model(cropped)
            else:
                outputs = self.model(cropped)

        return self._assemble_results(
            outputs["jaw_params"].cpu(),
            outputs["expression_params"].cpu(),
            outputs["eyelid_params"].cpu(),
            outputs["shape_params"].cpu(),
            outputs["pose_params"].cpu(),
            outputs["cam"].cpu(),
            enc_boxes,
            enc_scores,
            enc_fid,
            total_frames,
        )

    # -----------------------------------------------------------------------
    # Helpers
    # -----------------------------------------------------------------------

    @staticmethod
    def _empty_results(total_frames: int) -> dict[str, Any]:
        return {
            "flame": {
                "jaw_pose": np.zeros((0, 3), dtype=np.float32),
                "expression": np.zeros((0, 50), dtype=np.float32),
                "eyelid_params": np.zeros((0, 2), dtype=np.float32),
                "shape": np.zeros((0, 300), dtype=np.float32),
            },
            "pose_params": np.zeros((0, 3), dtype=np.float16),
            "cam": np.zeros((0, 3), dtype=np.float16),
            "boxes": np.zeros((0, 4), dtype=np.float16),
            "boxes_scores": np.zeros((0,), dtype=np.float16),
            "successful_frames": np.array([], dtype=np.int32),
            "frame_idx": np.zeros((total_frames, 2), dtype=np.int32),
            "num_detections": 0,
        }

    @staticmethod
    def _assemble_results(
        jaw: torch.Tensor,
        expr: torch.Tensor,
        eyelid: torch.Tensor,
        shape: torch.Tensor,
        pose: torch.Tensor,
        cam: torch.Tensor,
        all_boxes: list[torch.Tensor],
        all_scores: list[torch.Tensor],
        enc_fid: list[int],
        total_frames: int,
    ) -> dict[str, Any]:
        boxes = torch.stack(all_boxes).numpy().astype(np.float16)
        scores = torch.stack(all_scores).numpy().astype(np.float16)
        sf = np.array(enc_fid, dtype=np.int32)

        # enc_fid is in non-decreasing frame order (frames processed sequentially)
        frame_idx = np.zeros((total_frames, 2), dtype=np.int32)
        i = 0
        while i < len(sf):
            fid = int(sf[i])
            start = i
            while i < len(sf) and sf[i] == fid:
                i += 1
            if 0 <= fid < total_frames:
                frame_idx[fid] = [start, i - start]

        return {
            "flame": {
                "jaw_pose": jaw.numpy().astype(np.float32),
                "expression": expr.numpy().astype(np.float32),
                "eyelid_params": eyelid.numpy().astype(np.float32),
                "shape": shape.numpy().astype(np.float32),
            },
            "pose_params": pose.numpy().astype(np.float16),
            "cam": cam.numpy().astype(np.float16),
            "boxes": boxes,
            "boxes_scores": scores,
            "successful_frames": sf,
            "frame_idx": frame_idx,
            "num_detections": len(sf),
        }
