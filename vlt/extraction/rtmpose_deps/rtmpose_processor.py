"""RTMPose whole-body keypoint processor.

Wraps rtmlib's YOLOX + RTMPose ONNX pipeline to extract 133 COCO-WholeBody
keypoints per person per frame.  Requires only onnxruntime-gpu / onnxruntime
(or opencv-dnn),
no mmpose/mmcv/mmengine needed.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np

from vlt.extraction.rtmpose_deps.rtmlib.tools.object_detection import YOLOX
from vlt.extraction.rtmpose_deps.rtmlib.tools.pose_estimation import RTMPose
from vlt.extraction.rtmpose_deps.rtmlib.tools.solution.wholebody import Wholebody

logger = logging.getLogger(__name__)

_WHOLEBODY_MODES = Wholebody.MODE


def _torch_device_to_rtmlib(device: str) -> str:
    """Convert a torch-style device string to a rtmlib device string."""
    if device.startswith("cuda"):
        return "cuda"
    return "cpu"


def _resolve_onnxruntime_device(rtmlib_device: str) -> str:
    """Return the device onnxruntime can actually run on.

    onnxruntime silently falls back to CPU when ``CUDAExecutionProvider`` is
    missing (the CPU-only ``onnxruntime`` package is installed, or the CUDA/cuDNN
    libraries are not found).  Detect that up front and warn loudly instead.
    """
    if rtmlib_device != "cuda":
        return rtmlib_device
    import onnxruntime as ort

    available = ort.get_available_providers()
    if "CUDAExecutionProvider" in available:
        return "cuda"
    logger.warning(
        "CUDA was requested for RTMPose but onnxruntime has no CUDAExecutionProvider "
        "(available: %s), so inference will run on CPU and be much slower.  Install "
        "the GPU build: `pip uninstall -y onnxruntime && pip install onnxruntime-gpu` "
        "(if the provider is still missing, the CUDA/cuDNN libraries it was built "
        "against are not found; `pip install \"onnxruntime-gpu[cuda,cudnn]\"` bundles them).",
        ", ".join(available),
    )
    return "cpu"


@dataclass
class RTMPoseProcessorConfig:
    """Configuration for :class:`RTMPoseProcessor`."""

    mode: str = "balanced"
    backend: str = "onnxruntime"
    kpt_thr: float = 0.5
    bbox_thr: float = 0.7
    kp_dtype: type = np.float16
    pose_batch_size: int = 0  # 0 = batch all crops in one call; >0 = sub-batch size


class RTMPoseProcessor:
    """rtmlib-based whole-body keypoint extraction.

    Uses YOLOX for person detection and RTMPose (rtmw-x ONNX) for pose
    estimation.  No mmpose/mmcv dependency.

    Usage::

        cfg = RTMPoseProcessorConfig()
        proc = RTMPoseProcessor(cfg, device="cuda:0")
        result = proc.process_frames(frames, frame_indices)

    Args:
        config: Processor configuration.
        device: Torch-style device string (``"cuda:0"``, ``"cpu"``).
    """

    def __init__(self, config: RTMPoseProcessorConfig, device: str = "cuda:0") -> None:
        self.config = config
        self.device = device

        rtmlib_device = _torch_device_to_rtmlib(device)
        if config.backend == "onnxruntime":
            rtmlib_device = _resolve_onnxruntime_device(rtmlib_device)
        mode_cfg = _WHOLEBODY_MODES[config.mode]

        self._det_model = YOLOX(
            mode_cfg["det"],
            model_input_size=mode_cfg["det_input_size"],
            score_thr=config.bbox_thr,
            backend=config.backend,
            device=rtmlib_device,
        )
        self._pose_model = RTMPose(
            mode_cfg["pose"],
            model_input_size=mode_cfg["pose_input_size"],
            backend=config.backend,
            device=rtmlib_device,
        )
        logger.info(
            "RTMPose (rtmlib) loaded: mode=%s, backend=%s, device=%s",
            config.mode,
            config.backend,
            rtmlib_device,
        )

    def process_frames(
        self,
        frames: list[np.ndarray],
        frame_indices: list[int],
    ) -> dict[str, Any]:
        """Run rtmlib inference on a list of frames.

        Detection runs per-frame; pose estimation is batched — all person crops
        across the batch are stacked and sent to the ONNX session in a single
        call (onnxruntime only; other backends fall back to per-crop inference).

        Args:
            frames: List of ``(H, W, 3)`` uint8 BGR numpy arrays.
            frame_indices: Corresponding absolute frame indices.

        Returns:
            Dict with per-frame detection lists:
              - ``all_kp``: list of ``(n_people, 133, 3)`` arrays per frame
              - ``all_bboxes``: list of ``(n_people, 2, 3)`` arrays per frame
              - ``all_bboxes_scores``: list of score lists per frame
              - ``successful_frames_per_person``: ``{person_id: [frame_indices]}``
              - ``num_total_detections``: total count
        """
        cfg = self.config
        kp_dtype = cfg.kp_dtype

        all_kp: list[np.ndarray | list] = []
        all_bboxes: list[np.ndarray | list] = []
        all_bboxes_scores: list[list[float] | list] = []
        successful_frames_per_person: dict[int, list[int]] = {}
        num_total_detections = 0

        # Phase 1: per-frame person detection
        all_bboxes_xyxy = [self._det_model(frame) for frame in frames]

        # Phase 2: batch pose inference across all detected crops
        if cfg.backend == "onnxruntime":
            pose_per_frame = self._run_pose_batch(frames, all_bboxes_xyxy)
        else:
            pose_per_frame = self._run_pose_sequential(frames, all_bboxes_xyxy)
        # frames are no longer needed; drop our reference so the caller's del
        # can reclaim the frame buffers as early as possible.
        del frames

        # Phase 3: package per-frame results
        for abs_idx, bboxes_xyxy, pose in zip(frame_indices, all_bboxes_xyxy, pose_per_frame):
            if len(bboxes_xyxy) == 0 or pose is None:
                all_kp.append([])
                all_bboxes.append([])
                all_bboxes_scores.append([])
                continue

            keypoints, kp_scores = pose  # (N, 133, 2), (N, 133)

            if cfg.kpt_thr > 0:
                low_conf = kp_scores < cfg.kpt_thr
                keypoints[low_conf] = 0.0
                kp_scores[low_conf] = 0.0

            n_det = len(keypoints)
            num_total_detections += n_det

            frame_kp = np.zeros((n_det, 133, 3), dtype=kp_dtype)
            frame_kp[:, :, :2] = keypoints.astype(kp_dtype)
            frame_kp[:, :, 2] = kp_scores.astype(kp_dtype)

            frame_bbox = np.zeros((n_det, 2, 3), dtype=kp_dtype)
            bbox_scores: list[float] = []
            for person_i, bbox in enumerate(bboxes_xyxy):
                frame_bbox[person_i, 0, :2] = bbox[:2].astype(kp_dtype)  # TL xy
                frame_bbox[person_i, 1, :2] = bbox[2:4].astype(kp_dtype)  # BR xy
                frame_bbox[person_i, :, 2] = 1.0  # rtmlib YOLOX drops scores
                bbox_scores.append(1.0)
                successful_frames_per_person.setdefault(person_i, []).append(abs_idx)

            all_kp.append(frame_kp)
            all_bboxes.append(frame_bbox)
            all_bboxes_scores.append(bbox_scores)

        del all_bboxes_xyxy, pose_per_frame
        return {
            "all_kp": all_kp,
            "all_bboxes": all_bboxes,
            "all_bboxes_scores": all_bboxes_scores,
            "successful_frames_per_person": successful_frames_per_person,
            "num_total_detections": num_total_detections,
        }

    def _run_pose_batch(
        self,
        frames: list[np.ndarray],
        all_bboxes_xyxy: list[np.ndarray],
    ) -> list[tuple[np.ndarray, np.ndarray] | None]:
        """Batch RTMPose ONNX inference over all person crops.

        Preprocesses every crop, stacks them into a single ``(N, 3, H, W)``
        tensor, runs the ONNX session once (or in sub-batches when
        ``pose_batch_size > 0``), then scatters results back per frame.

        Returns:
            One ``(keypoints (N,133,2), scores (N,133))`` pair per frame, or
            ``None`` for frames with no detections.
        """
        from vlt.extraction.rtmpose_deps.rtmlib.tools.pose_estimation.post_processings import (
            get_simcc_maximum,
        )

        # Preprocess every crop and record its frame index + affine params
        crops: list[np.ndarray] = []
        meta: list[tuple[int, np.ndarray, np.ndarray]] = []  # (frame_i, center, scale)

        for frame_i, (frame, bboxes) in enumerate(zip(frames, all_bboxes_xyxy)):
            for bbox in bboxes:
                crop_img, center, scale = self._pose_model.preprocess(frame, bbox)
                crops.append(crop_img)
                meta.append((frame_i, center, scale))

        if not crops:
            return [None] * len(frames)

        session = self._pose_model.session
        input_name = session.get_inputs()[0].name
        output_names = [out.name for out in session.get_outputs()]
        model_input_size = np.array(self._pose_model.model_input_size, dtype=np.float32)
        simcc_split_ratio = 2.0
        sub_batch = self.config.pose_batch_size or len(crops)

        all_locs: list[np.ndarray] = []
        all_vals: list[np.ndarray] = []

        for b in range(0, len(crops), sub_batch):
            batch_crops = crops[b : b + sub_batch]
            # (N, H, W, 3) → (N, 3, H, W), float32
            batch_arr = np.ascontiguousarray(
                np.stack([c.transpose(2, 0, 1) for c in batch_crops]),
                dtype=np.float32,
            )
            del batch_crops  # free stacked crops after building the array
            outputs = session.run(output_names, {input_name: batch_arr})
            del batch_arr    # free the ONNX input array after inference
            simcc_x, simcc_y = outputs  # (N, K, Wx), (N, K, Wy)
            locs, vals = get_simcc_maximum(simcc_x, simcc_y)  # (N, K, 2), (N, K)
            del outputs, simcc_x, simcc_y
            all_locs.append(locs)
            all_vals.append(vals)

        del crops  # all crops preprocessed; free before concatenation
        all_locs_arr = np.concatenate(all_locs, axis=0)  # (total_crops, K, 2)
        all_vals_arr = np.concatenate(all_vals, axis=0)   # (total_crops, K)
        del all_locs, all_vals

        # Postprocess each crop with its own affine params
        per_frame_kp: list[list[np.ndarray]] = [[] for _ in frames]
        per_frame_sc: list[list[np.ndarray]] = [[] for _ in frames]

        for crop_i, (frame_i, center, scale) in enumerate(meta):
            kpts = all_locs_arr[crop_i] / simcc_split_ratio  # (K, 2)
            kpts = kpts / model_input_size * scale
            kpts = kpts + center - scale / 2
            per_frame_kp[frame_i].append(kpts)
            per_frame_sc[frame_i].append(all_vals_arr[crop_i])

        results: list[tuple[np.ndarray, np.ndarray] | None] = []
        for frame_i in range(len(frames)):
            kp_list = per_frame_kp[frame_i]
            if kp_list:
                results.append((np.stack(kp_list), np.stack(per_frame_sc[frame_i])))
            else:
                results.append(None)

        return results

    def _run_pose_sequential(
        self,
        frames: list[np.ndarray],
        all_bboxes_xyxy: list[np.ndarray],
    ) -> list[tuple[np.ndarray, np.ndarray] | None]:
        """Per-crop RTMPose inference fallback for non-onnxruntime backends."""
        results: list[tuple[np.ndarray, np.ndarray] | None] = []
        for frame, bboxes in zip(frames, all_bboxes_xyxy):
            if len(bboxes) == 0:
                results.append(None)
                continue
            keypoints, kp_scores = self._pose_model(frame, bboxes=bboxes)
            results.append((keypoints, kp_scores))
        return results
