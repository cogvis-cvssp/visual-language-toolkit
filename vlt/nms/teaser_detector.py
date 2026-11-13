"""TEASER-based non-manual-signal detector (the default ``"teaser"`` backend).

Signal-processing detection (not a learned model) over the TEASER FLAME face
stream, optionally fused with NLF eye pose for gaze. Wraps the former
``vlt.nms.runner.detect_nms`` / ``export_results`` as a class + config.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from vlt._stability import experimental
from vlt.nms.base import BaseNMSDetector, DetectionResult, NMSConfig
from vlt.nms.constants import ALL_DETECTORS, FPS, THRESHOLD_DEFAULTS
from vlt.nms.detectors.blinks import detect_blinks
from vlt.nms.detectors.pipeline import detect_all_nms
from vlt.nms.io.exporters import export_csv, export_elan, export_json
from vlt.nms.io.loaders import load_smpl_eye_data, load_teaser_data, resolve_smpl_path
from vlt.nms.processing.adaptive import compute_adaptive_thresholds
from vlt.nms.processing.validity import compute_validity_mask, segment_valid_regions

logger = logging.getLogger(__name__)


@dataclass
class TeaserNMSConfig(NMSConfig):
    """Config for :class:`NonManualSignalDetector` (no extra fields today)."""


def _read_fps(h5_path: str) -> float | None:
    """Read the source video frame rate from a TEASER H5's attrs, if present."""
    try:
        import h5py

        with h5py.File(h5_path, "r") as f:
            value = f.attrs.get("fps")
        return float(value) if value is not None else None
    except (OSError, KeyError, ValueError, TypeError):
        return None


@experimental
class NonManualSignalDetector(BaseNMSDetector):
    """Detect blinks + non-manual signals from a TEASER FLAME H5."""

    config: TeaserNMSConfig

    def __init__(self, config: TeaserNMSConfig | None = None):
        super().__init__(config or TeaserNMSConfig())

    @property
    def name(self) -> str:
        return "teaser"

    def detect(self, h5_path: str | Path) -> DetectionResult:
        h5_path = str(h5_path)
        cfg = self.config
        if not Path(h5_path).exists():
            raise FileNotFoundError(f"HDF5 file not found: {h5_path}")

        # Read the true frame rate from the TEASER H5 so detector-computed
        # duration_ms/width_ms metadata is correct for any video.
        fps = _read_fps(h5_path)
        if fps is None or fps <= 0:
            fps = FPS

        # Parse detectors.
        if cfg.detectors is not None:
            det_set = set(cfg.detectors)
            if "all" in det_set:
                det_set = ALL_DETECTORS.copy()
                run_blinks = True
            else:
                run_blinks = "blink" in det_set
                det_set.discard("blink")
                det_set &= ALL_DETECTORS
            nms_detectors = det_set if det_set else None
            run_nms = nms_detectors is not None
        else:
            run_blinks = True
            nms_detectors = None
            run_nms = False

        # Load data.
        eyelid, successful_frames, boxes, pose, scores, expression, jaw_pose, quality = (
            load_teaser_data(
                h5_path,
                cfg.person,
                load_expression=True,
                load_nms=run_nms,
            )
        )

        skip_blinks = False
        if quality.active_eye == -1:
            if not run_nms:
                return DetectionResult([], [], quality)
            skip_blinks = True

        # Load SMPL eye gaze data.
        leye_pose, reye_pose = None, None
        if run_nms and not cfg.no_gaze:
            resolved_smpl = None
            if cfg.smpl_path:
                p = Path(cfg.smpl_path)
                if p.exists():
                    resolved_smpl = p
            if resolved_smpl is None:
                root = Path(cfg.smpl_root) if cfg.smpl_root else None
                resolved_smpl = (
                    resolve_smpl_path(h5_path, root) if root else resolve_smpl_path(h5_path)
                )
            if resolved_smpl is not None:
                leye_pose, reye_pose = load_smpl_eye_data(
                    resolved_smpl,
                    successful_frames,
                    boxes,
                )

        # Validity masks.
        valid = compute_validity_mask(
            eyelid,
            scores,
            pose,
            min_score=cfg.min_score,
            yaw_limit=cfg.yaw_limit,
            require_eyelid=True,
        )

        if run_nms:
            nms_valid = compute_validity_mask(
                eyelid,
                scores,
                pose,
                min_score=max(0.30, cfg.min_score - 0.20),
                yaw_limit=cfg.yaw_limit,
                require_eyelid=False,
            )
        else:
            nms_valid = valid

        # Segment valid regions.
        segments = segment_valid_regions(valid, min_segment=cfg.min_segment)
        nms_segments = (
            segment_valid_regions(nms_valid, min_segment=cfg.min_segment) if run_nms else segments
        )

        if not segments and not (run_nms and nms_segments):
            return DetectionResult([], [], quality)

        # Adaptive thresholds.
        user_thresholds = cfg.thresholds or {}

        if cfg.no_adaptive:
            adaptive: dict[str, float] = {}
        else:
            adaptive = compute_adaptive_thresholds(
                pose,
                jaw_pose,
                expression,
                nms_valid if run_nms else valid,
                eyelid=eyelid,
            )

        def _pick(user_val, key):
            """Use user override > adaptive > default."""
            if key in user_thresholds:
                return user_thresholds[key]
            if user_val is not None:
                return user_val
            return adaptive.get(key, THRESHOLD_DEFAULTS.get(key, 0.0))

        blink_prom = _pick(cfg.prominence, "prominence")

        # Detect blinks.
        blinks = []
        if run_blinks and not skip_blinks and segments:
            blinks = detect_blinks(
                eyelid,
                successful_frames,
                valid,
                segments,
                sigma=cfg.sigma,
                prominence=blink_prom,
                min_distance=cfg.min_distance,
                min_width=cfg.min_width,
                max_width=cfg.max_width,
                expression=expression,
                fps=fps,
            )

        # Detect NMS events.
        nms_events = []
        if run_nms and nms_detectors:
            nms_events = detect_all_nms(
                pose,
                jaw_pose,
                expression,
                successful_frames,
                nms_valid,
                nms_segments,
                detectors=nms_detectors,
                nod_amplitude=_pick(None, "nod_amplitude"),
                shake_amplitude=_pick(None, "shake_amplitude"),
                tilt_threshold=_pick(None, "tilt_threshold"),
                mouth_threshold=_pick(None, "mouth_threshold"),
                eyebrow_threshold=_pick(None, "eyebrow_threshold"),
                leye_pose=leye_pose,
                reye_pose=reye_pose,
                gaze_threshold=user_thresholds.get("gaze_threshold", 1.5),
                eyelid=eyelid,
                blink_events=blinks,
                squint_threshold=_pick(None, "squint_threshold"),
                lip_threshold=_pick(None, "lip_threshold"),
                fps=fps,
            )

        return DetectionResult(blinks, nms_events, quality)

    def export(
        self,
        result: DetectionResult,
        h5_path: str | Path,
        *,
        output_dir: str | None = None,
        eaf_path: str | None = None,
        formats: list[str] | None = None,
        participant_id: str | None = None,
        media_path: str = "",
    ) -> dict[str, str]:
        h5_path = str(h5_path)
        if not formats:
            return {}

        stem = Path(h5_path).stem

        # Read the true frame rate from the TEASER H5 so ELAN timestamps are
        # correct for any video.
        fps = _read_fps(h5_path)

        blinks = result.blinks
        nms_events = result.nms_events
        export_paths: dict[str, str] = {}

        for fmt in formats:
            fmt = fmt.lower().strip()
            if fmt == "elan":
                if eaf_path:
                    path = eaf_path
                elif output_dir:
                    path = str(Path(output_dir) / f"{stem}_nms.eaf")
                else:
                    raise ValueError("Provide output_dir or eaf_path to export ELAN")
                Path(path).parent.mkdir(parents=True, exist_ok=True)
                export_elan(
                    blinks,
                    path,
                    media_path=media_path,
                    nms_events=nms_events if nms_events else None,
                    participant_id=participant_id,
                    h5_path=h5_path,
                    fps=fps,
                )
                export_paths["elan"] = path
            elif fmt == "csv":
                if not output_dir:
                    raise ValueError("Provide output_dir to export CSV")
                Path(output_dir).mkdir(parents=True, exist_ok=True)
                path = str(Path(output_dir) / f"{stem}_nms.csv")
                export_csv(blinks, path, nms_events=nms_events if nms_events else None)
                export_paths["csv"] = path
            elif fmt == "json":
                if not output_dir:
                    raise ValueError("Provide output_dir to export JSON")
                Path(output_dir).mkdir(parents=True, exist_ok=True)
                path = str(Path(output_dir) / f"{stem}_nms.json")
                export_json(blinks, path, nms_events=nms_events if nms_events else None)
                export_paths["json"] = path

        return export_paths
