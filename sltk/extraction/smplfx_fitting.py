"""SMPLFX fitting wrapper for SLTK.

Runs SMPLFX body-model optimisation using outputs from NLF, WiLoR, TEASER,
RTMPose, and (optionally) Video Depth Anything.  Produces optimised SMPL-X
parameters and 3D keypoints that can be consumed by downstream classifiers.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch

from sltk.exceptions import ValidationError

logger = logging.getLogger(__name__)


def _append_h5_datasets(path: Path, datasets: dict[str, np.ndarray]) -> None:
    """Open an existing H5 file and append datasets (creates nested groups as needed)."""
    import h5py

    ck = {"compression": "gzip", "compression_opts": 4}
    with h5py.File(path, "a") as f:
        for name, arr in datasets.items():
            if name in f:
                del f[name]
            parts = name.split("/")
            grp = f
            for part in parts[:-1]:
                grp = grp.require_group(part)
            grp.create_dataset(parts[-1], data=arr.astype(np.float32), **ck)


def _align_smpl_translation(
    transl: torch.Tensor,
    K_old: torch.Tensor,
    K_new: torch.Tensor,
) -> torch.Tensor:
    """Analytically re-align SMPL-X translation from K_old to K_new camera space.

    Ensures the projected body position remains visually consistent when the
    intrinsic matrix is replaced (e.g. by MoGe-estimated intrinsics).

    Args:
        transl: ``(N, 3)`` tensor of original translations.
        K_old: ``(3, 3)`` original intrinsic matrix.
        K_new: ``(3, 3)`` new intrinsic matrix.

    Returns:
        ``(N, 3)`` updated translation tensor.
    """
    fx1, fy1, cx1, cy1 = K_old[0, 0], K_old[1, 1], K_old[0, 2], K_old[1, 2]
    fx2, _fy2, cx2, cy2 = K_new[0, 0], K_new[1, 1], K_new[0, 2], K_new[1, 2]
    t1x, t1y, t1z = transl[:, 0], transl[:, 1], transl[:, 2]
    t2z = t1z * (fx2 / fx1)
    t2x = t1x + (t1z / fx1) * (cx1 - cx2)
    t2y = t1y + (t1z / fy1) * (cy1 - cy2)
    return torch.stack((t2x, t2y, t2z), dim=1)


def _clip_first_dim(x, n: int):
    """Clip the leading (time/frame) dimension of a tensor or array to ``n``."""
    if torch.is_tensor(x):
        return x[:n] if x.ndim >= 1 and x.shape[0] > n else x
    arr = np.asarray(x)
    return arr[:n] if arr.ndim >= 1 and arr.shape[0] > n else x


@dataclass
class SMPLFXFittingConfig:
    """Configuration for SMPLFX optimisation."""

    device: str = "auto"
    max_iters: int = 350
    depth_weight_loss: float = 20.0
    mesh_intersection_weight: float = 100.0
    model_path: str | None = None
    gender: str = "neutral"  # "neutral", "male", or "female"
    segmentation_path: str | None = None
    flame_masks_path: str | None = None
    flame_corr_path: str | None = None
    optimize_hands: bool = False
    optimize_shape: bool = False
    optimize_faces: bool = True
    optimize_body_pose: bool = True
    # Which NLF-detected person to fit when more than one is found:
    # "largest" (default), "confidence", or an int track index (largest-first).
    # See sltk.extraction.smplfx_deps.h5_adapters.summarize_nlf_persons.
    nlf_person: str | int = "largest"
    chunk_size: int = 700
    lr: float = 5e-3
    min_lr: float = 1e-5
    scheduler_patience: int = 10
    print_every: int = 15
    verbose: bool = True

    def __post_init__(self):
        from sltk.utils.device import resolve_device

        self.device = resolve_device(self.device)


class FittingResult(NamedTuple):
    """Result from SMPLFX fitting."""

    smplfx_h5: Path
    num_frames: int


class SMPLFXFitter:
    """Post-processing fitter that optimises SMPLFX from multi-source H5 inputs."""

    name = "smplfx_fitting"

    def __init__(self, config: SMPLFXFittingConfig | None = None) -> None:
        self.config = config or SMPLFXFittingConfig()
        self._resolve_weight_paths()

    def _build_smplx_kwargs_from_params(self, smplx_params: dict) -> dict:
        """Construct SMPLFX kwargs from stored SMPLX params."""
        from .smplfx_deps.utils_smplx import convertSMPLX2SMPLFXKwargs

        cfg = self.config
        betas = smplx_params.get("betas")
        shape = smplx_params.get("shape")
        expression = smplx_params.get("expression")

        num_betas = int(betas.shape[-1]) if isinstance(betas, torch.Tensor) else 10
        num_betas_flame = int(shape.shape[-1]) if isinstance(shape, torch.Tensor) else num_betas
        num_expression = int(expression.shape[-1]) if isinstance(expression, torch.Tensor) else 50

        return convertSMPLX2SMPLFXKwargs(
            {
                "model_path": cfg.model_path,
                "model_type": "smplx",
                "gender": cfg.gender,
                "use_face_contour": False,
                "num_betas": num_betas,
                "num_expression_coeffs": num_expression,
                "use_pca": False,
                "ext": "npz",
                "batch_size": 1,
                "flat_hand_mean": True,
                "use_euler_angles": True,
                "gender_flame": "generic",
                "ext_flame": "pkl",
            },
            num_betas_flame=num_betas_flame,
            v_mask_path_flame=cfg.flame_masks_path,
            corr_fname=cfg.flame_corr_path,
        )

    @staticmethod
    def _infer_num_frames(smplx_params: dict) -> int:
        """Infer temporal length from SMPLX parameter tensors."""
        for key in (
            "body_pose",
            "transl",
            "global_orient",
            "expression",
            "jaw_pose",
            "left_hand_pose",
            "right_hand_pose",
        ):
            value = smplx_params.get(key)
            if isinstance(value, torch.Tensor) and value.ndim >= 1:
                return int(value.shape[0])
        return 0

    # ------------------------------------------------------------------
    # Weight resolution
    # ------------------------------------------------------------------

    def _resolve_weight_paths(self) -> None:
        """Auto-resolve model weight paths from the SLTK weights dir."""
        import os

        from sltk.extraction.weights import WEIGHTS_DIR, get_weight_path

        cfg = self.config

        if cfg.model_path is None:
            # Environment variable takes priority (must point to the directory
            # that contains the smplx/ subdirectory, i.e. model_path+'smplx/')
            env_path = os.environ.get("SLTK_SMPLFX_MODEL")
            if env_path:
                cfg.model_path = env_path if env_path.endswith("/") else env_path + "/"
            else:
                # Search bundled weights dir then HF cache for
                # SMPLX_{GENDER}.npz, trying the configured gender first then
                # "neutral" as a universal fallback.
                # Always include the default cache dir (~/.cache/sltk/weights/)
                # so that SLTK_WEIGHTS_DIR overrides for other weights don't
                # hide an SMPLX model the user placed in the standard location.
                from sltk.weights.hub import _DEFAULT_CACHE_DIR, get_cache_dir

                genders_to_try = [cfg.gender]
                if cfg.gender != "neutral":
                    genders_to_try.append("neutral")

                cache_dir = get_cache_dir()
                search_dirs = [WEIGHTS_DIR, cache_dir]
                if cache_dir != _DEFAULT_CACHE_DIR:
                    search_dirs.append(_DEFAULT_CACHE_DIR)

                resolved = None
                for search_dir in search_dirs:
                    for g in genders_to_try:
                        candidate = search_dir / "smplfx" / "smplx" / f"SMPLX_{g.upper()}.npz"
                        if candidate.exists():
                            resolved = candidate
                            cfg.gender = g
                            break
                    if resolved is not None:
                        break

                if resolved is not None:
                    # SMPLX body_models.py appends 'smplx/' to model_path, so
                    # we need the directory one level above the smplx/ folder.
                    cfg.model_path = str(resolved.parent.parent) + "/"
                else:
                    raise FileNotFoundError(
                        "SMPLX model not found. "
                        "Set SLTK_SMPLFX_MODEL=/path/to/dir/ (the directory "
                        "whose smplx/ sub-folder contains SMPLX_NEUTRAL.npz), "
                        "or place the file at "
                        "~/.cache/sltk/weights/smplfx/smplx/SMPLX_NEUTRAL.npz"
                    )

        if cfg.segmentation_path is None:
            resolved = get_weight_path("smplfx_segmentation")
            if resolved is not None:
                cfg.segmentation_path = str(resolved)
            else:
                print(
                    "smplx_vert_segmentation.json not found – mesh intersection "
                    "loss will be disabled."
                )

        if cfg.flame_masks_path is None:
            resolved = get_weight_path("smplfx_flame_masks")
            if resolved is not None:
                cfg.flame_masks_path = str(resolved)

        if cfg.flame_corr_path is None:
            resolved = get_weight_path("smplfx_flame_corr")
            if resolved is not None:
                cfg.flame_corr_path = str(resolved)

    # ------------------------------------------------------------------
    # Core fitting
    # ------------------------------------------------------------------

    def fit(
        self,
        teaser_h5: str | Path,
        rtm_h5: str | Path,
        nlf_h5: str | Path,
        wilor_h5: str | Path,
        depth_h5: str | Path | None = None,
        output_path: str | Path = ".",
    ) -> FittingResult:
        """Run SMPLFX optimisation.

        Args:
            teaser_h5: Path to TEASER face H5.
            rtm_h5: Path to RTMPose wholebody H5.
            nlf_h5: Path to NLF body H5.
            wilor_h5: Path to WiLoR hands H5.
            depth_h5: Path to per-keypoint depth H5 (optional).
            output_path: Path to output directory.

        Returns:
            ``FittingResult`` with paths and frame count.
        """
        cfg = self.config
        output_dir = Path(output_path).parent
        output_dir.mkdir(parents=True, exist_ok=True)

        # -- 1. Load data through adapters --
        from .smplfx_deps.extraction_utils import (
            replaceKeypointsWeightsWithHandModelSuccess,
        )
        from .smplfx_deps.h5_adapters import (
            load_depth_for_fitting,
            load_nlf_for_fitting,
            load_rtm_for_fitting,
            load_teaser_for_fitting,
            load_wilor_for_fitting,
        )
        from .smplfx_deps.smplx_smoother_optimizer import SMPLXOptimizer
        from .smplfx_deps.utils import (
            convertMMPoseScores2WeightsOpenPose133,
            matrix_to_euler_angles,
        )
        from .smplfx_deps.utils_smplx import (
            SMPLX2DJointMapper,
            convertSMPLX2SMPLFXKwargs,
            remapIndependentHandToBody,
        )
        from .smplfx_deps.vision3d import intrinsic_matrix_from_field_of_view

        logger.info("Loading TEASER data from %s", teaser_h5)
        data_teaser = load_teaser_for_fitting(
            teaser_h5, median_shape=True, jaw_pose="euler", conv="ZYX"
        )

        logger.info("Loading RTMPose data from %s", rtm_h5)
        data_kpts = load_rtm_for_fitting(rtm_h5)

        logger.info("Loading NLF data from %s (person=%r)", nlf_h5, cfg.nlf_person)
        data_nlf = load_nlf_for_fitting(
            nlf_h5, angle_format="euler", conv="ZYX", person=cfg.nlf_person
        )

        logger.info("Loading WiLoR data from %s", wilor_h5)
        data_wilor = load_wilor_for_fitting(wilor_h5)

        # -- 2. Reconcile per-modality frame counts --
        # With the shared decord decode the dense modalities (RTMPose, WiLoR,
        # NLF) should already agree.  A residual mismatch (corrupt clip, partial
        # extraction) is clipped to the common minimum and logged rather than
        # aborting the whole sample.  TEASER is sparse (frame-index scatter), so
        # it does not define the length — its indices are filtered to ``< T``.
        rtm_T = int(data_kpts["people"]["person_0"]["keypoints"].shape[0])
        wilor_T = int(data_wilor.num_frames)
        nlf_T = int(data_nlf.num_frames)
        num_frames = min(rtm_T, wilor_T, nlf_T)
        if len({rtm_T, wilor_T, nlf_T}) > 1:
            logger.warning(
                "Frame-count mismatch across modalities (RTM=%d, WiLoR=%d, "
                "NLF=%d); clipping all to %d.",
                rtm_T,
                wilor_T,
                nlf_T,
                num_frames,
            )
        if num_frames <= 0:
            raise ValidationError(
                "No common frames across modalities "
                f"(RTM={rtm_T}, WiLoR={wilor_T}, NLF={nlf_T})."
            )

        # Clip dense per-frame arrays to the common length.
        for key, val in data_wilor.data["mano"].items():
            data_wilor.data["mano"][key] = _clip_first_dim(val, num_frames)
        for key, val in data_nlf.data["smplx"].items():
            data_nlf.data["smplx"][key] = _clip_first_dim(val, num_frames)

        # Drop TEASER face detections that fall outside the common range,
        # keeping flame rows aligned with their (integer) frame indices.
        teaser_sf = np.asarray(data_teaser["successful_frames"])
        keep_idx = np.where(teaser_sf < num_frames)[0]
        if len(keep_idx) != len(teaser_sf):
            data_teaser["successful_frames"] = teaser_sf[keep_idx]
            for key in list(data_teaser["flame"].keys()):
                if key != "shape":
                    data_teaser["flame"][key] = data_teaser["flame"][key][keep_idx]

        # -- 2b. Prepare 2D keypoints --
        if len(data_kpts["people"]) > 1:
            logger.warning("Multiple people in RTM detections – using person_0 only.")
        kpts_2d = torch.from_numpy(
            data_kpts["people"]["person_0"]["keypoints"][:num_frames]
        ).float()

        mapper = SMPLX2DJointMapper(
            with_hips=False,
            with_legs=False,
            with_top_feet=False,
            with_mp_main_face=False,
            with_hand_palm=False,
            with_shoulders=True,
            detector_name="rtmp",
            use_face_contour=False,
            is_full_face=False,
        )
        kpts_2d = replaceKeypointsWeightsWithHandModelSuccess(
            kpts_2d,
            mapper.rhand_idxs,
            mapper.lhand_idxs,
            data_wilor.data["mano"]["success_r"],
            data_wilor.data["mano"]["success_l"],
        )

        # -- 3. Build SMPLX init --
        smplx_init = data_nlf.data["smplx"]
        smplx_init["expression"] = torch.zeros(
            num_frames, data_teaser["flame"]["expression"].shape[-1]
        )
        smplx_init["eyelid_params"] = torch.zeros(
            num_frames, data_teaser["flame"]["eyelid_params"].shape[-1]
        )
        for key in data_teaser["flame"]:
            if key != "shape":
                smplx_init[key][data_teaser["successful_frames"]] = data_teaser["flame"][key]

        smplx_init["body_pose"] = remapIndependentHandToBody(
            data_wilor.data["mano"]["global_orient_r"],
            data_wilor.data["mano"]["global_orient_l"],
            smplx_init["body_pose"],
            smplx_init["global_orient"],
            "rot",
            "euler",
            conv="ZYX",
        )
        smplx_init["right_hand_pose"] = matrix_to_euler_angles(
            data_wilor.data["mano"]["right_hand_pose"], "ZYX"
        ).flatten(1, -1)
        smplx_init["left_hand_pose"] = matrix_to_euler_angles(
            data_wilor.data["mano"]["left_hand_pose"], "ZYX"
        ).flatten(1, -1)

        smplx_init["shape"] = data_teaser["flame"]["shape"]
        for key in ("betas", "shape", "global_orient", "transl"):
            smplx_init[key] = smplx_init[key].median(0).values[None]

        # -- 4. Keypoint weights --
        # RTMPose confidence scores are in [0, 1] — use quantile-based normalization
        # for all regions (normalize_min_body/hand are pixel-distance-based and wrong here).
        poses_2d_weights_bin = convertMMPoseScores2WeightsOpenPose133(
            kpts_2d[:, None][..., 2].clone(),
            mapper.face_idxs,
            mapper.hand_idxs,
            mapper.body_idxs,
            low_q_face=0.05,
            high_q_face=0.95,
            low_q_body=0.05,
            high_q_body=0.95,
            low_q_hand=0.05,
            high_q_hand=0.95,
        )[..., None]

        # -- 5. SMPLX kwargs --
        smplx_kwargs = convertSMPLX2SMPLFXKwargs(
            {
                "model_path": cfg.model_path,
                "model_type": "smplx",
                "gender": "female",
                "use_face_contour": False,
                "num_betas": smplx_init["betas"].shape[-1],
                "num_expression_coeffs": smplx_init["expression"].shape[-1],
                "use_pca": False,
                "ext": "npz",
                "batch_size": 1,
                "flat_hand_mean": True,
                "use_euler_angles": True,
                "gender_flame": "generic",
                "ext_flame": "pkl",
            },
            num_betas_flame=smplx_init["shape"].shape[-1],
            v_mask_path_flame=cfg.flame_masks_path,
            corr_fname=cfg.flame_corr_path,
        )

        # -- 6. Camera intrinsics --
        nlf_attrs = data_nlf.data.get("_attrs", data_nlf.meta)
        fov = nlf_attrs.get("fov", 55.0)
        fps = float(nlf_attrs.get("fps", 25.0))
        # Use RTMPose/native frame resolution in (H, W) order when available.
        # This matches intrinsic_matrix_from_field_of_view() expectation.
        resolution_hw = data_kpts.get(
            "resolution",
            nlf_attrs.get("resolution", np.array([1080, 1920])),
        )
        if isinstance(resolution_hw, np.ndarray):
            resolution_hw = resolution_hw.tolist()
        else:
            resolution_hw = list(resolution_hw)

        ks = intrinsic_matrix_from_field_of_view(fov, resolution_hw, to_torch=True)[None]
        rts = torch.eye(3, 4)[None]

        # -- 7. Fitting kwargs --
        mesh_weight = cfg.mesh_intersection_weight
        if cfg.segmentation_path is None:
            logger.warning("No segmentation path – disabling mesh intersection loss.")
            mesh_weight = 0.0

        fitting_kwargs: dict = {
            "smplx_kwargs": smplx_kwargs,
            "smplx_params_init": smplx_init,
            "right_hand_constraints": None,
            "left_hand_constraints": None,
            "K": ks,
            "RT": rts,
            "mapper": mapper,
            "poses_2d": kpts_2d[:, None][:, :, mapper.idxs, :2],
            "poses_2d_weights": poses_2d_weights_bin[:, :, mapper.idxs],
            "device": cfg.device,
            "MAX_ITERS": cfg.max_iters,
            "min_lr": cfg.min_lr,
            "chunk_size": cfg.chunk_size,
            "loss_fn": "huber",
            "optimize_shape": cfg.optimize_shape,
            "optimize_hands": cfg.optimize_hands,
            "optimize_smplx_rt": True,
            "OPTIMIZE_RT": True,
            "OPTIMIZE_RT_FIX_CAM_0": False,
            "MESH_INTERSECTION_LOSS_WEIGHT": mesh_weight,
            "other_params_init": {},
            "lr": cfg.lr,
            "SMOOTHNESS_TERMS": [("vertices", "acceleration", 1e2)],
            "is_smplfx": True,
            "keys": np.arange(num_frames),
            "PRINT_EVERY": cfg.print_every,
            "SCHEDULER_PATIENCE": cfg.scheduler_patience,
            "GLOBAL_ORIENT_ZERO_X": True,
            "GLOBAL_ORIENT_FIX_Z": True,
            "body_zero_angles_idxs": [0, 1, 3, 4, 6, 7, 9, 10],
            "LRs": {
                "J_regressor": 0.0,
                "expression": 1e-6,
                "jaw_pose": 1e-5,
                "eyelid_params": 1e-6,
                "body_pose": 5e-3,
            },
            "are_control_points": False,
            "REG_NORM_EXPRESSION_W": 0,
            "BETA_REG_W": 1e-4,
            "USE_SIGMOID_ACTIVATION": False,
            "spacing": 3,
            "APPLY_SMOOTHNESS_ON_CP": True,
            "apply_constraints_before_decode": False,
            "ANGLES_REG_W": 0.0,
            "ANGLES_REG_IDXS": [2, 5, 8, 11, 14, 12, 13],
            "OPTIMIZE_FLAME_SHAPE": False,
            "body_constraints": None,
            "is_single_smplx_rt": True,
            "poses_3d": None,
            "OPTIMIZE_FACES": cfg.optimize_faces,
            "IS_BODY_POSE_6D": False,
            "OPTIMIZE_BODY_POSE": cfg.optimize_body_pose,
            "depths": None,
            "depths_mask": None,
            "DEPTH_LOSS_WEIGHT": 0.0,
            "z_3d": None,
            "Z_3D_LOSS_WEIGHT": 0.0,
            "segmentation_path": cfg.segmentation_path,
            "smplx_model_path": cfg.model_path,
        }

        # -- 8. Depth supervision --
        if depth_h5 is not None and cfg.depth_weight_loss > 0:
            logger.info("Loading depth data from %s", depth_h5)
            depths_data = load_depth_for_fitting(depth_h5)
            depths = _clip_first_dim(depths_data["person_0"]["depths"], num_frames)
            depths_mask = _clip_first_dim(depths_data["person_0"]["depths_mask"], num_frames)
            fitting_kwargs["depths"] = depths[:, mapper.idxs][:, None]
            fitting_kwargs["depths_mask"] = depths_mask[:, mapper.idxs][:, None]
            fitting_kwargs["DEPTH_LOSS_WEIGHT"] = cfg.depth_weight_loss

            # Override K with MoGe-estimated intrinsics when available
            attrs = depths_data.get("attrs", {})
            if "focal_x" in attrs:
                logger.info("Using MoGe-estimated camera intrinsics from depth H5.")
                ks_nlf = ks.clone()  # save original FOV-based K
                ks[0, 0, 0] = float(attrs["focal_x"])
                ks[0, 1, 1] = float(attrs["focal_y"])
                ks[0, 0, 2] = float(attrs["pp_x"])
                ks[0, 1, 2] = float(attrs["pp_y"])
                fitting_kwargs["K"] = ks
                smplx_init["transl"] = _align_smpl_translation(
                    smplx_init["transl"], ks_nlf[0], ks[0]
                )

        elif cfg.depth_weight_loss > 0:
            logger.warning("Depth weight > 0 but no depth H5 provided – depth loss disabled.")

        # -- 9. Run optimisation --
        logger.info("Starting SMPLFX optimisation (%d iters)...", cfg.max_iters)
        fitter = SMPLXOptimizer(**fitting_kwargs)
        optimized_smplx, optimized_others = fitter.optimize()

        # -- 10. Save everything into one H5 --
        self._save_keypoints_h5(
            smplx_kwargs, optimized_smplx, optimized_others, Path(output_path), cfg.device, fps=fps
        )
        logger.info("Saved SMPLFX results to %s", output_path)

        return FittingResult(
            smplfx_h5=Path(output_path),
            num_frames=num_frames,
        )

    def export_from_optimised(
        self,
        optimised_pt: str | Path,
        output_h5: str | Path,
        fps: float = 25.0,
    ) -> FittingResult:
        """Export SMPLFX keypoints/features from an existing optimised .pt file.

        Args:
            optimised_pt: Path to ``smplfx_optimised.pt``.
            output_h5: Output path for ``body_smplfx.h5``.
            fps: Frame rate to embed in the output H5 attrs.

        Returns:
            ``FittingResult`` with regenerated H5 and optional location features.
        """
        optimised_path = Path(optimised_pt)
        output_h5_path = Path(output_h5)
        output_h5_path.parent.mkdir(parents=True, exist_ok=True)

        if not optimised_path.exists():
            raise FileNotFoundError(f"Optimised SMPLFX file not found: {optimised_path}")

        payload = torch.load(
            str(optimised_path),
            map_location="cpu",
            weights_only=False,
        )
        if isinstance(payload, dict) and "smplx" in payload:
            smplx_params = payload["smplx"]
        elif isinstance(payload, dict):
            smplx_params = payload
        else:
            raise TypeError("Unsupported optimised SMPLFX payload type: " f"{type(payload)}")
        if not isinstance(smplx_params, dict):
            raise TypeError("Expected dict for smplx params, got " f"{type(smplx_params)}")

        smplx_kwargs = self._build_smplx_kwargs_from_params(smplx_params)
        others = payload.get("others", {}) if isinstance(payload, dict) else {}
        self._save_keypoints_h5(
            smplx_kwargs=smplx_kwargs,
            smplx_params=smplx_params,
            others=others,
            output_path=output_h5_path,
            device=self.config.device,
            fps=fps,
        )
        num_frames = self._infer_num_frames(smplx_params)
        return FittingResult(
            smplfx_h5=output_h5_path,
            num_frames=num_frames,
        )

    # ------------------------------------------------------------------
    # Extract and save 3D joints
    # ------------------------------------------------------------------

    @staticmethod
    def _save_keypoints_h5(
        smplx_kwargs: dict,
        smplx_params: dict,
        others: dict,
        output_path: Path,
        device: str = "auto",
        fps: float = 25.0,
    ) -> None:
        """Run SMPLFX forward passes and save everything into one H5.

        Writes a canonical schema-2 detection H5 (readable via
        ``load_detections``) containing:
        - ``keypoints_3d`` ``(T, 1, J, 3)`` — camera-space SMPL-X joints
        - ``params/smplx/*`` — optimised SMPL-X parameters ``(T, 1, ...)``
        - ``location_features`` ``(T, 1268, 3)`` — 127 joints + 1141 sampled
          vertices for the location classifier (if vertex forward succeeds)
        - ``camera/RTs`` ``(T, 3, 4)`` — optimised camera extrinsics (if present)

        Args:
            smplx_kwargs: Model constructor arguments.
            smplx_params: Optimised parameter dict.
            others: Extra optimiser outputs (``RTs``, etc.).
            output_path: Where to write the H5 file.
            device: Torch device for the forward pass.
            fps: Frame rate to embed in the H5 attrs.
        """
        from sltk.io import save_detections

        from .smplfx_deps.utils_smplx import getSMPLXOut

        with torch.no_grad():
            out_camera, _model = getSMPLXOut(
                smplx_kwargs,
                device,
                smplx_params,
                BS=512,
                run_with_verts=False,
            )

        joints_3d = out_camera["joints"].cpu().numpy()  # (T, J, 3)
        T, J = joints_3d.shape[:2]

        # Reshape each optimised SMPL-X param to (T, 1, ...) for save_detections.
        # Constant params (shape[0]==1, e.g. betas / global_orient / transl after
        # median) are broadcast to T before adding the detection axis.
        params_2d: dict[str, np.ndarray] = {}
        for key, val in smplx_params.items():
            arr = (
                val.detach().cpu().numpy()
                if torch.is_tensor(val)
                else np.asarray(val, dtype=np.float32)
            )
            if arr.ndim == 0:
                continue
            if arr.shape[0] == 1:
                arr = np.broadcast_to(arr, (T, *arr.shape[1:])).copy()
            if arr.shape[0] == T:
                params_2d[f"smplx/{key}"] = arr[:, np.newaxis]  # (T, 1, ...)

        save_detections(
            output_path,
            valid=np.ones((T, 1), dtype=bool),
            fps=fps,
            extractor="smplfx_fitting",
            keypoint_format=f"smplx_{J}",
            keypoints_3d=joints_3d[:, np.newaxis],  # (T, 1, J, 3)
            params=params_2d or None,
            extra_attrs={"num_joints": J},
        )

        # location_features: 127 body-centred joints → (T, 127, 3)
        try:
            body_centred_params = {
                k: v for k, v in smplx_params.items() if k not in {"transl", "global_orient"}
            }
            with torch.no_grad():
                out_body_centred, _ = getSMPLXOut(
                    smplx_kwargs,
                    device,
                    body_centred_params,
                    BS=512,
                    run_with_verts=False,
                )
            joints = out_body_centred.get("joints")
            if joints is None:
                raise ValueError("SMPLFX body-centred output missing joints.")

            n_frames = int(joints.shape[0])
            if int(joints.shape[1]) < 127:
                pad = torch.zeros(
                    n_frames,
                    127 - int(joints.shape[1]),
                    3,
                    device=joints.device,
                    dtype=joints.dtype,
                )
                location_features = torch.cat([joints, pad], dim=1)
            else:
                location_features = joints[:, :127, :]

            _append_h5_datasets(
                output_path,
                {
                    "location_features": location_features.float().cpu().numpy(),
                },
            )
            logger.info(
                "Saved location_features %s into %s", tuple(location_features.shape), output_path
            )
        except Exception as exc:
            logger.warning("location_features not saved (%s).", exc)

        # Camera params from the optimiser (if present)
        cam_datasets = {}
        rts = others.get("RTs")
        if rts is not None:
            try:
                cam_datasets["camera/RTs"] = (
                    rts.detach().float().cpu().numpy()
                    if torch.is_tensor(rts)
                    else np.asarray(rts, dtype=np.float32)
                )
            except Exception as exc:
                logger.warning("camera/RTs not saved (%s).", exc)
        input_kwargs = others.get("input_kwargs", {})
        K = input_kwargs.get("K")
        if K is not None:
            try:
                K_np = (
                    K.detach().float().cpu().numpy()
                    if torch.is_tensor(K)
                    else np.asarray(K, dtype=np.float32)
                )
                # K may be (1, 3, 3) — store as (3, 3)
                cam_datasets["camera/K"] = K_np.squeeze(0) if K_np.ndim == 3 else K_np
            except Exception as exc:
                logger.warning("camera/K not saved (%s).", exc)
        if cam_datasets:
            _append_h5_datasets(output_path, cam_datasets)

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Release GPU resources."""
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def __enter__(self) -> SMPLFXFitter:
        return self

    def __exit__(self, *_) -> None:
        self.close()
