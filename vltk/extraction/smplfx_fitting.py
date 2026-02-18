"""SMPLFX fitting wrapper for VLTK.

Runs SMPLFX body-model optimisation using outputs from NLF, WiLoR, TEASER,
RTMPose, and (optionally) Video Depth Anything.  Produces optimised SMPL-X
parameters and 3D keypoints that can be consumed by downstream classifiers.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch

logger = logging.getLogger(__name__)


@dataclass
class SMPLFXFittingConfig:
    """Configuration for SMPLFX optimisation."""

    device: str = "cuda:0"
    max_iters: int = 350
    depth_weight_loss: float = 20.0
    mesh_intersection_weight: float = 200.0
    model_path: str | None = None
    segmentation_path: str | None = None
    flame_masks_path: str | None = None
    flame_corr_path: str | None = None
    optimize_hands: bool = False
    optimize_shape: bool = False
    optimize_faces: bool = True
    optimize_body_pose: bool = True
    chunk_size: int = 700
    lr: float = 5e-3
    min_lr: float = 1e-5
    scheduler_patience: int = 10
    print_every: int = 15
    verbose: bool = True


class FittingResult(NamedTuple):
    """Result from SMPLFX fitting."""

    optimised_pt: Path
    smplfx_h5: Path
    num_frames: int


class SMPLFXFitter:
    """Post-processing fitter that optimises SMPLFX from multi-source H5 inputs."""

    name = "smplfx_fitting"

    def __init__(self, config: SMPLFXFittingConfig | None = None) -> None:
        self.config = config or SMPLFXFittingConfig()
        self._resolve_weight_paths()

    # ------------------------------------------------------------------
    # Weight resolution
    # ------------------------------------------------------------------

    def _resolve_weight_paths(self) -> None:
        """Auto-resolve model weight paths from the VLTK weights dir."""
        from vltk.extraction.weights import get_weight_path

        cfg = self.config

        if cfg.model_path is None:
            resolved = get_weight_path("smplfx_model")
            if resolved is not None:
                # The optimizer expects the *directory* containing the model
                # SMPLFX body_models.py uses string concat (model_path+'smplx/')
                # so we need a trailing /
                cfg.model_path = str(resolved.parent.parent) + "/"
            else:
                raise FileNotFoundError(
                    "SMPLX model not found. Set config.model_path or place "
                    "SMPLX_NEUTRAL.npz at vltk/weights/smplfx/smplx/"
                )

        if cfg.segmentation_path is None:
            resolved = get_weight_path("smplfx_segmentation")
            if resolved is not None:
                cfg.segmentation_path = str(resolved)
            else:
                logger.warning(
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
        output_dir: str | Path = ".",
    ) -> FittingResult:
        """Run SMPLFX optimisation.

        Args:
            teaser_h5: Path to TEASER face H5.
            rtm_h5: Path to RTMPose wholebody H5.
            nlf_h5: Path to NLF body H5.
            wilor_h5: Path to WiLoR hands H5.
            depth_h5: Path to per-keypoint depth H5 (optional).
            output_dir: Directory for output files.

        Returns:
            ``FittingResult`` with paths and frame count.
        """
        cfg = self.config
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        pt_path = output_dir / "smplfx_optimised.pt"
        h5_path = output_dir / "body_smplfx.h5"

        # -- 1. Load data through adapters --
        from .smplfx_deps.h5_adapters import (
            load_depth_for_fitting,
            load_nlf_for_fitting,
            load_rtm_for_fitting,
            load_teaser_for_fitting,
            load_wilor_for_fitting,
        )
        from .smplfx_deps.extraction_utils import (
            replaceKeypointsWeightsWithHandModelSuccess,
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

        logger.info("Loading NLF data from %s", nlf_h5)
        data_nlf = load_nlf_for_fitting(nlf_h5, angle_format="euler", conv="ZYX")

        logger.info("Loading WiLoR data from %s", wilor_h5)
        data_wilor = load_wilor_for_fitting(wilor_h5)

        num_frames = data_wilor.num_frames

        # -- 2. Prepare 2D keypoints --
        if len(data_kpts["people"]) > 1:
            logger.warning(
                "Multiple people in RTM detections – using person_0 only."
            )
        kpts_2d = torch.from_numpy(
            data_kpts["people"]["person_0"]["keypoints"]
        ).float()
        assert kpts_2d.shape[0] == num_frames, (
            f"RTM frames ({kpts_2d.shape[0]}) != video frames ({num_frames})"
        )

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
                smplx_init[key][data_teaser["successful_frames"]] = data_teaser[
                    "flame"
                ][key]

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
        poses_2d_weights_bin = convertMMPoseScores2WeightsOpenPose133(
            kpts_2d[:, None][..., 2].clone(),
            mapper.face_idxs,
            mapper.hand_idxs,
            mapper.body_idxs,
            low_q_face=0.05,
            high_q_face=0.95,
            low_q_body=None,
            high_q_body=0.95,
            low_q_hand=None,
            high_q_hand=0.95,
            normalize_min_body=4.0,
            normalize_min_hand=4.5,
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
        resolution = nlf_attrs.get("resolution", np.array([1080, 1920]))
        if isinstance(resolution, np.ndarray):
            resolution = resolution[::-1]  # (H,W) -> (W,H) for intrinsic fn
        else:
            resolution = list(reversed(list(resolution)))

        ks = intrinsic_matrix_from_field_of_view(
            fov, resolution, to_torch=True
        )[None]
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
            depths = depths_data["person_0"]["depths"]
            depths_mask = depths_data["person_0"]["depths_mask"]
            fitting_kwargs["depths"] = depths[:, mapper.idxs][:, None]
            fitting_kwargs["depths_mask"] = depths_mask[:, mapper.idxs][:, None]
            fitting_kwargs["DEPTH_LOSS_WEIGHT"] = cfg.depth_weight_loss
        elif cfg.depth_weight_loss > 0:
            logger.warning(
                "Depth weight > 0 but no depth H5 provided – depth loss disabled."
            )

        # -- 9. Run optimisation --
        logger.info("Starting SMPLFX optimisation (%d iters)...", cfg.max_iters)
        fitter = SMPLXOptimizer(**fitting_kwargs)
        optimized_smplx, optimized_others = fitter.optimize()

        # -- 10. Save optimised params --
        torch.save(
            {"smplx": optimized_smplx, "others": optimized_others},
            pt_path,
        )
        logger.info("Saved optimised params to %s", pt_path)

        # -- 11. Extract 3D keypoints and save as H5 --
        self._save_keypoints_h5(
            smplx_kwargs, optimized_smplx, h5_path, cfg.device
        )
        logger.info("Saved 3D keypoints to %s", h5_path)

        return FittingResult(
            optimised_pt=pt_path,
            smplfx_h5=h5_path,
            num_frames=num_frames,
        )

    # ------------------------------------------------------------------
    # Extract and save 3D joints
    # ------------------------------------------------------------------

    @staticmethod
    def _save_keypoints_h5(
        smplx_kwargs: dict,
        smplx_params: dict,
        output_path: Path,
        device: str = "cuda:0",
    ) -> None:
        """Run SMPLFX forward pass and save 3D joints to H5.

        Args:
            smplx_kwargs: Model constructor arguments.
            smplx_params: Optimised parameter dict.
            output_path: Where to write the H5 file.
            device: Torch device for the forward pass.
        """
        import h5py

        from .smplfx_deps.utils_smplx import getSMPLXOut

        with torch.no_grad():
            out, model = getSMPLXOut(
                smplx_kwargs, device, smplx_params, BS=512, run_with_verts=False
            )

        joints_3d = out["joints"].cpu().numpy()  # (T, J, 3)

        with h5py.File(str(output_path), "w") as hf:
            hf.create_dataset(
                "joints3d",
                data=joints_3d.astype(np.float32),
                compression="gzip",
                compression_opts=4,
            )
            hf.attrs["num_frames"] = joints_3d.shape[0]
            hf.attrs["num_joints"] = joints_3d.shape[1]
            hf.attrs["source"] = "smplfx_fitting"

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Release GPU resources."""
        torch.cuda.empty_cache()
