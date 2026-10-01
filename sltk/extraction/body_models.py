"""Public SMPL-FX body-model class.

A batteries-included wrapper around the vendored SMPL-FX model
(:mod:`sltk.extraction.smplfx_deps.smpl_fx.body_models`) that resolves all of its
weight/asset paths from the SLTK weights registry, so it can be constructed and
called just like the external ``smplx`` body models.

SMPL-FX is SMPL-X (body + hands) with a FLAME head grafted on for detailed face
geometry (jaw, expression, eyelids, teeth, mouth interior). The vendored class
needs a fully-populated kwargs dict (via :func:`convertSMPLX2SMPLFXKwargs`) plus
manually resolved FLAME asset paths; this wrapper fills those in from the weights
registry (``body_models/`` layout, ``SLTK_SMPLFX_MODEL`` env override, HF
auto-download) using the same logic as :class:`~sltk.extraction.SMPLFXFitter`.

Example
-------
    import torch
    from sltk.extraction import SMPLFX

    model = SMPLFX(gender="neutral").eval()          # weights auto-resolved
    out = model(
        betas=torch.zeros(1, 10),
        global_orient=torch.zeros(1, 3),
        body_pose=torch.zeros(1, 21, 3),
    )
    vertices, joints, faces = out.vertices, out.joints, model.faces
"""

from __future__ import annotations

import os
from typing import Any

import torch

from sltk.extraction.smplfx_deps.smpl_fx.body_models import SMPLFX as _VendoredSMPLFX  # noqa: N811
from sltk.extraction.smplfx_deps.utils_smplx import (
    convertSMPLX2SMPLFXKwargs,
    runBatchedSMPLX,
)

__all__ = ["SMPLFX", "create_smplfx"]


def _resolve_smplfx_paths(
    model_path: str | None,
    flame_masks_path: str | None,
    flame_corr_path: str | None,
) -> tuple[str, str | None, str | None]:
    """Resolve the SMPL-X model dir + FLAME asset paths from the weights registry.

    Mirrors ``SMPLFXFitter._resolve_weight_paths`` so the standalone body model
    and the fitter agree on where assets live: the ``body_models/`` layout, the
    ``SLTK_SMPLFX_MODEL`` env override, and HF auto-download.

    Returns the model directory (with a trailing slash, as the vendored SMPL-X
    loader appends ``smplx/`` to it) plus the FLAME mask and correspondence
    paths (``None`` if unresolved, letting the vendored code fall back to the
    flat model_path-adjacent layout).
    """
    from sltk.extraction.weights import get_weight_path

    if model_path is None:
        env_path = os.environ.get("SLTK_SMPLFX_MODEL")
        if env_path:
            model_path = env_path if env_path.endswith("/") else env_path + "/"
        else:
            resolved = get_weight_path("smplx_model")
            if resolved is None:
                raise FileNotFoundError(
                    "SMPL-X model not found. Set SLTK_SMPLFX_MODEL=/path/to/dir/ "
                    "(the directory whose smplx/ sub-folder contains "
                    "SMPLX_NEUTRAL.npz), or place the file at "
                    "~/.cache/sltk/weights/body_models/smplx/SMPLX_NEUTRAL.npz"
                )
            # The vendored SMPL-X loader appends 'smplx/' to model_path, so hand
            # it the directory one level above the resolved smplx/ folder.
            model_path = str(resolved.parent.parent) + "/"
            # The vendored SMPLFX derives the FLAME model as
            # <model_path>/flame/FLAME_NEUTRAL.pkl. It's mirrored (non-gated) on
            # HF, so ensure it's fetched into the cache's body_models/flame/
            # alongside the SMPL-X model. (ensure_weights only fetches missing.)
            get_weight_path("smplfx_flame_model")
    elif not model_path.endswith("/"):
        model_path = model_path + "/"

    if flame_masks_path is None:
        resolved = get_weight_path("smplfx_flame_masks")
        flame_masks_path = str(resolved) if resolved is not None else None
    if flame_corr_path is None:
        resolved = get_weight_path("smplfx_flame_corr")
        flame_corr_path = str(resolved) if resolved is not None else None

    return model_path, flame_masks_path, flame_corr_path


class SMPLFX(_VendoredSMPLFX):
    """SMPL-FX body model — SMPL-X body/hands fused with a FLAME face.

    A drop-in, self-configuring ``nn.Module`` you construct and call like an
    ``smplx`` model. It resolves every weight/asset from the SLTK weights registry
    and applies the same FLAME/eyelid/teeth/mouth-interior defaults the fitter
    uses, so a bare ``SMPLFX()`` is ready to run.

    Args:
        model_path: Directory whose ``smplx/`` sub-folder holds
            ``SMPLX_NEUTRAL.npz``. ``None`` (default) resolves from the weights
            registry (``SLTK_SMPLFX_MODEL`` env → cache → HF auto-download).
        gender: ``"neutral"`` (default), ``"male"`` or ``"female"``. Note the
            auto-resolved registry model is neutral-only; other genders require an
            explicit ``model_path`` containing the matching ``SMPLX_*.npz``.
        num_betas: Number of SMPL-X body-shape coefficients.
        num_expression_coeffs: Number of FLAME expression coefficients.
        num_betas_flame: Number of FLAME shape coefficients.
        use_face_contour: Include the dynamic face-contour landmarks.
        flat_hand_mean: Use a flat (zero) mean hand pose.
        use_euler_angles: Interpret axis-angle-shaped pose inputs as Euler angles.
        batch_size: Default batch size for the model's parameter buffers.
        flame_masks_path: Override the FLAME vertex-mask file; ``None`` resolves
            from the registry (``body_models/flame/FLAME_masks.pkl``).
        flame_corr_path: Override the SMPL-X↔FLAME correspondence file; ``None``
            resolves from the registry
            (``body_models/shared/SMPL-X__FLAME_vertex_ids.npy``).
        device: If given, move the constructed model to this device.
        **kwargs: Forwarded to the vendored ``SMPLFX`` / ``SMPLX`` constructors
            (e.g. ``dtype``, ``create_*`` flags), overriding the defaults above.
    """

    def __init__(
        self,
        model_path: str | None = None,
        gender: str = "neutral",
        num_betas: int = 10,
        num_expression_coeffs: int = 50,
        num_betas_flame: int = 300,
        use_face_contour: bool = False,
        flat_hand_mean: bool = True,
        use_euler_angles: bool = True,
        batch_size: int = 1,
        flame_masks_path: str | None = None,
        flame_corr_path: str | None = None,
        device: str | torch.device | None = None,
        **kwargs: Any,
    ) -> None:
        model_path, flame_masks_path, flame_corr_path = _resolve_smplfx_paths(
            model_path, flame_masks_path, flame_corr_path
        )

        smplx_kwargs = convertSMPLX2SMPLFXKwargs(
            {
                "model_path": model_path,
                "model_type": "smplx",
                "gender": gender,
                "use_face_contour": use_face_contour,
                "num_betas": num_betas,
                "num_expression_coeffs": num_expression_coeffs,
                "use_pca": False,
                "ext": "npz",
                "batch_size": batch_size,
                "flat_hand_mean": flat_hand_mean,
                "use_euler_angles": use_euler_angles,
                "gender_flame": "generic",
                "ext_flame": "pkl",
                **kwargs,
            },
            num_betas_flame=num_betas_flame,
            v_mask_path_flame=flame_masks_path,
            corr_fname=flame_corr_path,
        )
        # convertSMPLX2SMPLFXKwargs hard-sets gender='neutral' and ext='pkl';
        # honour the caller's SMPL-X body gender / npz format.
        smplx_kwargs["gender"] = gender
        smplx_kwargs["ext"] = kwargs.get("ext", "npz")

        super().__init__(**smplx_kwargs)

        if device is not None:
            self.to(device)

    @torch.no_grad()
    def forward_batched(
        self,
        params: dict[str, torch.Tensor],
        batch_size: int = 512,
        with_vertices: bool = True,
        to_cpu: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Run a long ``(T, ...)`` sequence through the model in chunks.

        Convenience wrapper over :func:`runBatchedSMPLX` for whole sequences that
        would not fit in one forward pass. ``params`` maps SMPL-X parameter names
        (``global_orient``, ``body_pose``, ``left_hand_pose`` …) to ``(T, ...)``
        tensors. Returns a dict with concatenated ``joints`` and, when
        ``with_vertices`` is True, ``vertices``.
        """
        device = next(self.parameters()).device
        return runBatchedSMPLX(
            params,
            self,
            BS=batch_size,
            with_vertices=with_vertices,
            device=device,
            to_cpu=to_cpu,
        )


def create_smplfx(**kwargs: Any) -> SMPLFX:
    """Factory for :class:`SMPLFX`, mirroring the external ``smplx.create`` API.

    Equivalent to ``SMPLFX(**kwargs)``; provided for parity with code that
    constructs body models through a ``create(...)`` factory.
    """
    return SMPLFX(**kwargs)
