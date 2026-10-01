"""
Pose extraction wrappers.

Provides consistent interfaces for different extraction backends:
- MediaPipe: Body, hand, and face landmarks
- WiLoR: High-quality 3D hand poses with MANO parameters
- NLF: Full-body SMPLX poses
- TEASER: FLAME 3D face parameters (jaw, expression, shape, eyelid, head pose)
- RTMPose: 133 COCO-WholeBody keypoints (body, foot, face, hands)
- Uplift: 2D to 3D pose conversion
- EHM: Expressive Human Mesh — fuses NLF body + WiLoR hands + TEASER face into a unified mesh

Example usage:
    from sltk.extraction import MediaPipeExtractor, extract_mediapipe

    # Using the class
    extractor = MediaPipeExtractor()
    extractor.load_model()
    result = extractor.extract_from_video("video.mp4")

    # Using the convenience function
    result = extract_mediapipe("video.mp4", output_path="poses.h5")
"""

from sltk.extraction.base import (
    ExtractionConfig,
    ExtractionResult,
    PoseExtractor,
    decode_video_frames,
    get_frame_count,
    get_video_info,
    merge_detection_results,
    read_video_array,
    read_video_frames,
)


# Lazy imports to avoid loading heavy dependencies
def __getattr__(name):
    """Lazy import extraction modules."""
    if name in ("register_extractor", "get_extractor", "list_extractors", "EXTRACTORS"):
        # The registry is torch-free; import it lazily anyway to keep the
        # package's import side effects minimal and consistent.
        from sltk.extraction import registry

        return getattr(registry, name)

    elif name in ("MediaPipeExtractor", "MediaPipeConfig", "extract_mediapipe"):
        from sltk.extraction.mediapipe import (
            MediaPipeConfig,
            MediaPipeExtractor,
            extract_mediapipe,
        )

        return locals()[name]

    elif name in ("WiLoRExtractor", "WiLoRConfig", "extract_wilor"):
        from sltk.extraction.wilor import (
            WiLoRConfig,
            WiLoRExtractor,
            extract_wilor,
        )

        return locals()[name]

    elif name in ("NLFExtractor", "NLFConfig", "extract_nlf"):
        from sltk.extraction.nlf import (
            NLFConfig,
            NLFExtractor,
            extract_nlf,
        )

        return locals()[name]

    elif name in ("TeaserExtractor", "TeaserConfig", "extract_teaser"):
        from sltk.extraction.teaser import (
            TeaserConfig,
            TeaserExtractor,
            extract_teaser,
        )

        return locals()[name]

    elif name in ("RTMPoseExtractor", "RTMPoseConfig", "extract_rtmpose"):
        from sltk.extraction.rtmpose import (
            RTMPoseConfig,
            RTMPoseExtractor,
            extract_rtmpose,
        )

        return locals()[name]

    elif name in ("PoseUplifter", "UpliftConfig", "uplift_poses"):
        from sltk.extraction.uplift import (
            PoseUplifter,
            UpliftConfig,
            uplift_poses,
        )

        return locals()[name]

    elif name in ("SMPLFXFitter", "SMPLFXFittingConfig"):
        from sltk.extraction.smplfx_fitting import (
            SMPLFXFitter,
            SMPLFXFittingConfig,
        )

        return locals()[name]

    elif name in ("SMPLFX", "create_smplfx"):
        from sltk.extraction.body_models import (
            SMPLFX,
            create_smplfx,
        )

        return locals()[name]

    elif name in ("EHMExtractor", "EHMConfig", "assemble_ehm"):
        from sltk.extraction.ehm import (
            EHMConfig,
            EHMExtractor,
            assemble_ehm,
        )

        return locals()[name]

    elif name in ("DepthExtractor", "DepthExtractionConfig"):
        from sltk.extraction.depth_extraction import (
            DepthExtractionConfig,
            DepthExtractor,
        )

        return locals()[name]

    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    # Base classes
    "PoseExtractor",
    "ExtractionConfig",
    "ExtractionResult",
    "get_video_info",
    "get_frame_count",
    "read_video_frames",
    "read_video_array",
    "decode_video_frames",
    "merge_detection_results",
    # Registry
    "register_extractor",
    "get_extractor",
    "list_extractors",
    "EXTRACTORS",
    # MediaPipe
    "MediaPipeExtractor",
    "MediaPipeConfig",
    "extract_mediapipe",
    # WiLoR
    "WiLoRExtractor",
    "WiLoRConfig",
    "extract_wilor",
    # NLF
    "NLFExtractor",
    "NLFConfig",
    "extract_nlf",
    # TEASER
    "TeaserExtractor",
    "TeaserConfig",
    "extract_teaser",
    # RTMPose
    "RTMPoseExtractor",
    "RTMPoseConfig",
    "extract_rtmpose",
    # Uplift
    "PoseUplifter",
    "UpliftConfig",
    "uplift_poses",
    # SMPLFX Fitting
    "SMPLFXFitter",
    "SMPLFXFittingConfig",
    # SMPLFX body model (usable like an smplx model)
    "SMPLFX",
    "create_smplfx",
    # EHM unified mesh
    "EHMExtractor",
    "EHMConfig",
    "assemble_ehm",
    # Depth Extraction
    "DepthExtractor",
    "DepthExtractionConfig",
]
