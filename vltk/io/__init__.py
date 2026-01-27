"""
I/O utilities for VLTK.
"""

from vltk.io.elan import read_eaf, write_eaf, get_eaf_metadata
from vltk.io.h5 import (
    load_h5_features,
    get_h5_metadata,
    save_poses_h5,
    load_poses_h5,
    get_frame_detections,
)
from vltk.io.annotations import (
    read_unified_annotation,
    write_unified_annotation,
    validate_annotation,
    read_manifest,
    write_manifest,
    generate_manifest,
    list_samples,
    SCHEMA_VERSION,
    TIER_GLOSS,
    TIER_GLOSS_RH,
    TIER_GLOSS_LH,
    TIER_MOUTHING,
    TIER_TRANSLATION,
    TIER_CAPTION,
    TIER_SUBTITLE,
)
from vltk.io.converters import (
    convert_elan,
    convert_wlasl_json,
    convert_msasl_json,
    convert_asldict_json,
    convert_how2sign_csv,
    convert_asl_citizen_csv,
    convert_bobsl,
    convert_csl_daily_json,
    convert_vtt,
    convert_vtt_directory,
    convert_bslzone,
    convert_phoenix_csv,
    convert_ytsl_tsv,
    convert_dataset,
    get_converter,
    list_converters,
)

__all__ = [
    # ELAN
    "read_eaf",
    "write_eaf",
    "get_eaf_metadata",
    # H5
    "load_h5_features",
    "get_h5_metadata",
    "save_poses_h5",
    "load_poses_h5",
    "get_frame_detections",
    # Unified Annotations
    "read_unified_annotation",
    "write_unified_annotation",
    "validate_annotation",
    "read_manifest",
    "write_manifest",
    "generate_manifest",
    "list_samples",
    "SCHEMA_VERSION",
    "TIER_GLOSS",
    "TIER_GLOSS_RH",
    "TIER_GLOSS_LH",
    "TIER_MOUTHING",
    "TIER_TRANSLATION",
    "TIER_CAPTION",
    "TIER_SUBTITLE",
    # Converters
    "convert_elan",
    "convert_wlasl_json",
    "convert_msasl_json",
    "convert_asldict_json",
    "convert_how2sign_csv",
    "convert_asl_citizen_csv",
    "convert_bobsl",
    "convert_csl_daily_json",
    "convert_vtt",
    "convert_vtt_directory",
    "convert_bslzone",
    "convert_phoenix_csv",
    "convert_ytsl_tsv",
    "convert_dataset",
    "get_converter",
    "list_converters",
]
