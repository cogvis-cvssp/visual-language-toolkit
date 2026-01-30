"""
Linguistic analysis tools for sign language research.

This module provides specialized tools for linguistic analysis of sign language
data, with a focus on features specific to visual-gestural languages.

Submodules:
    phonology: Phonological representations and analysis (HLMO parameters)
    nonmanual: Non-manual signal (NMS) analysis tools
    reliability: Inter-rater reliability metrics for corpus annotation

The phonological model follows standard sign language linguistics
frameworks based on Stokoe (1960), Battison (1978), and Brentari (1998).
"""

from vltk.linguistics.nonmanual import (
    # Constants
    GRAMMATICAL_MARKERS,
    NMS_TIERS,
    # Result dataclasses
    GrammaticalPattern,
    NMSCooccurrenceResult,
    NMSDurationStats,
    NMSInventoryResult,
    NMSScopeResult,
    NMSTimingResult,
    ScopeExample,
    # Main analysis functions
    analyze_nms_cooccurrence,
    analyze_nms_inventory,
    analyze_nms_scope,
    analyze_nms_timing,
    detect_grammatical_patterns,
    nms_duration_stats,
    # Convenience functions
    get_grammatical_markers,
    get_standard_nms_tiers,
    summarize_nms,
)
from vltk.linguistics.phonology import (
    # Constants
    CORE_PARAMETERS,
    EXTENDED_PARAMETERS,
    # Enums - Standard inventories
    FingerOrientation,
    HandArrangement,
    Handshape,
    Location,
    Movement,
    NonManualSignal,
    PalmOrientation,
    # Data models
    InventoryStats,
    LinguisticSegment,
    PhonologicalForm,
    # Distance functions
    get_differing_parameters,
    phonological_distance,
    # Minimal pair detection
    find_minimal_pairs,
    find_near_minimal_pairs,
    # Inventory analysis
    analyze_inventory,
    compute_phonological_neighborhood,
    filter_by_parameter,
    group_by_parameter,
)
from vltk.linguistics.reliability import (
    # Result dataclasses
    BoundaryAgreementResult,
    ConfusionMatrixResult,
    KappaResult,
    LabelAgreementResult,
    ReliabilityResult,
    # Kappa metrics
    cohens_kappa,
    fleiss_kappa,
    krippendorff_alpha,
    # Temporal agreement
    analyze_reliability_by_tier,
    boundary_agreement,
    temporal_label_agreement,
    # Confusion matrix
    annotation_confusion_matrix,
)

__all__ = [
    # Phonology - Constants
    "CORE_PARAMETERS",
    "EXTENDED_PARAMETERS",
    # Phonology - Standard inventories (enums)
    "Handshape",
    "Location",
    "Movement",
    "PalmOrientation",
    "FingerOrientation",
    "HandArrangement",
    "NonManualSignal",
    # Phonology - Data models
    "PhonologicalForm",
    "LinguisticSegment",
    "InventoryStats",
    # Phonology - Distance functions
    "phonological_distance",
    "get_differing_parameters",
    # Phonology - Minimal pair detection
    "find_minimal_pairs",
    "find_near_minimal_pairs",
    # Phonology - Inventory analysis
    "analyze_inventory",
    "filter_by_parameter",
    "group_by_parameter",
    "compute_phonological_neighborhood",
    # Non-manual constants
    "NMS_TIERS",
    "GRAMMATICAL_MARKERS",
    # Non-manual result dataclasses
    "ScopeExample",
    "NMSCooccurrenceResult",
    "NMSScopeResult",
    "GrammaticalPattern",
    "NMSDurationStats",
    "NMSTimingResult",
    "NMSInventoryResult",
    # Non-manual analysis functions
    "analyze_nms_cooccurrence",
    "analyze_nms_scope",
    "detect_grammatical_patterns",
    "nms_duration_stats",
    "analyze_nms_timing",
    "analyze_nms_inventory",
    # Non-manual convenience functions
    "get_standard_nms_tiers",
    "get_grammatical_markers",
    "summarize_nms",
    # Reliability result dataclasses
    "KappaResult",
    "BoundaryAgreementResult",
    "LabelAgreementResult",
    "ReliabilityResult",
    "ConfusionMatrixResult",
    # Reliability kappa metrics
    "cohens_kappa",
    "fleiss_kappa",
    "krippendorff_alpha",
    # Reliability temporal agreement
    "boundary_agreement",
    "temporal_label_agreement",
    "analyze_reliability_by_tier",
    # Reliability confusion matrix
    "annotation_confusion_matrix",
]
