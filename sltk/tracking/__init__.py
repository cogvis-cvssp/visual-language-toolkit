"""Person tracking for multi-person sign language videos.

Provides consistent left-to-right person ID assignment, SMPL–WiLoR hand
matching, and H5 write-back so that extraction, segmentation, and
visualisation all use the same stable person identities.
"""

from sltk.tracking.person_tracker import (
    PersonTrack,
    PersonTrackingResult,
    match_wilor_hands,
    track_persons,
    write_person_ids,
)

__all__ = [
    "PersonTrack",
    "PersonTrackingResult",
    "match_wilor_hands",
    "track_persons",
    "write_person_ids",
]
