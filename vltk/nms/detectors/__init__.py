"""NMS detectors: blinks, head movements, mouth, eyes."""

from .pipeline import detect_all_nms
from .blinks import detect_blinks
from .head import detect_head_oscillations, detect_single_head_movements, detect_head_tilts
from .mouth import detect_mouth_open, detect_lip_activity
from .eyes import detect_eyebrow_events, detect_eye_gaze_events, detect_eye_squint
