"""Orchestrator that runs all NMS detectors and returns combined events."""

from ..constants import ALL_DETECTORS, FPS
from ..processing.utils import build_idx_to_frame
from .registry import DETECTOR_REGISTRY


def detect_all_nms(
    pose,
    jaw_pose,
    expression,
    successful_frames,
    valid,
    segments,
    *,
    detectors=None,
    nod_amplitude=0.010,
    shake_amplitude=0.025,
    tilt_threshold=0.06,
    mouth_threshold=0.06,
    eyebrow_threshold=1.0,
    leye_pose=None,
    reye_pose=None,
    gaze_threshold=1.5,
    eyelid=None,
    blink_events=None,
    squint_threshold=0.03,
    lip_threshold=0.15,
    fps=FPS,
    verbose=False,
):
    """Run all non-manual signal detectors and return combined event list."""
    if detectors is None:
        detectors = ALL_DETECTORS
    else:
        detectors = set(detectors) & ALL_DETECTORS

    idx_to_frame = build_idx_to_frame(successful_frames)

    # Shared context consumed by the registered detector specs. It carries every
    # signal, threshold, and helper the underlying detect_* calls need, plus the
    # original `detectors` set under "requested" (so e.g. the "lips" spec can
    # honour its `"mouth" not in detectors` guard).
    ctx = {
        "pose": pose,
        "jaw_pose": jaw_pose,
        "expression": expression,
        "successful_frames": successful_frames,
        "valid": valid,
        "segments": segments,
        "idx_to_frame": idx_to_frame,
        "requested": detectors,
        "nod_amplitude": nod_amplitude,
        "shake_amplitude": shake_amplitude,
        "tilt_threshold": tilt_threshold,
        "mouth_threshold": mouth_threshold,
        "eyebrow_threshold": eyebrow_threshold,
        "leye_pose": leye_pose,
        "reye_pose": reye_pose,
        "gaze_threshold": gaze_threshold,
        "eyelid": eyelid,
        "blink_events": blink_events,
        "squint_threshold": squint_threshold,
        "lip_threshold": lip_threshold,
        "fps": fps,
        "verbose": verbose,
    }

    events = []

    for spec in DETECTOR_REGISTRY:
        if spec.name not in detectors:
            continue
        # Skip detectors whose required input signals are unavailable, exactly
        # mirroring the original `and pose is not None` / `and ... is not None`
        # guards in the previous if-chain.
        if any(ctx[signal] is None for signal in spec.requires):
            continue
        spec.run(ctx, events)

    events.sort(key=lambda e: e.start_frame)
    return events
