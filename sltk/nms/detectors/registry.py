"""Registry of NMS detector descriptors used by :func:`detect_all_nms`.

This module turns the previously hard-coded ``if "nod" in detectors and pose is
not None: ...`` chain in :mod:`sltk.nms.detectors.pipeline` into a declarative
registry. Each :class:`DetectorSpec` captures:

* the detector ``name`` it answers to (as used in ``detectors`` / ``ALL_DETECTORS``),
* the ``requires`` tuple of signal names that must be non-``None`` for it to run
  (mirroring the original ``and pose is not None`` / ``and ... is not None`` guards),
* a ``run`` callable that performs the underlying ``detect_*`` call(s), the exact
  same argument/threshold wiring, tier/label munging, ``verbose`` printing, and
  appends its events to the shared ``events`` list.

``detect_all_nms`` iterates :data:`DETECTOR_REGISTRY`, skips specs whose required
signals are ``None`` or that were not requested, and invokes each ``run``. This
is a behaviour-preserving refactor: the resolved detectors and emitted events are
identical to the previous inline implementation.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from .eyes import detect_eye_gaze_events, detect_eye_squint, detect_eyebrow_events
from .head import detect_head_oscillations, detect_head_tilts, detect_single_head_movements
from .mouth import detect_lip_activity, detect_mouth_open


@dataclass(frozen=True)
class DetectorSpec:
    """Declarative description of a single NMS detector branch.

    Attributes:
        name: Detector key (as found in ``detectors`` / ``ALL_DETECTORS``).
        requires: Names of context signals that must be non-``None`` for this
            detector to run. Names are resolved against the ``ctx`` mapping built
            in :func:`detect_all_nms` (e.g. ``"pose"``, ``"expression"``,
            ``"leye_pose"``, ``"reye_pose"``, ``"eyelid"``).
        run: Callable ``(ctx, events) -> None`` that performs the detection and
            extends ``events`` in place. ``ctx`` carries every signal, threshold,
            and helper the underlying ``detect_*`` calls need.
    """

    name: str
    requires: tuple[str, ...]
    run: Callable[[dict, list], None]


# Populated by the @register_detector decorator below; ordering is preserved and
# matches the original top-to-bottom order of the if-chain in detect_all_nms.
DETECTOR_REGISTRY: list[DetectorSpec] = []


def register_detector(name: str, requires: tuple[str, ...]):
    """Decorator registering ``run`` under ``name`` with the given ``requires``."""

    def _wrap(run: Callable[[dict, list], None]) -> Callable[[dict, list], None]:
        DETECTOR_REGISTRY.append(DetectorSpec(name=name, requires=requires, run=run))
        return run

    return _wrap


@register_detector("nod", requires=("pose",))
def _run_nod(ctx: dict, events: list) -> None:
    pose = ctx["pose"]
    nods = detect_head_oscillations(
        pose[:, 0],
        ctx["successful_frames"],
        ctx["valid"],
        ctx["segments"],
        tier="HEAD-NOD",
        min_amplitude=ctx["nod_amplitude"],
        idx_to_frame=ctx["idx_to_frame"],
        fps=ctx["fps"],
    )
    single_nods = detect_single_head_movements(
        pose[:, 0],
        ctx["successful_frames"],
        ctx["valid"],
        ctx["segments"],
        tier="HEAD-NOD",
        min_amplitude=ctx["nod_amplitude"],
        existing_events=nods,
        idx_to_frame=ctx["idx_to_frame"],
        fps=ctx["fps"],
    )
    events.extend(nods)
    events.extend(single_nods)
    if ctx["verbose"]:
        print(
            f"  HEAD-NOD: {len(nods)} oscillatory + {len(single_nods)} single = {len(nods) + len(single_nods)} total"
        )


@register_detector("shake", requires=("pose",))
def _run_shake(ctx: dict, events: list) -> None:
    pose = ctx["pose"]
    shakes = detect_head_oscillations(
        pose[:, 1],
        ctx["successful_frames"],
        ctx["valid"],
        ctx["segments"],
        tier="HEAD-SHAKE",
        min_amplitude=ctx["shake_amplitude"],
        idx_to_frame=ctx["idx_to_frame"],
        fps=ctx["fps"],
    )
    single_shakes = detect_single_head_movements(
        pose[:, 1],
        ctx["successful_frames"],
        ctx["valid"],
        ctx["segments"],
        tier="HEAD-SHAKE",
        min_amplitude=ctx["shake_amplitude"],
        existing_events=shakes,
        idx_to_frame=ctx["idx_to_frame"],
        fps=ctx["fps"],
    )
    events.extend(shakes)
    events.extend(single_shakes)
    if ctx["verbose"]:
        print(
            f"  HEAD-SHAKE: {len(shakes)} oscillatory + {len(single_shakes)} single = {len(shakes) + len(single_shakes)} total"
        )


@register_detector("tilt", requires=("pose",))
def _run_tilt(ctx: dict, events: list) -> None:
    pose = ctx["pose"]
    tilts = detect_head_tilts(
        pose[:, 2],
        ctx["successful_frames"],
        ctx["valid"],
        ctx["segments"],
        threshold=ctx["tilt_threshold"],
        idx_to_frame=ctx["idx_to_frame"],
        fps=ctx["fps"],
    )
    events.extend(tilts)
    if ctx["verbose"]:
        print(f"  HEAD-TILT: {len(tilts)} events")


@register_detector("mouth", requires=("expression",))
def _run_mouth(ctx: dict, events: list) -> None:
    lip_events = detect_lip_activity(
        ctx["expression"],
        ctx["successful_frames"],
        ctx["valid"],
        ctx["segments"],
        threshold=ctx["lip_threshold"],
        idx_to_frame=ctx["idx_to_frame"],
        fps=ctx["fps"],
    )
    # Also run the jaw-based mouth-open detector when jaw_pose is available.
    # This consumes jaw_pose and the (adaptive) mouth_threshold, and merges
    # its events with the expression-based lip activity into MOUTH-MOVEMENT.
    mouth_open_events = []
    if ctx["jaw_pose"] is not None:
        mouth_open_events = detect_mouth_open(
            ctx["jaw_pose"][:, 0],
            ctx["successful_frames"],
            ctx["valid"],
            ctx["segments"],
            threshold=ctx["mouth_threshold"],
            idx_to_frame=ctx["idx_to_frame"],
            fps=ctx["fps"],
        )
    for e in lip_events + mouth_open_events:
        e.tier = "MOUTH-MOVEMENT"
        e.label = "mouth movement"
        events.append(e)
    if ctx["verbose"]:
        print(
            f"  MOUTH-MOVEMENT: {len(lip_events)} lip + "
            f"{len(mouth_open_events)} jaw-open = "
            f"{len(lip_events) + len(mouth_open_events)} events"
        )


@register_detector("eyebrow", requires=("expression",))
def _run_eyebrow(ctx: dict, events: list) -> None:
    brows = detect_eyebrow_events(
        ctx["expression"],
        ctx["successful_frames"],
        ctx["valid"],
        ctx["segments"],
        threshold_std=ctx["eyebrow_threshold"],
        idx_to_frame=ctx["idx_to_frame"],
        pose=ctx["pose"],
        fps=ctx["fps"],
    )
    events.extend(brows)
    if ctx["verbose"]:
        raises = [e for e in brows if e.tier == "EYEBROW-RAISE"]
        furrows = [e for e in brows if e.tier == "EYEBROW-FURROW"]
        print(f"  EYEBROW-RAISE: {len(raises)} events")
        print(f"  EYEBROW-FURROW: {len(furrows)} events")


@register_detector("gaze", requires=("leye_pose", "reye_pose"))
def _run_gaze(ctx: dict, events: list) -> None:
    gaze_events = detect_eye_gaze_events(
        ctx["leye_pose"],
        ctx["reye_pose"],
        ctx["successful_frames"],
        ctx["valid"],
        ctx["segments"],
        threshold_factor=ctx["gaze_threshold"],
        idx_to_frame=ctx["idx_to_frame"],
        fps=ctx["fps"],
    )
    events.extend(gaze_events)
    if ctx["verbose"]:
        print(f"  EYE-GAZE: {len(gaze_events)} events")


@register_detector("squint", requires=("eyelid",))
def _run_squint(ctx: dict, events: list) -> None:
    squints = detect_eye_squint(
        ctx["eyelid"],
        ctx["successful_frames"],
        ctx["valid"],
        ctx["segments"],
        threshold=ctx["squint_threshold"],
        blink_events=ctx["blink_events"],
        idx_to_frame=ctx["idx_to_frame"],
        fps=ctx["fps"],
    )
    events.extend(squints)
    if ctx["verbose"]:
        print(f"  EYE-SQUINT: {len(squints)} events")


@register_detector("lips", requires=("expression",))
def _run_lips(ctx: dict, events: list) -> None:
    # "lips" only runs when "mouth" was not also requested (mouth already emits
    # the expression-based lip activity into MOUTH-MOVEMENT).
    if "mouth" in ctx["requested"]:
        return
    lip_events = detect_lip_activity(
        ctx["expression"],
        ctx["successful_frames"],
        ctx["valid"],
        ctx["segments"],
        threshold=ctx["lip_threshold"],
        idx_to_frame=ctx["idx_to_frame"],
        fps=ctx["fps"],
    )
    for e in lip_events:
        e.tier = "MOUTH-MOVEMENT"
        e.label = "mouth movement"
        events.append(e)
    if ctx["verbose"]:
        print(f"  MOUTH-MOVEMENT (lips only): {len(lip_events)} events")
