"""Shared private helpers for the SLTK CLI commands.

These were previously module-level helpers in ``sltk.cli.main``; they were
factored out so the individual command modules under ``sltk.cli.commands`` can
import them without depending on ``main`` (which would create an import cycle
with the group wiring).

Heavy imports (torch, the extraction/visualization stacks) stay inside the
functions so ``import sltk`` and ``import sltk.cli.*`` remain torch-free.
"""

import platform
import shutil
import subprocess
from dataclasses import fields
from pathlib import Path
from typing import Any

import click

# Backends accepted by the ``extract`` command, and video extensions the
# ``segment`` command treats as "run extraction first" inputs.  Kept here so
# multiple command modules can share them.
EXTRACTOR_BACKENDS = ["wilor", "nlf", "teaser", "rtmpose"]

_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".mpg", ".mpeg"}


def _open_in_elan(eaf_path: str | Path) -> None:
    """Launch ELAN with the given .eaf file.

    ELAN reads ``<MEDIA_DESCRIPTOR>`` from the .eaf XML and loads
    the linked video automatically.
    """
    eaf_path = Path(eaf_path).resolve()
    system = platform.system()

    if system == "Darwin":
        # macOS: try 'open -a ELAN' first, fall back to 'open'
        try:
            subprocess.Popen(["open", "-a", "ELAN", str(eaf_path)])
            return
        except FileNotFoundError:
            subprocess.Popen(["open", str(eaf_path)])
            return
    elif system == "Windows":
        import os

        os.startfile(str(eaf_path))  # type: ignore[attr-defined]  # noqa: S606
        return
    else:
        # Linux: look for ELAN on PATH or common install locations
        elan_bin = shutil.which("ELAN") or shutil.which("elan")
        if elan_bin is None:
            # Check common install paths
            for candidate in [
                Path.home() / "ELAN" / "ELAN",
                Path("/opt/ELAN/ELAN"),
                Path("/usr/local/bin/ELAN"),
            ]:
                if candidate.exists():
                    elan_bin = str(candidate)
                    break

        if elan_bin is not None:
            subprocess.Popen([elan_bin, str(eaf_path)])
            return

        # Last resort: xdg-open
        xdg = shutil.which("xdg-open")
        if xdg:
            subprocess.Popen([xdg, str(eaf_path)])
            return

    click.echo("Could not find ELAN. Make sure ELAN is installed and on your PATH.")
    click.echo(f"You can open the file manually: {eaf_path}")


def _run_viz(viz: str, video_path: Path, h5_path: Path, backend: str) -> None:
    """Run visualization after extraction based on --viz spec."""
    from sltk.visualization.frames import parse_viz_spec, render_frames

    mode, start, end = parse_viz_spec(viz)

    if mode == "video":
        from sltk.visualization.pipeline import generate_overlay_video

        overlay_path = h5_path.with_suffix(".overlay.mp4")
        generate_overlay_video(video_path, h5_path, overlay_path, backend)
        click.echo(f"  Overlay:    {overlay_path}")
    else:
        frames_dir = h5_path.parent / f"{h5_path.stem}_frames"
        saved = render_frames(video_path, h5_path, range(start, end), backend, frames_dir)
        click.echo(f"  Viz frames: {len(saved)} PNGs in {frames_dir}/")


def _run_extractor(
    backend: str,
    video: str | Path,
    output: str | Path | None,
    device: str,
    batch_size: int | None,
    start_frame: int = 0,
    end_frame: int | None = None,
    **backend_opts,
):
    """Run a single extraction backend end-to-end.

    Resolves the backend via the lazy extractor registry, builds its config
    (applying ``batch_size`` and any ``backend_opts`` that the config supports),
    runs ``load_model()`` + ``extract_from_video()`` inside the extractor's
    context manager, and empties the CUDA cache afterwards.

    Args:
        backend: Registered backend name (e.g. ``"wilor"``).
        video: Path to the source video.
        output: H5 output path, or ``None`` to skip writing.
        device: Torch device string passed to the config.
        batch_size: If given, overrides the config's ``img_batch_size``.
        start_frame: First frame to process (inclusive, 0-based).
        end_frame: Last frame to process (exclusive).  ``None`` = end of video.
        **backend_opts: Extra config fields (e.g. ``use_compile`` for wilor).
            Only keys the config dataclass actually declares are applied.

    Returns:
        The backend's :class:`~sltk.extraction.base.ExtractionResult`.
    """
    import torch

    extractor_cls: type
    config_cls: type
    if backend == "rtmpose":
        from sltk.extraction.rtmpose import RTMPoseConfig, RTMPoseExtractor

        extractor_cls, config_cls = RTMPoseExtractor, RTMPoseConfig
    else:
        from sltk.extraction.registry import get_extractor

        extractor_cls, config_cls = get_extractor(backend)

    # Only forward options the config dataclass actually declares so a flag
    # valid for one backend isn't passed to another that lacks the field.
    config_fields = {f.name for f in fields(config_cls)}
    config_kwargs: dict[str, Any] = {"device": device}
    for key, value in backend_opts.items():
        if value is not None and key in config_fields:
            config_kwargs[key] = value

    config = config_cls(**config_kwargs)
    if batch_size is not None:
        config.img_batch_size = batch_size

    with extractor_cls(config) as ext:
        ext.load_model()
        result = ext.extract_from_video(video, output, start_frame=start_frame, end_frame=end_frame)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return result
