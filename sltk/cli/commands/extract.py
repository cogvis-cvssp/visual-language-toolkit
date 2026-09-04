"""The ``extract`` command: run a single extraction backend on a video."""

from pathlib import Path

import click

from sltk.cli._helpers import EXTRACTOR_BACKENDS, _run_extractor, _run_viz


@click.command("extract")
@click.argument("backend", type=click.Choice(EXTRACTOR_BACKENDS))
@click.argument("video", type=click.Path(exists=True))
@click.option(
    "--output",
    "-o",
    type=click.Path(),
    default=None,
    help="Output H5 path (default: <stem>_<backend>.h5)",
)
@click.option("--device", "-d", default="auto", help="Torch device (default: auto-detect)")
@click.option("--batch-size", "-b", type=int, default=None, help="Frames per GPU batch")
@click.option(
    "--compile", is_flag=True, default=False, help="Enable torch.compile (slow first run)"
)
@click.option(
    "--viz",
    default=None,
    help="Visualize: frame number (50), range (10:20), or 'video' for full overlay",
)
@click.option(
    "--start",
    default=None,
    help="Start of video subset: frame number (450) or time code (0:00:30 or 30.5)",
)
@click.option(
    "--end",
    default=None,
    help="End of video subset (exclusive): frame number or time code",
)
# ── RTMPose-specific options (ignored for other backends) ─────────────────
@click.option(
    "--mode",
    type=click.Choice(["performance", "balanced", "lightweight"]),
    default=None,
    help="RTMPose model quality preset (rtmpose only, default: balanced).",
)
@click.option(
    "--filter/--no-filter",
    "rtm_filter",
    default=None,
    help="Enable/disable person tracking and bad-detection removal (rtmpose only).",
)
@click.option(
    "--pose-batch-size",
    type=int,
    default=None,
    help="RTMPose crops per ONNX call; 0=whole img-batch at once (rtmpose only).",
)
@click.option(
    "--kpt-thr",
    type=float,
    default=None,
    help="Per-keypoint confidence threshold (rtmpose only, default: 0.5).",
)
@click.option(
    "--bbox-thr",
    type=float,
    default=None,
    help="Person detection score threshold (rtmpose only, default: 0.7).",
)
def extract(
    backend,
    video,
    output,
    device,
    batch_size,
    compile,
    viz,
    start,
    end,
    mode,
    rtm_filter,
    pose_batch_size,
    kpt_thr,
    bbox_thr,
):
    """Extract poses from video.

    \b
    Backends:
      wilor    - 3D hand keypoints + MANO rotations (~2.5 GB weights)
      nlf      - 55 SMPL-X body joints + params (~540 MB weights)
      teaser   - FLAME face parameters (~360 MB weights)
      rtmpose  - 133 COCO-WholeBody keypoints; requires onnxruntime

    \b
    Examples:
      sltk extract wilor video.mp4
      sltk extract wilor video.mp4 -o hands.h5
      sltk extract teaser video.mp4 --device cpu
      sltk extract rtmpose video.mp4
      sltk extract rtmpose video.mp4 --mode performance --pose-batch-size 8
      sltk extract rtmpose video.mp4 --no-filter
      sltk extract wilor video.mp4 --viz 50
      sltk extract wilor video.mp4 --start 0:00:30 --end 0:01:00
    """
    # --compile is only wired into the wilor backend (NLF/Teaser configs have
    # no use_compile field), so reject it elsewhere instead of silently ignoring.
    if compile and backend != "wilor":
        raise click.ClickException("--compile is only supported for the wilor backend")

    video_path = Path(video)
    if output is None:
        output = str(video_path.with_name(f"{video_path.stem}_{backend}.h5"))

    # Resolve --start/--end to frame indices before extraction.
    start_frame, end_frame = 0, None
    if start is not None or end is not None:
        try:
            from sltk.extraction.base import get_video_info
            from sltk.utils.time_spec import resolve_frame_range

            info = get_video_info(video_path)
            start_frame, end_frame = resolve_frame_range(
                start, end, info["fps"], info["num_frames"]
            )
            click.echo(
                f"Subset: frames {start_frame}–{end_frame - 1} "
                f"({(end_frame - start_frame) / info['fps']:.2f}s @ {info['fps']:.2f} fps)"
            )
        except ValueError as e:
            raise click.ClickException(str(e))

    click.echo(f"Extracting {backend} from {video_path.name}...")

    try:
        # RTMPose options: map CLI names back to config field names.
        # _run_extractor discards keys not in the config, so passing them for
        # every backend is safe (they're None for non-rtmpose runs anyway).
        result = _run_extractor(
            backend,
            video,
            output,
            device=device,
            batch_size=batch_size,
            use_compile=compile,
            start_frame=start_frame,
            end_frame=end_frame,
            mode=mode,
            filter=rtm_filter,
            pose_batch_size=pose_batch_size,
            kpt_thr=kpt_thr,
            bbox_thr=bbox_thr,
        )

        click.echo(f"  Frames:     {result.num_frames}")
        click.echo(f"  Detections: {result.num_detections}")
        click.echo(f"  FPS:        {result.fps}")
        click.echo(f"  Output:     {output}")

        # Visualization
        if viz is not None:
            _run_viz(viz, video_path, Path(output), backend)

    except FileNotFoundError as e:
        raise click.ClickException(str(e))
    except RuntimeError as e:
        if "CUDA" in str(e) or "out of memory" in str(e):
            raise click.ClickException(
                f"GPU error: {e}\nTry reducing --batch-size or using --device cpu"
            )
        raise click.ClickException(f"Extraction failed: {e}")
    except Exception as e:
        raise click.ClickException(f"Extraction failed: {e}")
