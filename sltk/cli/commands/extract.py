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
def extract(backend, video, output, device, batch_size, compile, viz):
    """Extract poses from video.

    \b
    Backends:
      wilor   - 3D hand keypoints + MANO rotations (~2.5 GB weights)
      nlf     - 55 SMPL-X body joints + params (~540 MB weights)
      teaser  - FLAME face parameters (~360 MB weights)

    \b
    Examples:
      sltk extract wilor video.mp4
      sltk extract wilor video.mp4 -o hands.h5
      sltk extract teaser video.mp4 --device cpu
      sltk extract wilor video.mp4 --viz 50
      sltk extract wilor video.mp4 --viz 10:20
      sltk extract wilor video.mp4 --viz video
    """
    # --compile is only wired into the wilor backend (NLF/Teaser configs have
    # no use_compile field), so reject it elsewhere instead of silently ignoring.
    if compile and backend != "wilor":
        raise click.ClickException("--compile is only supported for the wilor backend")

    video_path = Path(video)
    if output is None:
        output = str(video_path.with_name(f"{video_path.stem}_{backend}.h5"))

    click.echo(f"Extracting {backend} from {video_path.name}...")

    try:
        # use_compile is wilor-only; _run_extractor drops it for configs that
        # don't declare the field, so passing it for every backend is safe.
        result = _run_extractor(
            backend,
            video,
            output,
            device=device,
            batch_size=batch_size,
            use_compile=compile,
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
