"""Segmentation and gloss-spotting commands: ``segment``, ``spot``."""

from pathlib import Path

import click

from vlt.cli._helpers import _VIDEO_EXTENSIONS, _open_in_elan


@click.command("segment")
@click.argument("input_path", type=click.Path(exists=True))
@click.option(
    "--output", "-o", type=click.Path(), default=None, help="Output path (.json, .eaf, or .pt)"
)
@click.option(
    "--format",
    "-f",
    "output_format",
    type=click.Choice(["json", "elan", "pt"]),
    default="json",
    help="Output format",
)
@click.option(
    "--fps", type=float, default=None, help="Video FPS (auto-detected from video/H5 if omitted)"
)
@click.option("--video", type=click.Path(), default=None, help="Video path to link in ELAN output")
@click.option("--device", "-d", default="auto", help="Torch device")
@click.option(
    "--segmenter", default="transformer", help="Segmenter backend (see list_segmenters())"
)
@click.option(
    "--batch-size",
    "-b",
    type=int,
    default=None,
    help="WiLoR batch size (only when input is a video)",
)
@click.option(
    "--keep-h5/--no-keep-h5", default=True, help="Keep intermediate WiLoR H5 when input is a video"
)
@click.option(
    "--min-segment-frames",
    type=int,
    default=1,
    show_default=True,
    help="Discard segments shorter than this many frames (1 = keep all)",
)
@click.option(
    "--open", "open_elan", is_flag=True, default=False, help="Open the output .eaf in ELAN"
)
@click.option(
    "--start",
    default=None,
    help="Start of video subset (only when input is a video): frame number or time code",
)
@click.option(
    "--end",
    default=None,
    help="End of video subset (exclusive, only when input is a video): frame number or time code",
)
@click.option(
    "--nlf",
    "nlf_path",
    type=click.Path(exists=True),
    default=None,
    help=(
        "NLF body H5 file (or directory) for multi-person tracking.  "
        "When provided, WiLoR hands are assigned to tracked persons.  "
        "Auto-detected in the same directory as the input when not given."
    ),
)
@click.option(
    "--select-primary/--no-select-primary",
    default=True,
    show_default=True,
    help=(
        "When multiple persons are detected, segment only the signer closest to "
        "the frame centre.  Disable to produce one output per person."
    ),
)
def segment(
    input_path,
    output,
    output_format,
    fps,
    video,
    device,
    segmenter,
    batch_size,
    keep_h5,
    min_segment_frames,
    open_elan,
    start,
    end,
    nlf_path,
    select_primary,
):
    """Segment signs from WiLoR H5 features or directly from video.

    INPUT_PATH can be a .h5 file, a directory of .h5 files, or a video file.
    When a video is given, WiLoR hand extraction runs automatically first.

    When an NLF body H5 companion is found (via --nlf or auto-detected in the
    same directory), persons are tracked with consistent left-to-right IDs and
    WiLoR hands are matched to the correct signer.  With --select-primary
    (default), only the most central signer is segmented.

    \b
    Examples:
      vlt segment video_wilor.h5
      vlt segment video.mp4                          # auto-extracts WiLoR first
      vlt segment video.mp4 -f elan -o segments.eaf
      vlt segment video_wilor.h5 -o segments.eaf -f elan --video video.mp4
      vlt segment video_wilor.h5 --nlf video_nlf.h5 -f elan
      vlt segment poses/ -o results.json
      vlt segment video.mp4 --start 0:00:30 --end 0:01:00 -f elan
      vlt segment video.mp4 --no-select-primary -f elan  # multi-person output
    """
    from vlt.segmentation import get_segmenter, save_predictions
    from vlt.segmentation.output import OutputFormat
    from vlt.segmentation.postprocess import extract_segments

    input_p = Path(input_path)
    is_video = input_p.is_file() and input_p.suffix.lower() in _VIDEO_EXTENSIONS
    h5_input = input_path
    extracted_fps = None
    video_start_frame = 0  # absolute frame offset for ELAN timestamp correction

    # ── If input is a video, run WiLoR extraction first ────────
    if is_video:
        import torch

        wilor_h5 = str(input_p.with_name(f"{input_p.stem}_wilor.h5"))

        click.echo(f"[1/2] Extracting WiLoR hands from {input_p.name}...")
        click.echo("  This requires a CUDA GPU and ~2.5 GB of model weights.")

        # Resolve --start/--end to frame indices.
        extraction_start_frame, extraction_end_frame = 0, None
        if start is not None or end is not None:
            try:
                from vlt.extraction.base import get_video_info
                from vlt.utils.time_spec import resolve_frame_range

                video_info = get_video_info(input_p)
                extraction_start_frame, extraction_end_frame = resolve_frame_range(
                    start, end, video_info["fps"], video_info["num_frames"]
                )
                video_start_frame = extraction_start_frame
                subset_dur = (extraction_end_frame - extraction_start_frame) / video_info["fps"]
                click.echo(
                    f"  Subset: frames {extraction_start_frame}–{extraction_end_frame - 1} "
                    f"({subset_dur:.2f}s)"
                )
            except ValueError as e:
                raise click.ClickException(str(e))

        try:
            from vlt.extraction.wilor import WiLoRConfig, WiLoRExtractor

            config = WiLoRConfig(device=device)
            if batch_size is not None:
                config.img_batch_size = batch_size

            with WiLoRExtractor(config) as ext:
                click.echo("  Loading WiLoR model...")
                ext.load_model()
                click.echo("  Running hand detection + pose estimation...")
                wilor_result = ext.extract_from_video(
                    str(input_p),
                    wilor_h5,
                    start_frame=extraction_start_frame,
                    end_frame=extraction_end_frame,
                )

            extracted_fps = wilor_result.fps
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            click.echo(
                f"  Done: {wilor_result.num_frames} frames, "
                f"{wilor_result.num_detections} hand detections, "
                f"{extracted_fps:.1f} FPS"
            )
            click.echo(f"  WiLoR H5: {wilor_h5}")

        except RuntimeError as e:
            if "CUDA" in str(e) or "out of memory" in str(e):
                raise click.ClickException(
                    f"GPU error during WiLoR extraction: {e}\n"
                    "Try reducing --batch-size or using --device cpu"
                )
            raise click.ClickException(f"WiLoR extraction failed: {e}")
        except Exception as e:
            raise click.ClickException(f"WiLoR extraction failed: {e}")

        h5_input = wilor_h5
        # Default video link to the input video for ELAN output
        if video is None:
            video = str(input_p)

        step_label = "[2/2] "
    else:
        step_label = ""

    # ── Resolve FPS ────────────────────────────────────────────
    if fps is None:
        fps = extracted_fps or 25.0

    # ── Resolve output path ────────────────────────────────────
    fmt_map = {"json": OutputFormat.JSON, "elan": OutputFormat.ELAN, "pt": OutputFormat.PT}
    fmt = fmt_map[output_format]

    if output is None:
        suffix = {"json": ".json", "elan": ".eaf", "pt": ".pt"}[output_format]
        stem = input_p.stem if is_video else Path(h5_input).stem
        output = str(input_p.with_name(f"{stem}_segments{suffix}"))

    # ── Resolve NLF companion for multi-person tracking ────────
    resolved_nlf = None
    if not is_video:
        # For H5 inputs, try to find an NLF companion automatically.
        h5_p = Path(h5_input)
        if nlf_path is not None:
            resolved_nlf = nlf_path
        else:
            # Auto-detect: look for <stem>_nlf.h5 / <base>_nlf.h5 next to the input.
            from vlt.segmentation.base import _resolve_nlf_path

            candidate = _resolve_nlf_path(h5_p, h5_p.parent)
            if candidate is not None:
                resolved_nlf = str(candidate)
                click.echo(f"  Auto-detected NLF companion: {Path(resolved_nlf).name}")
    elif nlf_path is not None:
        resolved_nlf = nlf_path

    # ── Run segmentation ───────────────────────────────────────
    click.echo(f"{step_label}Segmenting{' ' + Path(h5_input).name if not is_video else ''}...")
    click.echo("  Loading segmentation model (~180 MB)...")

    try:
        seg = get_segmenter(segmenter)  # cached; loads the model once
        predictions = seg.run_h5(
            h5_input,
            nlf_dir=resolved_nlf,
            select_primary=select_primary,
        )
        save_predictions(
            predictions,
            Path(output),
            fmt,
            fps=fps,
            media_path=video,
            min_frames=min_segment_frames,
            start_frame_offset=video_start_frame,
        )

        for name, labels in predictions.items():
            segs = extract_segments(labels, min_frames=min_segment_frames)
            n_frames = len(labels)
            click.echo(f"  {name}: {len(segs)} segments ({n_frames} frames)")

        click.echo(f"  Output: {output}")

        # Clean up intermediate H5 if requested
        if is_video and not keep_h5:
            Path(wilor_h5).unlink(missing_ok=True)
            click.echo(f"  Removed intermediate: {wilor_h5}")

        if open_elan and output_format == "elan":
            click.echo("\nOpening in ELAN...")
            _open_in_elan(output)

    except FileNotFoundError as e:
        raise click.ClickException(str(e))
    except Exception as e:
        raise click.ClickException(f"Segmentation failed: {e}")


@click.command("spot")
@click.argument("video", type=click.Path(exists=True))
@click.option(
    "--segments", "-s", type=click.Path(exists=True), required=True, help="Segments JSON file"
)
@click.option(
    "--dictionary",
    "-D",
    type=click.Path(exists=True),
    multiple=True,
    required=True,
    help="Dictionary directory (repeatable)",
)
@click.option("--output", "-o", type=click.Path(), default=None, help="Output .eaf path")
@click.option("--top-k", "-k", type=int, default=10, help="Top-K glosses per segment")
@click.option(
    "--stride",
    type=int,
    default=None,
    help="Frames between windows (default: the spotter's; 4 for signrep, 16 for signmatch)",
)
@click.option(
    "--pooling", type=click.Choice(["max", "mean"]), default="max", help="Segment pooling strategy"
)
@click.option("--spotter", default="signrep", help="Spotter backend (see list_spotters())")
@click.option(
    "--embedder",
    default=None,
    help="Embedder backend (see list_embedders()); defaults to the spotter's own",
)
@click.option("--device", "-d", default="auto", help="Torch device")
def spot(video, segments, dictionary, output, top_k, stride, pooling, spotter, embedder, device):
    """Spot glosses in video segments.

    Matches each detected segment against a dictionary of known signs
    by cosine similarity of visual embeddings.

    \b
    Examples:
      vlt spot video.mp4 -s segments.json -D dict/ -o spotted.eaf
      vlt spot video.mp4 -s segments.json -D dict1/ -D dict2/ -k 5
      vlt spot video.mp4 -s segments.json -D dictionary_videos/ --spotter signmatch

    A dictionary directory holds embedded .npz files, or dictionary videos,
    which are embedded on the fly.
    """
    from vlt.embedding import get_spotter

    video_path = Path(video)
    if video_path.suffix.lower() in {".h5", ".hdf5"}:
        raise click.UsageError(
            f"{video_path.name} is an H5 file, but `vlt spot` reads RGB video. For pose "
            "files (SignSeek), use `vlt retrieve POSES.h5 -D DICT --segments SEGMENTS.json`."
        )
    if output is None:
        output = str(video_path.with_name(f"{video_path.stem}_spotted.eaf"))

    click.echo(f"Spotting glosses in {video_path.name}...")

    try:
        sp = get_spotter(spotter, embedder=embedder, device=device)
        stride_kwargs = {} if stride is None else {"stride": stride}
        result = sp.spot_from_video(
            video_path=str(video),
            segments_json=segments,
            dictionary_dirs=[str(d) for d in dictionary],
            top_k=top_k,
            segment_pooling=pooling,
            **stride_kwargs,
        )

        click.echo(f"  Segments matched: {len(result.segments)}")

        # Show top matches for first few segments
        for seg in result.segments[:5]:
            if seg.top_glosses:
                best = seg.top_glosses[0]
                click.echo(
                    f"    {seg.start_ms}ms–{seg.end_ms}ms: "
                    f"{best['gloss']} ({best['similarity']:.3f})"
                )
        if len(result.segments) > 5:
            click.echo(f"    ... and {len(result.segments) - 5} more")

        result.save_eaf(output, media_path=str(video))
        click.echo(f"  Output: {output}")

    except FileNotFoundError as e:
        raise click.ClickException(str(e))
    except Exception as e:
        raise click.ClickException(f"Gloss spotting failed: {e}")
