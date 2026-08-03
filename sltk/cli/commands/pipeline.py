"""The ``pipeline`` command: full extraction-to-ELAN pipeline on a video."""

from pathlib import Path

import click

from sltk.cli._helpers import _open_in_elan, _run_extractor, _run_viz


@click.command("pipeline")
@click.argument("video", type=click.Path(exists=True))
@click.option(
    "--output", "-o", type=click.Path(), default=None, help="Output directory (default: ./output)"
)
@click.option("--device", "-d", default="auto", help="Torch device (default: auto-detect)")
@click.option("--skip-nlf", is_flag=True, default=False, help="Skip NLF body extraction")
@click.option(
    "--skip-teaser", is_flag=True, default=False, help="Skip TEASER face extraction and NMS"
)
@click.option(
    "--skip-nms", is_flag=True, default=False, help="Skip NMS detection (still extracts TEASER)"
)
@click.option(
    "--batch-size", "-b", type=int, default=None, help="Override batch size for all extractors"
)
@click.option(
    "--viz",
    default=None,
    help="Visualize each extraction: frame number (50), range (10:20), or 'video'",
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
def pipeline(video, output, device, skip_nlf, skip_teaser, skip_nms, batch_size, viz,
             min_segment_frames, open_elan):
    """Run the full extraction-to-ELAN pipeline on a video.

    Runs all extractors (WiLoR, NLF, TEASER), sign segmentation,
    NMS detection, and assembles a multi-tier ELAN file.

    \b
    Examples:
      sltk pipeline video.mp4
      sltk pipeline video.mp4 -o results/
      sltk pipeline video.mp4 --skip-nlf --device cuda:1
      sltk pipeline video.mp4 -b 32  # smaller batches for low VRAM
    """
    video_path = Path(video)
    out_dir = Path(output) if output else Path("output")
    # Convert filesystem errors into clean ClickExceptions like the rest of the CLI.
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
    except (PermissionError, OSError) as e:
        raise click.ClickException(f"Failed to create output directory {out_dir}: {e}")
    stem = video_path.stem

    click.echo(f"Pipeline: {video_path.name}")
    click.echo(f"Output:   {out_dir}/")

    # ── Step 1: WiLoR extraction ───────────────────────────────
    wilor_h5 = str(out_dir / f"{stem}_wilor.h5")
    click.echo("\n[1/5] Extracting WiLoR hands...")
    try:
        wilor_result = _run_extractor(
            "wilor", video, wilor_h5, device=device, batch_size=batch_size
        )
        fps = wilor_result.fps
        click.echo(f"  {wilor_result.num_frames} frames, {wilor_result.num_detections} detections")
        if wilor_result.num_detections == 0:
            click.secho(
                "  WARNING: WiLoR detected zero hands. Segmentation and downstream "
                "outputs will be empty. Check that the video contains visible hands, "
                "that detector weights loaded correctly, and that --device matches "
                "where the model is loaded.",
                fg="yellow",
                err=True,
            )
        if viz is not None:
            _run_viz(viz, video_path, Path(wilor_h5), "wilor")
    except Exception as e:
        raise click.ClickException(f"WiLoR extraction failed: {e}")

    # ── Step 2: NLF extraction (optional) ──────────────────────
    nlf_h5 = str(out_dir / f"{stem}_nlf.h5")
    if not skip_nlf:
        click.echo("\n[2/5] Extracting NLF body...")
        try:
            nlf_result = _run_extractor("nlf", video, nlf_h5, device=device, batch_size=batch_size)
            click.echo(f"  {nlf_result.num_frames} frames, {nlf_result.num_detections} detections")
            if viz is not None:
                _run_viz(viz, video_path, Path(nlf_h5), "nlf")
        except Exception as e:
            raise click.ClickException(f"NLF extraction failed: {e}")
    else:
        nlf_h5 = None
        click.echo("\n[2/5] Skipping NLF")

    # ── Step 3: TEASER extraction (optional) ───────────────────
    teaser_h5 = str(out_dir / f"{stem}_teaser.h5")
    if not skip_teaser:
        click.echo("\n[3/5] Extracting TEASER face...")
        try:
            teaser_result = _run_extractor(
                "teaser", video, teaser_h5, device=device, batch_size=batch_size
            )
            click.echo(
                f"  {teaser_result.num_frames} frames, {teaser_result.num_detections} detections"
            )
            if viz is not None:
                _run_viz(viz, video_path, Path(teaser_h5), "teaser")
        except Exception as e:
            raise click.ClickException(f"TEASER extraction failed: {e}")
    else:
        teaser_h5 = None
        click.echo("\n[3/5] Skipping TEASER")

    # ── Step 4: Segmentation ───────────────────────────────────
    click.echo("\n[4/5] Segmenting signs...")
    try:
        from sltk.segmentation import get_segmenter
        from sltk.segmentation.postprocess import extract_segments

        seg = get_segmenter("transformer")
        features = seg.load_features(wilor_h5)
        # predict() already applies label_fixes internally, so don't re-apply it.
        labels = seg.predict(features)
        segments = extract_segments(labels, min_frames=min_segment_frames)
        click.echo(f"  {len(segments)} segments")
    except Exception as e:
        raise click.ClickException(f"Segmentation failed: {e}")

    # ── Step 5: NMS detection (optional) ───────────────────────
    blinks = []
    nms_events = []
    if teaser_h5 and not skip_nms:
        click.echo("\n[5/5] Detecting NMS...")
        try:
            from sltk.nms import NMSConfig, get_nms_detector

            det = get_nms_detector("teaser", config=NMSConfig(detectors={"all"}, smpl_path=nlf_h5))
            blinks, nms_events, quality = det.detect(teaser_h5)
            click.echo(f"  {len(blinks)} blinks, {len(nms_events)} NMS events")
            click.echo(f"  Tracking quality: {quality.detection_rate:.1%}")
        except Exception as e:
            click.echo(f"  Warning: NMS detection failed: {e}")
    else:
        click.echo("\n[5/5] Skipping NMS")

    # ── Build ELAN file ────────────────────────────────────────
    click.echo("\nBuilding ELAN file...")
    try:
        from sltk.io.elan_roundtrip import ElanDocument

        doc = ElanDocument.new(video_path=video)

        # Segmentation tier
        doc.add_tier("Segmentation")
        for start_frame, end_frame in segments:
            # end_frame is the inclusive last frame; the segment ends at the
            # start of the *next* frame, so add 1 before dividing by fps.
            # Without this, single-frame segments (start==end) produce zero-
            # duration ELAN annotations that ELAN cannot display or select.
            doc.add_segment("Segmentation", start_frame / fps, (end_frame + 1) / fps, "SIGN")

        # NMS tiers
        if blinks or nms_events:
            for tier_name in dict.fromkeys(["BLINK"] + [ev.tier for ev in nms_events]):
                doc.add_tier(tier_name)

            for b in blinks:
                doc.add_segment("BLINK", b.start_frame / fps, (b.end_frame + 1) / fps, "blink")

            for ev in nms_events:
                doc.add_segment(ev.tier, ev.start_frame / fps, (ev.end_frame + 1) / fps, ev.label)

        eaf_path = str(out_dir / f"{stem}.eaf")
        doc.save(eaf_path)

        # Summary
        tiers = doc.get_tiers()
        total_annotations = sum(t.segment_count for t in tiers)
        click.echo(f"\nSaved: {eaf_path}")
        click.echo(f"  {len(tiers)} tiers, {total_annotations} annotations")
        for t in tiers:
            if t.segment_count > 0:
                click.echo(f"    {t.name:25s} {t.segment_count:4d}")

        if open_elan:
            click.echo("\nOpening in ELAN...")
            _open_in_elan(eaf_path)

    except Exception as e:
        raise click.ClickException(f"ELAN file generation failed: {e}")
