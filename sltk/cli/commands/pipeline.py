"""The ``pipeline`` command: full extraction-to-ELAN pipeline on a video."""

from pathlib import Path

import click
import numpy as np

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
@click.option(
    "--select-primary/--no-select-primary",
    default=True,
    show_default=True,
    help=(
        "When multiple persons are detected, segment only the signer closest to "
        "the frame centre (primary signer).  Disable to get one output per person."
    ),
)
@click.option(
    "--index/--no-index",
    "run_index",
    default=False,
    help="Classify each segment as index (pointing) or lexical, adding an 'Index' "
    "ELAN tier. Requires --language and NLF body extraction (not --skip-nlf).",
)
@click.option(
    "--language",
    "-l",
    type=click.Choice(["bsl", "dgs"]),
    default=None,
    help="Sign language of the video, required with --index: bsl (British) or "
    "dgs (German). Each released IPN model transfers poorly to the other language.",
)
def pipeline(
    video,
    output,
    device,
    skip_nlf,
    skip_teaser,
    skip_nms,
    batch_size,
    viz,
    min_segment_frames,
    open_elan,
    start,
    end,
    select_primary,
    run_index,
    language,
):
    """Run the full extraction-to-ELAN pipeline on a video.

    Runs all extractors (WiLoR, NLF, TEASER), person tracking, sign
    segmentation, NMS detection, and assembles a multi-tier ELAN file.

    When NLF body extraction is not skipped, persons are tracked across frames:
    consistent left-to-right IDs are assigned and written back to the H5 files.
    With --select-primary (default), only the signer closest to the frame centre
    is segmented.  With --no-select-primary, each detected person gets its own
    segmentation tier.

    \b
    Examples:
      sltk pipeline video.mp4
      sltk pipeline video.mp4 -o results/
      sltk pipeline video.mp4 --skip-nlf --device cuda:1
      sltk pipeline video.mp4 -b 32  # smaller batches for low VRAM
      sltk pipeline video.mp4 --start 0:00:30 --end 0:01:00
      sltk pipeline video.mp4 --no-select-primary  # multi-person ELAN output
      sltk pipeline video.mp4 --index --language bsl  # + Index (pointing/lexical) tier
    """
    if run_index:
        if skip_nlf:
            raise click.ClickException(
                "--index requires NLF body extraction; cannot combine with --skip-nlf."
            )
        if language is None:
            raise click.ClickException("--index requires --language (bsl or dgs).")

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

    # ── Resolve --start/--end to frame indices ─────────────────
    video_start_frame = 0
    extraction_end_frame = None
    if start is not None or end is not None:
        try:
            from sltk.extraction.base import get_video_info
            from sltk.utils.time_spec import resolve_frame_range

            video_info = get_video_info(video_path)
            video_start_frame, extraction_end_frame = resolve_frame_range(
                start, end, video_info["fps"], video_info["num_frames"]
            )
            subset_dur = (extraction_end_frame - video_start_frame) / video_info["fps"]
            click.echo(
                f"Subset:   frames {video_start_frame}–{extraction_end_frame - 1} "
                f"({subset_dur:.2f}s)"
            )
        except ValueError as e:
            raise click.ClickException(str(e))

    # ── Step 1: WiLoR extraction ───────────────────────────────
    wilor_h5 = str(out_dir / f"{stem}_wilor.h5")
    click.echo("\n[1/5] Extracting WiLoR hands...")
    try:
        wilor_result = _run_extractor(
            "wilor",
            video,
            wilor_h5,
            device=device,
            batch_size=batch_size,
            start_frame=video_start_frame,
            end_frame=extraction_end_frame,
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
            nlf_result = _run_extractor(
                "nlf",
                video,
                nlf_h5,
                device=device,
                batch_size=batch_size,
                start_frame=video_start_frame,
                end_frame=extraction_end_frame,
            )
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
                "teaser",
                video,
                teaser_h5,
                device=device,
                batch_size=batch_size,
                start_frame=video_start_frame,
                end_frame=extraction_end_frame,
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

    # ── Step 3.5: Person tracking (when NLF was extracted) ────
    video_info = None
    if nlf_h5 is not None:
        click.echo("\n[3.5/5] Tracking persons (left-to-right ID assignment)...")
        try:
            from sltk.extraction.base import get_video_info
            from sltk.io.detections import load_detections
            from sltk.tracking import match_wilor_hands, track_persons, write_person_ids

            video_info = get_video_info(video_path)
            nlf_det = load_detections(nlf_h5)
            tracking = track_persons(
                nlf_det,
                frame_width=video_info["width"],
                frame_height=video_info["height"],
                select_primary=select_primary,
            )

            click.echo(
                f"  {tracking.num_persons} person(s) detected, "
                f"primary={tracking.primary_person_id} "
                f"({'left-to-right IDs' if tracking.num_persons > 1 else 'single signer'})"
            )

            # Build NLF person_id array: (T, D_nlf) with left-to-right IDs.
            T_nlf, D_nlf = nlf_det.valid.shape
            nlf_pid = np.full((T_nlf, D_nlf), -1, dtype=np.int32)
            for t in tracking.tracks:
                nlf_pid[:, t.slot_idx] = np.where(nlf_det.valid[:, t.slot_idx], t.person_id, -1)
            write_person_ids(
                Path(nlf_h5),
                nlf_pid,
                primary_person_id=tracking.primary_person_id,
            )

            # Match WiLoR hands to tracked persons; write back to WiLoR H5.
            wilor_det = load_detections(wilor_h5)
            wilor_pid = match_wilor_hands(wilor_det, nlf_det, tracking)
            write_person_ids(
                Path(wilor_h5),
                wilor_pid,
                primary_person_id=tracking.primary_person_id,
            )
            click.echo(f"  Person IDs written to {Path(wilor_h5).name} and {Path(nlf_h5).name}")
        except Exception as e:
            click.secho(
                f"  Warning: person tracking failed ({e}); continuing.", fg="yellow", err=True
            )
            tracking = None
    else:
        tracking = None

    # ── Step 4: Segmentation ───────────────────────────────────
    click.echo("\n[4/5] Segmenting signs...")
    try:
        from sltk.segmentation import get_segmenter
        from sltk.segmentation.postprocess import extract_segments

        seg = get_segmenter("transformer")

        nlf_for_seg = nlf_h5 if (nlf_h5 is not None and Path(nlf_h5).exists()) else None
        if nlf_for_seg is not None:
            # Multi-person path: use NLF-guided hand assignment.
            from sltk.segmentation.h5_loader import h5_to_features_multi_person

            try:
                per_person = h5_to_features_multi_person(
                    Path(wilor_h5),
                    Path(nlf_for_seg),
                    select_primary=select_primary,
                )
            except Exception as e:
                click.secho(
                    f"  Warning: multi-person feature extraction failed ({e}); "
                    "falling back to single-person path.",
                    fg="yellow",
                    err=True,
                )
                features = seg.load_features(wilor_h5)
                per_person = {"": features}
        else:
            # No NLF companion: use the WiLoR file's own ``person_id`` (if
            # present) for multi-person splitting, else a single person.
            from sltk.segmentation.h5_loader import h5_to_features_multi_person_wilor

            try:
                per_person = h5_to_features_multi_person_wilor(
                    Path(wilor_h5), select_primary=select_primary
                )
            except Exception as e:
                click.secho(
                    f"  Warning: WiLoR feature loading via person_id failed ({e}); "
                    "falling back to single-person path.",
                    fg="yellow",
                    err=True,
                )
                per_person = {"": seg.load_features(wilor_h5)}

        # predict() already applies label_fixes internally.
        all_predictions: dict[str, object] = {}
        for suffix, features in per_person.items():
            all_predictions[suffix] = seg.predict(features)

        # For ELAN building, collect segments per person suffix.
        all_segments: dict[str, list] = {}
        for suffix, labels in all_predictions.items():
            segs = extract_segments(labels, min_frames=min_segment_frames)
            all_segments[suffix] = segs

        # Summary: report total segments across all persons.
        total_segs = sum(len(s) for s in all_segments.values())
        click.echo(f"  {total_segs} segments ({len(all_segments)} person(s))")
    except Exception as e:
        raise click.ClickException(f"Segmentation failed: {e}")

    # ── Step 4.5: Index classification (optional) ──────────────
    index_predictions: dict[str, list] = {}
    if run_index:
        click.echo(f"\n[Index] Classifying segments as index/lexical ({language})...")
        try:
            from sltk.indexing import get_index_detector

            detector = get_index_detector(language=language, device=device)
            for suffix, segs in all_segments.items():
                if not segs:
                    index_predictions[suffix] = []
                    continue
                preds = detector.predict_segments(
                    nlf_h5, wilor_h5, segs, batch_size=batch_size or 8
                )
                index_predictions[suffix] = preds
                n_index = sum(p.is_index for p in preds)
                label = suffix or " (single person)"
                click.echo(f"  {stem}{label}: {n_index}/{len(preds)} index")
        except Exception as e:
            click.secho(
                f"  Warning: index classification failed ({e}); skipping Index tier.",
                fg="yellow",
                err=True,
            )
            index_predictions = {}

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

        # Time offset so that ELAN timestamps reference the original video
        # even when --start/--end is used to extract a subset.
        time_offset = video_start_frame / fps

        # Segmentation tiers — one per person suffix.
        # Bare suffix "" → single tier named "Segmentation".
        # Person suffixes "__person_0", … → "Segmentation_person_0", …
        for suffix, segs in all_segments.items():
            if suffix == "":
                tier_name = "Segmentation"
            else:
                # "__person_0" → "Segmentation_person_0"
                tier_name = "Segmentation" + suffix.replace("__person_", "_person_")
            doc.add_tier(tier_name)
            for seg_start, seg_end in segs:
                # seg_end is inclusive; add 1 so single-frame segments get
                # non-zero duration ELAN annotations.
                doc.add_segment(
                    tier_name,
                    time_offset + seg_start / fps,
                    time_offset + (seg_end + 1) / fps,
                    "SIGN",
                )

        # Index tiers — one per person suffix, label "index" or "lexical" per segment.
        for suffix, preds in index_predictions.items():
            if not preds:
                continue
            tier_name = (
                "Index" if suffix == "" else "Index" + suffix.replace("__person_", "_person_")
            )
            doc.add_tier(tier_name)
            for (seg_start, seg_end), pred in zip(all_segments[suffix], preds):
                doc.add_segment(
                    tier_name,
                    time_offset + seg_start / fps,
                    time_offset + (seg_end + 1) / fps,
                    pred.label,
                )

        # NMS tiers
        if blinks or nms_events:
            for tier_name in dict.fromkeys(["BLINK"] + [ev.tier for ev in nms_events]):
                doc.add_tier(tier_name)

            for b in blinks:
                doc.add_segment(
                    "BLINK",
                    time_offset + b.start_frame / fps,
                    time_offset + (b.end_frame + 1) / fps,
                    "blink",
                )

            for ev in nms_events:
                doc.add_segment(
                    ev.tier,
                    time_offset + ev.start_frame / fps,
                    time_offset + (ev.end_frame + 1) / fps,
                    ev.label,
                )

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
