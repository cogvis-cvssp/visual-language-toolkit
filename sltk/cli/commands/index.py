"""The ``index`` command: classify sign segments as index (pointing) or lexical."""

import json
from pathlib import Path

import click


def _segments_from_json(
    path: Path, video_key: str | None, person_id: int | None, default_person_id: int | None
) -> tuple[list[tuple[int, int]], int | None]:
    """Read ``(start_frame, end_frame)`` tuples from a ``sltk segment`` JSON output.

    Accepts either the full ``{video_name: {"segments": [...]}}`` (or
    ``{"persons": {...}}``) document written by ``sltk segment -f json``, or a
    bare ``[{"start_frame": ..., "end_frame": ...}, ...]`` list.

    In a multi-person document the ``persons`` keys are person ids, so one id
    picks both the segments and the H5 detections: ``person_id`` if given,
    else ``default_person_id`` (the H5 files' primary signer), else the only
    person. Returns the segments and the person id to load poses for.
    """
    data = json.loads(path.read_text())

    if isinstance(data, list):
        entries = data
    else:
        if video_key is None:
            if len(data) != 1:
                raise click.ClickException(
                    f"--segments JSON has multiple videos ({', '.join(data)}); "
                    "pass --video-key to pick one."
                )
            video_key = next(iter(data))
        elif video_key not in data:
            raise click.ClickException(
                f"--video-key {video_key!r} not found in {path}; available: {', '.join(data)}"
            )
        video_entry = data[video_key]

        if "persons" in video_entry:
            persons = video_entry["persons"]
            if person_id is not None:
                key = str(person_id)
            elif default_person_id is not None and str(default_person_id) in persons:
                key = str(default_person_id)
            elif len(persons) == 1:
                key = next(iter(persons))
            else:
                raise click.ClickException(
                    f"{path} has segments for several people ({', '.join(persons)}); "
                    "pass --person-id to pick one."
                )
            if key not in persons:
                raise click.ClickException(
                    f"--person-id {key} not found in {path}; available: {', '.join(persons)}"
                )
            entries = persons[key]["segments"]
            person_id = int(key)
        else:
            entries = video_entry["segments"]

    return [(int(e["start_frame"]), int(e["end_frame"])) for e in entries], person_id


def _segments_from_eaf(path: Path, tier: str | None):
    """Read segments from an ELAN tier as ``sltk.io.elan_roundtrip.SegmentInfo``
    objects (seconds); :meth:`IndexDetector.predict_segments` converts these to
    frames using the NLF file's fps."""
    from sltk.io.elan_roundtrip import ElanDocument

    doc = ElanDocument.open(path)
    tiers = [t.name for t in doc.get_tiers()]
    if tier is None:
        if len(tiers) != 1:
            raise click.ClickException(
                f"--tier is required with --eaf ({path} has tiers: {', '.join(tiers)})"
            )
        tier = tiers[0]
    elif tier not in tiers:
        raise click.ClickException(
            f"--tier {tier!r} not found in {path}; available: {', '.join(tiers)}"
        )

    return doc.get_segments(tiers=[tier])


@click.command("index")
@click.argument("nlf_h5", type=click.Path(exists=True))
@click.argument("wilor_h5", type=click.Path(exists=True))
@click.option(
    "--segments",
    "-s",
    "segments_json",
    type=click.Path(exists=True),
    default=None,
    help="Segments JSON, as written by `sltk segment -f json` (or a bare list of "
    "{start_frame, end_frame} dicts).",
)
@click.option(
    "--eaf",
    "eaf_path",
    type=click.Path(exists=True),
    default=None,
    help="Read segments from an ELAN tier instead of --segments.",
)
@click.option("--tier", default=None, help="ELAN tier to read segments from (with --eaf).")
@click.option(
    "--video-key",
    default=None,
    help="Which video's entry to use in a multi-video --segments JSON.",
)
@click.option(
    "--person-id",
    type=int,
    default=None,
    help="Which signer to classify in a multi-person recording: picks both that person's "
    "segments (multi-person --segments JSON) and their H5 detections. Default: the "
    "primary signer recorded in the NLF file.",
)
@click.option(
    "--language",
    "-l",
    type=click.Choice(["bsl", "dgs"]),
    required=True,
    help="Sign language of the input video: bsl (British) or dgs (German). "
    "Each released model transfers poorly to the other language.",
)
@click.option(
    "--threshold",
    type=float,
    default=None,
    help="Index-probability decision threshold (default: value stored with the weights, 0.5).",
)
@click.option("--device", "-d", default="auto", help="Torch device")
@click.option(
    "--batch-size", "-b", type=int, default=8, show_default=True, help="Inference batch size"
)
@click.option("--output", "-o", type=click.Path(), default=None, help="Output JSON path")
@click.option(
    "--eaf-out",
    type=click.Path(),
    default=None,
    help="Also write an 'Index' ELAN tier (label index/lexical per segment) to this .eaf file. "
    "Updates the file in place if it already exists (e.g. pass the same file as --eaf).",
)
def index(
    nlf_h5,
    wilor_h5,
    segments_json,
    eaf_path,
    tier,
    video_key,
    person_id,
    language,
    threshold,
    device,
    batch_size,
    output,
    eaf_out,
):
    """Classify sign segments as index (pointing) or lexical.

    NLF_H5 and WILOR_H5 are the body / hand pose H5 files for the video (as
    written by ``sltk extract`` or ``sltk pipeline``). Segments come from
    --segments (a `sltk segment` JSON file) or --eaf (+ --tier).

    \b
    Examples:
      sltk index video_nlf.h5 video_wilor.h5 -s segments.json -l bsl
      sltk index video_nlf.h5 video_wilor.h5 --eaf video.eaf --tier Segmentation -l dgs
      sltk index video_nlf.h5 video_wilor.h5 -s segments.json -l bsl --eaf-out video.eaf
    """
    if (segments_json is None) == (eaf_path is None):
        raise click.ClickException("Provide exactly one of --segments or --eaf.")

    try:
        from sltk.indexing.h5_loader import VideoPoses, resolve_segment_frames

        poses = VideoPoses(nlf_h5, wilor_h5)  # read each H5 once for the whole video

        if segments_json is not None:
            segments, person_id = _segments_from_json(
                Path(segments_json), video_key, person_id, poses.default_person_id()
            )
        else:
            segments = _segments_from_eaf(Path(eaf_path), tier)
        frame_segments = resolve_segment_frames(segments, fps=poses.fps)

        # Load every segment up front; one with no body anywhere is skipped
        # rather than stopping the run (a missing hand is zero-filled by the loader).
        kept, triples = [], []
        for s, e in frame_segments:
            try:
                triples.append(poses.segment(s, e, person_id=person_id))
                kept.append((s, e))
            except ValueError as err:
                click.secho(f"  Warning: skipping segment [{s}, {e}]: {err}", fg="yellow", err=True)

        from sltk.indexing import get_index_detector

        click.echo(f"Loading IPN ({language}) model...")
        detector = get_index_detector(language=language, device=device, threshold=threshold)

        click.echo(f"Classifying {len(kept)} segment(s)...")
        predictions = detector.predict_batch(triples, batch_size=batch_size) if triples else []

        n_index = sum(p.is_index for p in predictions)
        click.echo(f"  {n_index} index, {len(predictions) - n_index} lexical")
        if len(kept) < len(frame_segments):
            click.echo(f"  {len(frame_segments) - len(kept)} segment(s) skipped")

        results = [
            {
                "start_frame": s,
                "end_frame": e,
                "label": p.label,
                "probability": p.probability,
                "threshold": p.threshold,
            }
            for (s, e), p in zip(kept, predictions)
        ]

        if output is None:
            output = str(Path(nlf_h5).with_name(f"{Path(nlf_h5).stem}_index.json"))
        Path(output).write_text(json.dumps(results, indent=2))
        click.echo(f"  Output: {output}")

        if eaf_out is not None:
            from sltk.io.elan_roundtrip import ElanDocument

            eaf_out_path = Path(eaf_out)
            doc = ElanDocument.open(eaf_out_path) if eaf_out_path.exists() else ElanDocument.new()
            # Replace any Index tier from an earlier run instead of appending to it.
            if "Index" in [t.name for t in doc.get_tiers()]:
                doc.delete_tier("Index")
            doc.add_tier("Index")
            for (s, e), p in zip(kept, predictions):
                doc.add_segment("Index", s / poses.fps, (e + 1) / poses.fps, p.label)
            doc.save(eaf_out_path)
            click.echo(f"  ELAN tier: {eaf_out_path}")

    except (FileNotFoundError, ImportError, ValueError) as e:
        raise click.ClickException(str(e))
