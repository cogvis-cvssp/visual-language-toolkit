"""The ``index`` command: classify sign segments as index (pointing) or lexical."""

import json
from pathlib import Path

import click


def _segments_from_json(
    path: Path, video_key: str | None, person: str | None
) -> list[tuple[int, int]]:
    """Read ``(start_frame, end_frame)`` tuples from a ``sltk segment`` JSON output.

    Accepts either the full ``{video_name: {"segments": [...]}}`` (or
    ``{"persons": {...}}``) document written by ``sltk segment -f json``, or a
    bare ``[{"start_frame": ..., "end_frame": ...}, ...]`` list.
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
            key = person if person is not None else next(iter(persons))
            if key not in persons:
                raise click.ClickException(
                    f"--person {key!r} not found in {path}; available: {', '.join(persons)}"
                )
            entries = persons[key]["segments"]
        else:
            entries = video_entry["segments"]

    return [(int(e["start_frame"]), int(e["end_frame"])) for e in entries]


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
@click.option("--person", default=None, help="Which person's segments to use (multi-person JSON).")
@click.option(
    "--person-id",
    type=int,
    default=None,
    help="Restrict H5 detections to this person id (multi-signer recordings).",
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
    person,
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
        from sltk.indexing import get_index_detector

        if segments_json is not None:
            segments = _segments_from_json(Path(segments_json), video_key, person)
        else:
            segments = _segments_from_eaf(Path(eaf_path), tier)

        click.echo(f"Loading IPN ({language}) model...")
        detector = get_index_detector(language=language, device=device, threshold=threshold)

        click.echo(f"Classifying {len(segments)} segment(s)...")
        predictions = detector.predict_segments(
            nlf_h5, wilor_h5, segments, person_id=person_id, batch_size=batch_size
        )

        from sltk.indexing.h5_loader import resolve_segment_frames

        frame_segments = resolve_segment_frames(segments, nlf_h5)

        n_index = sum(p.is_index for p in predictions)
        click.echo(f"  {n_index} index, {len(predictions) - n_index} lexical")

        results = [
            {
                "start_frame": s,
                "end_frame": e,
                "label": p.label,
                "probability": p.probability,
                "threshold": p.threshold,
            }
            for (s, e), p in zip(frame_segments, predictions)
        ]

        if output is None:
            output = str(Path(nlf_h5).with_name(f"{Path(nlf_h5).stem}_index.json"))
        Path(output).write_text(json.dumps(results, indent=2))
        click.echo(f"  Output: {output}")

        if eaf_out is not None:
            from sltk.io.detections import load_detections
            from sltk.io.elan_roundtrip import ElanDocument

            eaf_out_path = Path(eaf_out)
            doc = ElanDocument.open(eaf_out_path) if eaf_out_path.exists() else ElanDocument.new()
            if "Index" not in [t.name for t in doc.get_tiers()]:
                doc.add_tier("Index")
            fps = load_detections(Path(nlf_h5)).fps
            for (s, e), p in zip(frame_segments, predictions):
                doc.add_segment("Index", s / fps, (e + 1) / fps, p.label)
            doc.save(eaf_out_path)
            click.echo(f"  ELAN tier: {eaf_out_path}")

    except FileNotFoundError as e:
        raise click.ClickException(str(e))
    except ValueError as e:
        raise click.ClickException(str(e))
