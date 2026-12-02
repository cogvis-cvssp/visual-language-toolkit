"""The ``retrieve`` command: look up sign clips, or the segments of a continuous
video, in a dictionary (SignSeek)."""

import json
from pathlib import Path

import click


def _is_store(path: Path) -> bool:
    """Whether ``path`` is a saved EmbeddingStore (an H5 with an ``embeddings`` group)."""
    import h5py

    if not path.is_file():
        return False
    try:
        with h5py.File(path, "r") as f:
            return "embeddings" in f
    except OSError:
        return False


@click.command("retrieve")
@click.argument("queries", nargs=-1, required=True, type=click.Path(exists=True))
@click.option(
    "--dictionary",
    "-D",
    "dictionaries",
    multiple=True,
    required=True,
    type=click.Path(exists=True),
    help="Dictionary: a pose H5 file or directory of them (repeatable; searched "
    "recursively), or a single saved embedding store .h5 (see --store).",
)
@click.option(
    "--gloss-csv",
    type=click.Path(exists=True, dir_okay=False),
    default=None,
    help="CSV with columns stem,gloss labelling the dictionary clips. Default: the "
    "file name without its numeric id suffix (HOUSE-12.h5 -> HOUSE) or SignSeek's "
    "_<n> (LOOK_2.h5 -> LOOK). A gloss ending in -<digits>, e.g. COVID-19, needs "
    "this CSV or a _<n> suffix.",
)
@click.option("--top-k", "-k", type=int, default=5, show_default=True, help="Glosses per query.")
@click.option(
    "--store",
    type=click.Path(),
    default=None,
    help="Save the dictionary embeddings here and reuse them on later runs. Entries "
    "are re-embedded when a file or the weights change.",
)
@click.option(
    "--weights-dir",
    type=click.Path(exists=True, file_okay=False),
    default=None,
    help="Folder with config.json + model.safetensors (default: $VLT_SIGNSEEK_DIR).",
)
@click.option("--device", "-d", default="auto", help="Torch device")
@click.option(
    "--dtype",
    type=click.Choice(["fp32", "bf16", "fp16"]),
    default="fp32",
    show_default=True,
    help="Model precision. SignSeek's own retrieval evaluation runs in bf16.",
)
@click.option(
    "--batch-size",
    "-b",
    type=int,
    default=1,
    show_default=True,
    help="Max clips per forward pass. Only clips of identical length are batched "
    "(padding changes SignSeek embeddings), so 1 is the reference setting.",
)
@click.option(
    "--person",
    type=int,
    default=None,
    help="Person slot to embed in QUERY files (default: the slot with the most valid "
    "frames). Dictionary files always use their default slot.",
)
@click.option(
    "--segments",
    "-s",
    "segments_json",
    type=click.Path(exists=True, dir_okay=False),
    default=None,
    help="Gloss the segments of a continuous video: a segments JSON as written by "
    "`vlt segment -f json` (or a bare list of {start_frame, end_frame}). QUERIES "
    "must then be the video's single pose file.",
)
@click.option(
    "--video-key",
    default=None,
    help="Which video's segments to use when the --segments JSON holds several.",
)
@click.option(
    "--segments-person",
    type=int,
    default=None,
    help="Which person's segments to use when the --segments JSON holds several. "
    "Its person ids are not the pose file's slots; choose the slot with --person.",
)
@click.option(
    "--eaf-out",
    type=click.Path(dir_okay=False),
    default=None,
    help="With --segments, also write 'Gloss' (best gloss) and 'Gloss candidates' "
    "(top-k with scores) ELAN tiers to this .eaf. An existing file, e.g. the one "
    "from `vlt segment -f elan`, is updated in place.",
)
@click.option(
    "--output",
    "-o",
    type=click.Path(),
    default=None,
    help="Write the results JSON here (default: print it to stdout).",
)
def retrieve(
    queries,
    dictionaries,
    gloss_csv,
    top_k,
    store,
    weights_dir,
    device,
    dtype,
    batch_size,
    person,
    segments_json,
    video_key,
    segments_person,
    eaf_out,
    output,
):
    """Find the dictionary glosses closest to isolated sign clips, or to each
    segment of a continuous video.

    QUERIES are pose H5 files or directories of them: RTMPose files from
    ``vlt extract rtmpose --kpt-thr 0.3`` (or SignSeek-format H5s), one sign per
    file. Each query is ranked against the dictionary with SignSeek; a gloss
    scores its best-matching clip, and a query's own clip is left out if the same
    file is in the dictionary.

    With --segments, QUERIES is the pose file of one continuous video, and each
    segment (from ``vlt segment``) is cut from it and ranked as a clip.

    \b
    Examples:
      vlt retrieve query.h5 -D dictionary/ -k 5
      vlt retrieve queries/ -D dictionary/ --store dict.h5 -o results.json
      vlt retrieve query.h5 -D dict.h5          # reuse a saved store
      vlt retrieve video_rtmpose.h5 -D dict.h5 -s video_segments.json --eaf-out video.eaf
    """
    if top_k < 1:
        raise click.BadParameter("must be >= 1", param_hint="--top-k")
    if batch_size < 1:
        raise click.BadParameter("must be >= 1", param_hint="--batch-size")
    if segments_json is None and (eaf_out or video_key or segments_person is not None):
        raise click.UsageError("--eaf-out, --video-key and --segments-person need --segments.")

    from vlt.embedding.spotting_core import VIDEO_EXTENSIONS

    for p in map(Path, (*queries, *dictionaries)):
        if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS:
            raise click.UsageError(
                f"{p.name} is a video, but SignSeek reads RTMPose pose files. Run "
                f"`vlt extract rtmpose {p.name} -o {p.stem}_rtmpose.h5 --kpt-thr 0.3` first, "
                "or use `vlt spot` to match RGB video with SignRep or SignMatch."
            )

    try:
        from vlt.embedding.signseek.retrieval import (
            build_dictionary,
            embed_pose_files,
            entries_for_file,
            find_pose_files,
            load_dictionary_store,
            load_gloss_csv,
            rank_glosses,
        )

        stores = [Path(d) for d in dictionaries if _is_store(Path(d))]
        if stores and (len(dictionaries) > 1 or store or gloss_csv):
            raise click.UsageError(
                "A saved store passed to -D must be the only -D, and cannot be combined "
                "with --store or --gloss-csv."
            )
        query_files = find_pose_files(queries)
        dict_files = [] if stores else find_pose_files(dictionaries)
        gloss_map = load_gloss_csv(gloss_csv) if gloss_csv else None
        if segments_json is not None:
            if len(query_files) != 1:
                raise click.UsageError(
                    f"--segments needs exactly one QUERY, the video's pose file "
                    f"(got {len(query_files)})."
                )
            from vlt.segmentation.segments_json import read_segments_json

            try:
                video_segments = read_segments_json(segments_json, video_key, segments_person)
            except ValueError as e:
                raise click.ClickException(
                    f"--segments: {e} (choose with --video-key / --segments-person)"
                ) from e

        from vlt.embedding import get_embedder

        click.echo("Loading SignSeek model...", err=True)
        embedder = get_embedder(
            "signseek", device=device, weights_dir=weights_dir, batch_size=batch_size, dtype=dtype
        )

        if stores:
            dictionary = load_dictionary_store(stores[0], embedder)
            click.echo(f"Dictionary: {len(dictionary)} clips from {stores[0]}", err=True)
            high_kpt = []
        else:
            click.echo(f"Embedding dictionary ({len(dict_files)} clips)...", err=True)
            dictionary, report = build_dictionary(
                dict_files,
                embedder,
                gloss_map=gloss_map,
                store_path=store,
                batch_size=batch_size,
            )
            click.echo(
                f"  {report.embedded} embedded, {report.reused} reused"
                + (f", {len(report.skipped)} skipped" if report.skipped else ""),
                err=True,
            )
            for path, reason in report.skipped.items():
                click.secho(
                    f"  Warning: skipping dictionary clip {path}: {reason}", fg="yellow", err=True
                )
            if gloss_map is not None and report.missing_gloss:
                click.secho(
                    f"  Warning: {report.missing_gloss} dictionary clip(s) are not in "
                    f"{gloss_csv}; their gloss comes from the file name.",
                    fg="yellow",
                    err=True,
                )
            high_kpt = list(report.high_kpt_thr)
            if store:
                click.echo(f"  Store: {store}", err=True)

        if segments_json is not None:
            _gloss_video(
                query_files[0],
                video_segments,
                embedder,
                dictionary,
                top_k=top_k,
                batch_size=batch_size,
                person=person,
                output=output,
                eaf_out=eaf_out,
                high_kpt=high_kpt,
            )
            return

        click.echo(f"Embedding {len(query_files)} query clip(s)...", err=True)
        embedded = embed_pose_files(query_files, embedder, person=person, batch_size=batch_size)
        for path, reason in embedded.skipped.items():
            click.secho(f"  Warning: skipping query {path}: {reason}", fg="yellow", err=True)
        high_kpt += embedded.high_kpt_thr
        _warn_high_kpt_thr(high_kpt)

        results = []
        for path in query_files:
            if path not in embedded.vectors:
                continue
            ranked = rank_glosses(
                embedded.vectors[path],
                dictionary,
                k=top_k,
                exclude=entries_for_file(dictionary, path),
            )
            results.append(
                {
                    "query": str(path),
                    "results": [
                        {"gloss": gloss, "score": float(score), "stem": stem}
                        for gloss, score, stem in ranked
                    ],
                }
            )
    except (FileNotFoundError, ImportError, ValueError) as e:
        raise click.ClickException(str(e))

    _emit(results, output)


def _emit(results, output) -> None:
    """Print the results JSON, or write it to ``output``."""
    text = json.dumps(results, indent=2)
    if output is None:
        click.echo(text)
    else:
        Path(output).write_text(text + "\n")
        click.echo(f"  Output: {output}", err=True)


def _warn_high_kpt_thr(paths) -> None:
    if paths:
        click.secho(
            f"  Warning: {len(paths)} file(s) were extracted with kpt_thr above 0.3 "
            "(e.g. the default 0.5): joints in between are already lost. SignSeek "
            "applies its own 0.3 threshold; extract with `vlt extract rtmpose "
            "--kpt-thr 0.3` or lower.",
            fg="yellow",
            err=True,
        )


def _gloss_video(
    pose_file,
    video_segments,
    embedder,
    dictionary,
    *,
    top_k,
    batch_size,
    person,
    output,
    eaf_out,
    high_kpt,
) -> None:
    """``--segments``: gloss each segment of one continuous video."""
    from vlt.embedding.signseek.h5_loader import PoseClips
    from vlt.embedding.signseek.preprocessing import CONF_THRESHOLD
    from vlt.embedding.signseek.retrieval import SignRetriever

    poses = PoseClips(pose_file)
    if poses.kpt_thr is not None and poses.kpt_thr > CONF_THRESHOLD:
        high_kpt.append(pose_file)
    _warn_high_kpt_thr(high_kpt)
    if video_segments.person_id is not None and poses.num_persons > 1 and person is None:
        click.secho(
            f"  Warning: the segments are for person {video_segments.person_id} of the "
            f"segments file, but {pose_file} numbers its {poses.num_persons} people "
            f"separately; embedding slot {poses.default_person()} (most valid frames). "
            "Pass --person to choose another.",
            fg="yellow",
            err=True,
        )
    if (
        video_segments.num_frames is not None
        and video_segments.num_frames + video_segments.frame_offset > poses.num_frames
    ):
        click.secho(
            f"  Warning: the segments cover {video_segments.num_frames} frames from frame "
            f"{video_segments.frame_offset}, but {pose_file} has {poses.num_frames}; are "
            "they from the same video?",
            fg="yellow",
            err=True,
        )

    click.echo(f"Glossing {len(video_segments.spans)} segment(s)...", err=True)
    retriever = SignRetriever(embedder, dictionary, batch_size=batch_size)
    glosses = retriever.gloss_segments(poses, video_segments, k=top_k, person=person)
    for s, e, reason in glosses.skipped:
        click.secho(f"  Warning: skipping segment [{s}, {e}]: {reason}", fg="yellow", err=True)
    click.echo(f"  {len(glosses.segments)} glossed, {len(glosses.skipped)} skipped", err=True)

    _emit(glosses.to_dict(), output)
    if eaf_out is not None:
        glosses.save_eaf(eaf_out)
        click.echo(f"  ELAN tiers: {eaf_out}", err=True)
