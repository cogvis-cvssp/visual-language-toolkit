"""The ``evaluate`` command: score predictions against references."""

import json
from pathlib import Path

import click


@click.command()
@click.argument("predictions", type=click.Path(exists=True))
@click.argument("references", type=click.Path(exists=True))
@click.option(
    "--task",
    type=click.Choice(["translation", "segmentation", "production"]),
    required=True,
    help="Evaluation task",
)
@click.option("--output", "-o", type=click.Path(), help="Output JSON file")
@click.option("--tolerance", type=float, default=0.1, help="Boundary tolerance (segmentation)")
@click.option("--encoding", default="utf-8", help="File encoding (default: utf-8)")
@click.option(
    "--metrics",
    "-m",
    multiple=True,
    help=(
        "Metrics to compute. Can be repeated. "
        "Translation: bleu1-4, rouge_l, bleurt, chrf, ter, meteor, bertscore. "
        "Production: mpjpe, pa_mpjpe, pck, dtw_mje, ape_mean."
    ),
)
@click.option(
    "--pck-threshold",
    type=float,
    default=0.05,
    help="PCK distance threshold (production, default 0.05)",
)
@click.option(
    "--pose-format",
    default=None,
    help="Pose format for prediction/reference files (required for --task production)",
)
@click.option(
    "--fps",
    type=float,
    default=25.0,
    help="Frames per second for pose files (production, default 25.0)",
)
@click.option(
    "--lang",
    default="en",
    help=(
        "Language of the reference text (translation task). 'en' (default) uses "
        "standard English tokenization; use 'zh'/'ja'/'ko' for CJK or another ISO "
        "code for international tokenization. Required for correct non-English BLEU/WER/TER."
    ),
)
def evaluate(
    predictions,
    references,
    task,
    output,
    tolerance,
    encoding,
    metrics,
    pck_threshold,
    pose_format,
    fps,
    lang,
):
    """Evaluate predictions against references.

    For SMPL-FX sign production scored with the SOKE protocol, see ``vlt evaluate-production``.
    """
    # Validate files exist
    pred_path = Path(predictions)
    ref_path = Path(references)

    if not pred_path.exists():
        raise click.ClickException(f"Predictions file not found: {predictions}")
    if not ref_path.exists():
        raise click.ClickException(f"References file not found: {references}")

    try:
        if task == "translation":
            from vlt.metrics import translation_metrics

            try:
                with open(predictions, encoding=encoding) as f:
                    preds = [line.strip() for line in f if line.strip()]
            except UnicodeDecodeError as e:
                raise click.ClickException(
                    f"Failed to read predictions file with encoding '{encoding}': {e}"
                )

            try:
                with open(references, encoding=encoding) as f:
                    refs = [line.strip() for line in f if line.strip()]
            except UnicodeDecodeError as e:
                raise click.ClickException(
                    f"Failed to read references file with encoding '{encoding}': {e}"
                )

            if len(preds) != len(refs):
                raise click.ClickException(
                    f"Length mismatch: {len(preds)} predictions vs {len(refs)} references"
                )

            if not preds:
                raise click.ClickException("Predictions file is empty")
            if not refs:
                raise click.ClickException("References file is empty")

            metric_list = list(metrics) if metrics else None
            results = translation_metrics(preds, refs, metrics=metric_list, lang=lang)

        elif task == "segmentation":
            from vlt.io.elan import read_eaf
            from vlt.metrics.segmentation import segmentation_metrics

            try:
                preds = read_eaf(predictions)
            except Exception as e:
                raise click.ClickException(f"Failed to read predictions ELAN file: {e}")

            try:
                refs = read_eaf(references)
            except Exception as e:
                raise click.ClickException(f"Failed to read references ELAN file: {e}")

            results = segmentation_metrics(preds, refs, tolerance_sec=tolerance)

        elif task == "production":
            from vlt.data.core import PoseSequence
            from vlt.metrics.production import production_metrics

            # PoseSequence.load() requires explicit format/fps (no defaults),
            # so --pose-format must be supplied for the production task.
            if not pose_format:
                raise click.ClickException(
                    "--pose-format is required for --task production "
                    "(see 'vlt formats' for valid values)"
                )

            try:
                pred_poses = PoseSequence.load(predictions, format=pose_format, fps=fps)
            except Exception as e:
                raise click.ClickException(f"Failed to load predictions pose file: {e}")

            try:
                ref_poses = PoseSequence.load(references, format=pose_format, fps=fps)
            except Exception as e:
                raise click.ClickException(f"Failed to load references pose file: {e}")

            metric_list = list(metrics) if metrics else None
            results = production_metrics(
                pred_poses,
                ref_poses,
                metrics=metric_list,
                pck_threshold=pck_threshold,
            )

        # Display results
        click.echo("\nResults:")
        for metric, value in sorted(results.items()):
            click.echo(f"  {metric}: {value:.4f}")

        # Save if requested
        if output:
            try:
                with open(output, "w", encoding="utf-8") as f:
                    json.dump(results, f, indent=2)
                click.echo(f"\nSaved to {output}")
            except PermissionError:
                raise click.ClickException(f"Permission denied writing to: {output}")
            except Exception as e:
                raise click.ClickException(f"Failed to save output: {e}")

    except click.ClickException:
        raise
    except Exception as e:
        raise click.ClickException(f"Evaluation failed: {e}")
