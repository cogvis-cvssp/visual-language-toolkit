"""The ``evaluate-production`` command: SOKE-protocol motion (and face) metrics of generated poses."""

from __future__ import annotations

import json
from pathlib import Path

import click

SUFFIXES = (".h5", ".npy")
DIR = click.Path(exists=True, file_okay=False, path_type=Path)


def _clips(path: Path) -> dict[str, Path]:
    """One file, or every *.h5 / *.npy in a directory, keyed by stem without VLT's ``_smplfx`` suffix."""
    files = [path] if path.is_file() else sorted(p for p in path.iterdir() if p.suffix in SUFFIXES)
    out: dict[str, Path] = {}
    for file in files:
        clip_id = file.stem.removesuffix("_smplfx")
        if file.suffix not in SUFFIXES or clip_id in out:
            raise click.ClickException(f"{file}: expected {SUFFIXES}, one file per clip")
        out[clip_id] = file
    return out


@click.command("evaluate-production")
@click.argument("generated", type=click.Path(exists=True, path_type=Path))
@click.argument("reference", type=click.Path(exists=True, path_type=Path))
@click.option("--fps", default=25.0, help="Frame rate of .npy inputs (H5 fits carry theirs)")
@click.option("--ref-fps", type=float, help="Frame rate of .npy references, if not --fps")
@click.option(
    "--target-fps",
    default=25.0,
    help="Both sides are resampled to this rate (face columns; joint columns too unless --dataset)",
)
@click.option("--dataset", type=click.Choice(["how2sign", "csl", "phoenix"]),
              help="Apply the SOKE paper frame protocol of this dataset")  # fmt: skip
@click.option("--no-pa", is_flag=True, help="Skip the DTW-PA-JPE columns")
@click.option("--face", is_flag=True, help="Also compute the SMPL-FX face columns")
@click.option("--smplx-dir", type=DIR, help="Holds smplx/SMPLX_NEUTRAL.npz (or $VLT_SMPLX_DIR)")
@click.option("--smplfx-assets", type=DIR, help="SMPL-FX root for --face (or $VLT_SMPLFX_ASSETS)")
@click.option("--soke-names", is_flag=True, help="Print and save SOKE's column names")
@click.option("--device", default="cpu", help="torch device")
@click.option("--output", "-o", type=click.Path(dir_okay=False, path_type=Path), help="Output JSON")
def evaluate_production(generated, reference, no_pa, smplx_dir, soke_names, output, **options):
    """Score GENERATED against REFERENCE sign production poses (SOKE protocol).

    Each is a VLT SMPL-FX fit (*_smplfx.h5) or a (T, 184) feature array (.npy), or a
    directory of them matched by file stem. Prints the per-clip mean of every column
    (see docs/tutorials/production_eval.md); --output also keeps the per-clip values.
    For generic pose metrics (MPJPE, PCK, DTW-MJE) see ``vlt evaluate --task production``.
    """
    import numpy as np

    from vlt.metrics.body_adapters import evaluate_clip
    from vlt.metrics.sign_production import SOKE_COLUMN_NAMES

    gen, ref = _clips(generated), _clips(reference)
    if generated.is_file() and reference.is_file():  # one pair: the names need not match
        gen, ref = {"clip": generated}, {"clip": reference}
    ids = sorted(set(gen) & set(ref))
    if not ids:
        raise click.ClickException("no generated / reference clips with matching names")
    if unmatched := sorted(set(gen) ^ set(ref)):
        click.echo(f"warning: no counterpart for {len(unmatched)} clips: {unmatched[:3]}", err=True)
    per_clip, names = {}, SOKE_COLUMN_NAMES if soke_names else {}
    for cid in ids:
        cols = evaluate_clip(
            *(p if p.suffix == ".h5" else np.load(p) for p in (gen[cid], ref[cid])),
            pa=not no_pa, model_dir=smplx_dir, **options,  # fps, ref_fps, target_fps, dataset, face, ...
        )  # fmt: skip
        per_clip[cid] = {names.get(k, k): v for k, v in cols.items()}
    mean = {c: sum(clip[c] for clip in per_clip.values()) / len(ids) for c in per_clip[ids[0]]}
    click.echo(f"{len(ids)} clips")
    for column, value in mean.items():
        click.echo(f"  {column}: {value:.4f}")
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps({"n": len(ids), "mean": mean, "clips": per_clip}, indent=1))
        click.echo(f"Saved to {output}")
