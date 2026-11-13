"""The ``smplfx`` command: multi-modal SMPL-X body fitting."""

from pathlib import Path

import click


@click.command("smplfx")
@click.option(
    "--nlf",
    required=True,
    type=click.Path(exists=True),
    help="NLF body H5 file.",
)
@click.option(
    "--wilor",
    required=True,
    type=click.Path(exists=True),
    help="WiLoR hands H5 file.",
)
@click.option(
    "--teaser",
    required=True,
    type=click.Path(exists=True),
    help="TEASER face H5 file.",
)
@click.option(
    "--rtm",
    required=True,
    type=click.Path(exists=True),
    help="RTMPose wholebody H5 file.",
)
@click.option(
    "--depth",
    default=None,
    type=click.Path(exists=True),
    help="Video Depth Anything H5 for depth supervision (optional).",
)
@click.option(
    "--output",
    "-o",
    default=None,
    type=click.Path(),
    help=(
        "Output H5 path or directory.  " "Defaults to <nlf-stem>_smplfx.h5 alongside the NLF file."
    ),
)
@click.option("--device", "-d", default="auto", show_default=True, help="Torch device.")
@click.option(
    "--max-iters",
    type=int,
    default=350,
    show_default=True,
    help="Optimisation iterations per chunk.",
)
@click.option(
    "--chunk-size",
    type=int,
    default=700,
    show_default=True,
    help="Frames per optimisation chunk.",
)
@click.option(
    "--lr",
    type=float,
    default=1e-2,
    show_default=True,
    help="Initial learning rate (matches the reference reoptimize_smplfx --lr).",
)
@click.option(
    "--optimize-hands",
    is_flag=True,
    default=False,
    help="Include hand pose in the optimisation.",
)
@click.option(
    "--optimize-shape",
    is_flag=True,
    default=False,
    help="Include body shape (betas) in the optimisation.",
)
@click.option(
    "--no-faces",
    is_flag=True,
    default=False,
    help="Disable face parameter optimisation.",
)
@click.option(
    "--no-body-pose",
    is_flag=True,
    default=False,
    help="Disable body pose optimisation.",
)
@click.option(
    "--depth-weight",
    type=float,
    default=20.0,
    show_default=True,
    help="Depth loss weight (ignored when --depth is not provided).",
)
@click.option(
    "--mesh-intersection-weight",
    type=float,
    default=20.0,
    show_default=True,
    help="Body-part collision penalty weight (matches the reference default).",
)
@click.option(
    "--nlf-person",
    default="largest",
    show_default=True,
    help=(
        "Which NLF-detected person to fit: 'largest' (most visible), "
        "'confidence', or an integer track index."
    ),
)
@click.option(
    "--verbose/--quiet",
    default=True,
    show_default=True,
    help="Print per-iteration loss during optimisation.",
)
def smplfx(
    nlf,
    wilor,
    teaser,
    rtm,
    depth,
    output,
    device,
    max_iters,
    chunk_size,
    lr,
    optimize_hands,
    optimize_shape,
    no_faces,
    no_body_pose,
    depth_weight,
    mesh_intersection_weight,
    nlf_person,
    verbose,
):
    """Fit SMPL-X body parameters by fusing NLF, WiLoR, TEASER, and RTMPose.

    Runs a differentiable multi-frame optimisation that jointly refines body
    pose, translation, and optionally shape/hands/face using all four modalities
    as supervision.  The output H5 contains camera-space SMPL-X joints, optimised
    parameters, and body-centred location features for downstream classifiers.

    Requires the SMPL-X model files from smpl-x.is.tue.mpg.de (license-gated).
    Place SMPLX_NEUTRAL.npz at ~/.cache/vlt/weights/body_models/smplx/ (the
    legacy smplfx/smplx/ layout still works) or set VLT_SMPLFX_MODEL to the
    directory whose smplx/ sub-folder contains the model.

    \b
    Examples:
      vlt smplfx --nlf body_nlf.h5 --wilor hands_wilor.h5 \\
                  --teaser face_teaser.h5 --rtm body_rtmpose.h5
      vlt smplfx --nlf body_nlf.h5 --wilor hands_wilor.h5 \\
                  --teaser face_teaser.h5 --rtm body_rtmpose.h5 \\
                  -o results/body_smplfx.h5
      vlt smplfx --nlf body_nlf.h5 --wilor hands_wilor.h5 \\
                  --teaser face_teaser.h5 --rtm body_rtmpose.h5 \\
                  --depth depth.h5 --max-iters 200 --optimize-hands
    """
    nlf_path = Path(nlf)

    # Resolve output path
    if output is None:
        stem = nlf_path.stem.removesuffix("_nlf")
        output_path = nlf_path.parent / f"{stem}_smplfx.h5"
    else:
        out = Path(output)
        if out.suffix == ".h5":
            output_path = out
        else:
            # Treat as directory
            stem = nlf_path.stem.removesuffix("_nlf")
            output_path = out / f"{stem}_smplfx.h5"
        output_path.parent.mkdir(parents=True, exist_ok=True)

    click.echo("SMPLFX fitting")
    click.echo(f"  NLF:     {nlf}")
    click.echo(f"  WiLoR:   {wilor}")
    click.echo(f"  TEASER:  {teaser}")
    click.echo(f"  RTMPose: {rtm}")
    if depth:
        click.echo(f"  Depth:   {depth}")
    click.echo(f"  Output:  {output_path}")
    click.echo(f"  Device:  {device}  iters={max_iters}  chunk={chunk_size}")

    try:
        from vlt.extraction.smplfx_fitting import SMPLFXFitter, SMPLFXFittingConfig

        config = SMPLFXFittingConfig(
            device=device,
            max_iters=max_iters,
            chunk_size=chunk_size,
            lr=lr,
            optimize_hands=optimize_hands,
            optimize_shape=optimize_shape,
            optimize_faces=not no_faces,
            optimize_body_pose=not no_body_pose,
            depth_weight_loss=depth_weight,
            mesh_intersection_weight=mesh_intersection_weight,
            nlf_person=nlf_person,
            verbose=verbose,
        )

        fitter = SMPLFXFitter(config)
        result = fitter.fit(
            teaser_h5=teaser,
            rtm_h5=rtm,
            nlf_h5=nlf,
            wilor_h5=wilor,
            depth_h5=depth,
            output_path=str(output_path),
        )

        click.echo(f"\nDone: {result.num_frames} frames → {result.smplfx_h5}")

    except FileNotFoundError as e:
        raise click.ClickException(str(e))
    except ImportError as e:
        raise click.ClickException(
            f"Missing dependency: {e}\n"
            "Install with: pip install 'visual-language-toolkit[smplfx]'"
        )
    except RuntimeError as e:
        if "CUDA" in str(e) or "out of memory" in str(e):
            raise click.ClickException(f"GPU error: {e}\nTry --chunk-size 300 or --device cpu")
        raise click.ClickException(f"Fitting failed: {e}")
    except Exception as e:
        raise click.ClickException(f"Fitting failed: {e}")
