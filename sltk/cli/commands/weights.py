"""License-gated weight download command: ``download-weights``.

Automates fetching models that cannot be redistributed (SMPL-X, MANO, FLAME):
reads a YAML file of download links, prompts for the user's portal credentials,
downloads the archive with those credentials, unzips it, and places the required
files in the SLTK weights cache so the normal resolver finds them.
"""

import click

from sltk.weights.gated import (
    CredentialsRequiredError,
    GatedDownloadError,
    default_links_file,
    download_gated_model,
    load_links,
)
from sltk.weights.hub import LICENSE_GATED_MODELS, get_cache_dir


@click.command("download-weights")
@click.argument("models", nargs=-1)
@click.option(
    "--all",
    "download_all",
    is_flag=True,
    help="Initialise every gated model that has a configured download link.",
)
@click.option(
    "--links-file",
    "-f",
    type=click.Path(exists=True, dir_okay=False),
    default=None,
    help="YAML file mapping model names to download URLs "
    "(default: bundled file or $SLTK_WEIGHTS_LINKS_FILE).",
)
@click.option(
    "--username",
    "-u",
    envvar="SLTK_MPI_USERNAME",
    default=None,
    help="Portal account username/email (or set SLTK_MPI_USERNAME).",
)
@click.option(
    "--password",
    "-p",
    envvar="SLTK_MPI_PASSWORD",
    default=None,
    help="Portal account password (prompted if omitted; or set SLTK_MPI_PASSWORD).",
)
@click.option(
    "--cache-dir",
    type=click.Path(file_okay=False),
    default=None,
    help="Weights cache root (default: $SLTK_WEIGHTS_DIR or ~/.cache/sltk/weights).",
)
@click.option("--force", is_flag=True, help="Re-download even if the files already exist.")
@click.option(
    "--archive",
    "archive_overrides",
    multiple=True,
    metavar="KEY=PATH",
    help="Use a local file for an archive instead of downloading it, e.g. "
    "--archive flame_pkl=/path/to/FLAME2020.zip (bypasses a rate-limited/gated "
    "server). Repeatable.",
)
@click.option(
    "--list",
    "list_models",
    is_flag=True,
    help="List gated models and their link status, then exit.",
)
def download_weights(
    models,
    download_all,
    links_file,
    username,
    password,
    cache_dir,
    force,
    archive_overrides,
    list_models,
):
    """Download license-gated models (smplx, mano, flame) into the SLTK cache.

    Pass one or more model names, or ``--all`` to initialise every model that has
    a configured download link. Each model lives behind its own portal with a
    separate registration and license, so you are asked for a fresh login per
    model; credentials are sent only to that model's download URL. The
    ``-u/-p`` options (or SLTK_MPI_USERNAME / SLTK_MPI_PASSWORD) only make sense
    when downloading a single model — they apply to every requested model.

    \b
    Examples:
      sltk download-weights smplx
      sltk download-weights smplx mano flame
      sltk download-weights --all
      sltk download-weights smplx -u me@uni.edu --links-file links.yaml
      sltk download-weights --list
    """
    if list_models:
        _list_models(links_file)
        return

    # Parse --archive KEY=PATH overrides into {archive_key: local_path}.
    link_overrides: dict[str, str] = {}
    for item in archive_overrides:
        if "=" not in item:
            raise click.BadParameter(f"expected KEY=PATH, got '{item}'", param_hint="--archive")
        key, path = item.split("=", 1)
        link_overrides[key.strip()] = path.strip()

    targets = _resolve_targets(models, download_all, links_file)

    cache_display = get_cache_dir() if cache_dir is None else cache_dir
    click.echo(f"Initialising {len(targets)} gated model(s): {', '.join(targets)}")
    click.echo(f"  Target cache: {cache_display}")
    for name in targets:
        click.echo(
            f"  - {LICENSE_GATED_MODELS[name]['name']} — {LICENSE_GATED_MODELS[name]['url']}"
        )
    if len(targets) > 1 and (username or password):
        click.echo(
            click.style(
                "  note: --username/--password apply to every model; each portal "
                "normally needs its own login.",
                fg="yellow",
            )
        )

    def _download(name, user, pw):
        return download_gated_model(
            name,
            links_file=links_file,
            username=user,
            password=pw,
            cache_dir=cache_dir,
            force=force,
            link_overrides=link_overrides,
        )

    failures: list[tuple[str, str]] = []
    for name in targets:
        info = LICENSE_GATED_MODELS[name]
        click.echo()
        click.echo(f"==> {name}  ({info['url']})")
        try:
            # Try first with any provided/env credentials. We only prompt if a
            # login-gated archive actually needs downloading (anything already
            # cached — or derivable locally — needs no login). Separate login
            # per portal.
            try:
                placed = _download(name, username, password)
            except CredentialsRequiredError:
                user = username or click.prompt(f"  {name} portal username/email")
                pw = password or click.prompt(f"  {name} portal password", hide_input=True)
                placed = _download(name, user, pw)
        except GatedDownloadError as exc:
            click.echo(click.style(f"  failed: {exc}", fg="red"), err=True)
            failures.append((name, str(exc)))
            continue

        click.echo(click.style(f"  installed {len(placed)} file(s):", fg="green"))
        for base, path in placed.items():
            click.echo(f"    {base} -> {path}")

    if failures:
        raise click.ClickException(
            f"{len(failures)} of {len(targets)} model(s) failed: "
            + ", ".join(name for name, _ in failures)
        )


def _resolve_targets(models, download_all, links_file) -> list[str]:
    """Validate requested models / expand ``--all`` into a deduped target list."""
    if download_all:
        if models:
            raise click.UsageError("Pass model names or --all, not both.")
        try:
            links = load_links(links_file)
        except GatedDownloadError as exc:
            raise click.ClickException(str(exc)) from exc
        targets = [m for m in sorted(LICENSE_GATED_MODELS) if links.get(m)]
        if not targets:
            raise click.ClickException(
                f"No gated models have a download link in {links_file or default_links_file()}."
            )
        return targets

    if not models:
        raise click.UsageError(
            "Specify one or more models (e.g. 'smplx mano flame'), use --all, "
            "or --list to see options."
        )

    unknown = [m for m in models if m not in LICENSE_GATED_MODELS]
    if unknown:
        available = ", ".join(sorted(LICENSE_GATED_MODELS))
        raise click.BadParameter(
            f"Unknown model(s): {', '.join(unknown)}. Available: {available}",
            param_hint="MODELS",
        )
    # De-dupe while preserving the order the user gave.
    return list(dict.fromkeys(models))


def _list_models(links_file):
    """Print each gated model with whether a download link is configured."""
    try:
        links = load_links(links_file)
    except GatedDownloadError:
        links = {}

    click.echo(f"Links file: {links_file or default_links_file()}\n")
    click.echo("Gated models:")
    for name, info in sorted(LICENSE_GATED_MODELS.items()):
        has_link = "link ✓" if links.get(name) else "no link"
        can_auto = "auto-install" if info.get("archives") else "manual only"
        click.echo(f"  {name:8s} {has_link:8s} {can_auto:13s} {info['url']}")
