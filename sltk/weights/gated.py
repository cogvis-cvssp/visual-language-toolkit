"""Download license-gated body-model weights into the SLTK cache.

Some parametric human models (SMPL-X, MANO, FLAME) cannot be redistributed and
must be fetched from the authors' portals behind a login (e.g. the MPI
``download.is.tue.mpg.de`` server).  This module automates that for users who
have registered: it reads a YAML file of download links, prompts for (or accepts)
the portal credentials, downloads the archive with those credentials, unzips it,
and places the required files at their canonical cache locations
(``~/.cache/sltk/weights/body_models/...``) so the normal weight-resolution path
(:func:`sltk.extraction.weights.get_weight_path`) finds them.

Usage (Python)::

    from sltk.weights.gated import download_gated_model

    paths = download_gated_model("smplx", username="me@uni.edu", password="...")

Usage (CLI)::

    sltk download-weights smplx            # prompts for credentials
"""

from __future__ import annotations

import logging
import os
import shutil
import tempfile
import zipfile
from pathlib import Path
from urllib.parse import urlparse

import yaml

from sltk.weights.hub import LICENSE_GATED_MODELS, get_cache_dir

logger = logging.getLogger(__name__)

# Bundled default links file, shipped alongside this module.  Overridable via
# the ``--links-file`` CLI option or the ``SLTK_WEIGHTS_LINKS_FILE`` env var.
_DEFAULT_LINKS_FILE = Path(__file__).parent / "gated_download_links.yaml"

# ZIP local-file-header magic — used to tell a real archive from an HTML login
# page returned when credentials are rejected.
_ZIP_MAGIC = b"PK\x03\x04"


class GatedDownloadError(RuntimeError):
    """Raised when a license-gated weight download or extraction fails."""


class CredentialsRequiredError(GatedDownloadError):
    """Raised when a login-gated archive must be downloaded but no credentials
    were supplied. Callers (e.g. the CLI) can catch this specifically to prompt
    for credentials and retry, rather than prompting pre-emptively."""


def default_links_file() -> Path:
    """Resolve the links YAML: ``SLTK_WEIGHTS_LINKS_FILE`` env var, else bundled."""
    env = os.environ.get("SLTK_WEIGHTS_LINKS_FILE")
    if env:
        return Path(env)
    return _DEFAULT_LINKS_FILE


def load_links(links_file: str | Path | None = None) -> dict[str, dict[str, str]]:
    """Load the model→archive→URL mapping from a links YAML file.

    Two entry shapes are accepted, so a model may come from one archive or
    several (e.g. FLAME's model is gated while its masks/landmarks are public)::

        smplx: https://.../models_smplx_v1_1.zip        # single archive
        flame:                                          # named archives
          flame_pkl:   https://.../FLAME2020.zip
          flame_masks: https://.../FLAME_masks.zip

    Args:
        links_file: Path to the YAML file.  Defaults to
            :func:`default_links_file` (``SLTK_WEIGHTS_LINKS_FILE`` or bundled).

    Returns:
        ``{model: {archive_key: url}}``.  A flat ``model: url`` entry is
        normalised to a single archive keyed by the model name.

    Raises:
        GatedDownloadError: If the file is missing or malformed.
    """
    path = Path(links_file) if links_file else default_links_file()
    if not path.is_file():
        raise GatedDownloadError(f"Links file not found: {path}")

    try:
        with open(path, encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
    except yaml.YAMLError as exc:
        raise GatedDownloadError(f"Could not parse links file {path}: {exc}") from exc

    if not isinstance(data, dict):
        raise GatedDownloadError(
            f"Links file {path} must map model names to a URL or a " "{archive: url} mapping."
        )

    result: dict[str, dict[str, str]] = {}
    for model, value in data.items():
        if isinstance(value, str):
            result[str(model)] = {str(model): value}
        elif isinstance(value, dict) and all(isinstance(v, str) for v in value.values()):
            result[str(model)] = {str(k): v for k, v in value.items()}
        else:
            raise GatedDownloadError(
                f"Entry '{model}' in {path} must be a URL string or a "
                "{archive_key: url} mapping of strings."
            )
    return result


def _as_local_path(url: str) -> Path | None:
    """Return a filesystem path if ``url`` is local (a bare path or ``file://``).

    Lets the links file point an archive at an already-downloaded file — handy to
    bypass a rate-limited / login-gated server (e.g. a manually fetched
    FLAME2020.zip). Returns ``None`` for http(s)/ftp URLs.
    """
    parsed = urlparse(url)
    if parsed.scheme == "file":
        return Path(parsed.path)
    if parsed.scheme in ("http", "https", "ftp"):
        return None
    # No scheme (or a bare Windows drive letter) → treat as a filesystem path.
    return Path(url)


def _download_archive(
    url: str,
    dest: Path,
    *,
    username: str | None = None,
    password: str | None = None,
    expect_zip: bool = True,
    chunk_size: int = 1 << 20,
) -> None:
    """Download ``url`` to ``dest``, streaming to disk.

    When ``username``/``password`` are given the request is a POST carrying those
    credentials — the way the MPI download portal (``download.php``) authenticates
    (the same mechanism the upstream ``fetch_data.sh`` scripts use via ``wget
    --post-data``). Without credentials it is a plain GET, for public direct
    downloads (e.g. the FLAME authors' file server or a GitHub raw URL). A single
    persistent session carries any auth cookie the server sets.

    With ``expect_zip`` (the default) the response must start with the ZIP magic;
    otherwise it is treated as a rejected-credentials/HTML page and rejected. Set
    ``expect_zip=False`` for a plain file download (e.g. a ``.npy``).

    Raises:
        GatedDownloadError: On a network/HTTP error, or when ``expect_zip`` and the
            response body is not a ZIP (an HTML login page for bad credentials).
    """
    dest.parent.mkdir(parents=True, exist_ok=True)

    # Local source (manually-downloaded archive) — copy instead of HTTP. This is
    # the escape hatch for a rate-limited / login-gated server.
    local = _as_local_path(url)
    if local is not None:
        if not local.is_file():
            raise GatedDownloadError(f"Local archive not found: {local}")
        logger.info("Using local archive %s -> %s", local, dest)
        shutil.copy2(local, dest)
        return

    try:
        import requests
    except ImportError as exc:  # pragma: no cover - requests ships with hf_hub
        raise GatedDownloadError(
            "The 'requests' package is required for gated downloads. "
            "Install it with: pip install requests"
        ) from exc

    authed = bool(username and password)
    logger.info("Downloading %s -> %s (%s)", url, dest, "auth" if authed else "public")

    # A browser-like User-Agent (+ Referer for the MPI portal) avoids the bot
    # filtering that otherwise answers plain python-requests with HTTP 403.
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/124.0 Safari/537.36"
        ),
        "Referer": "https://flame.is.tue.mpg.de/",
    }

    try:
        with requests.Session() as session:
            session.headers.update(headers)
            if authed:
                resp = session.post(
                    url,
                    data={"username": username, "password": password},
                    stream=True,
                    timeout=(30, 300),
                )
            else:
                resp = session.get(url, stream=True, timeout=(30, 300))
            if resp.status_code == 403:
                raise GatedDownloadError(
                    f"Access forbidden (403) for {url}. The portal rejected the "
                    "request — most often a temporary rate-limit after repeated "
                    "downloads of this file, or an account that hasn't accepted the "
                    "model's license. Wait a few minutes and retry; if it persists, "
                    "download the archive in a browser and unzip it into the cache "
                    "(generic_model.pkl -> body_models/flame/)."
                )
            resp.raise_for_status()

            first = next(resp.iter_content(chunk_size=chunk_size), b"")
            if expect_zip and first[:4] != _ZIP_MAGIC:
                # The portal serves its login page (HTML) with HTTP 200 when
                # credentials are wrong, so a non-ZIP body means auth failed (or,
                # for a public URL, that the link is stale/incorrect).
                hint = (
                    "the server likely rejected the credentials or the account "
                    "lacks access to this file. Verify your login and that you "
                    "have accepted the model's license."
                    if authed
                    else "the link may be wrong or require a login."
                )
                raise GatedDownloadError(f"Download did not return a ZIP archive — {hint}")
            with open(dest, "wb") as fh:
                fh.write(first)
                for chunk in resp.iter_content(chunk_size=chunk_size):
                    if chunk:
                        fh.write(chunk)
    except requests.RequestException as exc:
        raise GatedDownloadError(f"Download failed for {url}: {exc}") from exc


def _extract_members(
    archive: Path,
    extract_map: dict[str, str | list[str]],
    cache_dir: Path,
) -> dict[str, Path]:
    """Copy wanted members out of ``archive`` into the cache.

    ``extract_map`` maps a member *basename* (e.g. ``SMPLX_NEUTRAL.npz``) to one
    cache-relative destination, or to a *list* of destinations when the same
    member should be placed under several names (e.g. FLAME's ``generic_model.pkl``
    duplicated as ``FLAME_GENERIC.pkl`` + ``FLAME_NEUTRAL.pkl``).  Matching on
    basename makes extraction robust to the archive's internal folder depth
    (``models/smplx/SMPLX_NEUTRAL.npz`` vs a flat layout).

    Returns:
        Mapping of each destination's basename to the absolute path written.

    Raises:
        GatedDownloadError: If the archive is not a valid ZIP or a wanted file is
            absent from it.
    """
    if not zipfile.is_zipfile(archive):
        raise GatedDownloadError(f"Downloaded file is not a valid ZIP archive: {archive}")

    placed: dict[str, Path] = {}
    with zipfile.ZipFile(archive) as zf:
        # Index members by basename; keep the shallowest match for each so a
        # top-level file wins over an incidental nested duplicate.
        by_base: dict[str, zipfile.ZipInfo] = {}
        for member in zf.infolist():
            if member.is_dir():
                continue
            base = Path(member.filename).name
            existing = by_base.get(base)
            if existing is None or member.filename.count("/") < existing.filename.count("/"):
                by_base[base] = member

        for base, rel_dest in extract_map.items():
            info = by_base.get(base)
            if info is None:
                raise GatedDownloadError(
                    f"'{base}' not found in archive {archive.name}. "
                    f"Archive members: {', '.join(sorted(by_base)[:20])}"
                )
            rel_dests = [rel_dest] if isinstance(rel_dest, str) else list(rel_dest)
            # Extract once to the first destination, then copy to any others.
            first = cache_dir / rel_dests[0]
            first.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, open(first, "wb") as out:
                shutil.copyfileobj(src, out)
            logger.info("Extracted %s -> %s", base, first)
            placed[first.name] = first
            for rel in rel_dests[1:]:
                dest = cache_dir / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(first, dest)
                logger.info("Copied %s -> %s", first.name, dest)
                placed[dest.name] = dest

    return placed


def model_archives(model: str) -> dict[str, dict]:
    """Return the ``{archive_key: spec}`` map for a gated model.

    Raises:
        GatedDownloadError: If the model is unknown or has no auto-install map.
    """
    info = LICENSE_GATED_MODELS.get(model)
    if info is None:
        available = ", ".join(sorted(LICENSE_GATED_MODELS))
        raise GatedDownloadError(f"Unknown gated model '{model}'. Available: {available}")
    archives = info.get("archives")
    if not archives:
        raise GatedDownloadError(
            f"Model '{model}' has no archive map and cannot be auto-installed. "
            "Place its files manually (see print_license_model_instructions)."
        )
    return archives


def model_needs_auth(model: str) -> bool:
    """True if any of the model's archives require a portal login."""
    return any(spec.get("auth") for spec in model_archives(model).values())


def _spec_targets(spec: dict) -> dict[str, str]:
    """Map an archive spec to ``{dest_basename: cache_rel_dest}``.

    A spec is either a ZIP (``extract_map`` of member-basename → dest, where dest
    may be a single path or a list of paths) or a plain file (``dest`` — the URL
    points straight at the file, e.g. a ``.npy``).
    """
    if "extract_map" in spec:
        targets: dict[str, str] = {}
        for rel_dest in spec["extract_map"].values():
            rel_dests = [rel_dest] if isinstance(rel_dest, str) else rel_dest
            for rel in rel_dests:
                targets[Path(rel).name] = rel
        return targets
    if "dest" in spec:
        return {Path(spec["dest"]).name: spec["dest"]}
    raise GatedDownloadError("Archive spec must define either 'extract_map' or 'dest'.")


def download_gated_model(
    model: str,
    *,
    links_file: str | Path | None = None,
    username: str | None = None,
    password: str | None = None,
    cache_dir: str | Path | None = None,
    force: bool = False,
    link_overrides: dict[str, str] | None = None,
) -> dict[str, Path]:
    """Download, unzip, and cache a license-gated model's weight files.

    A model may span several archives (see :data:`LICENSE_GATED_MODELS`): each is
    downloaded from its URL in the links file, with portal credentials POSTed only
    for the archives marked ``auth`` (public archives use a plain GET).

    Args:
        model: Gated-model key (one of :data:`LICENSE_GATED_MODELS`, e.g. ``"smplx"``).
        links_file: YAML of model→archive→URL links.  Defaults to the bundled
            file / ``SLTK_WEIGHTS_LINKS_FILE``.
        username: Portal account username/email.  Falls back to ``SLTK_MPI_USERNAME``.
            Required only if the model has an ``auth`` archive; this function does
            not prompt.
        password: Portal account password.  Falls back to ``SLTK_MPI_PASSWORD``.
        cache_dir: Weights cache root.  Defaults to :func:`get_cache_dir`.
        force: Re-download even if the target files already exist.

    Returns:
        Mapping of archive basename to the cached file path (across all archives).

    Raises:
        GatedDownloadError: On unknown model, missing credentials/link, or any
            download/extraction failure.
    """
    archives = model_archives(model)
    model_links = dict(load_links(links_file).get(model, {}))
    # Per-archive link overrides (e.g. a manually-downloaded FLAME2020.zip local
    # path, to bypass the rate-limited/gated server). Unknown keys are rejected.
    for akey, override in (link_overrides or {}).items():
        if akey not in archives:
            raise GatedDownloadError(
                f"--archive key '{akey}' is not an archive of '{model}'. "
                f"Valid keys: {', '.join(archives)}."
            )
        model_links[akey] = override
    root = Path(cache_dir) if cache_dir else get_cache_dir()
    placed: dict[str, Path] = {}

    # First pass: satisfy what we can without the network — fill in missing local
    # copies for multi-destination members (e.g. FLAME_NEUTRAL.pkl from an already
    # cached generic_model.pkl) and skip archives whose files are all present.
    pending: list[tuple[str, dict]] = []
    for akey, spec in archives.items():
        if not force and "extract_map" in spec:
            _reconcile_local_copies(spec, root)
        dests = {label: root / rel for label, rel in _spec_targets(spec).items()}
        if not force and all(p.exists() for p in dests.values()):
            logger.info("%s/%s already present in %s", model, akey, root)
            placed.update(dests)
            continue
        pending.append((akey, spec))

    # Only demand credentials if a login-gated archive actually needs downloading
    # from a REMOTE server. A local-path override (manually-downloaded archive)
    # needs no login.
    username = username or os.environ.get("SLTK_MPI_USERNAME")
    password = password or os.environ.get("SLTK_MPI_PASSWORD")
    needs_login = any(
        spec.get("auth") and _as_local_path(model_links.get(akey) or "") is None
        for akey, spec in pending
    )
    if needs_login and not (username and password):
        raise CredentialsRequiredError(
            f"Credentials required to download '{model}'. Provide username/password "
            "(or set SLTK_MPI_USERNAME / SLTK_MPI_PASSWORD)."
        )

    for akey, spec in pending:
        url = model_links.get(akey)
        if not url:
            raise GatedDownloadError(
                f"No download link for '{model}.{akey}' in the links file. "
                f"Add it under '{model}:' (see {default_links_file()})."
            )
        # Credentials are POSTed only for login-gated archives.
        user = username if spec.get("auth") else None
        pw = password if spec.get("auth") else None

        if "extract_map" in spec:
            # ZIP: download to a temp file, extract the wanted members.
            with tempfile.TemporaryDirectory(prefix="sltk-gated-") as tmp:
                archive = Path(tmp) / f"{model}-{akey}.zip"
                _download_archive(url, archive, username=user, password=pw)
                placed.update(_extract_members(archive, spec["extract_map"], root))
        else:
            # Plain file: the URL is the file itself (e.g. a .npy); save directly.
            dest = root / spec["dest"]
            dest.parent.mkdir(parents=True, exist_ok=True)
            _download_archive(url, dest, username=user, password=pw, expect_zip=False)
            placed[dest.name] = dest

    return placed


def _reconcile_local_copies(spec: dict, root: Path) -> None:
    """Fill missing destinations of a multi-dest member from an existing sibling.

    When an ``extract_map`` member maps to several destinations (e.g. FLAME's
    ``generic_model.pkl`` -> generic_model.pkl + FLAME_GENERIC.pkl +
    FLAME_NEUTRAL.pkl) and at least one already exists in the cache, create the
    missing ones by copying locally — no need to re-download the archive.
    """
    for rel_dest in spec.get("extract_map", {}).values():
        if isinstance(rel_dest, str):
            continue  # single destination: nothing to reconcile
        paths = [root / rel for rel in rel_dest]
        source = next((p for p in paths if p.exists()), None)
        if source is None:
            continue
        for p in paths:
            if p.exists():
                continue
            p.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, p)
            logger.info("Created %s by copying cached %s", p, source.name)
