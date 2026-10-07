"""Tests for the license-gated weight downloader (sltk.weights.gated)."""

import zipfile
from pathlib import Path

import pytest
from click.testing import CliRunner

from sltk.cli.commands.weights import download_weights
from sltk.weights import gated
from sltk.weights.gated import (
    GatedDownloadError,
    _extract_members,
    download_gated_model,
    load_links,
)


class TestLinksFile:
    def test_bundled_links_file_normalises_flat_and_nested(self):
        links = load_links()
        # Flat smplx entry -> single archive keyed by the model name.
        assert links["smplx"]["smplx"].startswith("http")
        # Nested flame group -> one url per named archive.
        assert set(links["flame"]) == {
            "flame_pkl",
            "flame_masks",
            "mediapipe_landmarks",
            "l_eyelid",
            "r_eyelid",
            "flame_static_embedding",
            "landmark_embedding",
            "neck_rings",
        }

    def test_load_links_missing_file(self, tmp_path):
        with pytest.raises(GatedDownloadError, match="not found"):
            load_links(tmp_path / "nope.yaml")

    def test_load_links_rejects_non_mapping(self, tmp_path):
        f = tmp_path / "bad.yaml"
        f.write_text("- just\n- a\n- list\n")
        with pytest.raises(GatedDownloadError, match="map model names"):
            load_links(f)

    def test_load_links_rejects_bad_entry(self, tmp_path):
        f = tmp_path / "bad.yaml"
        f.write_text("flame:\n  - not\n  - a map\n")
        with pytest.raises(GatedDownloadError, match="must be a URL string"):
            load_links(f)

    def test_env_var_overrides_default(self, tmp_path, monkeypatch):
        f = tmp_path / "mine.yaml"
        f.write_text("smplx: https://example.com/x.zip\n")
        monkeypatch.setenv("SLTK_WEIGHTS_LINKS_FILE", str(f))
        assert load_links() == {"smplx": {"smplx": "https://example.com/x.zip"}}


def _make_zip(path: Path, members: dict[str, bytes]) -> Path:
    with zipfile.ZipFile(path, "w") as zf:
        for name, data in members.items():
            zf.writestr(name, data)
    return path


class TestExtractMembers:
    def test_matches_by_basename_ignoring_depth(self, tmp_path):
        archive = _make_zip(
            tmp_path / "a.zip",
            {"models/smplx/SMPLX_NEUTRAL.npz": b"weights", "readme.txt": b"hi"},
        )
        cache = tmp_path / "cache"
        placed = _extract_members(
            archive,
            {"SMPLX_NEUTRAL.npz": "body_models/smplx/SMPLX_NEUTRAL.npz"},
            cache,
        )
        dest = cache / "body_models/smplx/SMPLX_NEUTRAL.npz"
        assert placed == {"SMPLX_NEUTRAL.npz": dest}
        assert dest.read_bytes() == b"weights"

    def test_member_copied_to_multiple_dests(self, tmp_path):
        archive = _make_zip(tmp_path / "a.zip", {"flame/generic_model.pkl": b"model"})
        cache = tmp_path / "cache"
        placed = _extract_members(
            archive,
            {
                "generic_model.pkl": [
                    "body_models/flame/generic_model.pkl",
                    "body_models/flame/FLAME_NEUTRAL.pkl",
                ]
            },
            cache,
        )
        assert set(placed) == {"generic_model.pkl", "FLAME_NEUTRAL.pkl"}
        for name in ("generic_model.pkl", "FLAME_NEUTRAL.pkl"):
            assert (cache / "body_models/flame" / name).read_bytes() == b"model"

    def test_missing_member_raises(self, tmp_path):
        archive = _make_zip(tmp_path / "a.zip", {"other.npz": b"x"})
        with pytest.raises(GatedDownloadError, match="not found in archive"):
            _extract_members(archive, {"SMPLX_NEUTRAL.npz": "d.npz"}, tmp_path / "c")

    def test_non_zip_raises(self, tmp_path):
        bad = tmp_path / "a.zip"
        bad.write_bytes(b"not a zip")
        with pytest.raises(GatedDownloadError, match="not a valid ZIP"):
            _extract_members(bad, {"x": "y"}, tmp_path / "c")


class TestDownloadGatedModel:
    def test_unknown_model(self, tmp_path):
        with pytest.raises(GatedDownloadError, match="Unknown gated model"):
            download_gated_model("nope", cache_dir=tmp_path, username="u", password="p")

    def test_requires_credentials(self, tmp_path, monkeypatch):
        monkeypatch.delenv("SLTK_MPI_USERNAME", raising=False)
        monkeypatch.delenv("SLTK_MPI_PASSWORD", raising=False)
        with pytest.raises(GatedDownloadError, match="Credentials required"):
            download_gated_model("smplx", cache_dir=tmp_path)

    def test_no_link_for_model(self, tmp_path):
        links = tmp_path / "links.yaml"
        links.write_text("mano: https://example.com/m.zip\n")
        with pytest.raises(GatedDownloadError, match="No download link"):
            download_gated_model(
                "smplx", links_file=links, cache_dir=tmp_path, username="u", password="p"
            )

    def test_skips_when_already_cached(self, tmp_path, monkeypatch):
        # All of smplx's targets across its three archives must be present.
        for rel in _SMPLX_TARGETS:
            p = tmp_path / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"already here")

        def _boom(*a, **k):
            raise AssertionError("should not download when cached")

        monkeypatch.setattr(gated, "_download_archive", _boom)
        placed = download_gated_model("smplx", cache_dir=tmp_path, username="u", password="p")
        assert {Path(r).name for r in _SMPLX_TARGETS} <= set(placed)

    def test_download_then_extract(self, tmp_path, monkeypatch):
        """End-to-end: smplx pulls two ZIPs + one raw .json across its archives."""
        monkeypatch.setattr(gated, "_download_archive", _fake_download)
        download_gated_model("smplx", cache_dir=tmp_path, username="u", password="p")
        for rel in _SMPLX_TARGETS:
            assert (tmp_path / rel).exists(), rel
        assert (tmp_path / "body_models/smplx/SMPLX_NEUTRAL.npz").read_bytes() == b"npz"
        # The segmentation JSON is a raw-file archive (no ZIP).
        assert (tmp_path / "body_models/shared/smplx_vert_segmentation.json").read_bytes() == b"raw"

    def test_flame_copies_made_locally_without_redownload(self, tmp_path, monkeypatch):
        """generic_model.pkl cached -> the renamed copies are created locally,
        with no network call and no credentials required (the gated archive is
        already satisfied)."""
        flame = tmp_path / "body_models/flame"
        shared = tmp_path / "body_models/shared"
        flame.mkdir(parents=True)
        shared.mkdir(parents=True)
        # Everything present except the two copies derived from generic_model.pkl.
        (flame / "generic_model.pkl").write_bytes(b"the-model")
        for name in (
            "FLAME_masks.pkl",
            "l_eyelid.npy",
            "r_eyelid.npy",
            "flame_static_embedding.pkl",
            "landmark_embedding.npy",
            "neck_rings.json",
        ):
            (flame / name).write_bytes(b"x")
        (shared / "mediapipe_landmark_embedding.npz").write_bytes(b"x")

        def _boom(*a, **k):
            raise AssertionError("no archive should be downloaded")

        monkeypatch.setattr(gated, "_download_archive", _boom)
        monkeypatch.delenv("SLTK_MPI_USERNAME", raising=False)
        monkeypatch.delenv("SLTK_MPI_PASSWORD", raising=False)

        # No username/password passed — must not raise "Credentials required".
        download_gated_model("flame", cache_dir=tmp_path)

        assert (flame / "FLAME_GENERIC.pkl").read_bytes() == b"the-model"
        assert (flame / "FLAME_NEUTRAL.pkl").read_bytes() == b"the-model"

    def test_local_archive_override_needs_no_credentials(self, tmp_path, monkeypatch):
        """A local FLAME2020.zip override extracts without network or login."""
        # A real local zip standing in for a manually-downloaded FLAME2020.zip.
        local_zip = tmp_path / "FLAME2020.zip"
        _make_zip(local_zip, {"FLAME2020/generic_model.pkl": b"REAL-MODEL"})

        def _boom_net(url, dest, **k):
            raise AssertionError(f"should not hit the network: {url}")

        # Only the public GitHub/HF archives may be fetched; the gated flame_pkl
        # must come from the local zip (copied, not downloaded).
        real = gated._download_archive

        def _wrapped(url, dest, **k):
            if "FLAME2020" in url and url.startswith("http"):
                _boom_net(url, dest, **k)
            return real(url, dest, **k)  # real path handles local copy + public GETs

        cache = tmp_path / "cache"
        monkeypatch.delenv("SLTK_MPI_USERNAME", raising=False)
        monkeypatch.delenv("SLTK_MPI_PASSWORD", raising=False)
        # Pre-stage the public archives so no real network is needed.
        for rel in (
            "body_models/flame/FLAME_masks.pkl",
            "body_models/shared/mediapipe_landmark_embedding.npz",
            "body_models/flame/l_eyelid.npy",
            "body_models/flame/r_eyelid.npy",
            "body_models/flame/flame_static_embedding.pkl",
            "body_models/flame/landmark_embedding.npy",
            "body_models/flame/neck_rings.json",
        ):
            p = cache / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"x")

        placed = download_gated_model(
            "flame",
            cache_dir=cache,
            link_overrides={"flame_pkl": str(local_zip)},  # local path, no creds
        )
        for name in ("generic_model.pkl", "FLAME_GENERIC.pkl", "FLAME_NEUTRAL.pkl"):
            assert (cache / "body_models/flame" / name).read_bytes() == b"REAL-MODEL"
        assert "FLAME_NEUTRAL.pkl" in placed

    def test_unknown_archive_override_rejected(self, tmp_path):
        with pytest.raises(GatedDownloadError, match="not an archive"):
            download_gated_model(
                "flame",
                cache_dir=tmp_path,
                username="u",
                password="p",
                link_overrides={"bogus": "/tmp/x.zip"},
            )

    def test_flame_multi_archive_mixed_auth(self, tmp_path, monkeypatch):
        """FLAME pulls ZIP + raw-file archives; only the gated one gets creds."""
        creds_by_member: dict[str, tuple] = {}

        def _fake(url, dest, *, username=None, password=None, expect_zip=True, **kwargs):
            if expect_zip:
                members = _members_for_url(url)
                _make_zip(dest, members)
                for path in members:
                    creds_by_member[Path(path).name] = (username, password)
            else:  # raw file (eyelid .npy): the URL is the file itself
                dest.write_bytes(b"npy")
                creds_by_member[dest.name] = (username, password)

        monkeypatch.setattr(gated, "_download_archive", _fake)
        download_gated_model("flame", cache_dir=tmp_path, username="u", password="p")

        assert (tmp_path / "body_models/flame/generic_model.pkl").read_bytes() == b"flame"
        # The neutral model is duplicated under the names downstream loaders want.
        assert (tmp_path / "body_models/flame/FLAME_GENERIC.pkl").read_bytes() == b"flame"
        assert (tmp_path / "body_models/flame/FLAME_NEUTRAL.pkl").read_bytes() == b"flame"
        assert (tmp_path / "body_models/flame/FLAME_masks.pkl").exists()
        assert (tmp_path / "body_models/shared/mediapipe_landmark_embedding.npz").exists()
        # Raw-file assets (eyelids + static embedding) land directly at their path.
        assert (tmp_path / "body_models/flame/l_eyelid.npy").read_bytes() == b"npy"
        assert (tmp_path / "body_models/flame/r_eyelid.npy").exists()
        assert (tmp_path / "body_models/flame/flame_static_embedding.pkl").exists()
        assert (tmp_path / "body_models/flame/landmark_embedding.npy").exists()
        assert (tmp_path / "body_models/flame/neck_rings.json").exists()
        # Gated model archive got credentials; the public ones did not.
        assert creds_by_member["generic_model.pkl"] == ("u", "p")
        assert creds_by_member["FLAME_masks.pkl"] == (None, None)
        assert creds_by_member["mediapipe_landmark_embedding.npz"] == (None, None)
        assert creds_by_member["l_eyelid.npy"] == (None, None)
        assert creds_by_member["flame_static_embedding.pkl"] == (None, None)
        assert creds_by_member["landmark_embedding.npy"] == (None, None)
        assert creds_by_member["neck_rings.json"] == (None, None)


# Every cache-relative file `download_gated_model("smplx")` should end up placing.
_SMPLX_TARGETS = [
    "body_models/smplx/SMPLX_NEUTRAL.npz",
    "body_models/smplx/SMPLX_NEUTRAL.pkl",
    "body_models/shared/MANO_SMPLX_vertex_ids.pkl",
    "body_models/shared/SMPL-X__FLAME_vertex_ids.npy",
    "body_models/shared/smplx_vert_segmentation.json",
]


def _fake_download(url, dest, *, username=None, password=None, expect_zip=True, **kwargs):
    """Stub for gated._download_archive: write a ZIP or a raw file per the spec."""
    if expect_zip:
        _make_zip(dest, _members_for_url(url))
    else:  # raw file: the URL is the file itself
        dest.write_bytes(b"raw")


def _members_for_url(url: str) -> dict[str, bytes]:
    """Return the ZIP members a stubbed download should produce for ``url``."""
    # Check correspondences before the generic "mano"/"smplx" substrings — the
    # filename smplx_mano_flame_correspondences.zip contains both.
    if "correspondences" in url:
        return {
            "MANO_SMPLX_vertex_ids.pkl": b"mano_corr",
            "SMPL-X__FLAME_vertex_ids.npy": b"flame_corr",
        }
    if "models_smplx" in url:
        return {
            "models/smplx/SMPLX_NEUTRAL.npz": b"npz",
            "models/smplx/SMPLX_NEUTRAL.pkl": b"pkl",
        }
    if "mano" in url:
        return {"mano_v1_2/models/MANO_LEFT.pkl": b"l", "mano_v1_2/models/MANO_RIGHT.pkl": b"r"}
    if "FLAME2020" in url:
        return {"generic_model.pkl": b"flame"}
    if "FLAME_masks" in url:
        return {"FLAME_masks.pkl": b"masks"}
    if "mediapipe_landmark" in url:
        return {"mediapipe_landmark_embedding.npz": b"mp"}
    raise AssertionError(f"unexpected url in stub: {url}")


class TestDownloadWeightsCLI:
    def _stub_network(self, monkeypatch):
        """Make _download_archive drop the right archive (or raw file) per URL."""

        def _fake(url, dest, *, username=None, password=None, expect_zip=True, **kwargs):
            if expect_zip:
                _make_zip(dest, _members_for_url(url))
            else:
                dest.write_bytes(b"npy")

        monkeypatch.setattr(gated, "_download_archive", _fake)

    def test_list(self):
        result = CliRunner().invoke(download_weights, ["--list"])
        assert result.exit_code == 0
        for name in ("smplx", "mano", "flame"):
            assert name in result.output

    def test_no_args_errors(self):
        result = CliRunner().invoke(download_weights, [])
        assert result.exit_code != 0
        assert "Specify one or more models" in result.output

    def test_unknown_model(self):
        result = CliRunner().invoke(download_weights, ["bogus", "-u", "x", "-p", "y"])
        assert result.exit_code != 0
        assert "Unknown model" in result.output

    def test_all_and_models_conflict(self):
        result = CliRunner().invoke(download_weights, ["--all", "smplx", "-u", "x", "-p", "y"])
        assert result.exit_code != 0
        assert "not both" in result.output

    def test_multiple_models(self, tmp_path, monkeypatch):
        self._stub_network(monkeypatch)
        result = CliRunner().invoke(
            download_weights,
            ["smplx", "mano", "flame", "-u", "x", "-p", "y", "--cache-dir", str(tmp_path)],
        )
        assert result.exit_code == 0, result.output
        assert (tmp_path / "body_models/smplx/SMPLX_NEUTRAL.npz").exists()
        assert (tmp_path / "body_models/mano/MANO_LEFT.pkl").exists()
        assert (tmp_path / "body_models/mano/MANO_RIGHT.pkl").exists()
        assert (tmp_path / "body_models/flame/generic_model.pkl").exists()

    def test_separate_login_prompt_per_model(self, tmp_path, monkeypatch):
        """With no -u/-p, each model prompts for its own portal credentials."""
        seen: list[tuple[str, str]] = []

        def _fake(url, dest, *, username=None, password=None, expect_zip=True, **kwargs):
            seen.append((username, password))
            if expect_zip:
                _make_zip(dest, _members_for_url(url))
            else:
                dest.write_bytes(b"raw")

        monkeypatch.setattr(gated, "_download_archive", _fake)
        # Two username/password pairs piped in, one per model.
        result = CliRunner().invoke(
            download_weights,
            ["smplx", "mano", "--cache-dir", str(tmp_path)],
            input="smplx_user\nsmplx_pw\nmano_user\nmano_pw\n",
        )
        assert result.exit_code == 0, result.output
        assert ("smplx_user", "smplx_pw") in seen
        assert ("mano_user", "mano_pw") in seen

    def test_all_flag(self, tmp_path, monkeypatch):
        self._stub_network(monkeypatch)
        result = CliRunner().invoke(
            download_weights,
            ["--all", "-u", "x", "-p", "y", "--cache-dir", str(tmp_path)],
        )
        assert result.exit_code == 0, result.output
        assert (tmp_path / "body_models/smplx/SMPLX_NEUTRAL.npz").exists()
        assert (tmp_path / "body_models/flame/generic_model.pkl").exists()

    def test_partial_failure_reported(self, tmp_path, monkeypatch):
        """A bad archive for one model fails only that model; the rest succeed."""

        def _fake(url, dest, *, username=None, password=None, expect_zip=True, **kwargs):
            # Corrupt only the MANO model archive (mano_v1_2.zip) — note smplx's
            # correspondences URL also contains "mano", so match on the filename.
            if "mano_v1_2" in url:
                dest.write_bytes(b"not a zip")  # triggers extraction error
            else:
                _fake_download(
                    url, dest, username=username, password=password, expect_zip=expect_zip
                )

        monkeypatch.setattr(gated, "_download_archive", _fake)
        result = CliRunner().invoke(
            download_weights,
            ["smplx", "mano", "-u", "x", "-p", "y", "--cache-dir", str(tmp_path)],
        )
        assert result.exit_code != 0
        assert "1 of 2 model(s) failed: mano" in result.output
        # smplx still installed despite mano failing
        assert (tmp_path / "body_models/smplx/SMPLX_NEUTRAL.npz").exists()
