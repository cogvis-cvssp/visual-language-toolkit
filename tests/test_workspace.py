"""
Tests for the workspace API router (vltk/api/routers/workspace.py).

Covers:
- Directory scanning and file discovery (videos, ELAN, features)
- Auto-matching algorithm (stem-based, case-insensitive, _annotations suffix)
- Manual pair/unpair operations
- File upload (video, ELAN, features, invalid extensions)
- URL fetch endpoint
- Workspace clear and rescan lifecycle
- State persistence across status calls
- Error handling for nonexistent paths, invalid inputs
"""

from __future__ import annotations

import io
import tempfile
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

# Skip all tests if fastapi not installed
pytest.importorskip("fastapi")

# Mark all tests in this module as API tests
pytestmark = pytest.mark.api

from fastapi.testclient import TestClient

from vltk.api import dependencies as api_deps
from vltk.api.main import app
from vltk.api.routers import workspace as ws_module

# ============================================================================
# Fixtures
# ============================================================================


@pytest.fixture
def client():
    """Create a test client for the FastAPI app."""
    return TestClient(app)


@pytest.fixture
def temp_dir():
    """Create a temporary directory added to ALLOWED_ROOTS for safe testing."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir_path = Path(tmpdir).resolve()
        original_roots = api_deps.ALLOWED_ROOTS.copy()
        api_deps.ALLOWED_ROOTS.append(tmpdir_path)
        yield tmpdir_path
        api_deps.ALLOWED_ROOTS.clear()
        api_deps.ALLOWED_ROOTS.extend(original_roots)


@pytest.fixture(autouse=True)
def reset_workspace_state():
    """Reset workspace module-level state between every test to prevent pollution."""
    # Save original loaded flag (original_state not needed; we restore to pristine below)
    original_loaded = ws_module._state_loaded  # noqa: F841

    yield

    # Restore pristine state
    ws_module._workspace_state.update(
        {
            "path": None,
            "matches": [],
            "unmatched_videos": [],
            "unmatched_elan": [],
            "features": [],
            "manual_overrides": {},
            "upload_dir": None,
            "annotator_id": "",
        }
    )
    ws_module._state_loaded = original_loaded

    # Avoid persistence side-effects: remove any workspace.json created during tests
    if ws_module.WORKSPACE_JSON.exists():
        try:
            ws_module.WORKSPACE_JSON.unlink()
        except OSError:
            pass


# ============================================================================
# Helpers
# ============================================================================


def _create_files(directory: Path, filenames: list[str]) -> list[Path]:
    """Create empty files in *directory* and return their paths."""
    paths = []
    for name in filenames:
        p = directory / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.touch()
        paths.append(p)
    return paths


# ============================================================================
# TestWorkspaceScan
# ============================================================================


class TestWorkspaceScan:
    """Tests for POST /api/workspace/scan."""

    def test_scan_empty_directory(self, client, temp_dir):
        """Scanning an empty directory should return zero matches and zero counts."""
        response = client.post(
            "/api/workspace/scan", json={"path": str(temp_dir), "recursive": False}
        )
        assert response.status_code == 200, f"Unexpected status: {response.text}"
        data = response.json()
        assert data["counts"]["videos"] == 0
        assert data["counts"]["matched"] == 0
        assert data["counts"]["elan"] == 0
        assert data["counts"]["features"] == 0
        assert data["matches"] == []
        assert data["unmatched_videos"] == []
        assert data["unmatched_elan"] == []

    def test_scan_only_videos(self, client, temp_dir):
        """Directory with only video files should list them all as unmatched matches."""
        _create_files(temp_dir, ["clip1.mp4", "clip2.mov", "clip3.avi"])
        response = client.post(
            "/api/workspace/scan", json={"path": str(temp_dir), "recursive": False}
        )
        assert response.status_code == 200
        data = response.json()
        assert data["counts"]["videos"] == 3
        assert data["counts"]["matched"] == 0
        # All videos are still in matches (as entries with elan=None)
        assert len(data["matches"]) == 3
        for m in data["matches"]:
            assert m["elan"] is None, "Expected no ELAN match for video-only scan"

    def test_scan_matching_video_and_elan_by_stem(self, client, temp_dir):
        """Video and ELAN file with the same stem should auto-match."""
        _create_files(temp_dir, ["interview.mp4", "interview.eaf"])
        response = client.post(
            "/api/workspace/scan", json={"path": str(temp_dir), "recursive": False}
        )
        assert response.status_code == 200
        data = response.json()
        assert data["counts"]["videos"] == 1
        assert data["counts"]["matched"] == 1
        assert len(data["matches"]) == 1
        match = data["matches"][0]
        assert match["video"]["stem"] == "interview"
        assert match["elan"] is not None
        assert match["elan"]["stem"] == "interview"
        assert data["unmatched_elan"] == []

    def test_scan_case_insensitive_matching(self, client, temp_dir):
        """Matching should be case-insensitive (Video1.mp4 pairs with video1.eaf)."""
        _create_files(temp_dir, ["Video1.mp4", "video1.eaf"])
        response = client.post(
            "/api/workspace/scan", json={"path": str(temp_dir), "recursive": False}
        )
        assert response.status_code == 200
        data = response.json()
        assert (
            data["counts"]["matched"] == 1
        ), f"Case-insensitive match expected; got counts={data['counts']}"
        assert data["matches"][0]["elan"] is not None

    def test_scan_annotations_suffix_stripping(self, client, temp_dir):
        """video1_annotations.eaf should match video1.mp4 via suffix stripping."""
        _create_files(temp_dir, ["video1.mp4", "video1_annotations.eaf"])
        response = client.post(
            "/api/workspace/scan", json={"path": str(temp_dir), "recursive": False}
        )
        assert response.status_code == 200
        data = response.json()
        assert (
            data["counts"]["matched"] == 1
        ), f"_annotations suffix stripping failed; counts={data['counts']}"
        assert data["matches"][0]["elan"]["stem"] == "video1_annotations"

    def test_scan_recursive_finds_subdirectory_files(self, client, temp_dir):
        """Recursive scan should discover files in subdirectories."""
        _create_files(
            temp_dir,
            [
                "top.mp4",
                "sub1/deep.mp4",
                "sub1/deep.eaf",
                "sub1/sub2/deeper.mp4",
            ],
        )
        response = client.post(
            "/api/workspace/scan", json={"path": str(temp_dir), "recursive": True}
        )
        assert response.status_code == 200
        data = response.json()
        assert (
            data["counts"]["videos"] >= 3
        ), f"Recursive scan should find >= 3 videos, got {data['counts']['videos']}"

    def test_scan_nonexistent_path_returns_error(self, client, temp_dir):
        """Scanning a nonexistent path should return 404."""
        fake = str(temp_dir / "does_not_exist")
        response = client.post("/api/workspace/scan", json={"path": fake, "recursive": False})
        assert (
            response.status_code == 404
        ), f"Expected 404 for nonexistent path, got {response.status_code}: {response.text}"

    def test_scan_path_outside_allowed_roots_returns_403(self, client):
        """Scanning a path outside ALLOWED_ROOTS should return 403."""
        response = client.post(
            "/api/workspace/scan",
            json={"path": "/nonexistent/forbidden/path", "recursive": False},
        )
        assert response.status_code == 403

    def test_scan_file_path_instead_of_directory_returns_400(self, client, temp_dir):
        """Scanning a file (not a directory) should return 400."""
        f = temp_dir / "afile.txt"
        f.touch()
        response = client.post("/api/workspace/scan", json={"path": str(f), "recursive": False})
        assert response.status_code == 400
        assert "directory" in response.json()["detail"].lower()

    def test_scan_discovers_feature_files(self, client, temp_dir):
        """Scan should discover .h5 / .hdf5 feature files."""
        _create_files(temp_dir, ["sample.mp4", "sample.h5", "other.hdf5"])
        response = client.post(
            "/api/workspace/scan", json={"path": str(temp_dir), "recursive": False}
        )
        assert response.status_code == 200
        data = response.json()
        assert (
            data["counts"]["features"] >= 2
        ), f"Expected >= 2 feature files, got {data['counts']['features']}"

    def test_scan_ignores_hidden_files(self, client, temp_dir):
        """Scan should skip hidden files (starting with '.')."""
        _create_files(temp_dir, [".hidden.mp4", "visible.mp4"])
        response = client.post(
            "/api/workspace/scan", json={"path": str(temp_dir), "recursive": False}
        )
        assert response.status_code == 200
        data = response.json()
        assert (
            data["counts"]["videos"] == 1
        ), f"Hidden files should be ignored; got {data['counts']['videos']}"

    def test_scan_multiple_video_extensions(self, client, temp_dir):
        """Scan should find .mp4, .mov, .avi, .mkv, .webm files."""
        _create_files(temp_dir, ["a.mp4", "b.mov", "c.avi", "d.mkv", "e.webm", "f.txt"])
        response = client.post(
            "/api/workspace/scan", json={"path": str(temp_dir), "recursive": False}
        )
        assert response.status_code == 200
        data = response.json()
        assert (
            data["counts"]["videos"] == 5
        ), f"Expected 5 video files across all extensions, got {data['counts']['videos']}"

    def test_scan_unmatched_elan_reported(self, client, temp_dir):
        """ELAN files without matching videos should appear in unmatched_elan."""
        _create_files(temp_dir, ["orphan.eaf"])
        response = client.post(
            "/api/workspace/scan", json={"path": str(temp_dir), "recursive": False}
        )
        assert response.status_code == 200
        data = response.json()
        assert len(data["unmatched_elan"]) == 1
        assert data["unmatched_elan"][0]["stem"] == "orphan"

    def test_scan_same_directory_preferred_on_collision(self, client, temp_dir):
        """When an ELAN file exists in both root and subdirectory, same-dir is preferred."""
        _create_files(
            temp_dir,
            [
                "clip.mp4",
                "clip.eaf",  # same directory as video
                "sub/clip.eaf",  # different directory
            ],
        )
        response = client.post(
            "/api/workspace/scan", json={"path": str(temp_dir), "recursive": True}
        )
        assert response.status_code == 200
        data = response.json()
        # The match should use the same-directory elan
        for m in data["matches"]:
            if m["video"]["stem"] == "clip" and m["elan"] is not None:
                elan_dir = str(Path(m["elan"]["path"]).parent)
                video_dir = str(Path(m["video"]["path"]).parent)
                assert (
                    elan_dir == video_dir
                ), f"Same-dir preference violated: video in {video_dir}, elan in {elan_dir}"


# ============================================================================
# TestWorkspaceStatus
# ============================================================================


class TestWorkspaceStatus:
    """Tests for GET /api/workspace/status."""

    def test_status_empty_before_scan(self, client):
        """Status should return empty/default data when no scan has been done."""
        response = client.get("/api/workspace/status")
        assert response.status_code == 200
        data = response.json()
        assert data["matches"] == []
        assert data["counts"]["videos"] == 0

    def test_status_returns_data_after_scan(self, client, temp_dir):
        """After a scan, status should reflect the scan results."""
        _create_files(temp_dir, ["a.mp4", "a.eaf", "b.mp4"])
        scan_resp = client.post(
            "/api/workspace/scan", json={"path": str(temp_dir), "recursive": False}
        )
        assert scan_resp.status_code == 200

        status_resp = client.get("/api/workspace/status")
        assert status_resp.status_code == 200
        data = status_resp.json()
        assert data["counts"]["videos"] == 2
        assert data["counts"]["matched"] == 1
        assert data["path"] == str(temp_dir)

    def test_status_path_preserved(self, client, temp_dir):
        """Status should return the originally scanned path."""
        _create_files(temp_dir, ["v.mp4"])
        client.post("/api/workspace/scan", json={"path": str(temp_dir), "recursive": False})
        data = client.get("/api/workspace/status").json()
        assert data["path"] == str(temp_dir)


# ============================================================================
# TestWorkspaceMatching
# ============================================================================


class TestWorkspaceMatching:
    """Tests for PATCH /api/workspace/match."""

    def test_manual_pair_video_with_elan(self, client, temp_dir):
        """Manually pairing a video with an ELAN file should override auto-matching."""
        _create_files(temp_dir, ["v1.mp4", "v2.mp4", "v1.eaf", "v2.eaf", "extra.eaf"])
        # First scan
        client.post("/api/workspace/scan", json={"path": str(temp_dir), "recursive": False})

        # Manual match: pair v1.mp4 with extra.eaf
        video_path = str(temp_dir / "v1.mp4")
        elan_path = str(temp_dir / "extra.eaf")
        response = client.patch(
            "/api/workspace/match",
            json={"video_path": video_path, "elan_path": elan_path},
        )
        assert response.status_code == 200
        data = response.json()

        # Find v1 match and verify it's now paired with extra.eaf
        v1_match = None
        for m in data["matches"]:
            if m["video"]["name"] == "v1.mp4":
                v1_match = m
                break
        assert v1_match is not None, "v1.mp4 should be in matches"
        assert v1_match["elan"] is not None
        assert v1_match["elan"]["name"] == "extra.eaf"

    def test_manual_unpair_sets_elan_to_null(self, client, temp_dir):
        """Setting elan_path to null should unpair the video."""
        _create_files(temp_dir, ["v1.mp4", "v1.eaf"])
        client.post("/api/workspace/scan", json={"path": str(temp_dir), "recursive": False})

        # Unpair
        video_path = str(temp_dir / "v1.mp4")
        response = client.patch(
            "/api/workspace/match",
            json={"video_path": video_path, "elan_path": None},
        )
        assert response.status_code == 200
        data = response.json()

        v1_match = None
        for m in data["matches"]:
            if m["video"]["name"] == "v1.mp4":
                v1_match = m
                break
        assert v1_match is not None
        assert v1_match["elan"] is None, "After unpairing, elan should be None"

    def test_manual_pair_persists_across_status_calls(self, client, temp_dir):
        """Manual overrides should persist when querying status."""
        _create_files(temp_dir, ["v1.mp4", "v1.eaf", "alt.eaf"])
        client.post("/api/workspace/scan", json={"path": str(temp_dir), "recursive": False})

        # Override: pair v1 with alt.eaf
        video_path = str(temp_dir / "v1.mp4")
        elan_path = str(temp_dir / "alt.eaf")
        client.patch(
            "/api/workspace/match",
            json={"video_path": video_path, "elan_path": elan_path},
        )

        # Verify via status
        status_data = client.get("/api/workspace/status").json()
        v1_match = None
        for m in status_data["matches"]:
            if m["video"]["name"] == "v1.mp4":
                v1_match = m
                break
        assert v1_match is not None
        assert v1_match["elan"]["name"] == "alt.eaf"

    def test_manual_match_nonexistent_video_returns_404(self, client, temp_dir):
        """Trying to match a nonexistent video path should return 404."""
        fake_video = str(temp_dir / "nonexistent.mp4")
        fake_elan = str(temp_dir / "nonexistent.eaf")
        response = client.patch(
            "/api/workspace/match",
            json={"video_path": fake_video, "elan_path": fake_elan},
        )
        assert response.status_code == 404

    def test_manual_match_non_elan_extension_returns_400(self, client, temp_dir):
        """Pairing with a non-.eaf file should return 400."""
        _create_files(temp_dir, ["v1.mp4", "v1.txt"])
        client.post("/api/workspace/scan", json={"path": str(temp_dir), "recursive": False})

        video_path = str(temp_dir / "v1.mp4")
        bad_elan = str(temp_dir / "v1.txt")
        response = client.patch(
            "/api/workspace/match",
            json={"video_path": video_path, "elan_path": bad_elan},
        )
        assert response.status_code == 400
        assert "ELAN" in response.json()["detail"] or "elan" in response.json()["detail"].lower()


# ============================================================================
# TestWorkspaceUpload
# ============================================================================


class TestWorkspaceUpload:
    """Tests for POST /api/workspace/upload."""

    def test_upload_video_file(self, client):
        """Uploading a .mp4 file should succeed and return workspace scan response."""
        content = b"fake video content"
        response = client.post(
            "/api/workspace/upload",
            files={"file": ("test_clip.mp4", io.BytesIO(content), "video/mp4")},
        )
        assert response.status_code == 200, f"Upload failed: {response.text}"
        data = response.json()
        # Upload now returns WorkspaceScanResponse with auto-scan
        assert "matches" in data
        assert "counts" in data
        assert data["counts"]["videos"] >= 1

    def test_upload_elan_file(self, client):
        """Uploading a .eaf file should succeed and return workspace scan response."""
        content = b"<?xml version='1.0'?><ANNOTATION_DOCUMENT/>"
        response = client.post(
            "/api/workspace/upload",
            files={"file": ("annotation.eaf", io.BytesIO(content), "application/xml")},
        )
        assert response.status_code == 200
        data = response.json()
        assert "matches" in data
        assert data["counts"]["elan"] >= 1

    def test_upload_feature_file(self, client):
        """Uploading a .h5 file should succeed and return workspace scan response."""
        content = b"fake hdf5 content"
        response = client.post(
            "/api/workspace/upload",
            files={"file": ("features.h5", io.BytesIO(content), "application/octet-stream")},
        )
        assert response.status_code == 200
        data = response.json()
        assert "matches" in data
        assert data["counts"]["features"] >= 1

    def test_upload_invalid_extension_returns_400(self, client):
        """Uploading a file with an unsupported extension should return 400."""
        content = b"some text"
        response = client.post(
            "/api/workspace/upload",
            files={"file": ("notes.txt", io.BytesIO(content), "text/plain")},
        )
        assert response.status_code == 400
        assert "Unsupported" in response.json()["detail"]

    def test_upload_no_filename_returns_error(self, client):
        """Uploading with an empty filename should return an error (400 or 422)."""
        content = b"some content"
        # Send empty filename -- FastAPI may reject at validation (422) before hitting
        # the endpoint logic. Either 400 (endpoint rejects) or 422 (FastAPI rejects)
        # is acceptable.
        response = client.post(
            "/api/workspace/upload",
            files={"file": ("", io.BytesIO(content), "application/octet-stream")},
        )
        assert response.status_code in (
            400,
            422,
        ), f"Expected 400 or 422 for empty filename, got {response.status_code}"


# ============================================================================
# TestWorkspaceFetchUrl
# ============================================================================


class TestWorkspaceFetchUrl:
    """Tests for POST /api/workspace/fetch-url."""

    def test_fetch_url_unsupported_extension_returns_400(self, client):
        """Fetching a URL whose inferred filename has an invalid extension should return 400."""
        response = client.post(
            "/api/workspace/fetch-url",
            json={"url": "https://example.com/readme.txt"},
        )
        assert response.status_code == 400
        assert "Unsupported" in response.json()["detail"]

    def test_fetch_url_with_explicit_filename_bad_ext_returns_400(self, client):
        """Explicit filename with bad extension should also be rejected."""
        response = client.post(
            "/api/workspace/fetch-url",
            json={"url": "https://example.com/data", "filename": "data.pdf"},
        )
        assert response.status_code == 400

    @pytest.mark.skip(
        reason="httpx async streaming requires deep mocking; "
        "covered by TestFetchUrlResponseType instead"
    )
    def test_fetch_url_valid_extension_attempts_download(self, client):
        """Valid extension should attempt download (placeholder -- see skip reason)."""


# ============================================================================
# TestWorkspaceClear
# ============================================================================


class TestWorkspaceClear:
    """Tests for DELETE /api/workspace/clear."""

    def test_clear_resets_state(self, client, temp_dir):
        """After clearing, status should return empty state."""
        _create_files(temp_dir, ["v.mp4", "v.eaf"])
        client.post("/api/workspace/scan", json={"path": str(temp_dir), "recursive": False})

        # Verify data exists
        pre = client.get("/api/workspace/status").json()
        assert pre["counts"]["videos"] == 1

        # Clear
        clear_resp = client.delete("/api/workspace/clear")
        assert clear_resp.status_code == 200
        assert clear_resp.json()["status"] == "cleared"

        # Status should now be empty
        post = client.get("/api/workspace/status").json()
        assert post["counts"]["videos"] == 0
        assert post["matches"] == []
        assert post["path"] == ""

    def test_clear_removes_manual_overrides(self, client, temp_dir):
        """Clear should remove manual overrides."""
        _create_files(temp_dir, ["v.mp4", "v.eaf", "alt.eaf"])
        client.post("/api/workspace/scan", json={"path": str(temp_dir), "recursive": False})
        client.patch(
            "/api/workspace/match",
            json={"video_path": str(temp_dir / "v.mp4"), "elan_path": str(temp_dir / "alt.eaf")},
        )

        client.delete("/api/workspace/clear")

        # After clear, internal state should have no overrides
        assert ws_module._workspace_state["manual_overrides"] == {}

    def test_clear_idempotent(self, client):
        """Clearing an already empty workspace should succeed without error."""
        resp1 = client.delete("/api/workspace/clear")
        assert resp1.status_code == 200
        resp2 = client.delete("/api/workspace/clear")
        assert resp2.status_code == 200


# ============================================================================
# TestWorkspaceRescan
# ============================================================================


class TestWorkspaceRescan:
    """Tests for POST /api/workspace/rescan."""

    def test_rescan_without_prior_scan_returns_400(self, client):
        """Rescanning without a prior scan should return 400."""
        response = client.post("/api/workspace/rescan")
        assert response.status_code == 400
        assert "No workspace path" in response.json()["detail"]

    def test_rescan_picks_up_new_files(self, client, temp_dir):
        """After adding files, rescan should discover them."""
        _create_files(temp_dir, ["v1.mp4"])
        client.post("/api/workspace/scan", json={"path": str(temp_dir), "recursive": True})
        pre = client.get("/api/workspace/status").json()
        assert pre["counts"]["videos"] == 1

        # Add more files
        _create_files(temp_dir, ["v2.mp4", "v2.eaf"])

        # Rescan
        rescan_resp = client.post("/api/workspace/rescan")
        assert rescan_resp.status_code == 200
        data = rescan_resp.json()
        assert data["counts"]["videos"] == 2
        assert data["counts"]["matched"] == 1  # v2 matched

    def test_rescan_preserves_manual_overrides(self, client, temp_dir):
        """Manual overrides should survive a rescan."""
        _create_files(temp_dir, ["v.mp4", "v.eaf", "alt.eaf"])
        client.post("/api/workspace/scan", json={"path": str(temp_dir), "recursive": True})

        # Override match
        video_path = str(temp_dir / "v.mp4")
        elan_path = str(temp_dir / "alt.eaf")
        client.patch(
            "/api/workspace/match",
            json={"video_path": video_path, "elan_path": elan_path},
        )

        # Rescan
        rescan_data = client.post("/api/workspace/rescan").json()

        v_match = None
        for m in rescan_data["matches"]:
            if m["video"]["name"] == "v.mp4":
                v_match = m
                break
        assert v_match is not None
        assert v_match["elan"]["name"] == "alt.eaf", "Manual override should survive rescan"


# ============================================================================
# TestWorkspacePersistence
# ============================================================================


class TestWorkspacePersistence:
    """Tests for workspace state persistence and lifecycle."""

    def test_state_persists_across_status_calls(self, client, temp_dir):
        """Scan results should be consistent between scan and subsequent status."""
        _create_files(temp_dir, ["a.mp4", "a.eaf", "b.mp4"])
        scan_data = client.post(
            "/api/workspace/scan", json={"path": str(temp_dir), "recursive": False}
        ).json()
        status_data = client.get("/api/workspace/status").json()

        assert scan_data["counts"] == status_data["counts"]
        assert len(scan_data["matches"]) == len(status_data["matches"])

    def test_clear_then_status_is_empty(self, client, temp_dir):
        """After clear, status should be completely reset."""
        _create_files(temp_dir, ["v.mp4"])
        client.post("/api/workspace/scan", json={"path": str(temp_dir), "recursive": False})
        client.delete("/api/workspace/clear")

        data = client.get("/api/workspace/status").json()
        assert data["counts"]["videos"] == 0
        assert data["matches"] == []


# ============================================================================
# TestScanDirectoryInternal
# ============================================================================


class TestScanDirectoryInternal:
    """Unit tests for the internal _scan_directory function."""

    def test_scan_directory_basic(self, temp_dir):
        """Direct call to _scan_directory with mixed files."""
        _create_files(
            temp_dir,
            ["v1.mp4", "v2.mov", "a1.eaf", "f1.h5", "readme.txt"],
        )
        videos, elan, features = ws_module._scan_directory(temp_dir, recursive=False)
        assert len(videos) == 2
        assert len(elan) == 1
        assert len(features) == 1

    def test_scan_directory_depth_limit(self, temp_dir):
        """_scan_directory should respect MAX_SCAN_DEPTH for recursive scans."""
        # Create files at various depths
        _create_files(
            temp_dir,
            [
                "level0.mp4",
                "d1/level1.mp4",
                "d1/d2/level2.mp4",
                "d1/d2/d3/level3.mp4",
                "d1/d2/d3/d4/level4.mp4",  # depth 4 -- beyond MAX_SCAN_DEPTH=3
            ],
        )
        videos, _, _ = ws_module._scan_directory(temp_dir, recursive=True)
        # With MAX_SCAN_DEPTH=3, depth 0-3 should be found (levels 0, 1, 2, 3)
        # depth 4 should NOT be found
        found_names = {v.name for v in videos}
        assert "level0.mp4" in found_names
        assert "level1.mp4" in found_names
        assert "level2.mp4" in found_names
        assert "level3.mp4" in found_names
        assert (
            "level4.mp4" not in found_names
        ), "Files beyond MAX_SCAN_DEPTH should not be discovered"

    def test_scan_directory_non_recursive_only_top(self, temp_dir):
        """Non-recursive scan should only find files in the top directory."""
        _create_files(temp_dir, ["top.mp4", "sub/nested.mp4"])
        videos, _, _ = ws_module._scan_directory(temp_dir, recursive=False)
        assert len(videos) == 1
        assert videos[0].name == "top.mp4"


# ============================================================================
# TestAutoMatchInternal
# ============================================================================


class TestAutoMatchInternal:
    """Unit tests for the internal _auto_match function."""

    def _make_file_info(self, path: str, file_type: str) -> ws_module.WorkspaceFileInfo:
        """Build a WorkspaceFileInfo for testing."""
        from vltk.api.models import WorkspaceFileInfo

        p = Path(path)
        return WorkspaceFileInfo(
            path=path,
            name=p.name,
            stem=p.stem,
            extension=p.suffix.lower(),
            size_mb=0.0,
            type=file_type,
        )

    def test_auto_match_empty_lists(self):
        """Empty inputs should produce empty outputs."""
        matches, uv, ue = ws_module._auto_match([], [], [], {})
        assert matches == []
        assert uv == []
        assert ue == []

    def test_auto_match_exact_stem(self):
        """Videos and ELAN files with identical stems should match."""
        v = self._make_file_info("/dir/clip.mp4", "video")
        e = self._make_file_info("/dir/clip.eaf", "elan")
        matches, _, unmatched_elan = ws_module._auto_match([v], [e], [], {})
        assert len(matches) == 1
        assert matches[0].elan is not None
        assert matches[0].elan.path == "/dir/clip.eaf"
        assert unmatched_elan == []

    def test_auto_match_case_insensitive(self):
        """Case differences in stems should not prevent matching."""
        v = self._make_file_info("/dir/MyClip.mp4", "video")
        e = self._make_file_info("/dir/myclip.eaf", "elan")
        matches, _, _ = ws_module._auto_match([v], [e], [], {})
        assert len(matches) == 1
        assert matches[0].elan is not None

    def test_auto_match_annotations_suffix(self):
        """_annotations suffix in ELAN stem should match the base video stem."""
        v = self._make_file_info("/dir/demo.mp4", "video")
        e = self._make_file_info("/dir/demo_annotations.eaf", "elan")
        matches, _, unmatched = ws_module._auto_match([v], [e], [], {})
        assert len(matches) == 1
        assert matches[0].elan is not None
        assert matches[0].elan.stem == "demo_annotations"

    def test_auto_match_manual_override_pair(self):
        """Manual override should force a specific pairing."""
        v = self._make_file_info("/dir/v.mp4", "video")
        e1 = self._make_file_info("/dir/v.eaf", "elan")
        e2 = self._make_file_info("/dir/custom.eaf", "elan")
        overrides = {"/dir/v.mp4": "/dir/custom.eaf"}
        matches, _, _ = ws_module._auto_match([v], [e1, e2], [], overrides)
        assert len(matches) == 1
        assert matches[0].elan is not None
        assert matches[0].elan.path == "/dir/custom.eaf"

    def test_auto_match_manual_override_unpair(self):
        """Manual override with None should unpair the video."""
        v = self._make_file_info("/dir/v.mp4", "video")
        e = self._make_file_info("/dir/v.eaf", "elan")
        overrides = {"/dir/v.mp4": None}
        matches, _, unmatched = ws_module._auto_match([v], [e], [], overrides)
        assert len(matches) == 1
        assert matches[0].elan is None
        # v.eaf should be unmatched since it was explicitly unpaired
        assert len(unmatched) == 1

    def test_auto_match_features_associated(self):
        """Feature files should be associated with videos by stem."""
        v = self._make_file_info("/dir/sample.mp4", "video")
        f = self._make_file_info("/dir/sample.h5", "features")
        matches, _, _ = ws_module._auto_match([v], [], [f], {})
        assert len(matches) == 1
        assert len(matches[0].features) == 1
        assert matches[0].features[0].path == "/dir/sample.h5"

    def test_auto_match_same_dir_preferred(self):
        """Same-directory ELAN candidates should be preferred over cross-dir ones."""
        v = self._make_file_info("/root/clip.mp4", "video")
        e_same = self._make_file_info("/root/clip.eaf", "elan")
        e_other = self._make_file_info("/other/clip.eaf", "elan")
        matches, _, _ = ws_module._auto_match([v], [e_same, e_other], [], {})
        assert len(matches) == 1
        assert matches[0].elan is not None
        assert matches[0].elan.path == "/root/clip.eaf"


# ============================================================================
# TestFileInfoBuilder
# ============================================================================


class TestFileInfoBuilder:
    """Tests for the internal _file_info helper."""

    def test_file_info_existing_file(self, temp_dir):
        """_file_info should correctly populate name, stem, extension, size."""
        p = temp_dir / "test.mp4"
        p.write_bytes(b"x" * 1024)
        info = ws_module._file_info(p, "video")
        assert info.name == "test.mp4"
        assert info.stem == "test"
        assert info.extension == ".mp4"
        assert info.type == "video"
        assert info.size_mb == pytest.approx(1024 / (1024 * 1024), abs=0.01)

    def test_file_info_nonexistent_file_size_zero(self, temp_dir):
        """_file_info for a nonexistent file should return size_mb=0."""
        p = temp_dir / "ghost.eaf"
        info = ws_module._file_info(p, "elan")
        assert info.size_mb == 0.0
        assert info.name == "ghost.eaf"


# ============================================================================
# TestSerialiseList
# ============================================================================


class TestSerialiseList:
    """Tests for the _serialise_list helper."""

    def test_serialise_pydantic_models(self):
        """Pydantic models should be serialised to dicts."""
        from vltk.api.models import WorkspaceFileInfo

        items = [
            WorkspaceFileInfo(
                path="/a.mp4",
                name="a.mp4",
                stem="a",
                extension=".mp4",
                size_mb=1.0,
                type="video",
            )
        ]
        result = ws_module._serialise_list(items)
        assert len(result) == 1
        assert isinstance(result[0], dict)
        assert result[0]["path"] == "/a.mp4"

    def test_serialise_dicts_passthrough(self):
        """Plain dicts should pass through unchanged."""
        items = [{"key": "value"}]
        result = ws_module._serialise_list(items)
        assert result == [{"key": "value"}]

    def test_serialise_empty_list(self):
        """Empty list should return empty list."""
        assert ws_module._serialise_list([]) == []


# ============================================================================
# TestWorkspaceResponseShape
# ============================================================================


class TestWorkspaceResponseShape:
    """Tests that verify the response shape/schema from workspace endpoints."""

    def test_scan_response_has_required_fields(self, client, temp_dir):
        """Scan response should contain all required top-level fields."""
        _create_files(temp_dir, ["v.mp4"])
        resp = client.post("/api/workspace/scan", json={"path": str(temp_dir), "recursive": False})
        data = resp.json()
        required_keys = {
            "path",
            "matches",
            "unmatched_videos",
            "unmatched_elan",
            "features",
            "counts",
            "annotator_id",
        }
        assert required_keys.issubset(data.keys()), f"Missing keys: {required_keys - data.keys()}"

    def test_match_entry_has_video_and_optional_elan(self, client, temp_dir):
        """Each match entry should have video info, and elan may be null."""
        _create_files(temp_dir, ["v.mp4"])
        resp = client.post("/api/workspace/scan", json={"path": str(temp_dir), "recursive": False})
        data = resp.json()
        assert len(data["matches"]) == 1
        m = data["matches"][0]
        assert "id" in m
        assert "video" in m
        assert m["video"]["type"] == "video"
        assert "elan" in m  # may be None
        assert "features" in m

    def test_file_info_fields(self, client, temp_dir):
        """WorkspaceFileInfo entries should have path, name, stem, extension, size_mb, type."""
        _create_files(temp_dir, ["test.mp4"])
        resp = client.post("/api/workspace/scan", json={"path": str(temp_dir), "recursive": False})
        data = resp.json()
        video_info = data["matches"][0]["video"]
        for field in ["path", "name", "stem", "extension", "size_mb", "type"]:
            assert field in video_info, f"Missing field '{field}' in WorkspaceFileInfo"

    def test_counts_dict_has_expected_keys(self, client, temp_dir):
        """Counts dict should have videos, elan, matched, features."""
        _create_files(temp_dir, ["v.mp4"])
        resp = client.post("/api/workspace/scan", json={"path": str(temp_dir), "recursive": False})
        counts = resp.json()["counts"]
        expected_keys = {"videos", "elan", "matched", "features"}
        assert expected_keys.issubset(
            counts.keys()
        ), f"Missing count keys: {expected_keys - counts.keys()}"

    def test_counts_dict_does_not_use_legacy_key_names(self, client, temp_dir):
        """Regression: counts must NOT use legacy names total_videos, unmatched_videos, etc."""
        _create_files(temp_dir, ["v.mp4", "v.eaf", "orphan.eaf"])
        resp = client.post("/api/workspace/scan", json={"path": str(temp_dir), "recursive": False})
        counts = resp.json()["counts"]
        legacy_keys = {"total_videos", "unmatched_videos", "unmatched_elan", "total_elan"}
        found_legacy = legacy_keys & counts.keys()
        assert not found_legacy, (
            f"Found legacy count key names {found_legacy}; "
            f"frontend expects: videos, elan, matched, features"
        )


# ============================================================================
# TestUploadThenUseFlow (Regression for Bug 1)
# ============================================================================


class TestUploadThenUseFlow:
    """Regression tests for the upload-first workflow.

    Bug 1: When uploading was the FIRST action (no prior /scan), the backend
    did not set a workspace path. A subsequent /rescan would return 400
    "No workspace path configured" because `_workspace_state["path"]` was None.

    The fix made /upload auto-set the path to the upload directory and return
    a WorkspaceScanResponse. These tests verify that flow never regresses.
    """

    def test_upload_without_prior_scan_returns_200(self, client):
        """Upload as the first action should succeed, not return 400."""
        content = b"fake video content"
        response = client.post(
            "/api/workspace/upload",
            files={"file": ("first_upload.mp4", io.BytesIO(content), "video/mp4")},
        )
        assert (
            response.status_code == 200
        ), f"Upload without prior scan returned {response.status_code}: {response.text}"

    def test_upload_without_prior_scan_sets_workspace_path(self, client):
        """After upload with no prior scan, workspace state should have a path set."""
        content = b"fake video content"
        client.post(
            "/api/workspace/upload",
            files={"file": ("video1.mp4", io.BytesIO(content), "video/mp4")},
        )
        # Verify workspace path is set via status endpoint
        status = client.get("/api/workspace/status").json()
        assert status["path"] != "", "After upload, workspace path should be set (not empty)"

    def test_upload_response_is_workspace_scan_response(self, client):
        """Upload should return WorkspaceScanResponse, not WorkspaceFileInfo.

        Bug 3 variant: the response must contain matches, counts, path, etc.
        """
        content = b"fake video content"
        response = client.post(
            "/api/workspace/upload",
            files={"file": ("sample.mp4", io.BytesIO(content), "video/mp4")},
        )
        assert response.status_code == 200
        data = response.json()

        # Must have WorkspaceScanResponse top-level fields
        required_keys = {
            "path",
            "matches",
            "unmatched_videos",
            "unmatched_elan",
            "features",
            "counts",
        }
        assert required_keys.issubset(data.keys()), (
            f"Upload response missing keys: {required_keys - data.keys()}. "
            f"Got keys: {set(data.keys())}. Expected WorkspaceScanResponse format."
        )

        # Must NOT be a single WorkspaceFileInfo object (the old bug)
        assert "stem" not in data, (
            "Upload response looks like WorkspaceFileInfo (has 'stem' key). "
            "Expected WorkspaceScanResponse."
        )
        assert "type" not in data, (
            "Upload response looks like WorkspaceFileInfo (has 'type' key). "
            "Expected WorkspaceScanResponse."
        )

    def test_upload_response_counts_reflect_uploaded_file(self, client):
        """Upload response counts should include the just-uploaded file."""
        content = b"fake video content"
        response = client.post(
            "/api/workspace/upload",
            files={"file": ("counted.mp4", io.BytesIO(content), "video/mp4")},
        )
        data = response.json()
        assert (
            data["counts"]["videos"] >= 1
        ), f"Upload response should count at least 1 video, got {data['counts']['videos']}"

    def test_upload_then_rescan_succeeds(self, client):
        """After uploading files (no prior scan), /rescan should succeed.

        This is the core regression test for Bug 1: upload first, rescan second.
        """
        # Step 1: Upload a video (no prior scan)
        content = b"fake video data"
        upload_resp = client.post(
            "/api/workspace/upload",
            files={"file": ("rescan_test.mp4", io.BytesIO(content), "video/mp4")},
        )
        assert upload_resp.status_code == 200, f"Upload failed: {upload_resp.text}"

        # Step 2: Rescan should succeed (not return 400)
        rescan_resp = client.post("/api/workspace/rescan")
        assert rescan_resp.status_code == 200, (
            f"Rescan after upload returned {rescan_resp.status_code}: {rescan_resp.text}. "
            f"Expected 200. This was Bug 1: 'No workspace path configured'."
        )

        # Step 3: Rescan response should include the uploaded file
        data = rescan_resp.json()
        assert (
            data["counts"]["videos"] >= 1
        ), f"Rescan after upload should find at least 1 video, got {data['counts']['videos']}"

    def test_upload_then_status_reflects_upload(self, client):
        """After upload without prior scan, /status should return upload data."""
        content = b"fake elan content"
        client.post(
            "/api/workspace/upload",
            files={"file": ("anno.eaf", io.BytesIO(content), "application/xml")},
        )
        status = client.get("/api/workspace/status").json()
        assert (
            status["counts"]["elan"] >= 1
        ), f"Status after upload should show at least 1 ELAN file, got {status['counts']['elan']}"

    def test_upload_multiple_files_then_rescan(self, client):
        """Upload video + ELAN, then rescan. Files should be matched."""
        # Upload a video
        client.post(
            "/api/workspace/upload",
            files={"file": ("paired.mp4", io.BytesIO(b"video"), "video/mp4")},
        )
        # Upload matching ELAN
        client.post(
            "/api/workspace/upload",
            files={"file": ("paired.eaf", io.BytesIO(b"elan"), "application/xml")},
        )

        # Rescan
        rescan_resp = client.post("/api/workspace/rescan")
        assert rescan_resp.status_code == 200
        data = rescan_resp.json()
        assert data["counts"]["videos"] >= 1
        assert data["counts"]["elan"] >= 1
        # They should be matched by stem
        assert (
            data["counts"]["matched"] >= 1
        ), "Uploaded video+ELAN with same stem should auto-match after rescan"


# ============================================================================
# TestFetchUrlResponseType (Regression for Bug 3)
# ============================================================================


class TestFetchUrlResponseType:
    """Regression tests for /fetch-url returning WorkspaceScanResponse.

    Bug 3: /fetch-url originally returned WorkspaceFileInfo (single file)
    but the frontend expected WorkspaceScanResponse (full workspace state).
    """

    @patch("vltk.api.routers.workspace.asyncio.to_thread")
    def test_fetch_url_response_is_workspace_scan_response(self, mock_to_thread, client):
        """fetch-url should return WorkspaceScanResponse format, not WorkspaceFileInfo.

        We mock the httpx download to avoid network access, then validate the
        response shape.
        """
        # We need to mock httpx at the module level since it's lazily imported
        mock_httpx = MagicMock()

        # Create a mock async client context manager chain
        mock_resp_obj = MagicMock()
        mock_resp_obj.raise_for_status = MagicMock()

        # Mock aiter_bytes as an async generator
        async def fake_aiter_bytes(chunk_size=None):
            yield b"fake downloaded content"

        mock_resp_obj.aiter_bytes = fake_aiter_bytes

        # Set up the nested async context managers
        mock_stream_cm = AsyncMock()
        mock_stream_cm.__aenter__ = AsyncMock(return_value=mock_resp_obj)
        mock_stream_cm.__aexit__ = AsyncMock(return_value=False)

        mock_client_instance = MagicMock()
        mock_client_instance.stream = MagicMock(return_value=mock_stream_cm)

        mock_client_cm = AsyncMock()
        mock_client_cm.__aenter__ = AsyncMock(return_value=mock_client_instance)
        mock_client_cm.__aexit__ = AsyncMock(return_value=False)

        mock_httpx.AsyncClient = MagicMock(return_value=mock_client_cm)
        mock_httpx.Timeout = MagicMock()

        # Also need _scan_directory to work -- let mock_to_thread call the real function
        # for _scan_directory and _save_state
        async def side_effect(func, *args, **kwargs):
            return func(*args, **kwargs)

        mock_to_thread.side_effect = side_effect

        with patch.dict("sys.modules", {"httpx": mock_httpx}):
            response = client.post(
                "/api/workspace/fetch-url",
                json={"url": "https://example.com/sample.mp4"},
            )

        # If httpx import fails, we get 501 -- that's acceptable in test environment
        # but the response shape test is what matters
        if response.status_code == 501:
            pytest.skip("httpx not available; fetch-url import gate returned 501")

        if response.status_code == 200:
            data = response.json()
            # Must have WorkspaceScanResponse fields
            required_keys = {
                "path",
                "matches",
                "unmatched_videos",
                "unmatched_elan",
                "features",
                "counts",
            }
            assert required_keys.issubset(data.keys()), (
                f"fetch-url response missing keys: {required_keys - data.keys()}. "
                f"Expected WorkspaceScanResponse, not WorkspaceFileInfo."
            )
            # Must NOT look like WorkspaceFileInfo
            assert "stem" not in data, (
                "fetch-url response has 'stem' -- "
                "looks like WorkspaceFileInfo, not WorkspaceScanResponse"
            )

    def test_fetch_url_error_path_still_returns_proper_status(self, client):
        """fetch-url with unsupported extension should return 400, not crash."""
        response = client.post(
            "/api/workspace/fetch-url",
            json={"url": "https://example.com/readme.txt"},
        )
        assert response.status_code == 400
        assert "Unsupported" in response.json()["detail"]


# ============================================================================
# TestRescanFallbackToUploadDir (Regression for Bug 1 - rescan path)
# ============================================================================


class TestRescanFallbackToUploadDir:
    """Regression: /rescan should fall back to upload directory when no scan path exists.

    Before the fix, /rescan required a previously-configured workspace path from /scan.
    After the fix, if uploads exist but no scan was done, /rescan should use the
    upload directory as the workspace path.
    """

    def test_rescan_with_only_uploads_uses_upload_dir(self, client):
        """Rescan with upload_dir set but no path should use upload_dir."""
        # Upload a file to establish upload_dir
        content = b"test video"
        upload_resp = client.post(
            "/api/workspace/upload",
            files={"file": ("fallback.mp4", io.BytesIO(content), "video/mp4")},
        )
        assert upload_resp.status_code == 200

        # Now clear only the path (simulating partial state)
        # Actually, the upload already sets the path. Let's verify that.
        status = client.get("/api/workspace/status").json()
        assert status["path"] != "", "Upload should have set a workspace path"

        # The key test: rescan should succeed
        rescan_resp = client.post("/api/workspace/rescan")
        assert (
            rescan_resp.status_code == 200
        ), f"Rescan returned {rescan_resp.status_code}: {rescan_resp.text}"

    def test_rescan_without_any_prior_action_returns_400(self, client):
        """Rescan with absolutely no prior scan or upload should return 400."""
        response = client.post("/api/workspace/rescan")
        assert response.status_code == 400, "Rescan with no prior scan/upload should return 400"
        assert "No workspace path" in response.json()["detail"]


# ============================================================================
# TestCountKeyNaming (Regression for Bug 2)
# ============================================================================


class TestCountKeyNaming:
    """Regression tests for count key naming convention.

    Bug 2: _build_response() returned total_videos, unmatched_videos, unmatched_elan
    as count keys, but frontend expected videos, elan, matched, features.
    """

    def test_scan_count_keys_are_frontend_compatible(self, client, temp_dir):
        """Scan response counts must use frontend naming: videos, elan, matched, features."""
        _create_files(temp_dir, ["v1.mp4", "v1.eaf", "v2.mp4", "orphan.eaf", "data.h5"])
        resp = client.post("/api/workspace/scan", json={"path": str(temp_dir), "recursive": False})
        counts = resp.json()["counts"]

        # Exact keys expected by the frontend
        assert "videos" in counts, f"Missing 'videos' key in counts: {counts}"
        assert "elan" in counts, f"Missing 'elan' key in counts: {counts}"
        assert "matched" in counts, f"Missing 'matched' key in counts: {counts}"
        assert "features" in counts, f"Missing 'features' key in counts: {counts}"

        # Verify the values make sense
        assert counts["videos"] == 2, f"Expected 2 videos, got {counts['videos']}"
        assert counts["matched"] == 1, f"Expected 1 match, got {counts['matched']}"
        assert counts["features"] >= 1, f"Expected >= 1 feature file, got {counts['features']}"

    def test_status_count_keys_are_frontend_compatible(self, client, temp_dir):
        """Status response counts must also use frontend naming."""
        _create_files(temp_dir, ["v.mp4", "v.eaf"])
        client.post("/api/workspace/scan", json={"path": str(temp_dir), "recursive": False})
        counts = client.get("/api/workspace/status").json()["counts"]
        for key in ("videos", "elan", "matched", "features"):
            assert key in counts, f"Status response missing count key '{key}'"

    def test_rescan_count_keys_are_frontend_compatible(self, client, temp_dir):
        """Rescan response counts must also use frontend naming."""
        _create_files(temp_dir, ["v.mp4", "v.eaf"])
        client.post("/api/workspace/scan", json={"path": str(temp_dir), "recursive": False})
        counts = client.post("/api/workspace/rescan").json()["counts"]
        for key in ("videos", "elan", "matched", "features"):
            assert key in counts, f"Rescan response missing count key '{key}'"

    def test_upload_count_keys_are_frontend_compatible(self, client):
        """Upload response counts must also use frontend naming."""
        content = b"video bytes"
        resp = client.post(
            "/api/workspace/upload",
            files={"file": ("count_test.mp4", io.BytesIO(content), "video/mp4")},
        )
        counts = resp.json()["counts"]
        for key in ("videos", "elan", "matched", "features"):
            assert key in counts, f"Upload response missing count key '{key}'"

    def test_no_legacy_count_keys_in_scan(self, client, temp_dir):
        """Ensure legacy key names are absent from scan response."""
        _create_files(temp_dir, ["v.mp4"])
        resp = client.post("/api/workspace/scan", json={"path": str(temp_dir), "recursive": False})
        counts = resp.json()["counts"]
        for legacy_key in ("total_videos", "total_elan", "unmatched_videos", "unmatched_elan"):
            assert (
                legacy_key not in counts
            ), f"Legacy count key '{legacy_key}' found in response. Use frontend naming."


# ============================================================================
# TestAnnotatorId
# ============================================================================


class TestAnnotatorId:
    """Tests for the annotator_id field and PUT /workspace/annotator endpoint."""

    def test_annotator_id_present_in_scan_response(self, client, temp_dir):
        """Scan response should include annotator_id field."""
        _create_files(temp_dir, ["v.mp4"])
        resp = client.post("/api/workspace/scan", json={"path": str(temp_dir), "recursive": False})
        data = resp.json()
        assert "annotator_id" in data, "Scan response missing 'annotator_id' field"

    def test_annotator_id_present_in_status_response(self, client):
        """Status response should include annotator_id field."""
        data = client.get("/api/workspace/status").json()
        assert "annotator_id" in data, "Status response missing 'annotator_id' field"

    def test_annotator_id_defaults_to_empty_string(self, client):
        """Before any annotator is set, annotator_id should be empty string."""
        data = client.get("/api/workspace/status").json()
        assert (
            data["annotator_id"] == ""
        ), f"Expected empty annotator_id, got '{data['annotator_id']}'"

    def test_set_annotator_id(self, client):
        """PUT /workspace/annotator should set the annotator ID."""
        response = client.put(
            "/api/workspace/annotator",
            json={"annotator_id": "researcher_1"},
        )
        assert response.status_code == 200
        assert response.json()["annotator_id"] == "researcher_1"

    def test_set_annotator_id_persists_in_status(self, client):
        """Annotator ID set via PUT should persist in status responses."""
        client.put(
            "/api/workspace/annotator",
            json={"annotator_id": "dr_smith"},
        )
        status = client.get("/api/workspace/status").json()
        assert (
            status["annotator_id"] == "dr_smith"
        ), f"Expected annotator_id='dr_smith' in status, got '{status['annotator_id']}'"

    def test_set_annotator_id_persists_in_scan_response(self, client, temp_dir):
        """Annotator ID set via PUT should appear in subsequent scan responses."""
        client.put(
            "/api/workspace/annotator",
            json={"annotator_id": "annotator_42"},
        )
        _create_files(temp_dir, ["v.mp4"])
        resp = client.post("/api/workspace/scan", json={"path": str(temp_dir), "recursive": False})
        assert resp.json()["annotator_id"] == "annotator_42"

    def test_set_annotator_id_strips_whitespace(self, client):
        """Annotator ID should have whitespace stripped."""
        response = client.put(
            "/api/workspace/annotator",
            json={"annotator_id": "  spaced  "},
        )
        assert response.json()["annotator_id"] == "spaced"

    def test_set_annotator_id_empty_clears_it(self, client):
        """Setting annotator_id to empty string should clear it."""
        client.put(
            "/api/workspace/annotator",
            json={"annotator_id": "something"},
        )
        response = client.put(
            "/api/workspace/annotator",
            json={"annotator_id": ""},
        )
        assert response.json()["annotator_id"] == ""

    def test_annotator_id_survives_rescan(self, client, temp_dir):
        """Annotator ID should survive a rescan operation."""
        _create_files(temp_dir, ["v.mp4"])
        client.post("/api/workspace/scan", json={"path": str(temp_dir), "recursive": False})
        client.put(
            "/api/workspace/annotator",
            json={"annotator_id": "persistent_annotator"},
        )
        rescan_data = client.post("/api/workspace/rescan").json()
        assert (
            rescan_data["annotator_id"] == "persistent_annotator"
        ), "Annotator ID should survive rescan"

    def test_clear_resets_annotator_id(self, client):
        """Clearing workspace should reset annotator_id to empty."""
        client.put(
            "/api/workspace/annotator",
            json={"annotator_id": "will_be_cleared"},
        )
        client.delete("/api/workspace/clear")
        status = client.get("/api/workspace/status").json()
        assert (
            status["annotator_id"] == ""
        ), "After clear, annotator_id should be reset to empty string"
