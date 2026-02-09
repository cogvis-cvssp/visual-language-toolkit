# Workspace Scan Bug Postmortem

**Date**: 2026-02-06
**Affected module**: `vltk/api/routers/workspace.py`
**Severity**: User-facing bugs in upload, fetch-url, and rescan flows

---

## Bug Summary

| # | Bug | Impact | Root Cause |
|---|-----|--------|------------|
| 1 | `/upload` + `/rescan` returned 400 when upload was the first action (no prior scan) | Users could not upload files as their first workspace action | Missing "upload-first" integration test |
| 2 | `_build_response()` returned `total_videos`, `unmatched_videos`, `unmatched_elan` count keys but frontend expected `videos`, `elan` | Frontend showed 0 counts for everything | No test validated count key names |
| 3 | `/fetch-url` returned `WorkspaceFileInfo` but frontend expected `WorkspaceScanResponse` | Frontend crashed after URL fetch | fetch-url response type never tested |
| 4 | No `loadStatus()` on app startup; stale localStorage state after backend restart | Workspace showed empty data after page reload | Not a backend test gap (frontend-only) |

---

## Root Cause Analysis

### Bug 1: "No workspace path configured" on upload-then-rescan

**What the existing tests tested:**
- `TestWorkspaceUpload.test_upload_video_file` -- uploaded a file and checked response status 200 and that `"matches"` and `"counts"` keys exist. This test was written AFTER the fix and does validate the correct response.
- `TestWorkspaceRescan.test_rescan_without_prior_scan_returns_400` -- explicitly tested that rescan returns 400 when no scan was done. This test *validated the bug as correct behavior*.

**What was missing:**
- No test for the **upload-then-rescan** lifecycle: upload files without a prior `/scan`, then call `/rescan`. Before the fix, `/upload` did not set `_workspace_state["path"]`, so a subsequent `/rescan` would fail with 400.
- No test for the **upload-then-status** lifecycle: after uploading without a scan, verify status reflects the uploaded files.
- The test `test_rescan_without_prior_scan_returns_400` was a correct test *for the old behavior* but encoded an assumption that "no prior scan" always means "no data". After uploads were introduced, this was no longer true -- the upload directory IS a valid workspace path. The test was correct at the time but became stale when the upload feature was added.

**Lesson**: Multi-step user journeys must be tested as integration scenarios, not just individual endpoint tests. The upload and rescan endpoints were tested in isolation but never in sequence.

### Bug 2: Count key name mismatch

**What the existing tests tested:**
- `TestWorkspaceResponseShape.test_counts_dict_has_expected_keys` -- checks that `counts` contains `{videos, elan, matched, features}`. This test exists and validates the correct key names.
- Multiple tests in `TestWorkspaceScan` assert `data["counts"]["videos"]`, `data["counts"]["elan"]`, etc.

**Why the bug got through:**
This appears to be a case where the tests were written (or updated) after the fix. The original `_build_response()` used keys like `total_videos`, `unmatched_videos`, `unmatched_elan` which did not match what the frontend expected (`videos`, `elan`, `matched`, `features`). The existing test file already uses the correct keys, meaning the tests were either:
1. Written after the fix was applied (no regression test for the OLD broken keys), or
2. Written against the frontend's expectation but the backend code diverged.

**What was missing:**
- No explicit contract test that says "these EXACT keys must be present, and NO other key naming conventions like `total_videos` are allowed."
- No cross-validation between frontend TypeScript types and backend Pydantic models.

**Lesson**: Response shape tests should be explicit about key names AND should include negative assertions ("these legacy key names must NOT appear").

### Bug 3: `/fetch-url` returned wrong response type

**What the existing tests tested:**
- `TestWorkspaceFetchUrl.test_fetch_url_unsupported_extension_returns_400` -- only tested error path.
- `TestWorkspaceFetchUrl.test_fetch_url_valid_extension_attempts_download` -- the test body is `pass`. It was abandoned because mocking the httpx async streaming client is complex.

**Why the bug got through:**
The happy path for `/fetch-url` was never tested. The test was explicitly skipped with a comment explaining the difficulty of mocking httpx. Since no happy-path test existed, the response type was never validated. The endpoint originally returned `WorkspaceFileInfo` (single file info) instead of `WorkspaceScanResponse` (full workspace state), and this went completely undetected.

**What was missing:**
- A happy-path test for `/fetch-url` that validates the response structure matches `WorkspaceScanResponse`.
- Even without a real HTTP download, a test could have mocked `httpx` at a higher level or mocked the file writing and then checked the response shape.

**Lesson**: Abandoned/placeholder tests are test gaps in disguise. A test with `pass` is a test that catches nothing. Either complete it or add a TODO marker that gets tracked.

### Bug 4: No `loadStatus()` on frontend startup

**Not a backend testing gap.** This is a frontend-only issue where the React app did not call `GET /api/workspace/status` on mount. Backend tests cannot catch this. The backend `/status` endpoint works correctly.

**What was missing (frontend):**
- No integration test verifying that the app fetches workspace status on initial load.
- No test verifying behavior when localStorage has stale workspace state but backend is fresh.

---

## Test Coverage Gaps Identified

| Gap | Risk | Regression Test Added |
|-----|------|-----------------------|
| Upload without prior scan, then rescan | HIGH | `test_rescan_works_after_upload_only` |
| Upload without prior scan, then status | HIGH | `test_upload_without_prior_scan_sets_workspace_path` |
| `/upload` returns `WorkspaceScanResponse` not `WorkspaceFileInfo` | HIGH | `test_upload_response_is_workspace_scan_response` |
| `/fetch-url` returns `WorkspaceScanResponse` not `WorkspaceFileInfo` | HIGH | `test_fetch_url_response_is_workspace_scan_response` |
| Count keys are `videos`, `elan`, `matched`, `features` (not `total_*`) | MEDIUM | `test_count_keys_use_frontend_naming_convention` |
| `annotator_id` field present in all scan responses | MEDIUM | `test_annotator_id_present_in_all_scan_responses` |
| `PUT /workspace/annotator` endpoint | MEDIUM | `test_set_and_get_annotator_id` |
| Rescan falls back to upload dir when no scan path | HIGH | `test_rescan_falls_back_to_upload_directory` |

---

## Recommendations

1. **Adopt user-journey integration tests**: Test multi-step workflows, not just isolated endpoints.
2. **Never leave `pass` test bodies**: Either implement the test or add `pytest.mark.skip(reason="...")`.
3. **Add contract tests**: Validate response shapes against known frontend expectations.
4. **Add negative shape assertions**: Verify legacy key names are absent, not just that correct ones are present.
5. **Reset fixture must track ALL state keys**: The `reset_workspace_state` fixture was missing `annotator_id` in its cleanup dict.
