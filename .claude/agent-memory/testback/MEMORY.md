# VLTK Test Agent Memory

## Project Summary
- **1191 tests** total, **1191 pass**, **0 fails** (updated after workspace regression tests)
- **51% overall coverage** (19% without full run; fluctuates based on test isolation)
- pytest configured in `pyproject.toml` with `--cov=vltk`
- Tests run in ~2.5 min
- Pytest markers registered: `slow`, `api`, `integration`, `gpu`

## Key Patterns
- See [test-patterns.md](test-patterns.md) for detailed test patterns
- See [coverage-gaps.md](coverage-gaps.md) for module-by-module coverage gaps
- See [audit-report.md](audit-report.md) for the full test audit report

## Completed Fixes (Wave 1)
- **H1**: Fixed `test_load_requires_model_path` - NLFConfig.__post_init__ auto-resolves bundled weights, so test now explicitly sets `config.model_path = None` after construction
- **H10**: Seeded all random fixtures in `conftest.py` with `np.random.default_rng(42)`
- **M7**: Renamed `sample_poses` fixture in `test_h5_io.py` to `h5_sample_poses` to avoid shadowing conftest fixture
- **M19**: Added pytest markers to `pyproject.toml` and applied `pytestmark = pytest.mark.api` to all 4 API test files

## Known Issues
- Dataset tests depend on real data paths (`/vol/research/...`) - skipped when unavailable
- `_signsegmentor/` bundled code has 0% coverage - should be excluded from coverage report

## Module Coverage Summary (sorted by risk)
| Module | Coverage | Priority |
|--------|----------|----------|
| `api/routers/extraction.py` | 9% | CRITICAL |
| `api/routers/analysis.py` | 12% | CRITICAL |
| `api/routers/datasets.py` | 20% | HIGH |
| `api/routers/search.py` | 20% | HIGH |
| `api/routers/videos.py` | 30% | HIGH |
| `api/routers/poses.py` | 27% | HIGH |
| `api/dependencies.py` | 30% | HIGH |
| `api/routers/linguistics.py` | 40% | MEDIUM |
| `api/routers/segments.py` | 41% | MEDIUM |
| `embedding/signrep.py` | 28% | MEDIUM |
| `extraction/uplift.py` | 25% | MEDIUM |

## Fixture Locations
- `tests/conftest.py` - shared fixtures: sample_poses, sample_segments, temp files (all seeded with rng(42))
- `tests/test_h5_io.py` - `h5_sample_poses` fixture (renamed from `sample_poses` to avoid shadowing)
- `tests/api/` - has its own test_segments.py with API-specific fixtures
- Most test files define their own fixtures for mock data

## Mocking Strategy
- Heavy deps (torch, mediapipe, sklearn) mocked or skip-if-unavailable
- FastAPI tests use `TestClient(app)` with temp_dir fixture that modifies `ALLOWED_ROOTS`
- `pytest.importorskip("fastapi")` gates API tests
- NLF extractor: bundled weights auto-resolve in `NLFConfig.__post_init__`; to test missing-path error, set `config.model_path = None` after construction

## API Test Files (all marked with pytestmark = pytest.mark.api)
- `tests/api/test_segments.py` (216 tests via marker collection)
- `tests/test_api.py`
- `tests/test_jobs_api.py`
- `tests/test_embeddings_api.py`
- `tests/test_workspace.py` (84 pass + 1 skip - scan, match, upload, clear, rescan, internals, regression tests for bugs 1-3)
- `tests/test_visualization_api.py` (50 tests - models, endpoints, pipeline, edge cases, bug probes)

## Workspace Router Testing Notes
- Module-level `_workspace_state` and `_state_loaded` must be reset between tests via autouse fixture
- **IMPORTANT**: reset fixture must include ALL state keys including `annotator_id` (was missing before)
- The `WORKSPACE_JSON` file at `~/.vltk/workspace.json` gets created by _save_state; clean up in teardown
- Upload endpoint writes to `~/.vltk/uploads/` -- files persist across tests unless cleaned
- FastAPI returns 422 (not 400) when UploadFile has empty filename -- test accepts both
- `_scan_directory` is sync; tested directly as unit tests (no need for TestClient)
- `_auto_match` is pure logic -- excellent target for fast unit tests with synthetic WorkspaceFileInfo
- temp_dir fixture must be added to ALLOWED_ROOTS or validate_path raises 403
- See [scan-bug-postmortem.md](scan-bug-postmortem.md) for root-cause analysis of 4 workspace bugs

## Visualization API Bugs Found
- **Duplicate job detection broken**: `_jobs` stores pending VizJob with `output_path=None`, but dedup check compares `job.output_path == str(output_path)` -- never matches pending jobs
- **`/check` ignores video_path**: accepts video_path param but only validates/uses h5_path
- **Cached results lose frame count**: cached completed jobs hardcode `total_frames=0`
- **Pipeline validation ordering**: file existence checked BEFORE viz_type validation, so invalid viz_type + missing file = FileNotFoundError not ValueError
- **`_output_path_for` shallow path bug**: H5 at `/tmp/video.h5` produces `/overlays/...` (root-level writes)
- **force=True + running job dedup**: force skips cache but dedup check still fires -- inconsistent semantics

## Visualization Skeleton/Pipeline Bugs (Round 1 Edge Cases, 2026-02-07)
See [visualization-bugs.md](visualization-bugs.md) for detailed analysis.
- 15 new tests in `tests/test_visualization.py` (classes TestSkeletonEdgeCases, TestPipelineEdgeCases, TestVisualizationAPIEdgeCases)
- **7 FAIL** exposing real bugs, **8 PASS** (confirming some edge cases are handled)
- `pytest.mark.visualization` NOT registered in pyproject.toml (causes warning)
- **skeleton.py bugs**: NaN/Inf crash `int()` at line 102; `to_pixels` `max()<2.0` heuristic fails with NaN/mixed data; NLF joints 22-24 gap
- **pipeline.py bugs**: `_reencode_h264` only catches CalledProcessError/TimeoutExpired/OSError (generic exceptions propagate)
- **visualization.py API bugs**: pending VizJob has output_path=None so dedup comparison never matches; `_output_path_for` parent.parent escapes

## Visualization Round 3 Edge Cases (2026-02-07)
See [visualization-bugs-r3.md](visualization-bugs-r3.md) for detailed analysis.
- 11 new tests in `tests/test_visualization.py` (class TestRound3EdgeCases)
- **8 FAIL** exposing new bugs, **3 PASS** (confirming some edge cases are handled)
- **skeleton.py bugs**: Large finite coords (>INT32_MAX) crash cv2.line/cv2.circle; SMPLX joints 52-54 never drawn
- **pipeline.py bugs**: _render_mediapipe ignores frame_idx entirely; _reencode_h264 leaks temp file on non-OSError exceptions
- **visualization.py API bugs**: Cached VizJob hardcodes total_frames=0; TOCTOU race in job dedup (non-atomic check+create)

## Lessons Learned (Workspace Bug Postmortem)
- **Test user journeys, not just endpoints**: upload-then-rescan was never tested as a flow
- **Never leave `pass` test bodies**: mark as `pytest.mark.skip(reason=...)` instead
- **Include negative shape assertions**: check that legacy key names are ABSENT, not just correct ones present
- **Response type tests are critical**: verify endpoint returns WorkspaceScanResponse not WorkspaceFileInfo
