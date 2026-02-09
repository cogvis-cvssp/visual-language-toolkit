# Test Patterns in VLTK

## Good Patterns Observed
1. **AAA structure** consistently used across all test files
2. **Descriptive test class names** (TestPoseSequence, TestSegmentIoU, etc.)
3. **Edge cases covered**: NaN, Inf, empty inputs, unicode, very long sequences
4. **Roundtrip tests** for I/O (ELAN, H5, annotation JSON, formats)
5. **Security tests** thorough - path traversal, null bytes, credential redaction
6. **Thread safety tests** in safe_write.py and jobs API
7. **Mock data fixtures** for datasets that need real data

## Patterns to Watch
1. **Random data without seeds** - conftest.py fixtures use `np.random.randn()` without seeds
2. **File cleanup** - some tests use `tempfile.NamedTemporaryFile(delete=False)` with try/finally cleanup
3. **Skip patterns** - `@pytest.mark.skipif` for real data, `pytest.importorskip` for optional deps

## Missing Test Categories
1. **No property-based testing** (Hypothesis) - would catch edge cases in core math
2. **No performance/benchmark tests** - no `@pytest.mark.slow` markers
3. **No integration tests** for full pipeline (extract -> process -> segment -> export)
4. **No async tests** despite FastAPI being async-capable
