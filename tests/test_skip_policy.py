"""The test suite's own policy: skipped tests are failures (see docs/testing.md).

These run the real ``tests/conftest.py`` hooks in an isolated pytest session, so
if the policy ever stops being enforced (a pytest upgrade, a refactor of the
hooks), CI fails here instead of silently going back to green skips.
"""

from pathlib import Path

import pytest

pytest_plugins = ["pytester"]

CONFTEST = (Path(__file__).parent / "conftest.py").read_text(encoding="utf-8")

PROBES = """
import pytest

@pytest.mark.skip(reason="mark-skip")
def test_mark_skip():
    pass

@pytest.mark.skipif(True, reason="skipif")
def test_skipif():
    pass

def test_body_skip():
    pytest.skip("body-skip")

@pytest.fixture
def unavailable():
    pytest.skip("fixture-skip")

def test_fixture_skip(unavailable):
    pass

@pytest.mark.xfail(reason="expected failure", strict=True)
def test_xfail():
    assert False

def test_passes():
    pass
"""


@pytest.fixture
def suite(pytester):
    pytester.makeconftest(CONFTEST)
    pytester.makeini("[pytest]\nmarkers =\n    integration: x\n    gpu: x\n")
    return pytester


def test_every_kind_of_skip_fails(suite):
    suite.makepyfile(test_probes=PROBES)
    result = suite.runpytest("-p", "no:cacheprovider")
    outcomes = result.parseoutcomes()
    # setup-phase skips (mark.skip, skipif, fixture) surface as errors, the
    # in-body skip as a failure; none may be reported as skipped.
    assert outcomes.get("skipped", 0) == 0
    assert outcomes.get("failed", 0) + outcomes.get("errors", 0) == 4
    assert outcomes["passed"] == 1
    assert outcomes["xfailed"] == 1  # xfail is a declared expectation, not a skip
    result.stdout.fnmatch_lines(["*Skipped tests are failures*"])
    assert result.ret != 0


def test_module_level_skip_fails(suite):
    suite.makepyfile(test_mod="""
import pytest
pytest.importorskip("a_module_that_does_not_exist_xyz")

def test_never_collected():
    pass
""")
    result = suite.runpytest("-p", "no:cacheprovider")
    assert result.parseoutcomes().get("skipped", 0) == 0
    assert result.ret != 0


def test_allow_skips_opt_out(suite):
    suite.makepyfile(test_probes=PROBES)
    outcomes = suite.runpytest("-p", "no:cacheprovider", "--allow-skips").parseoutcomes()
    assert outcomes["skipped"] == 4
    assert outcomes.get("failed", 0) + outcomes.get("errors", 0) == 0


TIERS = """
import pytest

@pytest.mark.integration
def test_needs_real_data():
    pass

@pytest.mark.gpu
def test_needs_cuda():
    pass

def test_default_tier():
    pass
"""


def test_opt_in_tiers_deselected_by_default(suite):
    suite.makepyfile(test_tiers=TIERS)
    outcomes = suite.runpytest("-p", "no:cacheprovider").parseoutcomes()
    assert outcomes == {"passed": 1, "deselected": 2}


def test_integration_runs_when_selected(suite):
    suite.makepyfile(test_tiers=TIERS)
    outcomes = suite.runpytest("-p", "no:cacheprovider", "-m", "integration").parseoutcomes()
    assert outcomes["passed"] == 1
    assert outcomes["deselected"] == 2


def test_gpu_without_cuda_fails_not_skips(suite):
    try:
        import torch

        has_cuda = torch.cuda.is_available()
    except ImportError:
        has_cuda = False
    suite.makepyfile(test_tiers=TIERS)
    result = suite.runpytest("-p", "no:cacheprovider", "-m", "gpu")
    outcomes = result.parseoutcomes()
    assert outcomes.get("skipped", 0) == 0
    if has_cuda:
        assert outcomes["passed"] == 1
    else:
        assert outcomes.get("errors", 0) == 1
        result.stdout.fnmatch_lines(["*gpu test requires*"])
