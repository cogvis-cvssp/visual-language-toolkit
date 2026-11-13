"""Experimental markers warn on use and can be silenced with the standard warnings filters."""

import warnings

import pytest

from vlt import ExperimentalWarning
from vlt._stability import experimental


def test_experimental_function_warns_and_returns():
    @experimental
    def add(a, b):
        return a + b

    with pytest.warns(ExperimentalWarning, match="experimental"):
        assert add(1, 2) == 3
    assert add.__name__ == "add"


def test_experimental_class_warns_on_construction():
    @experimental
    class Thing:
        def __init__(self, x):
            self.x = x

    with pytest.warns(ExperimentalWarning, match="Thing"):
        assert Thing(5).x == 5


def test_warning_can_be_silenced():
    @experimental
    def f():
        return 1

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warnings.filterwarnings("ignore", category=ExperimentalWarning)
        assert f() == 1


def test_tracking_and_nms_are_marked():
    from vlt.nms import NonManualSignalDetector
    from vlt.tracking import track_persons

    with pytest.warns(ExperimentalWarning):
        NonManualSignalDetector()
    with pytest.warns(ExperimentalWarning), pytest.raises(Exception):
        track_persons(None)
