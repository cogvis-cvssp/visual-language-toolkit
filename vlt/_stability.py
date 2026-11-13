"""Maturity markers: experimental parts of the toolkit warn when first used."""

from __future__ import annotations

import functools
import warnings


class ExperimentalWarning(UserWarning):
    """The feature is experimental and may change or break between releases."""


def experimental(obj):
    """Mark a function or class as experimental; using it emits an ``ExperimentalWarning``."""
    message = f"{obj.__module__}.{obj.__qualname__} is experimental and may change or break."

    if isinstance(obj, type):
        init = obj.__init__

        @functools.wraps(init)
        def wrapped_init(self, *args, **kwargs):
            warnings.warn(message, ExperimentalWarning, stacklevel=2)
            init(self, *args, **kwargs)

        obj.__init__ = wrapped_init
        return obj

    @functools.wraps(obj)
    def wrapper(*args, **kwargs):
        warnings.warn(message, ExperimentalWarning, stacklevel=2)
        return obj(*args, **kwargs)

    return wrapper
