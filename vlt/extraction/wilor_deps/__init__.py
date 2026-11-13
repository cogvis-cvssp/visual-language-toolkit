"""
WiLoR dependencies bundled for VLTK.

This package contains vendored WiLoR code with modifications for
compatibility and integration with the VLTK extraction pipeline.
"""

import inspect
import sys
from collections import namedtuple
from pathlib import Path

# inspect.getargspec was removed in Python 3.12; chumpy calls it at import time.
# Shim it with getfullargspec, preserving the original field name 'keywords'
# so any attribute-based access in chumpy still works.
if not hasattr(inspect, "getargspec"):
    _ArgSpec = namedtuple("ArgSpec", ["args", "varargs", "keywords", "defaults"])

    def _getargspec(func):
        s = inspect.getfullargspec(func)
        return _ArgSpec(s.args, s.varargs, s.varkw, s.defaults)

    inspect.getargspec = _getargspec  # type: ignore[attr-defined]

# Register chumpy (real package preferred; stub fallback if not installed)
try:
    import chumpy
except (ImportError, AttributeError):
    # chumpy not installed or incompatible - use our stub
    from . import chumpy_stub
    sys.modules["chumpy"] = chumpy_stub
