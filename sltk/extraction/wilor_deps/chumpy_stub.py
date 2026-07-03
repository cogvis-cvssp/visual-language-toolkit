"""
Minimal chumpy stub for loading legacy MANO .pkl files in Python 3.12+.

The original chumpy package uses deprecated inspect.getargspec which
was removed in Python 3.12. This stub provides minimal compatibility
for loading MANO model parameters without the full chumpy functionality.
"""

import sys
import types

import numpy as np


class Ch:
    """Minimal chumpy Ch stub: behaves like a numpy array for MANO loading."""

    def __new__(cls, *args, **kwargs):
        return object.__new__(cls)

    def __init__(self, data=None):
        if data is not None:
            if isinstance(data, np.ndarray):
                self.x = data
            elif hasattr(data, "r"):
                self.x = np.asarray(data.r)
            else:
                try:
                    self.x = np.asarray(data)
                except Exception:
                    self.x = np.array([])
        else:
            self.x = np.array([])

    def __setstate__(self, state):
        """Restore from chumpy's pickle state.

        Chumpy uses Python default pickling (__dict__ round-trip).  We update
        the instance __dict__ directly so all chumpy attributes (x, idxs, a,
        preferred_shape, …) are available for subclass .r implementations.
        """
        if isinstance(state, dict):
            self.__dict__.update(state)
        elif isinstance(state, np.ndarray):
            self.x = state

    @property
    def r(self):
        """Underlying numpy array (chumpy's computed value accessor)."""
        x = self.__dict__.get("x")
        if x is None:
            return np.array([])
        if isinstance(x, np.ndarray):
            return x
        # Nested Ch object — recurse one level
        if hasattr(x, "r"):
            return np.asarray(x.r)
        try:
            return np.asarray(x)
        except Exception:
            return np.array([])

    def __array__(self, dtype=None):
        arr = self.r
        return arr if dtype is None else arr.astype(dtype)

    def __getattr__(self, name):
        # Forward unknown attribute lookups to the underlying numpy array
        try:
            return getattr(self.r, name)
        except AttributeError:
            raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")

    def __getitem__(self, key):
        return self.r[key]

    def __len__(self):
        return len(self.r)


class Select(Ch):
    """chumpy.reordering.Select: flat-index selection + reshape.

    In MANO pkl files, ``shapedirs`` is stored as a ``Select`` node:
      result = a.r.ravel()[idxs].reshape(preferred_shape)
    where ``a`` is a plain Ch array and ``idxs`` is a flat index array.
    """

    @property
    def r(self):
        d = self.__dict__
        a = d.get("a")
        idxs = d.get("idxs")
        preferred_shape = d.get("preferred_shape")

        if a is None or idxs is None:
            return np.array([])

        src = np.asarray(a.r) if hasattr(a, "r") else np.asarray(a)
        result = src.ravel()[idxs]

        if preferred_shape is not None:
            try:
                result = result.reshape(preferred_shape)
            except ValueError:
                pass

        return result


def array(*args, **kwargs):
    """Create a chumpy array (returns Ch wrapping numpy)."""
    return Ch(np.array(*args, **kwargs))


# Known chumpy classes that need real implementations, keyed by submodule name.
_KNOWN_CLASSES: dict[str, dict[str, type]] = {
    "chumpy.reordering": {"Select": Select},
}


def _make_submodule(module_name: str) -> types.ModuleType:
    """Return a fake chumpy submodule that provides Ch-like classes on demand.

    Known operation classes (e.g. Select) are registered directly; any other
    class referenced by a pkl file gets a generic Ch subclass so pickle
    reconstruction never fails regardless of which chumpy classes appear.
    """
    mod = types.ModuleType(module_name)
    known = _KNOWN_CLASSES.get(module_name, {})
    _cache: dict = dict(known)

    # Register known classes as real module attributes
    for name, cls in known.items():
        setattr(mod, name, cls)

    def _getattr(name: str):
        if name.startswith("__"):
            raise AttributeError(name)
        if name not in _cache:
            _cache[name] = type(name, (Ch,), {"__module__": module_name})
        return _cache[name]

    mod.__getattr__ = _getattr  # type: ignore[attr-defined]
    return mod


# Pre-register chumpy submodules that MANO pkl files reference.
# Our stub is a flat module (not a real package), so Python's import
# machinery cannot auto-discover submodules from it — we must inject them
# into sys.modules before pickle tries to import them.
_CHUMPY_SUBMODULES = [
    "chumpy.reordering",
    "chumpy.ch",
    "chumpy.utils",
    "chumpy.linalg",
]
for _name in _CHUMPY_SUBMODULES:
    if _name not in sys.modules:
        sys.modules[_name] = _make_submodule(_name)


__all__ = ["Ch", "array", "Select"]
