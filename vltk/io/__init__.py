"""
I/O utilities for VLTK.
"""

from vltk.io.elan import read_eaf, write_eaf
from vltk.io.h5 import load_h5_features, get_h5_metadata

__all__ = [
    "read_eaf",
    "write_eaf",
    "load_h5_features",
    "get_h5_metadata",
]
