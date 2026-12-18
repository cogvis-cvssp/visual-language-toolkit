"""SOKE's outputs on 3 real test clips (``$VLT_TEST_EVAL_BT_ROOT/vlt_refs``, not distributed).

Per clip: (T, 184) ``feats_{rst,ref}``, the joints SOKE posed and its columns (``col``, ``ubfit``,
``proto``, ``madis``, ``mr``, ``face``). ⚠ Bit-exact: keep the default BLAS thread settings.
"""

from __future__ import annotations

import numpy as np

from vlt.metrics.sign_production import SOKE_COLUMN_NAMES

PARTS = ("body", "lhand", "rhand")
_VLT_NAMES = {soke: vlt for vlt, soke in SOKE_COLUMN_NAMES.items()}


def load() -> np.lib.npyio.NpzFile:
    from tests.integration.conftest import require_dataset

    return np.load(require_dataset("eval_bt") / "vlt_refs" / "soke_motion_reference.npz")


def get(ref: np.lib.npyio.NpzFile, index: int, field: str) -> np.ndarray:
    return ref[f"clip/{ref['clip_names'][index]}/{field}"]


def joints(ref: np.lib.npyio.NpzFile, index: int) -> dict[str, np.ndarray]:
    """``{part}_{rst,ref}`` joint arrays of clip ``index``, as SOKE posed them."""
    return {f"{p}_{s}": get(ref, index, f"{p}_{s}") for p in PARTS for s in ("rst", "ref")}


def columns(ref: np.lib.npyio.NpzFile, index: int, group: str) -> dict[str, np.ndarray]:
    """SOKE's values of one column group, keyed by VLT column name."""
    prefix = f"clip/{ref['clip_names'][index]}/{group}/"
    return {
        _VLT_NAMES.get(k[len(prefix) :], k[len(prefix) :]): ref[k]
        for k in ref.files
        if k.startswith(prefix)
    }
