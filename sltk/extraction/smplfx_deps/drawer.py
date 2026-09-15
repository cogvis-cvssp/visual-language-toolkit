"""Minimal drawer stub for the SMPLFX optimizer.

The upstream ``smplx_opt.drawer`` pulls in matplotlib / cv2 / joblib and is used
only inside disabled (``if False``) visualisation blocks of the optimizer. To
avoid those heavy, optional dependencies in the SLTK runtime we provide the one
pure-numpy helper that is used in live code (``getEdgesPairs``) and no-op stubs
for the plotting functions. If a visualisation block is ever re-enabled, install
the upstream drawer or replace these stubs.
"""

import numpy as np


def getEdgesPairs(N):
    return np.concatenate((np.arange(N)[:, None], N + np.arange(N)[:, None]), -1).tolist()


def _noop(*args, **kwargs):  # pragma: no cover - visualisation only
    raise NotImplementedError(
        "drawer plotting is stubbed out in SLTK; install smplx_opt.drawer to use it."
    )


plotMesh = _noop
plotPoses = _noop
plotPoses2d = _noop
