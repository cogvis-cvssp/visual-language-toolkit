"""Joint layout and skeleton graph of the 50-joint IPN input.

Ported from the ``ipn`` package (index-model repo). Nodes: 0..7 body (SMPL-X
joints ``BODY_JOINTS``), 8..28 right hand, 29..49 left hand (21 WiLoR/MANO
keypoints each).
"""

from __future__ import annotations

import numpy as np

# SMPL-X joints kept for the body, in node order: right wrist, right elbow,
# right shoulder, left shoulder, left elbow, left wrist, pelvis, jaw.
BODY_JOINTS = [21, 19, 17, 16, 18, 20, 0, 22]
HAND_JOINTS = 21
NUM_JOINTS = len(BODY_JOINTS) + 2 * HAND_JOINTS

# Finger chains of one WiLoR/MANO hand (root = wrist, joint 0).
HAND_EDGES = [
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    (0, 5),
    (5, 6),
    (6, 7),
    (7, 8),
    (0, 9),
    (9, 10),
    (10, 11),
    (11, 12),
    (0, 13),
    (13, 14),
    (14, 15),
    (15, 16),
    (0, 17),
    (17, 18),
    (18, 19),
    (19, 20),
]

# Body edges in node indices. The last four point at right-hand nodes 8..11, a
# leftover of an older 12-joint body layout, kept to match the trained weights.
BODY_EDGES = [
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    (4, 5),
    (2, 6),
    (3, 6),
    (2, 7),
    (3, 7),
    (0, 8),
    (0, 9),
    (5, 10),
    (5, 11),
]


def adjacency() -> np.ndarray:
    """``(3, 50, 50)`` adjacency ``[I, A, A]`` used by the SL-GCN units."""
    right, left = len(BODY_JOINTS), len(BODY_JOINTS) + HAND_JOINTS
    edges = list(BODY_EDGES)
    edges += [(u + right, v + right) for u, v in HAND_EDGES]
    edges += [(u + left, v + left) for u, v in HAND_EDGES]
    edges += [(0, right), (5, left), (right, left)]  # wrists to hands, hand to hand

    a = np.zeros((NUM_JOINTS, NUM_JOINTS), dtype=np.float32)
    for u, v in edges:
        a[u, v] = a[v, u] = 1.0
    return np.stack([np.eye(NUM_JOINTS, dtype=np.float32), a, a])
