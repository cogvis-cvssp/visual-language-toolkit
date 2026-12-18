"""Write ``tests/fixtures/soke_motion_reference.json`` for the DTW and per-clip motion tests.

Values come from ``vlt.metrics`` on the seeded joints of ``tests/_soke_synthetic.py``, each checked here
against plain float64 loops (rtol 1e-12, 1e-6 for float32 joints, 1e-5 for torch Procrustes). The pull
request that added this script records a one-off cross-check against the original SOKE code.

Usage (repo root; needs torch): ``python scripts/make_soke_motion_reference.py [--check]``
(``--check`` compares with the committed file instead of rewriting it).
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tests import _soke_synthetic as synthetic  # noqa: E402
from vlt.metrics import dtw  # noqa: E402
from vlt.metrics import sign_production as sp  # noqa: E402

OUT_PATH = ROOT / "tests" / "fixtures" / "soke_motion_reference.json"
FPS = 25.0
RTOL, RTOL_F32, RTOL_PA = 1e-12, 1e-6, 1e-5


def loop_umeyama(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Similarity transform of ``source`` onto ``target`` (Umeyama 1991, eqs. 40-42), float64."""
    source, target = source.astype(np.float64), target.astype(np.float64)
    mu_s, mu_t = source.mean(0), target.mean(0)
    var_s = ((source - mu_s) ** 2).sum(1).mean()
    sigma = (target - mu_t).T @ (source - mu_s) / len(source)
    u, d, vt = np.linalg.svd(sigma)
    sign = np.eye(3)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        sign[2, 2] = -1
    rot = u @ sign @ vt
    scale = np.trace(np.diag(d) @ sign) / var_s
    return (scale * (rot @ source.T)).T + (mu_t - scale * rot @ mu_s)


def loop_cost(pred, ref, joint_idx, procrustes: bool) -> np.ndarray:
    cost = np.empty((len(pred), len(ref)))
    for i in range(len(pred)):
        for j in range(len(ref)):
            if procrustes:
                a, b = loop_umeyama(pred[i], ref[j]), ref[j].astype(np.float64)
            else:
                a, b = pred[i] - pred[i, 0], ref[j] - ref[j, 0]
            if joint_idx is not None:
                a, b = a[joint_idx], b[joint_idx]
            cost[i, j] = np.mean([math.dist(p, q) for p, q in zip(a, b)])
    return cost


def loop_dtw(cost: np.ndarray) -> tuple[float, int]:
    """Total cost and path length (backtrack prefers diagonal, then up, then left)."""
    rows, cols = cost.shape
    acc = [[math.inf] * (cols + 1) for _ in range(rows + 1)]
    acc[0][0] = 0.0
    for i in range(1, rows + 1):
        for j in range(1, cols + 1):
            acc[i][j] = cost[i - 1, j - 1] + min(acc[i - 1][j - 1], acc[i - 1][j], acc[i][j - 1])
    i, j, steps = rows, cols, 1
    while i > 1 or j > 1:
        if i == 1:
            j -= 1
        elif j == 1:
            i -= 1
        else:
            move = int(np.argmin([acc[i - 1][j - 1], acc[i - 1][j], acc[i][j - 1]]))
            i, j = (i - 1, j - 1) if move == 0 else (i - 1, j) if move == 1 else (i, j - 1)
        steps += 1
    return acc[rows][cols], steps


def loop_frame_errors(pred, ref, joint_idx) -> tuple[float, float]:
    """(MPJPE, ACCEL) in mm on the overlapping prefix, root = first scored joint."""
    n = min(len(pred), len(ref))
    a, b = (x[:n].astype(np.float64)[:, joint_idx or slice(None)] for x in (pred, ref))
    joints = range(a.shape[1])
    mpjpe = np.mean(
        [math.dist(a[t, k] - a[t, 0], b[t, k] - b[t, 0]) for t in range(n) for k in joints]
    )
    if n < 3:
        return 1000 * mpjpe, 0.0
    acc = [math.dist(a[t - 1, k] - 2 * a[t, k] + a[t + 1, k], b[t - 1, k] - 2 * b[t, k] + b[t + 1, k])
           for t in range(1, n - 1) for k in joints]  # fmt: skip
    return 1000 * mpjpe, 1000 * float(np.mean(acc))


def loop_columns(clip: dict[str, np.ndarray], with_all: bool) -> dict[str, float]:
    """``score_clip`` columns (but the ``hands`` means) from the loops above."""
    out = {}
    for part, idx in zip(sp.PARTS, (sp.UPPER_BODY_IDX, None, None)):
        rst, ref = clip[f"{part}_rst"], clip[f"{part}_ref"]
        total, steps = loop_dtw(loop_cost(rst, ref, idx, False))
        out[f"DTW_JPE_{part}"], out[f"DTWNORM_{part}"] = total, total / steps
        out[f"DTWGT_{part}"] = total / len(ref)
        out[f"DTW_PAJPE_{part}"] = loop_dtw(loop_cost(rst, ref, idx, True))[0]
        padded = np.concatenate([rst, np.repeat(rst[-1:], max(0, len(ref) - len(rst)), 0)])
        for suffix, pred in (("", rst), ("_GT", padded[: len(ref)])):
            mpjpe, accel = loop_frame_errors(pred, ref, idx)
            out[f"MPJPE{suffix}_{part}"], out[f"ACCEL{suffix}_{part}"] = mpjpe, accel
    body = [clip[f"body_{s}"][:, sp.UPPER_BODY_IDX] for s in ("rst", "ref")]
    out["DTW_PAJPE_UBFIT_body"] = loop_dtw(loop_cost(*body, None, True))[0]
    if with_all:
        rst, ref = (sp.all_points(*(clip[f"{p}_{s}"] for p in sp.PARTS)) for s in ("rst", "ref"))
        out["DTW_JPE_all"] = loop_dtw(loop_cost(rst, ref, list(range(1, ref.shape[1])), False))[0]
    return out


def check(prefix: str, ours: dict, loops: dict, rtol: float) -> None:
    for key, theirs in loops.items():
        tol = RTOL_PA if "PAJPE" in key or key == "pa" else rtol
        if not math.isclose(ours[key], theirs, rel_tol=tol, abs_tol=1e-12):
            raise SystemExit(f"{prefix}/{key}: vlt {ours[key]!r} != plain loop {theirs!r}")


def build() -> dict:
    out: dict = {"cases": {}, "clips": {}}
    cases = synthetic.joint_cases()
    for case in synthetic.JOINT_CASES:
        x, y, wanted = cases[case]
        total, path_len = dtw.dtw_accumulate(dtw.cost_matrix_jpe(x, y, wanted))
        pa = dtw.dtw_jpe(x, y, wanted, procrustes=True)
        mpjpe, accel = dtw.perframe_mpjpe_mm(x, y, wanted), dtw.accel_err_mm(x, y, wanted)
        values = dict(jpe_None=total, jpe_path=total / path_len, jpe_frames=total / len(y), pa=pa,
                      mpjpe=mpjpe, accel=accel)  # fmt: skip
        total, path_len = loop_dtw(loop_cost(x, y, wanted, False))
        pa = loop_dtw(loop_cost(x, y, wanted, True))[0]
        mpjpe, accel = loop_frame_errors(x, y, wanted)
        loops = dict(jpe_None=total, jpe_path=total / path_len, jpe_frames=total / len(y), pa=pa,
                     mpjpe=mpjpe, accel=accel)  # fmt: skip
        check(case, values, loops, RTOL)
        out["cases"][case] = values
    a, b, _ = cases["rigid"]
    out["rigid"] = dtw.rigid_align(a, b).tolist()
    np.testing.assert_allclose(out["rigid"], loop_umeyama(a, b), rtol=0, atol=1e-12)
    for name, (dataset, clip) in synthetic.joint_clips().items():
        cropped = sp.apply_soke_protocol(clip, dataset, FPS)
        cols = sp.score_clip(clip, pa=True, all_points_dtw=True)
        proto = sp.score_clip(cropped, pa=True)
        check(name, cols, loop_columns(clip, with_all=True), RTOL_F32)
        check(f"{name}/proto", proto, loop_columns(cropped, with_all=False), RTOL_F32)
        out["clips"][name] = {"dataset": dataset, "fps": FPS, "col": cols, "proto": proto}
    return out


def flatten(data, path: str = "") -> dict:
    if isinstance(data, dict):
        return {
            k: v for key, value in data.items() for k, v in flatten(value, f"{path}/{key}").items()
        }
    return {path: data}


if __name__ == "__main__":
    data = build()
    if "--check" not in sys.argv:
        OUT_PATH.write_text(json.dumps(data, indent=1) + "\n")
        print(f"wrote {OUT_PATH}")
        sys.exit()
    new, old = flatten(data), flatten(json.loads(OUT_PATH.read_text()))
    assert set(new) == set(old), sorted(set(new) ^ set(old))
    for key, value in new.items():  # exact, but the float32 torch Procrustes (BLAS builds differ)
        rtol = 1e-6 if "PAJPE" in key or key.endswith("/pa") else 0.0
        atol = 1e-12 if "rigid" in key else 0  # numpy's SVD: last bit differs between LAPACK builds
        assert (
            value == old[key]
            if isinstance(value, str)
            else np.allclose(value, old[key], rtol, atol)
        ), key
    print(f"{OUT_PATH.name}: matches")
