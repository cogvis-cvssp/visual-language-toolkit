"""FLAME 2020 <-> FLAME 2023 parameters for SMPL-FX's head.

Both versions share the topology, joint regressor, skinning weights and pose correctives; only the template
and the shape / expression blendshapes differ (templates 6.6 mm apart). A head is template + shapedirs @ params,
so a parameter vector maps linearly from one version to the other: the least-squares map M (300 + 100, 300 + 100 + 1)
with  B_dst @ M = [B_src | T_src - T_dst]  over all vertices. Jaw, eyelids and pose carry over unchanged.
Measured on the neutral FLAMEs: ~0.6 mm (2020 -> 2023) and ~0.8 mm (2023 -> 2020) mean face vertex error for
typical parameters, against 6.6 mm when 2020 parameters are read by the 2023 model as they are.
Inside SMPL-FX the head also shifts by ~1.9 mm as a whole: SMPLFX centres each version's template on the SMPL-X face.

The 2020 model is <assets>/flame/FLAME_{GENDER}.pkl, the 2023 one <assets>/flame/FLAME_{GENDER}_2023.pkl (SMPL-FX's FLAME).
"""

from __future__ import annotations

import functools
import os
import pickle

import numpy as np
import torch

FLAME_VERSIONS = ("2020", "2023")
NUM_SHAPE, NUM_EXPRESSION = 300, 100


def flameModelPath(assets: str, version: str, gender: str = "neutral") -> str:
    name = gender.upper() if version == "2020" else f"{gender.upper()}_{version}"
    return os.path.join(assets, "flame", f"FLAME_{name}.pkl")


def _blendshapes(path: str) -> tuple:
    with open(path, "rb") as fh:
        model = pickle.load(fh, encoding="latin1")
    return np.asarray(model["shapedirs"], dtype=np.float64).reshape(
        -1, NUM_SHAPE + NUM_EXPRESSION
    ), np.asarray(model["v_template"], dtype=np.float64).reshape(-1)


@functools.lru_cache(maxsize=4)
def flameVersionMap(assets: str, src: str, dst: str, gender: str = "neutral") -> np.ndarray:
    """(400, 401) map from [shape (300), expression (100), 1] of `src` to [shape, expression] of `dst`."""
    basis_src, template_src = _blendshapes(flameModelPath(assets, src, gender))
    basis_dst, template_dst = _blendshapes(flameModelPath(assets, dst, gender))
    return np.linalg.lstsq(
        basis_dst,
        np.concatenate([basis_src, (template_src - template_dst)[:, None]], 1),
        rcond=None,
    )[0]


def convertFLAMEParams(
    flame: dict,
    assets: str,
    src: str,
    dst: str,
    num_expression: int = NUM_EXPRESSION,
    gender: str = "neutral",
) -> dict:
    """FLAME parameters {'shape': (F, <=300), 'expression': (F, <=100), ...} of version `src` -> `dst`.

    Shape comes out 300-d and expression `num_expression`-d; the other keys are returned as they are. A single
    shape (1, d) (a sequence's median) stays single: the median of its per-frame conversions.
    """
    if src == dst:
        return flame
    shape, expression = flame["shape"], flame["expression"]
    as_torch = isinstance(shape, torch.Tensor)
    shape, expression = (
        np.asarray(x.detach().cpu() if as_torch else x, dtype=np.float64)
        for x in (shape, expression)
    )
    params = np.zeros((max(len(shape), len(expression)), NUM_SHAPE + NUM_EXPRESSION + 1))
    params[:, : shape.shape[-1]] = shape
    params[:, NUM_SHAPE : NUM_SHAPE + expression.shape[-1]] = expression
    params[:, -1] = 1.0
    converted = params @ flameVersionMap(assets, src, dst, gender).T  # (F, 400)
    out = {
        "shape": converted[:, :NUM_SHAPE],
        "expression": converted[:, NUM_SHAPE : NUM_SHAPE + num_expression],
    }
    if len(shape) == 1:
        out["shape"] = np.median(out["shape"], axis=0, keepdims=True)
    out = {
        key: (
            torch.as_tensor(value, dtype=flame["shape"].dtype)
            if as_torch
            else value.astype(np.float32)
        )
        for key, value in out.items()
    }
    return {**flame, **out}


if __name__ == "__main__":
    import sys

    assets = sys.argv[1]
    rng = np.random.default_rng(0)
    flame = {
        "shape": rng.normal(0, 1, (8, 300)) * (np.arange(300) < 100),
        "expression": rng.normal(0, 1, (8, 50)),
    }
    assert convertFLAMEParams({**flame, "shape": flame["shape"][:1]}, assets, "2020", "2023")[
        "shape"
    ].shape == (1, 300)
    there = convertFLAMEParams(flame, assets, "2020", "2023")
    back = convertFLAMEParams(there, assets, "2023", "2020", num_expression=50)
    basis, template = _blendshapes(flameModelPath(assets, "2020"))

    def head(f: dict) -> np.ndarray:
        expression = np.pad(
            f["expression"], ((0, 0), (0, NUM_EXPRESSION - f["expression"].shape[-1]))
        )
        return (np.concatenate([f["shape"], expression], 1) @ basis.T + template).reshape(
            len(f["shape"]), -1, 3
        )

    error_mm = 1000 * np.linalg.norm(head(back) - head(flame), axis=-1).mean()
    print(f"2020 -> 2023 -> 2020 round trip: {error_mm:.2f} mm mean vertex error")
    assert error_mm < 2.0
