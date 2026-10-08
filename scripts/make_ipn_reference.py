"""Generate the IPN reference fixture used by ``tests/gpu/test_indexing.py``.

Runs the **original** ``ipn`` package (not the SLTK port) to produce a small,
fully-reproducible reference: a random-init model (fixed torch seed) scored on
synthetic segments (fixed numpy seed), with the resulting probabilities and a
few preprocessed tensors saved to ``tests/fixtures/ipn_reference.npz``.

The test does *not* load a saved model: it rebuilds ``IndexProposalNetwork``
with the same ``torch.manual_seed(0)`` construction via ``sltk.indexing`` and
checks that random init is bit-identical between the original package and the
port (verified once here -- see ``scripts/make_ipn_reference.py`` output --
and re-verified by the test itself), so only the *inputs* and *expected
outputs* need to be committed, not any weights.

Usage (from the SLTK repo root, with a checkout of the ``indexer`` repo)::

    python scripts/make_ipn_reference.py --ipn-src <indexer checkout>/index_model/src

``--ipn-src`` is the ``src`` folder of the original ``ipn`` package. Omit it if
``ipn`` is already importable (e.g. ``pip install <indexer checkout>/index_model``).

The committed fixture was generated with Python 3.14, torch 2.14.0, from the
``ipn`` package on the ``indexer`` branch ``index-model-torch-2.9`` (commit
``b3b42bd``).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

OUT_PATH = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "ipn_reference.npz"

TORCH_SEED = 0
DATA_SEED = 20260929
NUM_SEGMENTS = 20
NUM_PREPROCESSED_SAVED = 4  # save full (12, 50, 3) preprocessed tensors for the first N segments
# Varied lengths, including some shorter than NUM_FRAMES=12 (zero-padded) and
# some longer (uniformly subsampled). Kept short overall so the fixture stays small.
SEGMENT_LENGTHS = [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 3, 4, 5, 6, 7, 8, 9, 10]  # 20 segments


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--ipn-src",
        type=Path,
        default=None,
        help="src folder of the original ipn package (<indexer checkout>/index_model/src).",
    )
    args = parser.parse_args()
    if args.ipn_src is not None:
        if not (args.ipn_src / "ipn" / "__init__.py").exists():
            parser.error(f"no ipn package found in {args.ipn_src}")
        sys.path.insert(0, str(args.ipn_src.resolve()))

    try:
        from ipn import IndexDetector, IndexProposalNetwork, IPNConfig  # original package
    except ImportError:
        parser.error("the original ipn package is not importable; pass --ipn-src")

    torch.manual_seed(TORCH_SEED)
    model = IndexProposalNetwork(IPNConfig(trained_on="synthetic-reference"))
    model.eval()

    rng = np.random.default_rng(DATA_SEED)
    segments = []
    for T in SEGMENT_LENGTHS[:NUM_SEGMENTS]:
        body = rng.normal(size=(T, 55, 3)).astype(np.float32)
        right = rng.normal(size=(T, 21, 3)).astype(np.float32) + np.array(
            [0.3, 0.1, 0.0], dtype=np.float32
        )
        left = rng.normal(size=(T, 21, 3)).astype(np.float32) + np.array(
            [-0.3, 0.1, 0.0], dtype=np.float32
        )
        segments.append((body, right, left))

    detector = IndexDetector(model, device="cpu")
    probs = detector.predict_proba_batch(segments, batch_size=4)

    preprocessed = [
        detector.preprocess(*segments[i]).numpy()
        for i in range(min(NUM_PREPROCESSED_SAVED, len(segments)))
    ]

    save_kwargs = {
        "torch_seed": np.array(TORCH_SEED),
        "data_seed": np.array(DATA_SEED),
        "segment_lengths": np.array(SEGMENT_LENGTHS[:NUM_SEGMENTS], dtype=np.int64),
        "probs": np.array(probs, dtype=np.float64),
    }
    for i, (body, right, left) in enumerate(segments):
        save_kwargs[f"body_{i}"] = body
        save_kwargs[f"right_{i}"] = right
        save_kwargs[f"left_{i}"] = left
    for i, pre in enumerate(preprocessed):
        save_kwargs[f"preprocessed_{i}"] = pre

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT_PATH, **save_kwargs)  # type: ignore[arg-type]
    size_kb = OUT_PATH.stat().st_size / 1024
    print(f"Wrote {OUT_PATH} ({size_kb:.1f} KB, {NUM_SEGMENTS} segments, probs={probs})")


if __name__ == "__main__":
    main()
