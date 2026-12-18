"""Write (or ``--check``) ``tests/fixtures/siclip_reference.json`` from the public SiCLIP weights.

Scores invented sentences against seeded random motions: 50 clips, so one full batch of 45 and a
partial one. Expected values come from VLT's own implementation.

Usage: ``VLT_SICLIP_ROOT=<MaDiS weights> python scripts/make_siclip_reference.py [--check]``
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from vlt.metrics import siclip

FIXTURE = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "siclip_reference.json"
NUM_CLIPS = 50
SENTENCE_PARTS = [
    "the teacher|my brother|a small dog|the old farmer|our neighbour|the pilot",
    "paints|carries|repairs|watches|sells|cleans|finds|describes",
    "a red kite|the garden fence|two wooden chairs|a broken clock|fresh bread",
    "before lunch|every morning|in the rain|with great care|near the river|",
]


def compute_similarities(device: str = "cpu") -> list[np.ndarray]:
    """One (B, B) similarity matrix per batch of the synthetic clips."""
    rng = np.random.default_rng(20261216)
    texts = [
        " ".join(rng.choice(part.split("|")) for part in SENTENCE_PARTS).strip() + "."
        for _ in range(NUM_CLIPS)
    ]
    stats = siclip.load_stats()
    motions = [
        siclip.prepare_motion(rng.normal(0.0, 0.3, (n, 133)).astype(np.float32), *stats)
        for n in rng.integers(32, 161, NUM_CLIPS)
    ]
    return list(siclip.batch_similarities(siclip.build_model(device=device), texts, motions))


def check_similarities(similarities: list[np.ndarray]) -> None:
    """Compare with the committed fixture: ranks exactly, similarities within 2e-4.

    The tolerance covers the fixture's 4-decimal rounding and CPU / GPU differences (up to about
    1e-4 measured). Some diagonal entries beat the next candidate by only ~3e-5, less than any
    similarity tolerance, so the ranks are what catch a drift that changes R@k.
    """
    stored = json.loads(FIXTURE.read_text())
    for new, old in zip(similarities, stored["similarities"], strict=True):
        np.testing.assert_allclose(new, old, atol=2e-4)
    assert siclip.retrieval_ranks(similarities).tolist() == stored["ranks"]


if __name__ == "__main__":
    if sys.argv[1:] not in ([], ["--check"]):
        sys.exit(__doc__)
    computed = compute_similarities()
    if "--check" in sys.argv:
        check_similarities(computed)
        print("siclip_reference.json: matches")
    else:
        rounded = [sim.round(4) for sim in computed]
        ranks = siclip.retrieval_ranks(rounded).tolist()
        FIXTURE.write_text(
            json.dumps({"similarities": [s.tolist() for s in rounded], "ranks": ranks}) + "\n"
        )
