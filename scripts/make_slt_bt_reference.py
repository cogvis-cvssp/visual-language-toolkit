"""Generate tests/fixtures/slt_bt_public_reference.json with the upstream SignSparK BT package.

The public weights translate seeded synthetic features; the fixture keeps the sha256 of every
hypothesis, so that the tests can check VLT's vendored copy against upstream.

Usage (an env with torch; --check compares instead of writing)::

    git clone https://github.com/JianHe0628/SignSparK_BT && git -C SignSparK_BT checkout 8dd7cdf
    huggingface-cli download LionelLow/SignSparK_BT --local-dir bt_models
    PYTHONPATH=.:SignSparK_BT python scripts/make_slt_bt_reference.py bt_models [--check]
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import torch
from signspark_bt import back_translate, make_back_translation_model

from tests._slt_synthetic import STORES, synthetic_features, text_hash
from vlt.metrics.backtranslation.slt import to_bt_features

OUT = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "slt_bt_public_reference.json"

if __name__ == "__main__":
    data: dict = {"upstream": "8dd7cdf", "languages": {}}
    for seed, (lang, store) in enumerate(STORES.items()):
        model_dir, clips = Path(sys.argv[1]) / store, synthetic_features(seed)
        hyps = back_translate(
            model=make_back_translation_model(model_dir, use_cuda=False),
            poses=[to_bt_features(torch.from_numpy(f)) for f in clips.values()],
        )
        data["languages"][lang] = {
            "store": store,
            "checkpoint_sha256": hashlib.sha256((model_dir / "best.ckpt").read_bytes()).hexdigest(),
            "hypotheses": {i: text_hash(h) for i, h in zip(clips, hyps)},
        }
    if "--check" in sys.argv:
        sys.exit(json.loads(OUT.read_text()) != data and f"{OUT.name} DIFFERS")
    OUT.write_text(json.dumps(data, indent=1) + "\n")
