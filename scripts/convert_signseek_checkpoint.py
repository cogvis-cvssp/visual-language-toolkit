#!/usr/bin/env python3
"""Convert the released SignSeek ``.pth`` checkpoint to an SLTK weights folder.

Writes ``config.json`` + ``model.safetensors`` (the layout
``SignSeekEncoder.from_pretrained`` and the SLTK weights hub expect, e.g.
``signseek/signseek-agcn-rtm/``).

* Tensors are kept **as stored** (bf16); they are cast to fp32 on load. This keeps
  the bf16-quantised positional-encoding buffer bit-exact.
* The 4 ``art_mask_tokens.*`` and 2 ``_smplx_*`` entries (training / SMPL-X only,
  not part of the ported encoder) are dropped. The remaining keys must match the
  ported model's state dict exactly, with the same shapes.
* The checkpoint's stored training config is **not** copied (it holds internal
  paths); ``config.json`` contains only the architecture hyperparameters,
  ``trained_on`` and the sha256 of the source checkpoint.

Usage::

    python scripts/convert_signseek_checkpoint.py \\
        --checkpoint signseek_agcn_rtm.pth --output-dir signseek-agcn-rtm
    export SLTK_SIGNSEEK_DIR=$PWD/signseek-agcn-rtm
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

DROPPED_PREFIXES = ("art_mask_tokens.", "_smplx_")
# The only configuration the ported (reduced) encoder supports.
EXPECTED_CHECKPOINT_CONFIG = {
    "backbone": "agcn",
    "feature_dim": 128,
    "num_conformer_blocks": 2,
    "skeleton_adj_mode": "none",
    "no_face": False,
    "use_activity_gate": False,
}
DEFAULT_TRAINED_ON = "MeinDGS, SemLex, AUTSL, SLR500, MSASL"


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=Path, required=True, help="signseek_agcn_rtm.pth")
    parser.add_argument(
        "--output-dir", type=Path, required=True, help="folder to create (config.json + weights)"
    )
    parser.add_argument(
        "--trained-on", default=DEFAULT_TRAINED_ON, help="training corpora, stored in config.json"
    )
    args = parser.parse_args()

    import torch
    from safetensors.torch import save_file

    from sltk.embedding.signseek.model import (
        CONFIG_NAME,
        WEIGHTS_NAME,
        SignSeekConfig,
        SignSeekEncoder,
    )

    if not args.checkpoint.is_file():
        parser.error(f"checkpoint not found: {args.checkpoint}")

    source_sha256 = sha256_of(args.checkpoint)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    stored_cfg = ckpt.get("config", {})
    for key, expected in EXPECTED_CHECKPOINT_CONFIG.items():
        if key in stored_cfg and stored_cfg[key] != expected:
            parser.error(
                f"checkpoint config {key}={stored_cfg[key]!r}, but the ported encoder supports "
                f"only {expected!r}"
            )
    state = ckpt["model"] if "model" in ckpt else ckpt

    kept = {k: v for k, v in state.items() if not k.startswith(DROPPED_PREFIXES)}
    dropped = sorted(set(state) - set(kept))

    config = SignSeekConfig(trained_on=args.trained_on, source_sha256=source_sha256)
    reference = SignSeekEncoder(config).state_dict()
    missing = sorted(set(reference) - set(kept))
    unexpected = sorted(set(kept) - set(reference))
    if missing or unexpected:
        parser.error(f"key mismatch: missing={missing[:5]} unexpected={unexpected[:5]}")
    bad_shapes = [k for k in kept if tuple(kept[k].shape) != tuple(reference[k].shape)]
    if bad_shapes:
        parser.error(f"shape mismatch for: {bad_shapes[:5]}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / CONFIG_NAME).write_text(json.dumps(asdict(config), indent=2) + "\n")
    save_file(
        {k: v.contiguous() for k, v in kept.items()},
        str(args.output_dir / WEIGHTS_NAME),
        metadata={"format": "pt"},
    )

    # Round trip: a strict load must succeed.
    SignSeekEncoder.from_pretrained(args.output_dir)
    print(
        f"wrote {args.output_dir} ({len(kept)} tensors; dropped {len(dropped)}: {dropped}); "
        f"source sha256 {source_sha256}"
    )


if __name__ == "__main__":
    main()
