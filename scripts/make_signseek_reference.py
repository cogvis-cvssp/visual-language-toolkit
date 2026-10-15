"""Generate the SignSeek parity fixture used by the SLTK SignSeek tests.

Runs the **original** SignSeek code (not the SLTK port) on a few synthetic pose
clips and stores the raw inputs, the original preprocessing output and the original
encoder's fp32 / CPU / batch-1 embeddings in ``tests/fixtures/signseek_reference.npz``.
The tests then check, against these numbers, that the port

* preprocesses raw keypoints to the same arrays (torch-free test), and
* embeds them to the same vectors (torch test; needs the converted weights).

Both original preprocessors (``datasets.S2T_Dataset_rtm`` and
``run_dir_retrieval.DirPoseDataset``) are run and asserted equal.

Usage, with the environment that runs SignSeek (torch, pandas, h5py, cv2)::

    PYTHONPATH=<SignSeek checkout> python scripts/make_signseek_reference.py \\
        --signseek-src <SignSeek checkout> --checkpoint signseek_agcn_rtm.pth

Keys, per clip ``clipNN``: ``raw_kp (T,133,2)``, ``raw_score (T,133)``,
``in_body`` / ``in_left`` / ``in_right`` / ``in_face_all`` (original preprocessing
output, float32) and ``emb_fp32 (128,)`` (L2-normalised). ``meta_*`` entries record
how the fixture was made.
"""

from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

OUT_PATH = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "signseek_reference.npz"
SEED = 0
LENGTHS = [1, 7, 40, 97, 256]  # all <= 256, so the original does no random frame sampling


def synthetic_clips() -> list[tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(SEED)
    clips = []
    for T in LENGTHS:
        base = rng.uniform(100, 400, size=(1, 133, 2))
        kp = (base + np.cumsum(rng.normal(0, 2, size=(T, 133, 2)), 0)).astype(np.float32)
        sc = rng.uniform(0, 1.2, size=(T, 133)).astype(np.float32)  # >1 exercises clipping
        clips.append((kp, sc))

    # Degenerate: no confident body joint at all (< 4 valid points) -> all-zero input.
    kp = rng.uniform(100, 400, size=(9, 133, 2)).astype(np.float32)
    sc = rng.uniform(0.35, 1.0, size=(9, 133)).astype(np.float32)
    sc[:, [0] + list(range(3, 11))] = 0.1
    clips.append((kp, sc))

    # Sparse: only a handful of confident joints, so the clip bbox is tiny and hands
    # and face (divided by the same scale) saturate at +-1.
    kp = rng.uniform(100, 400, size=(15, 133, 2)).astype(np.float32)
    sc = np.full((15, 133), 0.1, dtype=np.float32)
    sc[:, [0, 5, 6, 9, 10]] = 0.9
    sc[:, 91:112] = 0.8
    clips.append((kp, sc))
    return clips


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--signseek-src", type=Path, required=True, help="SignSeek checkout (original code)."
    )
    parser.add_argument(
        "--checkpoint", type=Path, required=True, help="signseek_agcn_rtm.pth (original)."
    )
    parser.add_argument("--out", type=Path, default=OUT_PATH, help="Output .npz.")
    args = parser.parse_args()
    if not (args.signseek_src / "models" / "net" / "encoder.py").exists():
        parser.error(f"no SignSeek checkout at {args.signseek_src}")
    if not args.checkpoint.is_file():
        parser.error(f"checkpoint not found: {args.checkpoint}")
    sys.path.insert(0, str(args.signseek_src.resolve()))

    import datasets as ds_mod  # original SignSeek
    import h5py
    import pandas as pd
    import torch
    import torch.nn.functional as F
    from models.net.encoder import build_encoder, load_encoder
    from run_dir_retrieval import DirPoseDataset

    sha = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    try:
        commit = subprocess.run(
            ["git", "-C", str(args.signseek_src), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = "unknown"

    clips = synthetic_clips()
    names = [f"clip{i:02d}" for i in range(len(clips))]
    save: dict[str, np.ndarray] = {}

    with tempfile.TemporaryDirectory() as tmp:
        h5_dir = Path(tmp) / "h5"
        h5_dir.mkdir()
        for name, (kp, sc) in zip(names, clips):
            with h5py.File(h5_dir / f"{name}.h5", "w") as hf:
                hf.attrs["num_frames"] = kp.shape[0]
                hf.create_dataset("keypoints", data=kp)
                hf.create_dataset("keypoint_scores", data=sc)
        csv = Path(tmp) / "fixture.csv"
        pd.DataFrame({"video_id": names, "label": list(range(len(names)))}).to_csv(csv, index=False)

        ds_dir = DirPoseDataset(str(h5_dir))  # sorted rglob order == names order
        ds_s2t = ds_mod.S2T_Dataset_rtm(str(csv), "test", str(h5_dir), max_frames=256, num_views=1)
        enc = load_encoder(build_encoder("agcn", "rtm", 128), str(args.checkpoint)).eval()

        with torch.no_grad():
            for i, (name, (kp, sc)) in enumerate(zip(names, clips)):
                a, _ = ds_dir[i]
                b, _ = ds_s2t[i]
                for part in a:
                    assert torch.equal(a[part], b[part]), (name, part)
                data = {part: a[part][None] for part in a}
                mask = torch.ones(1, a["body"].shape[0], dtype=torch.bool)
                emb = F.normalize(enc(data, mask), dim=1)[0].numpy()
                for part in a:
                    save[f"{name}/in_{part}"] = a[part].numpy().astype(np.float32)
                save[f"{name}/emb_fp32"] = emb.astype(np.float32)
                save[f"{name}/raw_kp"] = kp
                save[f"{name}/raw_score"] = sc

    save["meta_torch_version"] = np.array(torch.__version__)
    save["meta_checkpoint_sha256"] = np.array(sha)
    save["meta_signseek_commit"] = np.array(commit)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **save)
    print(f"wrote {args.out} ({args.out.stat().st_size / 1e6:.2f} MB); preprocessors agree")
    for n in names:
        print(n, save[f"{n}/in_body"].shape, save[f"{n}/emb_fp32"][:3])


if __name__ == "__main__":
    main()
