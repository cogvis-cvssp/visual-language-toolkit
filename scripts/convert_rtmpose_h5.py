#!/usr/bin/env python3
"""Convert BOBSL-style RTMPose H5s into the schema readRTMDetections expects.

Source schema (per file in e.g. /vol/research/SignFeaturePool/features2/bobsl/rtmpose_h5s/):
    attrs:     T (int), fps (int)
    keypoints  (T, 133, 2)  float32, normalized to [0, 1]
    scores     (T, 133)     float32
    mask       (T,)         bool   (True = valid frame)

Target schema (filtered mode, single person -- see readRTMDetections):
    attrs:     resolution (H, W), filter=True, video_path, fps, num_frames
    keypoints  (T, 133, 3)  float32, pixel coords with confidence in channel 3

Keypoints are denormalized by the video resolution; confidence for frames whose
mask is False is zeroed so they carry no weight downstream.
"""
import argparse
import subprocess
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import h5py
import numpy as np


def probe_resolution(video_path):
    """Return (H, W) from a video via ffprobe, or None if unavailable."""
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=width,height", "-of", "csv=p=0", str(video_path)],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
        w, h = (int(x) for x in out.split(","))
        return (h, w)
    except Exception:
        return None


def convert_one(src, dst, default_res, video_dir, overwrite):
    src, dst = Path(src), Path(dst)
    if dst.exists() and not overwrite:
        return src.name, "skipped (exists)"

    stem = src.stem
    video_path = ""
    res = default_res
    if video_dir is not None:
        vp = Path(video_dir) / f"{stem}.mp4"
        if vp.exists():
            video_path = str(vp)
            probed = probe_resolution(vp)
            if probed is not None:
                res = probed
    if res is None:
        return src.name, "ERROR: no resolution (pass --resolution or --video_dir)"
    res_h, res_w = res

    with h5py.File(src, "r") as hf:
        kp = hf["keypoints"][:].astype(np.float32)      # (T, 133, 2) normalized
        scores = hf["scores"][:].astype(np.float32)     # (T, 133)
        mask = hf["mask"][:].astype(bool)               # (T,)
        fps = int(hf.attrs.get("fps", 25))
        T = int(hf.attrs.get("T", kp.shape[0]))

    if kp.ndim == 4 and kp.shape[1] == 1:               # (T, 1, 133, 2) -> (T, 133, 2)
        kp = kp[:, 0]
        scores = scores[:, 0] if scores.ndim == 3 else scores

    kp[..., 0] *= res_w
    kp[..., 1] *= res_h
    conf = scores.copy()
    conf[~mask] = 0.0                                    # invalid frames carry no weight
    kp3 = np.concatenate([kp, conf[..., None]], axis=-1).astype(np.float32)  # (T, 133, 3)

    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".h5.tmp")
    with h5py.File(tmp, "w") as hf:
        hf.attrs["resolution"] = np.array([res_h, res_w], dtype=np.int64)
        hf.attrs["filter"] = True
        hf.attrs["video_path"] = video_path
        hf.attrs["fps"] = fps
        hf.attrs["num_frames"] = T
        hf.create_dataset("keypoints", data=kp3, compression="gzip", compression_opts=4)
    tmp.replace(dst)
    return src.name, "ok"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src_dir", required=True, help="Directory of source RTMPose H5s")
    ap.add_argument("--dst_dir", required=True, help="Output directory for converted H5s")
    ap.add_argument("--video_dir", default=None,
                    help="Optional video dir; per-file resolution read via ffprobe and video_path recorded")
    ap.add_argument("--resolution", type=int, nargs=2, metavar=("H", "W"), default=None,
                    help="Fallback resolution when a video is unavailable, e.g. --resolution 444 444")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    src_files = sorted(Path(args.src_dir).glob("*.h5"))
    print(f"Found {len(src_files)} source files")
    default_res = tuple(args.resolution) if args.resolution else None

    ok = skipped = failed = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {
            ex.submit(convert_one, f, Path(args.dst_dir) / f.name,
                      default_res, args.video_dir, args.overwrite): f
            for f in src_files
        }
        for fut in as_completed(futs):
            name, status = fut.result()
            if status == "ok":
                ok += 1
            elif status.startswith("skipped"):
                skipped += 1
            else:
                failed += 1
                print(f"  {name}: {status}")
            if (ok + skipped + failed) % 100 == 0:
                print(f"  progress: ok={ok} skipped={skipped} failed={failed}")

    print(f"Done. ok={ok} skipped={skipped} failed={failed}")


if __name__ == "__main__":
    main()
