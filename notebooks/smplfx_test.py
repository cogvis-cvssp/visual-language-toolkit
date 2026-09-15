import os
import sys
from pathlib import Path

sys.path.append("/home/ks0085/Documents/libraries/Sign-Language-Toolkit")  # add root dir to PYTHONPATH

os.environ.setdefault("SLTK_AUTO_DOWNLOAD", "1")     # weights fetch non-interactively (NB00)
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")    # headless offscreen GL for the mesh renderers

os.environ.setdefault("SLTK_WEIGHTS_DIR", "/home/ks0085/Documents/libraries/vltk")

import argparse

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="BSLCP", choices=["BSLCP", "Phoenix2014"], help="Dataset to use for the demo")
    return parser.parse_args()

args = parse_args()

NB_DIR = Path.cwd()
if NB_DIR.name != "notebooks" and (NB_DIR / "notebooks").exists():
    NB_DIR = NB_DIR / "notebooks"
OUTPUT_DIR = NB_DIR / "output"; OUTPUT_DIR.mkdir(exist_ok=True)

if args.dataset == "BSLCP":
    VIDEO = str(f"/home/ks0085/Documents/libraries/smplx_optimization/assets/data/BF3n.mov")

    # Canonical pose H5s from NB01 (schema_version 2). Guard real extraction so re-runs
    # are cheap; all four are committed under notebooks/output/.
    WILOR_H5  = Path(f"/home/ks0085/Documents/libraries/smplx_optimization/assets/data/BF3n_wilor.h5")
    NLF_H5    = Path(f"/home/ks0085/Documents/libraries/smplx_optimization/assets/data/BF3n_nlf.h5")
    TEASER_H5 = Path(f"/home/ks0085/Documents/libraries/smplx_optimization/assets/data/BF3n.h5")
    RTM_H5    = Path(f"/home/ks0085/Documents/libraries/smplx_optimization/assets/data/BF3n_rtm.h5")
    SMPLFX_H5 = OUTPUT_DIR / "example_smplfx.h5"


if args.dataset == "Phoenix2014":

    import random
    _id = random.choice(os.listdir("/media/ks0085/storage/ks0085/datasets/DGS/Phoenix2014/videos/dev"))
    _id = _id.replace(".mp4", "")

    VIDEO = str(f"/media/ks0085/storage/ks0085/datasets/DGS/Phoenix2014/videos/dev/{_id}.mp4")

    # Canonical pose H5s from NB01 (schema_version 2). Guard real extraction so re-runs
    # are cheap; all four are committed under notebooks/output/.
    WILOR_H5  = Path(f"/media/ks0085/storage/ks0085/datasets/DGS/Phoenix2014/wilor/dev/{_id}_wilor.h5")
    NLF_H5    = Path(f"/media/ks0085/storage/ks0085/datasets/DGS/Phoenix2014/smpl/dev/{_id}_nlf.h5")
    TEASER_H5 = Path(f"/media/ks0085/storage/ks0085/datasets/DGS/Phoenix2014/teaser/dev/{_id}_teaser.h5")
    RTM_H5    = Path(f"/media/ks0085/storage/ks0085/datasets/DGS/Phoenix2014/rtm/dev/{_id}_rtm.h5")
    SMPLFX_H5 = OUTPUT_DIR / f"example_smplfx_{args.dataset.lower()}.h5"


from sltk.visualization import has_mesh_deps
print("Input video        :", Path(VIDEO).name)
print("3-D mesh deps ok   :", has_mesh_deps(), "(pyrender + trimesh)")
print("RTM H5             :", RTM_H5.name, "| exists:", RTM_H5.exists())
print("SMPLFX H5          :", SMPLFX_H5.name, "| exists:", SMPLFX_H5.exists())
print("TEASER H5          :", TEASER_H5.name, "| exists:", TEASER_H5.exists())
print("WILOR H5           :", WILOR_H5.name, "| exists:", WILOR_H5.exists())

# (Re)extract only what is missing — inference is the cost, the overlay is not.
from sltk.extraction import (
    MediaPipeExtractor, MediaPipeConfig,
    WiLoRExtractor, WiLoRConfig,
    NLFExtractor, NLFConfig,
    TeaserExtractor, TeaserConfig,
    EHMExtractor, EHMConfig,
    SMPLFXFitter, SMPLFXFittingConfig,
    RTMPoseExtractor, RTMPoseConfig,
)

# if not MP_H5.exists():
#     with MediaPipeExtractor(MediaPipeConfig(enable_hands=True)) as ext:
#         ext.extract_from_video(VIDEO, output_path=str(MP_H5))
if not WILOR_H5.exists():
    with WiLoRExtractor(WiLoRConfig()) as ext:
        ext.extract_from_video(VIDEO, output_path=str(WILOR_H5))
if not NLF_H5.exists():
    with NLFExtractor(NLFConfig()) as ext:
        ext.extract_from_video(VIDEO, output_path=str(NLF_H5))
if not TEASER_H5.exists():
    with TeaserExtractor(TeaserConfig()) as ext:
        ext.extract_from_video(VIDEO, output_path=str(TEASER_H5))
if not RTM_H5.exists():
    with RTMPoseExtractor(RTMPoseConfig(filter=True)) as ext:
        ext.load_model()
        ext.extract_from_video(VIDEO, output_path=str(RTM_H5))

# if not SMPLFX_H5.exists():  # always re-fit for demo
with SMPLFXFitter(SMPLFXFittingConfig(
        mesh_intersection_every_k=1,
        max_iters=200,
    )) as ext:
    ext.fit(
        teaser_h5=str(TEASER_H5),
        rtm_h5=str(RTM_H5),
        nlf_h5=str(NLF_H5),
        wilor_h5=str(WILOR_H5),
        output_path=str(SMPLFX_H5)  
    )


print("poses present:", {p.name: p.exists() for p in (WILOR_H5, NLF_H5, TEASER_H5, RTM_H5, SMPLFX_H5)})


from sltk.visualization import generate_overlay_video

SMPLFX_VIDEO = OUTPUT_DIR / f"example_smplfx_mesh_{args.dataset.lower()}.mp4"

if SMPLFX_H5.exists():
    def on_progress(current: int, total: int) -> None:
        if current == 1 or current % 20 == 0 or current == total:
            print(f"  smplfx overlay {current}/{total}", end="\r")

    out = generate_overlay_video(
        video_path=VIDEO,
        h5_path=SMPLFX_H5,
        output_path=SMPLFX_VIDEO,
        viz_type="smplfx",          # mesh when mesh-viz deps are present, else 2-D joints
        progress_callback=on_progress,
    )
    print()
    print(f"Written: {out.name}  ({out.stat().st_size // 1024} KiB)")
else:
    print("Skipped: run SMPLFXFitter (NB01) to produce", SMPLFX_H5.name + ".")
