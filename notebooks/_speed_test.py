import os, sys, time, logging
from pathlib import Path

sys.path.append("/home/ks0085/Documents/libraries/Sign-Language-Toolkit")
os.environ.setdefault("SLTK_SMPLFX_MODEL", "/mnt/fast/nobackup/scratch4weeks/provv/smplfx_assets")

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

import torch
from sltk.extraction import SMPLFXFitter, SMPLFXFittingConfig

base = "/home/ks0085/Documents/libraries/smplx_optimization/assets/data"
OUT = Path("/home/ks0085/Documents/libraries/Sign-Language-Toolkit/notebooks/output")
OUT.mkdir(exist_ok=True)

cfg = SMPLFXFittingConfig()  # ALL DEFAULTS
print("=== CONFIG (all defaults) ===")
for k, v in cfg.__dict__.items():
    print(f"  {k} = {v}")

t0 = time.perf_counter()
with SMPLFXFitter(cfg) as ext:
    t_init = time.perf_counter()
    res = ext.fit(
        teaser_h5=f"{base}/BF3n.h5",
        rtm_h5=f"{base}/BF3n_rtm.h5",
        nlf_h5=f"{base}/BF3n_nlf.h5",
        wilor_h5=f"{base}/BF3n_wilor.h5",
        output_path=str(OUT / "example_smplfx_speed.h5"),
    )
if torch.cuda.is_available():
    torch.cuda.synchronize()
t1 = time.perf_counter()

n = res.num_frames
total = t1 - t0
print("\n=== SPEED (all defaults) ===")
print(f"num_frames       : {n}")
print(f"fitter init      : {t_init - t0:.2f} s")
print(f"fit() total      : {t1 - t_init:.2f} s")
print(f"wall total       : {total:.2f} s")
print(f"per-frame        : {1000*(t1 - t_init)/max(n,1):.1f} ms/frame")
print(f"realtime factor  : {(n/25.0)/(t1 - t_init):.2f}x  (assuming 25 fps source)")
