# Third-party notices

The toolkit's own code is released under the [PolyForm Noncommercial License 1.0.0](LICENSE).
That licence does **not** apply to the third-party code, models and data below, which keep
their own terms. Where a component is non-commercial or has other restrictions, those
restrictions apply to you as well.

## Code bundled in this repository

| Component | Where | Upstream licence |
|---|---|---|
| WiLoR | `vlt/extraction/wilor_deps/` | CC BY-NC-ND 4.0 ([rolpotamias/WiLoR](https://github.com/rolpotamias/WiLoR)). Modified copy; the upstream licence applies to this directory (see its `LICENSE` and `NOTICE.md`). |
| TEASER | `vlt/extraction/teaser_deps/` | No licence file upstream ([Pixel-Talk/TEASER](https://github.com/Pixel-Talk/TEASER)); the authors keep their rights. Modified copy; see `NOTICE.md`. |
| FLAME PyTorch layer | `vlt/extraction/teaser_deps/flame/`, `vlt/extraction/ehm_deps/flame/` | MIT ([soubhiksanyal/FLAME_PyTorch](https://github.com/soubhiksanyal/FLAME_PyTorch)); file headers also carry the Max-Planck-Gesellschaft (MPG) non-commercial notice |
| SMPL-X / ExPose code | `vlt/extraction/ehm_deps/smplx/` | MPG licence (non-commercial research; [smplx](https://github.com/vchoutas/smplx), [ExPose](https://github.com/vchoutas/expose)) |
| pytorch3d rotation code | `vlt/extraction/smplfx_deps/rotation_conversions.py` | BSD-style, Meta Platforms, Inc. |
| rtmlib | `vlt/extraction/rtmpose_deps/rtmlib/` | Apache-2.0 ([Tau-J/rtmlib](https://github.com/Tau-J/rtmlib)) |
| GaussianAvatars | `vlt/extraction/smplfx_deps/smpl_fx/teeth.py` | CC BY-NC-SA 4.0 ([GaussianAvatars](https://github.com/ShenhanQian/GaussianAvatars)). Modified; this file is under that licence (see `NOTICE.md` and `LICENSE_GaussianAvatars.md` in its directory). |
| EHM assembler | `vlt/extraction/ehm_deps/` | Adapted from EHM-Tracker and GUAVA ([Pixel-Talk/EHM-Tracker](https://github.com/Pixel-Talk/EHM-Tracker), [Pixel-Talk/GUAVA](https://github.com/Pixel-Talk/GUAVA)), Apache-2.0; its SMPL-X, FLAME and MANO submodules carry the MPG notices described above. |
| diffusers-derived attention code | `vlt/extraction/depth_anything_deps/.../motion_module/` | Apache-2.0 ([huggingface/diffusers](https://github.com/huggingface/diffusers)) |
| MMPose / RTMPose | `vlt/extraction/rtmpose_deps/` | Apache-2.0 ([open-mmlab/mmpose](https://github.com/open-mmlab/mmpose)) |
| DWPose / ControlNet annotator | `vlt/extraction/rtmpose_deps/` | Apache-2.0 ([IDEA-Research/DWPose](https://github.com/IDEA-Research/DWPose), [lllyasviel/ControlNet](https://github.com/lllyasviel/ControlNet)) |
| Video Depth Anything | `vlt/extraction/depth_anything_deps/` | Apache-2.0 (code); model checkpoints may differ |
| Hiera | `vlt/embedding/signrep_models/backbones/hiera*.py` | Apache-2.0 ([facebookresearch/hiera](https://github.com/facebookresearch/hiera)) |
| MAE-derived code | `vlt/embedding/signrep_models/backbones/` | CC BY-NC 4.0 ([facebookresearch/mae](https://github.com/facebookresearch/mae)) |
| SlowFast-derived code | `vlt/embedding/signrep_models/backbones/` | Apache-2.0 ([facebookresearch/SlowFast](https://github.com/facebookresearch/SlowFast)) |
| timm-derived code | `vlt/extraction/depth_anything_deps/`, backbones | Apache-2.0 ([huggingface/pytorch-image-models](https://github.com/huggingface/pytorch-image-models)) |
| SignSparK BT | `vlt/metrics/backtranslation/signspark_deps/` | Apache-2.0, Copyright 2026 Low Jian He ([JianHe0628/SignSparK_BT](https://github.com/JianHe0628/SignSparK_BT) @ `8dd7cdf`); derives from Sign Language Transformers and JoeyNMT (Apache-2.0) and OpenNMT-py (MIT). Modified inference-only subset; the upstream licence applies to this directory (see its `NOTICE.md`). |
| SOKE evaluation protocol | `vlt/metrics/dtw.py`, `dtw_pa.py`, `sign_production.py`, `body_adapters.py`, `face.py`, `reconstruction.py`, `backtranslation/slt.py` | Reproduces the evaluation of SOKE (Zuo et al., [2000ZRL/SOKE](https://github.com/2000ZRL/SOKE), upstream CC BY-NC-ND 4.0): metric definitions, joint index sets, render shape and dataset frame protocol, kept numerically identical. |
| SiCLIP evaluator (MaDiS / SEEL) | `vlt/metrics/siclip.py` | Re-implements the SiCLIP text-to-motion evaluator of MaDiS ([2000zrl/MaDiS](https://huggingface.co/2000zrl/MaDiS)) to load its released checkpoint; no MaDiS code or weights are included. Users download the weights under their own licence. |
| SignMatch | `vlt/embedding/signmatch/` | SignMatch Non-Commercial License (see `vlt/embedding/signmatch/LICENSE`) |
| Index Proposal Network ("ipn") | `vlt/indexing/` | Ported from an internal repository of the same research group |
| Sign segmenter ("segmenterv2") | `vlt/segmentation/` | Ported from an internal repository; method from He et al., FG 2025 |

SOKE: DTW-JPE, DTW-PA-JPE, the reconstruction errors, joint sets, render shape and frame protocol follow SOKE's evaluation code. The per-part MPJPE / ACCEL, DTWNORM / DTWGT, UBFIT and face columns are VLT extensions with no SOKE counterpart, and VLT's `MPVPE_all` does not reproduce a running-total bug in SOKE's.

## Licence texts

Several bundled files carry headers such as "licensed under the LICENSE file in the root directory
of this source tree". Those refer to the upstream project's licence, not to this repository's
[LICENSE](LICENSE). The standard texts are in [LICENSES/](LICENSES/): `Apache-2.0.txt`, `MIT.txt` and
`BSD-3-Clause.txt`. The MIT text carries the copyright line of FLAME_PyTorch (Soubhik Sanyal) and the BSD text that of the pytorch3d code (Meta Platforms, Inc.). Copyright in every other bundled file stays with the authors of the project linked in the table above; where a file header names a holder (for example Meta Platforms, Inc., OpenMMLab, ByteDance Ltd. or the Max-Planck-Gesellschaft) it is kept unchanged, and many files carry no header, so the upstream project is the authority. Licences that differ
(CC BY-NC-ND for WiLoR, CC BY-NC-SA for the GaussianAvatars-derived file, the SignMatch licence) sit
next to the code they cover.

## Dependencies installed separately (not bundled)

| Component | Used by | Licence | Note |
|---|---|---|---|
| Ultralytics (YOLO) | `wilor` and `nlf` extras; NLF and WiLoR person and hand detectors | **AGPL-3.0** ([ultralytics/ultralytics](https://github.com/ultralytics/ultralytics)) | Not shipped with this repository: the `wilor`, `nlf` and `all` extras install it, and it is imported only when the WiLoR and NLF extractors run. AGPL terms apply to your use of it; Ultralytics sells a separate commercial licence. |
| MediaPipe | `mediapipe`, `teaser` extras | Apache-2.0 |
| Uni-Sign | `vlt.metrics.backtranslation.unisign` (Uni-Sign BT) | No licence upstream ([ZechengLi19/Uni-Sign](https://github.com/ZechengLi19/Uni-Sign)); the authors keep their rights. Released weights CC BY-NC 4.0 | Not bundled: you clone it at `eed438b` (`VLT_UNISIGN_ROOT`). The fine-tuned BT checkpoints derive from its weights. |
| PyTorch, timm, h5py, numpy, scipy and others | core and extras | Permissive (BSD, MIT, Apache-2.0) | Standard; see each package. |

## Models and data you obtain yourself

These are not distributed with this repository. You must register with their authors and
accept their terms, and the toolkit never redistributes them.

| Model | Terms |
|---|---|
| SMPL-X | Non-commercial, [smpl-x.is.tue.mpg.de](https://smpl-x.is.tue.mpg.de/modellicense.html) |
| MANO | Non-commercial, [mano.is.tue.mpg.de](https://mano.is.tue.mpg.de/license.html) |
| FLAME | Non-commercial (FLAME 2023 and later also CC BY 4.0), [flame.is.tue.mpg.de](https://flame.is.tue.mpg.de) |

Model weights that the toolkit downloads are covered by their own upstream terms, which
may be more restrictive than this repository's licence. Datasets used to train or evaluate
models (for example BOBSL, How2Sign, WLASL, BSLCP, Phoenix-2014T) have their own licences
and access agreements.

## Sample data

`sample-data/example.mp4` is a short clip from the How2Sign dataset (Duarte et al., CVPR 2021,
<https://how2sign.github.io/>), included for demonstration under the dataset's non-commercial
terms. See `sample-data/README.md`.
