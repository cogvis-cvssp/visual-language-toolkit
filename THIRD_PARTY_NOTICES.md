# Third-party notices

The toolkit's own code is released under the [PolyForm Noncommercial License 1.0.0](LICENSE).
That licence does **not** apply to the third-party code, models and data below, which keep
their own terms. Where a component is non-commercial or has other restrictions, those
restrictions apply to you as well.

## Code bundled in this repository

| Component | Where | Upstream licence |
|---|---|---|
| WiLoR | `sltk/extraction/wilor_deps/` | CC BY-NC-ND 4.0 ([rolpotamias/WiLoR](https://github.com/rolpotamias/WiLoR)). Modified copy; the upstream licence applies to this directory (see its `LICENSE` and `NOTICE.md`). |
| TEASER | `sltk/extraction/teaser_deps/` | No licence file upstream ([Pixel-Talk/TEASER](https://github.com/Pixel-Talk/TEASER)); the authors keep their rights. Modified copy; see `NOTICE.md`. |
| FLAME PyTorch layer | `sltk/extraction/teaser_deps/flame/`, `sltk/extraction/ehm_deps/flame/` | MIT ([soubhiksanyal/FLAME_PyTorch](https://github.com/soubhiksanyal/FLAME_PyTorch)); file headers also carry the Max-Planck-Gesellschaft (MPG) non-commercial notice |
| SMPL-X / ExPose code | `sltk/extraction/ehm_deps/smplx/` | MPG licence (non-commercial research; [smplx](https://github.com/vchoutas/smplx), [ExPose](https://github.com/vchoutas/expose)) |
| pytorch3d rotation code | `sltk/extraction/smplfx_deps/rotation_conversions.py` | BSD-style, Meta Platforms, Inc. |
| MMPose / RTMPose | `sltk/extraction/rtmpose_deps/` | Apache-2.0 ([open-mmlab/mmpose](https://github.com/open-mmlab/mmpose)) |
| DWPose / ControlNet annotator | `sltk/extraction/rtmpose_deps/` | Apache-2.0 ([IDEA-Research/DWPose](https://github.com/IDEA-Research/DWPose), [lllyasviel/ControlNet](https://github.com/lllyasviel/ControlNet)) |
| Video Depth Anything | `sltk/extraction/depth_anything_deps/` | Apache-2.0 (code); model checkpoints may differ |
| DINOv2 layers | `sltk/extraction/depth_anything_deps/.../dinov2_layers/`, `sltk/embedding/` | Apache-2.0 ([facebookresearch/dinov2](https://github.com/facebookresearch/dinov2)) |
| Hiera | `sltk/embedding/signrep_models/backbones/hiera*.py` | Apache-2.0 ([facebookresearch/hiera](https://github.com/facebookresearch/hiera)) |
| MAE-derived code | `sltk/embedding/signrep_models/backbones/` | CC BY-NC 4.0 ([facebookresearch/mae](https://github.com/facebookresearch/mae)) |
| SlowFast-derived code | `sltk/embedding/signrep_models/backbones/` | Apache-2.0 ([facebookresearch/SlowFast](https://github.com/facebookresearch/SlowFast)) |
| timm-derived code | `sltk/extraction/depth_anything_deps/`, backbones | Apache-2.0 ([huggingface/pytorch-image-models](https://github.com/huggingface/pytorch-image-models)) |
| SignMatch | `sltk/embedding/signmatch/` | SignMatch Non-Commercial License (see `sltk/embedding/signmatch/LICENSE`) |
| Index Proposal Network ("ipn") | `sltk/indexing/` | Ported from an internal repository of the same research group |
| Sign segmenter ("segmenterv2") | `sltk/segmentation/` | Ported from an internal repository; method from He et al., FG 2025 |

## Dependencies installed separately (not bundled)

| Component | Used by | Licence | Note |
|---|---|---|---|
| Ultralytics (YOLO) | `wilor` extra; NLF and WiLoR person and hand detectors | **AGPL-3.0** ([ultralytics/ultralytics](https://github.com/ultralytics/ultralytics)) | Installed by you, not shipped with this repository, and imported only when those extractors run. AGPL terms apply to your use of it; Ultralytics sells a separate commercial licence. |
| MediaPipe | `mediapipe`, `teaser` extras | Apache-2.0 |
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
