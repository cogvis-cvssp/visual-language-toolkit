# Evaluating Sign Production

Motion, face and back-translation metrics of the SOKE (Zuo et al.) evaluation protocol for SMPL-FX sign production,
giving the same numbers as the original evaluation code.

| Family | Module | Input | Needs |
|---|---|---|---|
| DTW-JPE, DTW-PA-JPE, MPJPE, ACCEL | `vlt.metrics.dtw`, `vlt.metrics.sign_production` | joints (T, J, 3) | numpy (PA columns: torch) |
| The same, from poses | `vlt.metrics.body_adapters.evaluate_clip`, `vlt evaluate-production` | SMPL-FX fits or (T, 184) features | `production-eval` extra, SMPL-X model |
| Face (FACEVPE, face DTW, VPE_all) | `vlt.metrics.face` | (T, 184) features | `production-eval` extra, SMPL-X and FLAME models |
| Reconstruction (J14 / hands / vertices) | `vlt.metrics.reconstruction` | equal-length pairs of posed joints and vertices | `production-eval` extra, SMPL-X model |
| SLT back-translation (SignSparK BT) | `vlt.metrics.backtranslation.slt` | (T, 184) features | `production-eval` extra, public SignSparK BT weights |
| Uni-Sign back-translation | `vlt.metrics.backtranslation.unisign` | (T, 184) features | `production-eval` extra, SMPL-X and FLAME models, a Uni-Sign clone, checkpoints and a kit |
| BT text scores, paired bootstrap | `vlt.metrics.backtranslation` | sentences | `metrics` extra ([Back-Translation Scoring](metrics.md#back-translation-scoring)) |
| SiCLIP text-to-motion retrieval (R@1 / R@5 / R@10) | `vlt.metrics.siclip` | (T, 184) features and texts | `production-eval` extra, MaDiS SiCLIP weights, SMPL-X model |

## Install

```bash
pip install "visual-language-toolkit[production-eval]"
vlt download-weights smplx flame   # free registration at smpl-x.is.tue.mpg.de and flame.is.tue.mpg.de
```

Model files come from `model_dir=` / `smplfx_assets=` (CLI `--smplx-dir`, `--smplfx-assets`), then
`VLT_SMPLX_DIR` / `VLT_SMPLFX_ASSETS`, then the weights cache. Reconstruction also reads
`SMPLX_to_J14.pkl`, downloaded with the NLF weights ([Installation](../getting-started/installation.md)).

## Inputs

VLT SMPL-FX fits (`*_smplfx.h5`) or the (T, 184) axis-angle features of SOKE-style models
(`vlt.metrics.smplfx_features.FEATURE_SLICES`):

| Slice | Content |
|---|---|
| `0:30` | SMPL-X body joints 11..20 (neck, collars, head, shoulders, elbows, wrists) |
| `30:75`, `75:120` | left, right hand (MANO, flat hand mean) |
| `120:123`, `123:173`, `173:175` | jaw, 50 FLAME expression coefficients, FLAME eyelids |
| `175:184` | SMPL-X spine joints 2, 5, 8 |

Posing (`vlt.metrics.body_adapters.features_to_joints`) follows SOKE: neutral SMPL-X, fixed render
betas, zero root, spine and expression. The spine slice is read but never posed (SOKE drops it with the
lower body). Zero the other slices your model does not predict (often eyelids) on both sides, and say so
with your numbers.

## Motion errors

```python
from vlt.metrics.body_adapters import evaluate_clip  # CLI: vlt evaluate-production gen/ ref/
from vlt.metrics.sign_production import score_clip

cols = evaluate_clip("generated_smplfx.h5", "reference_smplfx.h5")        # or (T, 184) arrays + fps=
cols = evaluate_clip(gen, ref, fps=25.0, ref_fps=30.0, dataset="how2sign", face=True)   # SOKE paper protocol + face
cols = score_clip({"body_rst": ..., "body_ref": ..., "lhand_rst": ...})   # joints, metres: no posing
```

`evaluate_clip` resamples both sides to `target_fps` (25), unless `dataset=` is given, poses them and
returns the `score_clip` columns per part (`body`, `lhand`, `rhand`, `hands` = their mean):

| Column | What | Units |
|---|---|---|
| `DTW_JPE_<part>` | DTW path sum of mean joint errors, every frame centred on joint 0 of the full skeleton | m |
| `DTWNORM_<part>`, `DTWGT_<part>` | the same per path step / per GT frame | m |
| `DTW_PAJPE_<part>` | DTW-PA-JPE: per-frame-pair Procrustes on **all** joints, scored on the part (SOKE's code) | m |
| `DTW_PAJPE_UBFIT_body` | Procrustes on the 12 upper-body joints only: SOKE's published body PA | m |
| `MPJPE_<part>`, `ACCEL_<part>` | per-frame error on the overlapping prefix; ⚠ body root-aligned at the neck (parity) | mm |
| `MPJPE_GT_<part>`, `ACCEL_GT_<part>` | the same after padding the output to the GT length | mm |
| `DTW_JPE_all` (`score_clip(..., all_points_dtw=True)` only) | MaDiS "All": pelvis-centred DTW over upper body, hands and 51 face landmarks | m |

SOKE names `DTW_JPE_<part>` `DTW_MPJPE_PA_<part>` though it is not Procrustes-aligned (`--soke-names`,
`SOKE_COLUMN_NAMES`). Set numbers are per-clip means. `dataset=` (`--dataset`) applies SOKE's frame protocol
to the joint columns at each side's native rate, with no resampling: How2Sign above 24 fps is subsampled once
to 24 fps, CSL and Phoenix keep every frame, GT 40..400 frames in multiples of 4, output up to 400. Pass the
true native rates of array inputs: `fps`, and `ref_fps` (`--ref-fps`) when the reference differs, e.g. 25 fps
output against a 30 fps How2Sign reference (H5 fits carry theirs). The CLI applies one rate to every `.npy`
file of a side; How2Sign rates differ per clip, so use H5 fits or one `evaluate_clip` call per clip.

!!! warning "Same name, different metric"
    `dtw_mje` and `pa_mpjpe` in `vlt.metrics.production` are not the SOKE metrics: `dtw_mje` is a
    banded, uncentred DTW averaged per path step; `pa_mpjpe` scales by the norm ratio, not Umeyama's
    scale. "MPJPE body" also means three things: `MPJPE_body` here (upper body, neck-aligned),
    `MPJPE_body` in `vlt.metrics.reconstruction` (LSP-14 with legs, pelvis-aligned, per frame) and
    `mpjpe` (no alignment).

## Face and reconstruction

`vlt.metrics.face.score_face(generated_184, reference_184)` gives `FACEVPE_{all,mouth,brows,eyes}`,
`DTWNORM_FACE`, `DTWGT_FACE` and `VPE_all` (mm): the SMPL-FX head posed with the body at rest, every
frame scored. `vlt.metrics.reconstruction.score_reconstruction` takes equal-length pairs of
`features_to_joints` outputs and averages SOKE's `MRMetrics` over frames.

## Back-translation (SLT BT)

The public SignSparK BT models (`How2Sign`, `CSL-Daily`, `PHOENIX-2014T`) translate generated and
reference poses to text; both are scored against the reference sentences with `SLT_BLEU`.

```bash
# hf needs huggingface_hub >= 0.34
hf download LionelLow/SignSparK_BT --local-dir bt_models
```

```python
from vlt.metrics.backtranslation.slt import SLTBackTranslator, evaluate_slt

translator = SLTBackTranslator("bt_models/How2Sign")
# clip id -> (T, 184) features (generated at 25 fps, reference at the native rate), sentence, fps
scores, clips = evaluate_slt(translator, generated, reference, texts, native_fps=fps)
```

| Output | Meaning |
|---|---|
| `bleu1..4`, `chrf`, `rouge` + `_rst` / `_ref` | generated poses / reference poses (the ceiling), 0-100 |
| `bleu4_norm` | BLEU-4 `_rst` / `_ref`; SOKE's `BT_BLEU4_norm` is its mean over languages |
| `fid` | Fréchet distance of the mean-pooled encoder features |
| `clips[id]` | `reference` sentence, `rst` and `ref` back-translations |

Pass `native_fps` for How2Sign only: SOKE resamples its clips back to their native rate.

!!! warning "How2Sign reference scores"
    Some How2Sign 6D exports hold rotations that are not orthonormal. To compare `_ref` with a run
    that used them, pass the same (T, >= 240) 6D arrays as `reference`.

## SiCLIP retrieval

SiCLIP is the text-to-motion evaluator of MaDiS / SEEL, re-implemented here. Its weights are not
redistributed; download them from [2000zrl/MaDiS](https://huggingface.co/2000zrl/MaDiS) (licence on
that page):

```bash
hf download 2000zrl/MaDiS siclip.ckpt mean.pt std.pt Qwen3-0.6B-Base-en-zh-de.zip --local-dir siclip
unzip siclip/Qwen3-0.6B-Base-en-zh-de.zip -d siclip && export VLT_SICLIP_ROOT=$PWD/siclip
```

```python
from vlt.metrics import siclip

stats, hand_mean = siclip.load_stats(), siclip.smplx_hand_mean()
raw = [siclip.features_to_soke133(f, hand_mean) for f in features_184]  # How2Sign: then resample_to_24fps
motions = [siclip.prepare_motion(m, *stats) for m in raw]
similarities = siclip.batch_similarities(siclip.build_model(device="cuda"), texts, motions)
siclip.retrieval_recalls(siclip.retrieval_ranks(similarities))  # {"R@1": ..., "R@5": ..., "R@10": ...} in %
```

Report it beside a ground-truth row from the same clips in the same order, because the release's
protocol (kept here) makes scores depend on the batch:

- batches of 45 in dataset order; the smaller last batch is slightly easier;
- each candidate pose is averaged over the clip length of the querying text, not its own.

## Back-translation (Uni-Sign BT)

Uni-Sign BT poses the generated features with each test clip's body and face shape, projects
COCO-WholeBody keypoints through the dataset's typical camera, weights them with a typical detector
confidence profile and translates them with a pose-only Uni-Sign model fine-tuned per language.

| Needs | Where from |
|---|---|
| Uni-Sign code | clone [Uni-Sign](https://github.com/ZechengLi19/Uni-Sign) at `eed438b`, install its requirements, put mT5-base in `pretrained_weight/mt5-base`; pass `unisign_root` or set `VLT_UNISIGN_ROOT`. It has no licence, so VLT does not ship it |
| Fine-tuned checkpoints and kit base per language (`unisign_bt.pth`, `view.json` camera, `profile.json` confidence, `shape.json` mean shape) | not publicly available: contact the authors for access, then `hf auth login` and `hf download as03095/vlt-unisign-bt --local-dir unisign_bt`; derived from Uni-Sign, CC BY-NC 4.0 |
| FLAME landmarks | `flame/landmark_embedding.npy` (`vlt download-weights flame`) or `flame/landmark_embedding_with_eyes.npy` in the SMPL-FX assets |

Kit base JSON: `view.json` holds `orient` (3,) axis-angle, `transl` (3,), `K` (3, 3), `RT` (3, 4) and
`image_size` (2,) in pixels; `profile.json` is (133,); `shape.json` holds `betas` (10,) and `face_shape` (300,).

```python
from vlt.metrics.backtranslation.unisign import (
    UniSignBackTranslator, back_translate, build_kit, load_kit, score_back_translations)

translator = UniSignBackTranslator("unisign_bt/dgs/unisign_bt.pth", "dgs")  # first: see below
kit = build_kit("dgs", texts, native_fps, "unisign_bt/dgs", "kit", fits_dir="fits/")  # later: load_kit("dgs", "kit")
results = back_translate(poses, kit, translator)   # poses: {test id: (T, 184) at 25 fps}, sorted by id
scores = score_back_translations(results, "dgs")   # bleu1..4, chrf, rouge with DEFAULT_BLEU
```

- `fits_dir` (VLT `*_smplfx.h5` fits of the test clips) gives each clip its own shape, the protocol
  of stored runs. Without it every clip takes the dataset mean shape, which gives slightly different
  numbers: say which one you used.
- Uni-Sign's top-level modules are named `config`, `datasets`, `models` and `utils`: build the
  translator before anything imports modules of those names (e.g. Hugging Face `datasets`), or in a
  fresh process.
- Batch composition changes bf16 results slightly: pass clips sorted by id to reproduce stored runs.
- The `transformers` version changes the translations: between 4.46.3 and 4.51.3, 5% (dgs) to 25% (asl) of
  them differ and BLEU-1 moves by up to 0.6. Score every system you compare with one version, and report it
  (Uni-Sign pins 4.40.0, the `production-eval` extra needs 4.51 or later).

## Tests

Default tier: `test_soke_motion.py`, `test_smplfx_features.py`, `test_evaluate_production_cli.py`.
`gpu`: `tests/gpu/test_soke_motion_pa.py` (torch). `gpu` + `integration`: `tests/gpu/test_soke_posed.py`
(SMPL-X and FLAME files). Inputs are seeded (`tests/_soke_synthetic.py`); expected values are written by
`scripts/make_soke_{motion,posed}_reference.py` (`--check` compares). The `real` integration tests
compare with SOKE's outputs on real clips kept outside the repository (`tests/_soke_reference.py`).

Back-translation: `test_backtranslation_scoring.py` (default), `tests/gpu/test_slt_bt_helpers.py` (`gpu`),
`tests/integration/test_slt_bt.py -k public` (`gpu` + `integration`, public weights in
`VLT_TEST_SLT_BT_MODELS`). Expected values come from public references: `scripts/make_bt_scoring_reference.py`
(sacrebleu, pycocoevalcap) and `scripts/make_slt_bt_reference.py` (upstream SignSparK BT).

SiCLIP: `test_siclip_helpers.py` (default) and `tests/integration/test_siclip.py -k synthetic` (`gpu` +
`integration`, needs `VLT_SICLIP_ROOT`; `scripts/make_siclip_reference.py`).

Uni-Sign: `test_unisign_bt_helpers.py` (default), `tests/integration/test_unisign_bt.py` (internal parity with a
stored run: `VLT_UNISIGN_ROOT`, `VLT_TEST_EVAL_BT_ROOT`).
