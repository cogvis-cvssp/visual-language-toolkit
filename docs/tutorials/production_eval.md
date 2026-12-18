# Evaluating Sign Production

Motion and face metrics of the SOKE (Zuo et al.) evaluation protocol for SMPL-FX sign production,
giving the same numbers as the original evaluation code.

| Family | Module | Input | Needs |
|---|---|---|---|
| DTW-JPE, DTW-PA-JPE, MPJPE, ACCEL | `vlt.metrics.dtw`, `vlt.metrics.sign_production` | joints (T, J, 3) | numpy (PA columns: torch) |
| The same, from poses | `vlt.metrics.body_adapters.evaluate_clip`, `vlt evaluate-production` | SMPL-FX fits or (T, 184) features | `production-eval` extra, SMPL-X model |
| Face (FACEVPE, face DTW, VPE_all) | `vlt.metrics.face` | (T, 184) features | `production-eval` extra, SMPL-X and FLAME models |
| Reconstruction (J14 / hands / vertices) | `vlt.metrics.reconstruction` | equal-length pairs of posed joints and vertices | `production-eval` extra, SMPL-X model |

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
cols = evaluate_clip(gen, ref, fps=25.0, dataset="how2sign", face=True)   # SOKE paper protocol + face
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
true native `fps` for array inputs (H5 fits carry theirs).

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

## Tests

Default tier: `test_soke_motion.py`, `test_smplfx_features.py`, `test_evaluate_production_cli.py`.
`gpu`: `tests/gpu/test_soke_motion_pa.py` (torch). `gpu` + `integration`: `tests/gpu/test_soke_posed.py`
(SMPL-X and FLAME files). Inputs are seeded (`tests/_soke_synthetic.py`); expected values are written by
`scripts/make_soke_{motion,posed}_reference.py` (`--check` compares). The `real` integration tests
compare with SOKE's outputs on real clips kept outside the repository (`tests/_soke_reference.py`).
