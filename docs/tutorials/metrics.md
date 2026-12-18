# Evaluation Metrics

This tutorial shows how to evaluate sign language translation, production, and segmentation systems using VLT's metrics suite.

## Setup

```bash
# Lightweight text metrics (no model downloads)
pip install "visual-language-toolkit[metrics]"

# Pose metrics need only numpy/scipy (already installed with core)
```

Optional extras for neural/video metrics:

```bash
pip install "visual-language-toolkit[metrics-neural]"   # BLEURT, BERTScore
pip install "visual-language-toolkit[metrics-video]"    # SSIM, PSNR, FID
```

---

## Translation Evaluation

Evaluate sign-to-text translation output against reference translations.

### Quick Start

```python
from vlt.metrics import translation_metrics

predictions = ["the woman talks about her family", "he went to the store"]
references = ["the woman is talking about her family", "he went to the shop"]

# Default: BLEU-1 through BLEU-4 + ROUGE-L
results = translation_metrics(predictions, references)
for name, score in sorted(results.items()):
    print(f"  {name}: {score:.4f}")
```

### All Available Metrics

```python
results = translation_metrics(
    predictions, references,
    metrics=["bleu4", "rouge_l", "chrf", "ter", "meteor"],
)
```

| Key | Metric | Scale | Direction |
|-----|--------|-------|-----------|
| `bleu1`..`bleu4` | BLEU n-gram precision | 0-100 | Higher = better |
| `rouge_l` | ROUGE-L (LCS F1) | 0-1 | Higher = better |
| `chrf` | chrF++ (char+word n-grams) | 0-100 | Higher = better |
| `ter` | Translation Edit Rate | 0-100+ | Lower = better |
| `meteor` | METEOR (synonym matching) | 0-1 | Higher = better |
| `bleurt` | BLEURT (learned metric) | ~0-1 | Higher = better |
| `bertscore` | BERTScore (embedding sim.) | 0-1 | Higher = better |

### Loading From Files

```python
# Read prediction and reference files (one sentence per line)
with open("predictions.txt") as f:
    predictions = [line.strip() for line in f if line.strip()]
with open("references.txt") as f:
    references = [line.strip() for line in f if line.strip()]

results = translation_metrics(predictions, references, metrics=["bleu4", "chrf", "ter"])
```

### Which Metric Should I Use?

- **BLEU-4** for comparing with published SLT benchmarks
- **chrF++** when tokenization varies or for morphologically rich target languages
- **TER** for an intuitive edit-distance measure that complements BLEU
- **METEOR** when synonym/paraphrase matching matters
- **BERTScore** for best correlation with human judgments (requires GPU for speed)

### Back-Translation Scoring

Back-translation (BT) evaluates sign production by translating generated poses back to text.
`vlt.metrics.backtranslation` scores the sentences and compares two systems on the same clips:

```python
from vlt.metrics.backtranslation import bt_scores, paired_bootstrap, sentence_bleu_stats

scores = bt_scores(hyps_a, refs, "de")             # bleu1..4, chrf, rouge (coco ROUGE-L), all 0-100
stats_a = sentence_bleu_stats(hyps_a, refs, "de")  # per-clip BLEU-4 statistics
stats_b = sentence_bleu_stats(hyps_b, refs, "de")
result = paired_bootstrap([stats_a], [stats_b])    # ΔBLEU-4: delta, low, high (95% CI), p_value
```

| `protocol=` (pass the same one to all three) | BLEU tokens | Smoothing | BLEU as in |
|---|---|---|---|
| `DEFAULT_BLEU` | sacrebleu `13a` | exp | sacrebleu defaults, Uni-Sign |
| `SLT_BLEU` | whitespace | none | SignSparK BT, SOKE |

The protocol sets BLEU only. `rouge` is always coco ROUGE-L (β = 1.2), as SignSparK BT computes it;
Uni-Sign (the `rouge` package) and SOKE (β = P / R) compute ROUGE-L differently, about 4 points apart,
so compare `rouge` only with SignSparK BT's numbers. Chinese (`"zh"`) is scored per character. A side may hold several sets (seeds), which are averaged;
`macro_bootstrap` averages over languages.

---

## Production Evaluation (Pose)

Evaluate sign language generation systems that produce 3D pose sequences. For the SOKE (Zuo et al.)
evaluation protocol of SMPL-FX models (DTW-JPE, face errors) see
[Evaluating Sign Production](production_eval.md).

### Quick Start

```python
import numpy as np
from vlt.metrics import production_metrics

pred = np.load("predicted_poses.npy")   # (T, N, 3)
ref = np.load("reference_poses.npy")    # (T, N, 3)

# Default: mpjpe, pa_mpjpe, pck
results = production_metrics(pred, ref)
for name, score in results.items():
    print(f"  {name}: {score:.4f}")
```

### All Pose Metrics

```python
results = production_metrics(
    pred, ref,
    metrics=["mpjpe", "pa_mpjpe", "pck", "dtw_mje", "ape_mean"],
    pck_threshold=0.05,
)
```

| Key | Metric | Scale | Direction | Notes |
|-----|--------|-------|-----------|-------|
| `mpjpe` | Mean Per Joint Position Error | 0-inf | Lower = better | Standard 3D pose metric |
| `pa_mpjpe` | Procrustes-Aligned MPJPE | 0-inf | Lower = better | Rotation/scale invariant |
| `pck` | Percentage of Correct Keypoints | 0-1 | Higher = better | Threshold-based |
| `dtw_mje` | DTW Mean Joint Error | 0-inf | Lower = better | Handles different-length sequences |
| `ape_mean` | Average Position Error | 0-inf | Lower = better | Mean of per-frame errors |

### Individual Metrics

```python
from vlt.metrics import mpjpe, pa_mpjpe, pck, dtw_mje, ape, fgd

# Basic error
error = mpjpe(pred, ref)

# Rotation-invariant error
aligned_error = pa_mpjpe(pred, ref)

# Fraction of joints within threshold
accuracy = pck(pred, ref, threshold=0.1)

# Different-length sequences
error = dtw_mje(pred_80_frames, ref_100_frames)

# Per-frame errors (returns array of shape (T,))
frame_errors = ape(pred, ref)
worst_frame = frame_errors.argmax()

# Corpus-level distribution comparison
score = fgd(list_of_pred_sequences, list_of_ref_sequences)
```

### Joint Weights

Weight specific joints higher (e.g., fingertips over wrist):

```python
weights = np.ones(21)
weights[4::4] = 2.0  # fingertips at indices 4, 8, 12, 16, 20

error = mpjpe(pred, ref, joint_weights=weights)
accuracy = pck(pred, ref, threshold=0.05, joint_weights=weights)
```

### From PoseSequence Files

```python
from vlt.data.core import PoseSequence
from vlt.metrics import production_metrics

pred_seq = PoseSequence.load("predicted.h5")
ref_seq = PoseSequence.load("reference.h5")

results = production_metrics(pred_seq, ref_seq)
```

---

## Production Evaluation (Video)

For systems that render sign language video.

```python
from vlt.metrics import ssim, psnr, ssim_video, psnr_video, fid

# Single image pair
ssim_score = ssim(pred_image, ref_image)
psnr_score = psnr(pred_image, ref_image)

# Video (mean over frames)
ssim_score = ssim_video(pred_frames, ref_frames)
psnr_score = psnr_video(pred_frames, ref_frames)

# Corpus-level (directories of frame images)
fid_score = fid("generated_frames/", "reference_frames/", device="cuda")
```

---

## Segmentation Evaluation

Evaluate sign boundary detection.

```python
from vlt.data.core import Segment, SegmentList
from vlt.metrics import segmentation_metrics

predictions = SegmentList([
    Segment(0.0, 1.15, "HELLO"),
    Segment(1.55, 2.85, "HOW"),
])
references = SegmentList([
    Segment(0.0, 1.2, "HELLO"),
    Segment(1.5, 2.8, "HOW"),
])

results = segmentation_metrics(predictions, references, tolerance_sec=0.1)
print(f"Boundary F1: {results['boundary_f1']:.3f}")
print(f"Mean IoU:    {results['mean_iou']:.3f}")
```

For detailed analysis (per-class, confusion matrix):

```python
from vlt.metrics import comprehensive_segmentation_metrics

result = comprehensive_segmentation_metrics(predictions, references)
print(f"Label accuracy: {result.label_accuracy:.3f}")
print(f"Per-class F1: {result.per_class_f1}")
```

---

## CLI

All metrics are available from the command line:

```bash
# Translation
vlt evaluate preds.txt refs.txt --task translation
vlt evaluate preds.txt refs.txt --task translation -m bleu4 -m chrf -m ter

# Production
vlt evaluate pred.h5 ref.h5 --task production
vlt evaluate pred.h5 ref.h5 --task production -m mpjpe -m pck --pck-threshold 0.1

# Segmentation
vlt evaluate preds.eaf refs.eaf --task segmentation --tolerance 0.1

# Save results
vlt evaluate preds.txt refs.txt --task translation -o results.json
```

---

## Notebook

For an interactive walkthrough, see the [Evaluation Metrics notebook](https://github.com/cogvis-cvssp/visual-language-toolkit/blob/main/notebooks/04_evaluation_metrics.ipynb).
