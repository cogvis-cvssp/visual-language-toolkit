# VLT Bundled Model Weights

This directory contains (or links to) model weights used by VLT extractors.

## Weight Files

| File | Model | Size | Description |
|------|-------|------|-------------|
| `wilor/wilor_final.ckpt` | WiLoR | ~2.5 GB | Hand pose estimation model (MANO parameters) |
| `wilor/detector.pt` | YOLO Hand | ~51 MB | Hand detection model for WiLoR |
| `wilor/model_config.yaml` | WiLoR Config | ~2 KB | Model configuration |
| `nlf/yolov8x.pt` | YOLOv8x | ~131 MB | Body detection model for NLF |
| `segmenter/segmentor_v2.ckpt` | Sign segmenter | ~180 MB | Sign boundary detection model |
| `signmatch/signmatch_rgb_v1.pt` | SignMatch | ~250 MB | Dictionary-to-video sign matching (non-commercial) |

## Environment Variable Overrides

You can override bundled weights using environment variables:

```bash
export VLT_WILOR_CHECKPOINT=/custom/path/to/wilor.ckpt
export VLT_WILOR_DETECTOR=/custom/path/to/detector.pt
export VLT_NLF_DETECTOR=/custom/path/to/yolov8x.pt
export VLT_SEGMENTER_CHECKPOINT=/custom/path/to/segmentor.ckpt
export VLT_SIGNMATCH_CHECKPOINT=/custom/path/to/signmatch_rgb_v1.pt
```

## Usage in Code

```python
from vlt.extraction.weights import get_weight_path, ensure_weights_available

# Get a single weight path
wilor_path = get_weight_path("wilor_checkpoint")

# Ensure multiple weights are available
paths = ensure_weights_available(["wilor_checkpoint", "wilor_detector"])
```

## Adding New Weights

1. Add the weight file to the appropriate subdirectory
2. Update `vlt/extraction/weights.py`:
   - Add the path to `WEIGHT_PATHS`
   - Add any environment override to `ENV_OVERRIDES`
   - Add a description to `WEIGHT_DESCRIPTIONS`

## Notes

- Large weight files may be symlinked to avoid duplication
- The weights resolver supports custom paths via the API
- Check weight status via the API: `GET /api/system/weights`
