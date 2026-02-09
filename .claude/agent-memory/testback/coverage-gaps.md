# Coverage Gaps by Module

## CRITICAL (< 15% coverage, high-risk code)
- `vltk/api/routers/extraction.py` - 9% - Extraction job management, file I/O
- `vltk/api/routers/analysis.py` - 12% - Analysis endpoints, dataset statistics

## HIGH (15-30% coverage)
- `vltk/api/routers/datasets.py` - 20%
- `vltk/api/routers/search.py` - 20%
- `vltk/api/routers/videos.py` - 30%
- `vltk/api/routers/poses.py` - 27%
- `vltk/api/dependencies.py` - 30%
- `vltk/extraction/uplift.py` - 25%
- `vltk/extraction/wilor.py` - 31%
- `vltk/embedding/signrep.py` - 28%
- `vltk/data/datasets/asl_citizen.py` - 22%
- `vltk/data/datasets/csl_daily.py` - 22%
- `vltk/data/datasets/how2sign.py` - 24%
- `vltk/analysis/clustering.py` - 17%

## MEDIUM (30-50% coverage)
- `vltk/api/routers/linguistics.py` - 40%
- `vltk/api/routers/segments.py` - 41%
- `vltk/api/routers/settings.py` - 47%
- `vltk/api/routers/admin.py` - 48%
- `vltk/data/datasets/base.py` - 44%
- `vltk/extraction/mediapipe.py` - 45%
- `vltk/extraction/nlf.py` - 42%
- `vltk/config.py` - 50%
- `vltk/extraction/base.py` - 50%

## Well Covered (>75%)
- `vltk/api/models.py` - 99%
- `vltk/glossing/vocabulary.py` - 96%
- `vltk/analysis/captions.py` - 95%
- `vltk/analysis/linguistic.py` - 91%
- `vltk/utils/research.py` - 91%
- `vltk/io/elan.py` - 88%
- `vltk/data/feature_discovery.py` - 86%
- `vltk/analysis/cross_dataset.py` - 85%
- `vltk/embedding/similarity.py` - 84%
- `vltk/io/annotations.py` - 80%
