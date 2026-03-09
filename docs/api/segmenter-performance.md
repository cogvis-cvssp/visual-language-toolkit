# Segmenter Performance Guide

This guide covers performance optimization strategies for the SLTK Segmentation Tool backend, focusing on handling large sign language datasets with thousands of segments.

## Overview

The segmentation backend is optimized for:
- **Large datasets**: Efficiently process thousands of segments
- **Batch operations**: Update 100+ segments in a single transaction
- **Metric caching**: Avoid recomputing expensive metrics
- **Lazy loading**: Load segment details on demand

## Caching System

### Architecture

The caching system uses a content-addressable approach with LRU eviction:

```
sltk/api/cache.py
├── LRUCache          # Thread-safe LRU cache with TTL
├── SegmentPredictionCache  # Cache predictions by feature file hash
├── MetricCache       # Cache metrics by file pair hash
└── LazySegmentLoader # Load segment collections on demand
```

### Segment Prediction Cache

Predictions are cached by feature file hash to avoid recomputation:

```python
from sltk.api.cache import get_segment_prediction_cache

cache = get_segment_prediction_cache()

# Create cache key from feature file
cache_key = cache.make_key(
    feature_path="/path/to/features.h5",
    model_version="v1.0",
    params={"threshold": 0.5}
)

# Check cache
if cached := cache.get(cache_key):
    return cached

# Compute predictions...
predictions = model.predict(features)

# Store in cache
cache.set(cache_key, predictions)
```

**Configuration:**
- `max_size`: 200 entries (default)
- `ttl_seconds`: 3600 (1 hour)

### Metric Cache

Evaluation metrics are cached by prediction/reference file pair:

```python
from sltk.api.cache import get_metric_cache

cache = get_metric_cache()

# Create cache key
cache_key = cache.make_key(
    predictions_path="/preds.eaf",
    references_path="/refs.eaf",
    metric_name="segmentation",
    params={"tolerance_sec": 0.1}
)

# Check cache
if cached := cache.get(cache_key):
    return cached

# Compute metrics and cache
metrics = segmentation_metrics(preds, refs)
cache.set(cache_key, metrics)
```

**Configuration:**
- `max_size`: 500 entries
- `ttl_seconds`: 1800 (30 minutes)

### Cache Invalidation

Caches are invalidated automatically when:
1. Entry exceeds TTL
2. Cache reaches max size (LRU eviction)

Manual invalidation:

```python
from sltk.api.cache import clear_all_caches

# Clear all caches
cleared = clear_all_caches()
print(f"Cleared {sum(cleared.values())} entries")

# Invalidate specific file
cache.invalidate_by_file("/path/to/modified.eaf")
```

## Batch Operations

### Batch Segment Updates

For updating many segments efficiently:

```python
from sltk.api.cache import batch_update_segments

segments = [
    {"start": 0.0, "end": 1.0, "label": "HELLO", "tier": "gloss"},
    {"start": 1.5, "end": 2.5, "label": "WORLD", "tier": "gloss"},
    # ... hundreds more
]

result = batch_update_segments(
    segments=segments,
    output_path="/output/annotations.eaf",
    video_path="/videos/source.mp4",
    chunk_size=100,  # Process 100 at a time
)

print(f"Updated {result.successful}/{result.total} segments")
print(f"Duration: {result.duration_ms:.0f}ms")
```

**API Endpoint:**
```http
POST /api/segments/batch/update
Content-Type: application/json

{
    "segments": [...],
    "output_path": "/path/to/output.eaf",
    "video_path": "/path/to/video.mp4",
    "chunk_size": 100
}
```

### Batch Metric Computation

For evaluating multiple file pairs:

```python
from sltk.api.cache import batch_compute_metrics, get_metric_cache

pairs = [
    ("/preds/file1.eaf", "/refs/file1.eaf"),
    ("/preds/file2.eaf", "/refs/file2.eaf"),
    # ... hundreds more
]

result = batch_compute_metrics(
    segment_pairs=pairs,
    metric_type="segmentation",
    tolerance_sec=0.1,
    cache=get_metric_cache(),  # Enable caching
    max_workers=4,  # Parallel processing
)

print(f"Computed {result.successful} metrics")
print(f"Cache hits: {result.cache_hits}")
print(f"Duration: {result.duration_ms:.0f}ms")
```

**API Endpoint:**
```http
POST /api/segments/batch/metrics
Content-Type: application/json

{
    "segment_pairs": [
        {"predictions_path": "/p1.eaf", "references_path": "/r1.eaf"},
        {"predictions_path": "/p2.eaf", "references_path": "/r2.eaf"}
    ],
    "tolerance_sec": 0.1,
    "use_cache": true,
    "max_workers": 4
}
```

## Lazy Loading

For large segment collections that don't fit in memory:

```python
from sltk.api.cache import LazySegmentLoader

# Create loader with file paths
loader = LazySegmentLoader(segment_paths=[
    "/data/segments/001.eaf",
    "/data/segments/002.eaf",
    # ... thousands more
])

# Iterate in batches
for batch in loader.iter_batches(batch_size=50, preload=True):
    for idx, segment_list in batch:
        process(segment_list)

# Segments are loaded on demand and unloaded after processing
```

## Performance Guidelines

### Memory Management

1. **Use batch operations** for 100+ segments
2. **Enable lazy loading** for thousands of files
3. **Set appropriate chunk sizes**:
   - Small GPU: `chunk_size=50`
   - Large GPU: `chunk_size=200`

### Cache Configuration

1. **Increase cache size** for repeated queries:
   ```python
   cache = LRUCache(max_size=1000, ttl_seconds=7200)
   ```

2. **Decrease TTL** for frequently changing data:
   ```python
   cache = MetricCache(ttl_seconds=300)  # 5 minutes
   ```

### Parallel Processing

1. **Adjust worker count** based on CPU:
   - Single core: `max_workers=1`
   - Quad core: `max_workers=4`
   - Many core: `max_workers=8`

2. **Monitor I/O bottlenecks** on network storage:
   - Reduce `max_workers` if storage is slow
   - Enable caching to reduce file reads

### Network Storage Optimization

For datasets on network mounts:

1. **Use quick hash** (file metadata) instead of content hash:
   ```python
   from sltk.api.cache import compute_quick_hash
   hash = compute_quick_hash("/network/file.h5")
   ```

2. **Increase cache TTL** to reduce network calls
3. **Use bounded directory scanning**:
   ```python
   from sltk.api.dependencies import scan_videos_bounded
   videos = scan_videos_bounded(
       root=Path("/network/videos"),
       extensions={".mp4"},
       max_depth=3,
       limit=1000
   )
   ```

## API Endpoints

### Cache Management

```http
# Get cache statistics
GET /api/segments/cache/stats

# Response:
{
    "segment_predictions": {
        "size": 150,
        "max_size": 200,
        "hits": 1200,
        "misses": 300,
        "hit_rate": 0.80,
        "ttl_seconds": 3600
    },
    "metrics": {
        "size": 89,
        "max_size": 500,
        "hits": 450,
        "misses": 50,
        "hit_rate": 0.90,
        "ttl_seconds": 1800
    }
}
```

```http
# Clear all caches
POST /api/segments/cache/clear

# Response:
{
    "cleared": {
        "segment_predictions": 150,
        "metrics": 89
    },
    "message": "Cleared 239 cache entries"
}
```

### Cached Evaluation

```http
# Evaluate with caching
POST /api/segments/evaluate/cached
Content-Type: application/json

{
    "predictions_path": "/path/to/predictions.eaf",
    "references_path": "/path/to/references.eaf",
    "tolerance_sec": 0.1
}

# Response:
{
    "metrics": {
        "boundary_precision": 0.85,
        "boundary_recall": 0.82,
        "boundary_f1": 0.83,
        "mean_iou": 0.78
    },
    "cached": false  # true on subsequent calls
}
```

## Benchmarks

Typical performance on a dataset with 5000 segments:

| Operation | Without Optimization | With Optimization | Improvement |
|-----------|---------------------|-------------------|-------------|
| Batch update (1000 segments) | 12.5s | 1.8s | 7x faster |
| Metric computation (100 pairs) | 45s | 8s | 5.6x faster |
| Repeated metric query | 0.8s | 0.002s | 400x faster |
| Memory usage (10k segments) | 2.4GB | 0.3GB | 8x reduction |

## Troubleshooting

### High Memory Usage

1. Reduce `chunk_size` in batch operations
2. Enable lazy loading for large collections
3. Decrease cache `max_size`

### Slow Network Storage

1. Increase cache TTL
2. Use `compute_quick_hash` instead of content hash
3. Reduce `max_workers` to avoid I/O contention

### Cache Misses

1. Check if files are being modified (triggers hash change)
2. Verify TTL is not too short
3. Ensure consistent parameter values in cache keys

### Thread Safety

All cache operations are thread-safe using `threading.RLock`. However:
1. Avoid modifying files while they're being cached
2. Use `cache.invalidate_by_file()` after file modifications
