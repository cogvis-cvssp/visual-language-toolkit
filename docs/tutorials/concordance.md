# Concordance Analysis

This tutorial covers building concordances (KWIC - Key Word In Context) from sign language annotation data.

## Overview

Concordance analysis shows each occurrence of a target gloss with its surrounding context, enabling pattern discovery and usage analysis.

## Basic Usage

### Build a Concordance

```python
from sltk.analysis import build_concordance
from sltk.io import read_eaf

# Load annotations from multiple files
segments_by_file = {}
for eaf_path in eaf_files:
    segments = read_eaf(eaf_path)
    segments_by_file[eaf_path.stem] = list(segments)

# Build concordance for target gloss
concordance = build_concordance(
    segments_by_file,
    target_gloss="HELLO",
    context_window=3,  # Number of signs before/after
)

# Display results
for line in concordance:
    print(line.to_kwic_string())
```

### Output Format

Each concordance line shows:
- Left context (preceding signs)
- **Target gloss** (highlighted)
- Right context (following signs)
- Source file and timestamp

```
GOOD MORNING ... [HELLO] ... HOW ARE-YOU    (video_001, 12.5s)
WAVE GOODBYE ... [HELLO] ... NICE MEET-YOU  (video_042, 8.2s)
```

## ConcordanceLine Object

Each result is a `ConcordanceLine` with attributes:

```python
line = concordance[0]

# Context segments
line.left_context   # List of preceding Segments
line.right_context  # List of following Segments
line.target         # The matched Segment

# Metadata
line.source_file    # Source file identifier
line.timestamp      # Time position in video

# Formatting
line.to_kwic_string()           # Formatted KWIC string
line.to_kwic_string(width=40)   # Fixed-width formatting
```

## Advanced Options

### Case-Insensitive Matching

```python
concordance = build_concordance(
    segments_by_file,
    target_gloss="hello",
    case_sensitive=False,  # Matches HELLO, Hello, hello
    context_window=5,
)
```

### Filter by Tier

```python
# Only search in specific annotation tiers
concordance = build_concordance(
    segments_by_file,
    target_gloss="THANK-YOU",
    tiers=["Gloss", "DominantHand"],
    context_window=3,
)
```

### Multiple Targets

```python
# Search for multiple glosses at once
targets = ["HELLO", "HI", "GREET"]
all_concordances = {}

for target in targets:
    all_concordances[target] = build_concordance(
        segments_by_file,
        target_gloss=target,
        context_window=3,
    )
```

## Export Results

### To DataFrame

```python
import pandas as pd

rows = []
for line in concordance:
    rows.append({
        "left": " ".join(s.label for s in line.left_context),
        "target": line.target.label,
        "right": " ".join(s.label for s in line.right_context),
        "source": line.source_file,
        "time": line.timestamp,
    })

df = pd.DataFrame(rows)
df.to_csv("concordance_results.csv", index=False)
```

### To JSON

```python
import json

results = [
    {
        "left_context": [s.label for s in line.left_context],
        "target": line.target.label,
        "right_context": [s.label for s in line.right_context],
        "source": line.source_file,
        "timestamp": line.timestamp,
    }
    for line in concordance
]

with open("concordance.json", "w") as f:
    json.dump(results, f, indent=2)
```

## REST API

Build concordances via the API:

```bash
curl -X POST http://localhost:8000/api/linguistic/concordance \
  -H "Content-Type: application/json" \
  -d '{
    "gloss": "HELLO",
    "context_window": 3,
    "elan_files": ["/path/to/annotations.eaf"]
  }'
```

Response:

```json
{
  "concordance": [
    {
      "left": ["GOOD", "MORNING"],
      "target": "HELLO",
      "right": ["HOW", "ARE-YOU"],
      "source": "annotations",
      "time": 12.5
    }
  ],
  "total_matches": 42
}
```

## Related Functions

- `analyze_cooccurrence()` - Find collocates near target glosses
- `extract_ngrams()` - Extract n-gram patterns
- `lexical_statistics()` - Vocabulary frequency analysis
