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

Each concordance line shows left context, **target gloss**, and right context:

```
                        GOOD MORNING |     HELLO       | HOW ARE-YOU
                       WAVE GOODBYE  |     HELLO       | NICE MEET-YOU
```

## ConcordanceLine Object

Each result is a `ConcordanceLine` dataclass with these fields:

```python
line = concordance[0]

# Context (lists of gloss strings)
line.left_context   # list[str] — preceding glosses
line.right_context  # list[str] — following glosses
line.gloss          # str — the matched gloss

# Timing and source
line.file_id        # Source file identifier
line.start_time     # Start time in seconds
line.end_time       # End time in seconds
line.duration       # Duration in seconds
line.tier           # Tier name the match came from
line.signer_id      # Signer identifier (if provided)

# Formatting
line.to_kwic_string()                   # Formatted KWIC string
line.to_kwic_string(context_width=3)    # Limit context words shown
```

## Advanced Options

### Case-Insensitive Matching

By default, matching is case-insensitive. Override with:

```python
concordance = build_concordance(
    segments_by_file,
    target_gloss="HELLO",
    case_sensitive=True,  # Exact case match only
    context_window=5,
)
```

### Include Signer Information

```python
# Provide signer IDs per file
signer_ids = {
    "video_001": "signer_A",
    "video_002": "signer_B",
}

concordance = build_concordance(
    segments_by_file,
    target_gloss="THANK-YOU",
    context_window=3,
    signer_ids=signer_ids,
)

for line in concordance:
    print(f"{line.signer_id}: {line.to_kwic_string()}")
```

### Multiple Targets

```python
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

### To CSV

```python
import csv

with open("concordance_results.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["left", "target", "right", "source", "start_time"])

    for line in concordance:
        writer.writerow([
            " ".join(line.left_context),
            line.gloss,
            " ".join(line.right_context),
            line.file_id,
            line.start_time,
        ])
```

### To JSON

```python
import json

results = [
    {
        "left_context": line.left_context,
        "target": line.gloss,
        "right_context": line.right_context,
        "source": line.file_id,
        "start_time": line.start_time,
        "end_time": line.end_time,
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

## Related Functions

- `analyze_cooccurrence()` — Find collocates near target glosses
- `lexical_statistics()` — Vocabulary frequency analysis
- `build_concordance()` — This function
