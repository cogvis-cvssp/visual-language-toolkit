# Glossing Module

Vocabulary management and gloss utilities for sign language datasets.

## Overview

The `sltk.glossing` package provides tools for working with sign language glosses — the written labels used to represent signs in corpus annotations and model training.

| Function / Class | Description |
|------------------|-------------|
| `Vocabulary` | Build, encode, decode, save, and load gloss vocabularies |
| `normalize_gloss` | Standardize gloss strings (whitespace, case) |
| `parse_compound_gloss` | Split compound glosses like `HELLO+WORLD` |
| `is_pointing_sign` | Detect pointing/pronominal signs (PT:, IX, POINT) |
| `is_fingerspelling` | Detect fingerspelling (FS:, #word) |
| `gloss_category` | Categorize glosses (lexical, pointing, fingerspelling, compound) |

---

## Vocabulary

### Building a Vocabulary

```python
from sltk.glossing import Vocabulary

# From a list of glosses
vocab = Vocabulary(["HELLO", "WORLD", "HELLO", "GOODBYE"], min_count=1)
print(f"Size: {vocab.size}")  # 7 (4 special tokens + 3 unique glosses)

# From dataset segments
from sltk.data.core import SegmentList, Segment
segments = SegmentList([
    Segment(0, 1, "HELLO"), Segment(1, 2, "WORLD"), Segment(2, 3, "HELLO"),
])
vocab = Vocabulary.from_segments(segments, min_count=1)

# From dataset samples (iterator)
from sltk.data.datasets import get_dataset
dataset = get_dataset("wlasl", root="/data/wlasl")
vocab = Vocabulary.from_samples(dataset, min_count=2)
```

### Encoding and Decoding

```python
# Encode glosses to integer IDs
ids = vocab.encode(["HELLO", "WORLD"], add_bos=True, add_eos=True)
# [2, 4, 5, 3]  →  [<bos>, HELLO, WORLD, <eos>]

# Decode IDs back to glosses
glosses = vocab.decode(ids, skip_special=True)
# ["HELLO", "WORLD"]

# Unknown glosses map to <unk>
ids = vocab.encode(["UNKNOWN_SIGN"])
# [1]  →  [<unk>]
```

### Special Tokens

| Token | Default ID | Constant |
|-------|-----------|----------|
| `<pad>` | 0 | `vocab.pad_id` |
| `<unk>` | 1 | `vocab.unk_id` |
| `<bos>` | 2 | `vocab.bos_id` |
| `<eos>` | 3 | `vocab.eos_id` |

### Save and Load

```python
# Save to JSON
vocab.save("vocab.json")

# Load from JSON
vocab = Vocabulary.load("vocab.json")
```

### Frequency Analysis

```python
# Get occurrence counts
count = vocab.get_count("HELLO")

# Most common glosses
top_10 = vocab.most_common(10)
for gloss, count in top_10:
    print(f"{gloss}: {count}")
```

---

## Gloss Utilities

### Normalization

```python
from sltk.glossing import normalize_gloss

normalize_gloss("  HELLO  WORLD  ")    # "hello world"
normalize_gloss("HELLO", lowercase=False)  # "HELLO"
```

### Compound Glosses

```python
from sltk.glossing import parse_compound_gloss

parse_compound_gloss("HELLO+WORLD")    # ["HELLO", "WORLD"]
parse_compound_gloss("A-B-C", separator="-")  # ["A", "B", "C"]
```

### Gloss Classification

```python
from sltk.glossing import is_pointing_sign, is_fingerspelling, gloss_category

# Pointing / pronominal signs
is_pointing_sign("PT:PRO1SG")  # True
is_pointing_sign("IX-he")       # True
is_pointing_sign("HELLO")       # False

# Fingerspelling
is_fingerspelling("FS:cat")    # True
is_fingerspelling("#dog")       # True
is_fingerspelling("HELLO")      # False

# Full categorization
gloss_category("HELLO")         # "lexical"
gloss_category("PT:PRO1SG")    # "pointing"
gloss_category("FS:cat")        # "fingerspelling"
gloss_category("HELLO+WORLD")  # "compound"
```
