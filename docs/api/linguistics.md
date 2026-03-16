# Linguistics Module

Specialized linguistic analysis tools for sign language research.

## Overview

The `sltk.linguistics` package provides three submodules for sign language linguistics:

| Submodule | Description | Key Functions |
|-----------|-------------|---------------|
| **Phonology** | HLMO parameter model — handshape, location, movement, orientation | `phonological_distance`, `find_minimal_pairs`, `analyze_inventory` |
| **Non-manual** | NMS scope, timing, co-occurrence, grammatical patterns | `analyze_nms_scope`, `analyze_nms_cooccurrence`, `detect_grammatical_patterns` |
| **Reliability** | Inter-rater agreement metrics for corpus annotation | `cohens_kappa`, `fleiss_kappa`, `boundary_agreement` |

---

## Phonology

Phonological representations based on the HLMO parameter model (Stokoe 1960, Battison 1978, Brentari 1998).

### Phonological Form

Represent the phonological structure of a sign:

```python
from sltk.linguistics import (
    PhonologicalForm, Handshape, Location, Movement,
    PalmOrientation, FingerOrientation
)

hello = PhonologicalForm(
    handshape_dom=Handshape.B_FLAT,
    location=Location.FOREHEAD,
    movement=Movement.LINEAR_AWAY,
    orientation_palm=PalmOrientation.PALM_OUT,
    orientation_fingers=FingerOrientation.FINGERS_UP,
)

fine = PhonologicalForm(
    handshape_dom=Handshape.FIVE,
    location=Location.CHEST,
    movement=Movement.LINEAR_AWAY,
    orientation_palm=PalmOrientation.PALM_OUT,
    orientation_fingers=FingerOrientation.FINGERS_UP,
)
```

### Standard Inventories

Enum classes for standard sign language phonological inventories:

| Enum | Values | Description |
|------|--------|-------------|
| `Handshape` | A, S, B_FLAT, FIVE, C, O, ONE, V, ... | BSL/ASL compatible handshapes |
| `Location` | FOREHEAD, NOSE, CHIN, CHEST, NEUTRAL, ... | Signing space locations |
| `Movement` | LINEAR_AWAY, ARC, CIRCLE, ZIGZAG, ... | Movement types |
| `PalmOrientation` | PALM_UP, PALM_DOWN, PALM_IN, PALM_OUT, ... | Palm facing direction |
| `FingerOrientation` | FINGERS_UP, FINGERS_DOWN, FINGERS_OUT, ... | Finger pointing direction |
| `HandArrangement` | ONE_HAND, TWO_SAME, TWO_ALTERNATING, ... | One- vs two-handed signs |

### Phonological Distance

Compare signs by counting differing parameters:

```python
from sltk.linguistics import phonological_distance, get_differing_parameters

distance = phonological_distance(hello, fine)
print(f"Distance: {distance}")  # 2 (handshape + location differ)

diffs = get_differing_parameters(hello, fine)
print(f"Differ in: {diffs}")  # ['handshape_dom', 'location']
```

### Minimal Pairs

Find signs that differ in exactly one phonological parameter:

```python
from sltk.linguistics import find_minimal_pairs, find_near_minimal_pairs

signs = {"HELLO": hello, "FINE": fine, "GOOD": good, ...}

# Exact minimal pairs (differ in 1 parameter)
pairs = find_minimal_pairs(signs)
for (name_a, name_b), param in pairs:
    print(f"{name_a} / {name_b} — differ in {param}")

# Near-minimal pairs (differ in up to 2 parameters)
near_pairs = find_near_minimal_pairs(signs, max_distance=2)
```

### Inventory Analysis

Analyze the distribution of phonological parameters in a corpus:

```python
from sltk.linguistics import analyze_inventory, filter_by_parameter, group_by_parameter

stats = analyze_inventory(signs)
print(f"Most common handshape: {stats.handshape_distribution.most_common(1)}")
print(f"Most common location: {stats.location_distribution.most_common(1)}")

# Filter signs by parameter value
b_flat_signs = filter_by_parameter(signs, "handshape_dom", Handshape.B_FLAT)

# Group signs by a parameter
by_location = group_by_parameter(signs, "location")
for loc, sign_names in by_location.items():
    print(f"{loc}: {len(sign_names)} signs")
```

### Phonological Neighbourhood

Compute the neighbourhood density for a sign:

```python
from sltk.linguistics import compute_phonological_neighborhood

neighbours = compute_phonological_neighborhood(hello, signs, max_distance=1)
print(f"Neighbourhood density: {len(neighbours)}")
```

---

## Non-Manual Signal Analysis

Analyse non-manual signals (NMS) from ELAN annotation data.

### NMS Scope

Measure how many manual signs an NMS spans:

```python
from sltk.linguistics import analyze_nms_scope
from sltk.data.core import SegmentList, Segment

manual_tier = SegmentList([
    Segment(0.0, 0.5, "WHO"),
    Segment(0.5, 1.0, "LIVE"),
    Segment(1.0, 1.5, "WHERE"),
])

nms_tier = SegmentList([
    Segment(0.0, 1.5, "brow_furrow"),  # Spans all 3 signs
])

result = analyze_nms_scope(nms_tier, manual_tier)
print(f"Mean scope: {result.mean_scope:.1f} signs")
print(f"Max scope: {result.max_scope}")
for ex in result.examples[:3]:
    print(f"  {ex.nms_label} spans: {ex.manual_signs}")
```

### NMS Co-occurrence

Analyse which NMS co-occur with which manual signs:

```python
from sltk.linguistics import analyze_nms_cooccurrence

result = analyze_nms_cooccurrence(nms_tier, manual_tier)
for nms_label, sign_counts in result.cooccurrences.items():
    print(f"{nms_label}: {dict(sign_counts.most_common(5))}")
```

### NMS Timing

Analyse onset/offset timing relative to manual signs:

```python
from sltk.linguistics import analyze_nms_timing

result = analyze_nms_timing(nms_tier, manual_tier)
print(f"Mean onset: {result.mean_onset_ms:.0f}ms before manual sign")
print(f"Mean offset: {result.mean_offset_ms:.0f}ms after manual sign")
```

### Grammatical Pattern Detection

Detect known grammatical constructions from NMS patterns:

```python
from sltk.linguistics import detect_grammatical_patterns

patterns = detect_grammatical_patterns(
    nms_tiers={"eyebrows": eyebrow_tier, "head": head_tier},
    manual_tier=gloss_tier,
)
for p in patterns:
    print(f"{p.pattern_type}: {p.nms_label} over '{' '.join(p.manual_signs)}'")
    # e.g., "wh_question: brow_furrow over 'WHO LIVE WHERE'"
```

### NMS Constants

Pre-defined tier name mappings and grammatical marker definitions:

```python
from sltk.linguistics import NMS_TIERS, GRAMMATICAL_MARKERS

# Standard tier aliases
print(NMS_TIERS["eyebrows"])  # ['eyebrow', 'brow', 'eb', ...]

# Grammatical markers
print(GRAMMATICAL_MARKERS["wh_question"]["nms"])  # ['furrowed', 'furrow', ...]
```

---

## Inter-Rater Reliability

Statistical measures for assessing annotator agreement.

### Cohen's Kappa (2 Raters)

```python
from sltk.linguistics import cohens_kappa

rater1 = ["HELLO", "WORLD", "HELLO", "GOODBYE"]
rater2 = ["HELLO", "WORLD", "HI", "GOODBYE"]

result = cohens_kappa(rater1, rater2)
print(f"Kappa: {result.kappa:.3f}")
print(f"Interpretation: {result.interpretation}")
# Landis & Koch scale: Poor / Slight / Fair / Moderate / Substantial / Almost perfect
print(f"Observed agreement: {result.observed_agreement:.1%}")
print(f"Expected by chance: {result.expected_agreement:.1%}")
```

### Fleiss' Kappa (N Raters)

```python
from sltk.linguistics import fleiss_kappa

# Multiple raters, each row = item, each column = rater
ratings = [
    ["HELLO", "HELLO", "HI"],    # Item 1: 3 raters
    ["WORLD", "WORLD", "WORLD"], # Item 2: 3 raters
    ["BYE", "GOODBYE", "BYE"],  # Item 3: 3 raters
]

result = fleiss_kappa(ratings)
print(f"Fleiss' Kappa: {result.kappa:.3f} ({result.interpretation})")
```

### Krippendorff's Alpha

Supports missing data and different measurement levels:

```python
from sltk.linguistics import krippendorff_alpha

result = krippendorff_alpha(ratings, level="nominal")
print(f"Alpha: {result.kappa:.3f}")
```

### Boundary Agreement

Measure temporal boundary placement agreement:

```python
from sltk.linguistics import boundary_agreement
from sltk.data.core import SegmentList, Segment

annotator1 = SegmentList([Segment(0, 1.0, "A"), Segment(1.5, 2.5, "B")])
annotator2 = SegmentList([Segment(0, 1.1, "A"), Segment(1.4, 2.6, "B")])

result = boundary_agreement(annotator1, annotator2, tolerance_sec=0.2)
print(f"Boundary Precision: {result.precision:.3f}")
print(f"Boundary Recall: {result.recall:.3f}")
print(f"Boundary F1: {result.f1:.3f}")
```

### Label + Temporal Agreement

Combined temporal and categorical agreement:

```python
from sltk.linguistics import temporal_label_agreement

result = temporal_label_agreement(annotator1, annotator2, tolerance_sec=0.2)
print(f"Label agreement: {result.label_accuracy:.1%}")
```

### Per-Tier Analysis

Analyse reliability across all tiers in an ELAN file:

```python
from sltk.linguistics import analyze_reliability_by_tier

results = analyze_reliability_by_tier(
    eaf_path_1="annotator_a.eaf",
    eaf_path_2="annotator_b.eaf",
    tolerance_sec=0.2,
)
for tier, result in results.items():
    print(f"{tier}: kappa={result.kappa.kappa:.3f}, boundary_f1={result.boundary.f1:.3f}")
```
