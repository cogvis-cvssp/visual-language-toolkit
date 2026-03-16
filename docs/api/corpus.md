# Corpus Database

Per-workspace SQLite database for ELAN annotation storage and linguistic queries.

## Overview

The `sltk.db` package provides `CorpusDB`, a SQLite-backed database that stores and indexes ELAN annotation data for fast linguistic queries. Each workspace gets its own corpus database at `~/.vltk/workspaces/{name}/corpus.db`.

Key features:

- **Auto-ingest:** ELAN (.eaf) files are automatically parsed and stored when a workspace is scanned.
- **Full-text search:** FTS5 index on segment labels enables fast gloss search.
- **Linguistic queries:** Frequency distributions, concordance (KWIC), n-grams, co-occurrence, duration analysis.
- **Cross-workspace comparison:** Compare vocabulary and patterns across corpora.
- **Thread-safe:** Read-write lock with per-thread connections and WAL journal mode.

---

## Quick Start

```python
from sltk.db import CorpusDB

# Open or create a corpus database
db = CorpusDB("/path/to/corpus.db")

# Ingest an ELAN file
db.ingest_eaf("/data/annotations/session01.eaf")

# Search for glosses
results = db.find_gloss("HELLO")
for row in results:
    print(f"File: {row['file_name']}, Tier: {row['tier_id']}, "
          f"Time: {row['start_ms']}-{row['end_ms']}ms")

# Get corpus statistics
stats = db.dashboard_stats()
print(f"Files: {stats['file_count']}, Segments: {stats['segment_count']}")
```

---

## Ingestion

### `ingest_eaf`

Parse an ELAN file and store all tiers and segments in the database.

```python
db.ingest_eaf("session01.eaf")

# Re-ingesting an already-ingested file updates it if the file has changed
db.ingest_eaf("session01.eaf")  # skips if mtime unchanged
```

### `ingest_directory`

Ingest all `.eaf` files in a directory:

```python
db.ingest_directory("/data/annotations/", recursive=True)
```

---

## Search

### `find_gloss`

Search for segments matching a gloss pattern:

```python
# Exact match (case-insensitive)
results = db.find_gloss("HELLO")

# With tier filtering
results = db.find_gloss("HELLO", tier_roles=["gloss"])
```

### Full-Text Search

The FTS5 index supports prefix matching and boolean queries:

```python
# Prefix match
results = db.fts_search("HEL*")

# Boolean query
results = db.fts_search("HELLO OR GOODBYE")
```

---

## Linguistic Analysis

### Frequency Distribution

```python
freq = db.frequency_distribution(top_n=50)
for gloss, count in freq:
    print(f"{gloss}: {count}")
```

### Concordance (KWIC)

Keyword-in-context with configurable window:

```python
kwic = db.concordance("THINK", window=3)
for row in kwic:
    left = " ".join(row["left_context"])
    right = " ".join(row["right_context"])
    print(f"...{left} [{row['target']}] {right}...")
```

### N-grams

```python
bigrams = db.ngrams(n=2, top_n=20)
for ngram, count in bigrams:
    print(f"{' → '.join(ngram)}: {count}")
```

### Co-occurrence

```python
results = db.cooccurrence("THINK", window=5, top_n=10)
for gloss, score in results:
    print(f"{gloss}: PMI={score:.2f}")
```

### Duration Analysis

```python
stats = db.duration_histogram(bin_width_ms=100)
```

---

## Statistics

### `dashboard_stats`

Summary statistics for the corpus:

```python
stats = db.dashboard_stats()
# Returns: {
#   "file_count": 42,
#   "segment_count": 12345,
#   "tier_count": 168,
#   "type_count": 890,        # unique glosses
#   "token_count": 12345,     # total segments
#   "mean_duration_ms": 450.2,
# }
```

### `corpus_summary`

Detailed summary with per-file breakdown:

```python
summary = db.corpus_summary()
```

---

## Schema

The corpus database uses the following tables:

| Table | Purpose |
|-------|---------|
| `files` | Ingested ELAN files with path, mtime, metadata |
| `media_refs` | Media file references per ELAN file |
| `tiers` | Tier definitions (tier_id, linguistic_type, participant) |
| `segments` | Annotation segments with start/end times and labels |
| `segments_fts` | FTS5 virtual table for full-text search on labels |
| `tier_roles` | Maps tier ID patterns to roles (gloss, translation, etc.) |
| `file_metadata` | Key-value metadata per file |
| `meta` | Database-level metadata (schema version, etc.) |

### Generated Columns

The `segments` table includes generated columns for efficient queries:

- `duration_ms` — computed as `end_ms - start_ms`
- `label_lower` — lowercase label for case-insensitive lookups

### Indexes

Optimized indexes on segment label, file, tier, duration, and composite keys for common query patterns.

---

## Cross-Workspace Comparison

Compare vocabulary and patterns across multiple corpus databases:

```python
db1 = CorpusDB("/workspace1/corpus.db")
db2 = CorpusDB("/workspace2/corpus.db")

# Compare via the API
comparison = db1.grouped_comparison(
    group_field="file_stem",
    top_n=20,
)
```

---

## Thread Safety

`CorpusDB` uses a read-write lock (`_RWLock`) with per-thread SQLite connections:

- Multiple threads can read concurrently.
- Write operations acquire an exclusive lock.
- Query results are cached and invalidated on writes.

```python
# Safe to use from multiple threads
import threading

db = CorpusDB("corpus.db")

def search_worker(gloss):
    results = db.find_gloss(gloss)
    print(f"Found {len(results)} results for {gloss}")

threads = [threading.Thread(target=search_worker, args=(g,))
           for g in ["HELLO", "WORLD", "THINK"]]
for t in threads:
    t.start()
for t in threads:
    t.join()
```

---

## Configuration

### Database Location

Per-workspace databases are stored at:

```
~/.vltk/workspaces/{workspace_name}/corpus.db
```

### SQLite Pragmas

The database is configured with:

- `journal_mode = WAL` — Write-Ahead Logging for concurrent reads
- `foreign_keys = ON` — Enforce referential integrity
- `busy_timeout = 5000` — 5-second timeout for lock contention
