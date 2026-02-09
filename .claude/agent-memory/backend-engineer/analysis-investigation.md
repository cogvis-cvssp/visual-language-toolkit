# Analysis Tools Investigation (2026-02-06)

## Problem
Frontend analysis tools show stale/old datasets and page freezes.

## Root Causes Found

### 1. Analysis pages use HARDCODED dataset list (Analysis.tsx)
- `Analysis.tsx` line 41-45: `AVAILABLE_DATASETS` is a hardcoded array of only bslcp, bobsl, asldict
- These datasets may not be accessible (network paths on /vol/research)
- The newer `analysis/index.tsx` (AnalysisHub) fetches dynamically via `api.listDatasets()`

### 2. Two competing Analysis pages exist
- `Analysis.tsx` (old, card-based) - hardcoded datasets, no workspace integration
- `analysis/index.tsx` (AnalysisHub, new) - dynamic datasets, workspace-aware
- Both call the same backend endpoints but with different dataset selection UX

### 3. Analysis backend is entirely dataset-centric, not workspace-aware
- All analysis endpoints in `datasets.py` use `get_cached_dataset()` which requires built-in DATASETS registry
- Built-in datasets require network paths (/vol/research/*) which may timeout or not exist
- Workspace router stores data in `~/.vltk/workspace.json` but analysis endpoints don't read it
- No bridge between workspace ELAN files and analysis tools

### 4. Cross-dataset endpoints try to load ALL 11 datasets
- `list_available_datasets()` at line 1331 iterates ALL DATASETS.keys()
- For each, calls `get_cached_dataset()` which tries to instantiate from network paths
- Then loads 100 samples from each dataset
- If network paths don't exist or timeout, this is extremely slow

### 5. Blocking I/O patterns causing freezes
- `_load_dataset_samples()` (analysis.py:1294) loads up to 1000 samples synchronously
- `list_available_datasets()` (analysis.py:1331) does NOT use asyncio.to_thread
  for dataset instantiation attempts - each failed dataset takes timeout time
- `validate_dataset_connections()` (datasets.py:284) checks all built-in+user datasets
  in parallel but the frontend calls this on load

### 6. validateDatasetConnections causes frontend freeze
- Called on every AnalysisHub mount with staleTime=2min
- Iterates all DATASETS.keys() checking filesystem paths via to_thread
- If network storage is slow/unavailable, all 11 checks hang
- Frontend keeps spinning while waiting for the 30s timeout per dataset

### 7. Workspace -> Dataset name mismatch
- Workspace sync sets `dataSource.type = 'local'` with no `datasetName`
- AnalysisHub checks `dataSource.datasetName` to suggest workspace dataset
- Since workspace never sets `datasetName`, the bridge never fires
- User sees workspace banner but clicking "Use Workspace Dataset" does nothing useful
