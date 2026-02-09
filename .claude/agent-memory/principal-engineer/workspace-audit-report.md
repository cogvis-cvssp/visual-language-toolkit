# Workspace Migration Audit Report

**Date**: 2026-02-06
**Scope**: All files under `frontend/src/`
**Purpose**: Identify every remaining reference to the old predefined dataset model that must be migrated to the new workspace model.

## Executive Summary

The workspace model (scan a directory, auto-discover videos/ELAN/features) was implemented in Phase 1-5 but the migration from the old dataset model is far from complete. **The entire analysis subsystem and extraction wizard still route through `/datasets/{name}/...` backend endpoints.** The `WorkspaceDatasetSelector` component that was created as a bridge still depends entirely on the old `listDatasets` and `validateDatasetConnections` APIs, making it a cosmetic wrapper rather than a genuine migration.

**Counts by priority:**
- CRITICAL (broken/hardcoded references): 3
- HIGH (still uses old dataset model, must change): 28
- MEDIUM (cosmetic or can work either way): 5

---

## Layer 1: Hardcoded Dataset Names

### CRITICAL-1: Hardcoded AVAILABLE_DATASETS array
- **File**: `frontend/src/pages/Analysis.tsx`
- **Lines**: 41-45, 159
- **Current behavior**: Defines a static array with three hardcoded datasets:
  ```typescript
  const AVAILABLE_DATASETS = [
    { id: 'bslcp', name: 'BSLCP', description: 'British Sign Language Corpus Project' },
    { id: 'bobsl', name: 'BOBSL', description: 'BBC-Oxford BSL Dataset' },
    { id: 'asldict', name: 'ASL Dictionary', description: 'ASL Dictionary Dataset' },
  ]
  ```
  Line 159 renders these as selectable cards.
- **What it should do**: Remove entirely. Dataset selection should come from workspace state (the scanned directory), not a hardcoded list. If this page is still in use, replace with workspace-derived data.
- **Priority**: CRITICAL

### CRITICAL-2: Hardcoded BSLCP path in placeholder
- **File**: `frontend/src/components/FeatureConnectionWizard.tsx`
- **Line**: 243
- **Current behavior**: Input placeholder reads `/vol/research/SignFeaturePool/features2/BSLCP2`
- **What it should do**: Use a generic placeholder like `Path to feature files...` or derive from workspace root path.
- **Priority**: CRITICAL

### CRITICAL-3: Direct fetch bypassing API layer
- **File**: `frontend/src/pages/Analysis.tsx`
- **Line**: ~600 (in `GlossExamples` component)
- **Current behavior**: Makes a direct `fetch('/api/datasets/${datasetId}/gloss/...')` call, bypassing the api module entirely.
- **What it should do**: Either use `api.getGlossExamples()` or migrate to workspace-aware equivalent.
- **Priority**: CRITICAL

---

## Layer 2: State Management (appStore.ts)

### HIGH-1: DataSourceType includes 'dataset'
- **File**: `frontend/src/stores/appStore.ts`
- **Line**: 11
- **Current behavior**: `export type DataSourceType = 'none' | 'dataset' | 'local' | 'uploaded'`
- **What it should do**: Remove `'dataset'` option. After workspace migration, data comes from workspace (local directory). The type should be `'none' | 'workspace' | 'uploaded'` or similar.
- **Priority**: HIGH

### HIGH-2: DataSource has datasetId/datasetName fields
- **File**: `frontend/src/stores/appStore.ts`
- **Lines**: 14-16
- **Current behavior**: `DataSource` type has `datasetId?: string` and `datasetName?: string` fields used to track which predefined dataset is selected.
- **What it should do**: Replace with workspace-oriented fields (e.g., `workspacePath`, `workspaceId`). Downstream consumers at lines 50, 58, 323, 326-327, 334-335, 565-566, 622-623 all reference these fields.
- **Priority**: HIGH

### HIGH-3: selectedAnalysisDataset field
- **File**: `frontend/src/stores/appStore.ts`
- **Lines**: 201, 466-467, 615
- **Current behavior**: Stores a dataset name string (`selectedAnalysisDataset: string | null`) persisted across sessions. Used by analysis pages to remember which dataset the user was working with.
- **What it should do**: Replace with workspace-aware selection. Since workspace has one directory, this may become unnecessary, or could store a sub-collection identifier.
- **Priority**: HIGH

---

## Layer 3: API Functions (api/index.ts)

All functions in this section call endpoints under `/datasets/{name}/...` which are part of the old dataset model. They need workspace-aware equivalents.

### HIGH-4: listDatasets()
- **File**: `frontend/src/api/index.ts`
- **Line**: 366-367
- **Current behavior**: `fetchAPI('/datasets/list')` -- returns predefined dataset list
- **What it should do**: Remove. The workspace model does not have a list of predefined datasets. Data comes from scanning the workspace directory.
- **Consumers**: WorkspaceDatasetSelector (line 37), DatasetSelector (line 37, 185), AnalysisHub (line 136), CrossDataset (line 69), DatasetComparison (line 108), ExtractionWizard (line 64), WorkspaceVideoSelector (line 120)
- **Priority**: HIGH

### HIGH-5: getDatasetSamples()
- **File**: `frontend/src/api/index.ts`
- **Lines**: 370-380
- **Current behavior**: `fetchAPI('/datasets/${name}/samples?...')` -- paginated sample list from predefined dataset
- **What it should do**: Derive from workspace scan results (matched ELAN files).
- **Consumers**: Analysis.tsx (line 70), AnalysisHub (line 190), DatasetComparison (line 143)
- **Priority**: HIGH

### HIGH-6: getDatasetVocabulary()
- **File**: `frontend/src/api/index.ts`
- **Lines**: 388-392
- **Current behavior**: `fetchAPI('/datasets/${name}/vocabulary?limit=...')` -- vocabulary from predefined dataset loader
- **What it should do**: Build vocabulary from workspace annotations (ELAN files parsed for glosses).
- **Consumers**: Analysis.tsx (line 63), AnalysisHub (line 183), Vocabulary.tsx (line 56), DatasetComparison (line 133), useLinguistic.ts useVocabularyAnalysis (line 200)
- **Priority**: HIGH

### HIGH-7: getGlossExamples()
- **File**: `frontend/src/api/index.ts`
- **Lines**: 473-480
- **Current behavior**: `fetchAPI('/datasets/${datasetName}/gloss/${gloss}/examples?limit=...')`
- **What it should do**: Search for gloss examples within workspace annotations.
- **Consumers**: useLinguistic.ts useGlossExamples (line 177)
- **Priority**: HIGH

### HIGH-8: buildConcordance()
- **File**: `frontend/src/api/index.ts`
- **Lines**: 533-540
- **Current behavior**: `fetchAPI('/datasets/${datasetName}/analysis/concordance?...')`
- **What it should do**: Run concordance on workspace annotation data.
- **Consumers**: Concordance.tsx (via mutation), CrossDataset.tsx (line 90), useLinguistic.ts (lines 38, 53)
- **Priority**: HIGH

### HIGH-9: extractNgrams()
- **File**: `frontend/src/api/index.ts`
- **Lines**: 557-565
- **Current behavior**: `fetchAPI('/datasets/${datasetName}/analysis/ngrams?...')`
- **What it should do**: Run n-gram analysis on workspace annotations.
- **Consumers**: Ngrams.tsx (via useNgrams), useLinguistic.ts (lines 65, 80)
- **Priority**: HIGH

### HIGH-10: getCooccurrence()
- **File**: `frontend/src/api/index.ts`
- **Lines**: 587-595
- **Current behavior**: `fetchAPI('/datasets/${datasetName}/analysis/cooccurrence?...')`
- **What it should do**: Run co-occurrence on workspace annotations.
- **Consumers**: Cooccurrence.tsx, useLinguistic.ts (lines 93, 110)
- **Priority**: HIGH

### HIGH-11: getDurationAnalysis()
- **File**: `frontend/src/api/index.ts`
- **Lines**: 616-627
- **Current behavior**: `fetchAPI('/datasets/${datasetName}/analysis/duration?...')`
- **What it should do**: Run duration analysis on workspace data.
- **Consumers**: useLinguistic.ts (lines 131, 138)
- **Priority**: HIGH

### HIGH-12: findMinimalPairs()
- **File**: `frontend/src/api/index.ts`
- **Lines**: 646-653
- **Current behavior**: `fetchAPI('/datasets/${datasetName}/analysis/minimal-pairs?...')`
- **What it should do**: Run on workspace annotations.
- **Consumers**: useLinguistic.ts (lines 150, 165)
- **Priority**: HIGH

### HIGH-13: getCooccurrenceMatrix()
- **File**: `frontend/src/api/index.ts`
- **Lines**: 666-673
- **Current behavior**: `fetchAPI('/datasets/${datasetName}/analysis/cooccurrence-matrix?...')`
- **What it should do**: Run on workspace annotations.
- **Consumers**: Cooccurrence.tsx, useLinguistic.ts (line 122)
- **Priority**: HIGH

### HIGH-14: loadDatasetForExtraction()
- **File**: `frontend/src/api/index.ts`
- **Lines**: 796-799
- **Current behavior**: `fetchAPI('/datasets/${datasetName}/videos')` -- loads video list from predefined dataset
- **What it should do**: Use workspace scan results (videos are already discovered via `scanWorkspace`).
- **Consumers**: ExtractionWizard (line 157), WorkspaceVideoSelector (line 145)
- **Priority**: HIGH

### HIGH-15: validateDatasetConnections()
- **File**: `frontend/src/api/index.ts`
- **Lines**: 1112-1113
- **Current behavior**: `fetchAPI('/datasets/validate')` -- checks which predefined datasets are accessible
- **What it should do**: Remove. Workspace model validates by scanning; no concept of "connections."
- **Consumers**: WorkspaceDatasetSelector (line 43), AnalysisHub (line 142), WorkspaceVideoSelector (line 127)
- **Priority**: HIGH

### HIGH-16: Feature connection API functions (6 functions)
- **File**: `frontend/src/api/index.ts`
- **Lines**: 1158-1264
- **Functions**: `connectFeatures`, `getFeatureConfig`, `startFeatureScan`, `getFeatureScanStatus`, `getFeatureAvailability`, `getFeatureSummary`, `getSampleFeatures`, `getExtractionPlan`, `startFeatureExtraction`
- **Current behavior**: All use `/datasets/${datasetName}/features/...` endpoints
- **What it should do**: Reroute to workspace-based feature paths. Features are discovered during workspace scan.
- **Priority**: HIGH

### HIGH-17: Embedding API functions (5 functions)
- **File**: `frontend/src/api/index.ts`
- **Lines**: 1303-1461
- **Functions**: `computeEmbeddings`, `getEmbeddingVisualization`, `getEmbeddingStatus`, `classifyDatasetForEmbedding`, `getDatasetPrerequisites`, `startEmbeddingJob`
- **Current behavior**: All pass `dataset_name` parameter to `/embeddings/...` endpoints
- **What it should do**: Pass workspace path or workspace ID instead of dataset name. The backend needs a parallel change.
- **Priority**: HIGH

---

## Layer 4: Query Keys (queryKeys.ts)

### HIGH-18: datasets query keys
- **File**: `frontend/src/api/queryKeys.ts`
- **Lines**: 16-29
- **Current behavior**: Keys for `list`, `detail`, `samples`, `vocabulary`, `videos`, `glossExamples` -- all dataset-based
- **What it should do**: Remove dataset-based keys. Add workspace-based keys (some already exist at lines 116-120).
- **Priority**: HIGH

### MEDIUM-1: analysis query keys use dataset parameter
- **File**: `frontend/src/api/queryKeys.ts`
- **Lines**: 53-66
- **Current behavior**: All analysis keys include `dataset` as a parameter (concordance, ngrams, cooccurrence, etc.)
- **What it should do**: Replace `dataset` with workspace identifier or annotation source path.
- **Priority**: MEDIUM (keys themselves just need renaming when API functions change)

### MEDIUM-2: features query keys use dataset parameter
- **File**: `frontend/src/api/queryKeys.ts`
- **Lines**: 91-93
- **Current behavior**: `availability(dataset)` and `summary(dataset)`
- **What it should do**: Replace with workspace-based keys.
- **Priority**: MEDIUM

---

## Layer 5: Analysis Pages

### HIGH-19: Analysis.tsx main page
- **File**: `frontend/src/pages/Analysis.tsx`
- **Lines**: 41-45 (AVAILABLE_DATASETS), 63 (getDatasetVocabulary), 70 (getDatasetSamples), ~159 (renders dataset cards), ~600 (direct fetch to /api/datasets/)
- **Current behavior**: Shows hardcoded dataset cards. When selected, fetches vocabulary and samples via dataset API.
- **What it should do**: Show workspace-derived data. If workspace has annotations, derive vocabulary from them. Remove hardcoded dataset list entirely.
- **Priority**: HIGH (also CRITICAL-1 and CRITICAL-3 above)

### HIGH-20: AnalysisHub (analysis/index.tsx)
- **File**: `frontend/src/pages/analysis/index.tsx`
- **Lines**: 99 (selectedAnalysisDataset from appStore), 113 (uses selectedAnalysisDataset), 136 (listDatasets), 142 (validateDatasetConnections), 183 (getDatasetVocabulary), 190 (getDatasetSamples), 336-358 (renders dataset buttons)
- **Current behavior**: Lists predefined datasets in sidebar. Selected dataset drives all analysis sub-pages.
- **What it should do**: Replace dataset list with workspace-based data source. If workspace has ELAN files, those become the annotation source for analysis.
- **Priority**: HIGH

### HIGH-21: CrossDataset.tsx
- **File**: `frontend/src/pages/analysis/CrossDataset.tsx`
- **Lines**: 67-70 (listDatasets), 73-77 (auto-select all datasets), 80-96 (search across all datasets via buildConcordance per dataset)
- **Current behavior**: Entire page is built around multi-dataset comparison -- fetches concordance from each dataset independently.
- **What it should do**: This page may need a conceptual redesign. In the workspace model, there is typically one data source. Cross-dataset comparison could compare across multiple workspace paths or multiple annotation tiers.
- **Priority**: HIGH (requires design decision)

### HIGH-22: Vocabulary.tsx
- **File**: `frontend/src/pages/analysis/Vocabulary.tsx`
- **Line**: 56 (getDatasetVocabulary)
- **Current behavior**: Uses `WorkspaceDatasetSelector` for selection but still calls `api.getDatasetVocabulary(selectedDataset!, 500)`.
- **What it should do**: Fetch vocabulary from workspace annotations.
- **Priority**: HIGH

### HIGH-23: Concordance.tsx
- **File**: `frontend/src/pages/analysis/Concordance.tsx`
- **Line**: ~51 (buildConcordance mutation)
- **Current behavior**: Uses `WorkspaceDatasetSelector` but concordance mutation calls `api.buildConcordance(dataset, gloss, contextWindow)` which hits `/datasets/{name}/analysis/concordance`.
- **What it should do**: Run concordance against workspace annotations.
- **Priority**: HIGH

### HIGH-24: Ngrams.tsx
- **File**: `frontend/src/pages/analysis/Ngrams.tsx`
- **Line**: ~55 (useNgrams hook)
- **Current behavior**: Uses `WorkspaceDatasetSelector` but calls `useNgrams` which hits `/datasets/{name}/analysis/ngrams`.
- **What it should do**: Run n-gram analysis against workspace annotations.
- **Priority**: HIGH

### HIGH-25: Cooccurrence.tsx
- **File**: `frontend/src/pages/analysis/Cooccurrence.tsx`
- **Lines**: ~51-64 (useCooccurrenceMatrix, useCooccurrence)
- **Current behavior**: Uses `WorkspaceDatasetSelector` but hooks route to dataset endpoints.
- **What it should do**: Run co-occurrence against workspace annotations.
- **Priority**: HIGH

### HIGH-26: Quality.tsx
- **File**: `frontend/src/pages/analysis/Quality.tsx`
- **Line**: ~65 (useDatasetQuality)
- **Current behavior**: Uses `WorkspaceDatasetSelector` but calls `useDatasetQuality(selectedDataset, 100)` which POSTs to `/api/analysis/quality`.
- **What it should do**: Run quality analysis against workspace data.
- **Priority**: HIGH

### HIGH-27: Embeddings.tsx
- **File**: `frontend/src/pages/analysis/Embeddings.tsx`
- **Lines**: 141 (getEmbeddingVisualization), 180 (computeEmbeddings), 320 (PrerequisiteChecker with datasetName)
- **Current behavior**: Uses `WorkspaceDatasetSelector` but embedding APIs pass dataset name.
- **What it should do**: Use workspace path for embedding computation.
- **Priority**: HIGH

### MEDIUM-3: AnalysisLayout.tsx
- **File**: `frontend/src/pages/analysis/AnalysisLayout.tsx`
- **Lines**: 25, 28
- **Current behavior**: Reads `selectedAnalysisDataset` from appStore to preserve as URL search param.
- **What it should do**: Update to workspace-aware parameter once appStore is migrated.
- **Priority**: MEDIUM (mechanical follow-on from HIGH-3)

---

## Layer 6: Hooks

### HIGH-28: useLinguistic.ts -- all hooks
- **File**: `frontend/src/hooks/useLinguistic.ts`
- **Lines**: 31-203 (entire file)
- **Functions affected**:
  - `useConcordance` (line 31) -> `api.buildConcordance`
  - `useConcordanceMutation` (line 43) -> `api.buildConcordance`
  - `useNgrams` (line 58) -> `api.extractNgrams`
  - `useNgramsMutation` (line 70) -> `api.extractNgrams`
  - `useCooccurrence` (line 85) -> `api.getCooccurrence`
  - `useCooccurrenceMutation` (line 98) -> `api.getCooccurrence`
  - `useCooccurrenceMatrix` (line 115) -> `api.getCooccurrenceMatrix`
  - `useDurationAnalysis` (line 128) -> `api.getDurationAnalysis`
  - `useDurationAnalysisMutation` (line 136) -> `api.getDurationAnalysis`
  - `useMinimalPairs` (line 143) -> `api.findMinimalPairs`
  - `useMinimalPairsMutation` (line 155) -> `api.findMinimalPairs`
  - `useGlossExamples` (line 170) -> `api.getGlossExamples`
  - `useGlossExamplesMutation` (line 182) -> `api.getGlossExamples`
  - `useVocabularyAnalysis` (line 197) -> `api.getDatasetVocabulary`
- **Current behavior**: Every hook passes a `dataset: string` parameter to an `api.*` function that calls `/datasets/{name}/analysis/*`.
- **What it should do**: Accept workspace context instead of dataset name. The underlying API functions need to change first (Layer 3).
- **Priority**: HIGH (but mechanically follows from Layer 3 migration)

### MEDIUM-4: useQuality.ts
- **File**: `frontend/src/hooks/useQuality.ts`
- **Lines**: 86-100 (useDatasetQuality), 106-112 (mutation), 134-149 (useProblemFrames)
- **Current behavior**: POSTs to `/api/analysis/quality` with `{ dataset, limit }` body.
- **What it should do**: Use workspace context instead of dataset name.
- **Priority**: MEDIUM (same pattern as useLinguistic)

---

## Layer 7: Components

### HIGH-29: WorkspaceDatasetSelector.tsx
- **File**: `frontend/src/components/WorkspaceDatasetSelector.tsx`
- **Lines**: 37 (listDatasets), 43 (validateDatasetConnections), 164 (selectedAnalysisDataset from appStore), 176-177 (fallback to selectedAnalysisDataset)
- **Current behavior**: Despite its name, this component still calls `api.listDatasets` and `api.validateDatasetConnections`. It renders dataset buttons from the old API response. It was intended as a migration bridge but remains fully dependent on the old model.
- **What it should do**: Source available data from workspace scan results. Show workspace annotations instead of predefined datasets.
- **Priority**: HIGH (this is the migration bridge -- fixing it unblocks the analysis pages that use it)

### HIGH-30: WorkspaceVideoSelector.tsx
- **File**: `frontend/src/components/segmenter/WorkspaceVideoSelector.tsx`
- **Lines**: 96 (SourceMode includes 'dataset'), 120 (listDatasets), 127 (validateDatasetConnections), 145 (loadDatasetForExtraction)
- **Current behavior**: Has dual mode ('workspace' | 'dataset'). In dataset mode, lists predefined datasets and loads their videos via `/datasets/{name}/videos`.
- **What it should do**: Remove the 'dataset' source mode. All videos come from workspace.
- **Priority**: HIGH

### MEDIUM-5: DatasetSelector.tsx (common)
- **File**: `frontend/src/components/common/DatasetSelector.tsx`
- **Lines**: 37, 185 (listDatasets)
- **Current behavior**: Generic dropdown that fetches from `listDatasets`. Used as a reusable dataset picker.
- **What it should do**: Either remove entirely (if workspace model eliminates need) or convert to workspace-aware selector.
- **Priority**: MEDIUM (depends on whether any page still needs a dataset picker)

### HIGH-31: DatasetComparison.tsx
- **File**: `frontend/src/components/DatasetComparison.tsx`
- **Lines**: 108 (listDatasets), 133 (getDatasetVocabulary), 143 (getDatasetSamples)
- **Current behavior**: Compares vocabulary and sample counts across predefined datasets.
- **What it should do**: May need redesign. In workspace model, comparison across multiple directories could be supported, or this component could compare annotation tiers/subsets.
- **Priority**: HIGH (requires design decision similar to CrossDataset)

### HIGH-32: PrerequisiteChecker.tsx
- **File**: `frontend/src/components/PrerequisiteChecker.tsx`
- **Lines**: 14 (datasetName prop), 31, 51 (getDatasetPrerequisites)
- **Current behavior**: Takes `datasetName` prop, calls `/embeddings/prerequisites/${datasetName}` to check if videos, poses, segments, embeddings exist.
- **What it should do**: Check prerequisites against workspace data instead of named dataset.
- **Priority**: HIGH

### HIGH-33: FeatureConnectionWizard.tsx
- **File**: `frontend/src/components/FeatureConnectionWizard.tsx`
- **Line**: 243 (BSLCP placeholder -- also CRITICAL-2), plus entire component accepts `datasetName` prop
- **Current behavior**: Wizard for connecting feature directories to a predefined dataset.
- **What it should do**: In workspace model, features are discovered during scan. This wizard may be unnecessary or should be reframed as "add feature directory to workspace."
- **Priority**: HIGH

### HIGH-34: GlossSearch.tsx
- **File**: `frontend/src/components/GlossSearch.tsx`
- **Lines**: 78, 247, 253, 301, 337, 343, 349, 359, 364
- **Current behavior**: Searches "across all connected datasets." Shows `result.dataset` in results. References "dataset connections" in UI text.
- **What it should do**: Search within workspace annotations. Remove "connected datasets" terminology.
- **Priority**: HIGH (UI text updates + API routing)

---

## Layer 8: Routing

### HIGH-35: datasets/:datasetName route
- **File**: `frontend/src/App.tsx`
- **Line**: 378
- **Current behavior**: Route `datasets/:datasetName` exists for dataset detail pages.
- **What it should do**: Remove or redirect. There are no "dataset detail" pages in the workspace model.
- **Priority**: HIGH

---

## Layer 9: Extraction

### HIGH-36: useExtractionWizard.ts -- dataset mode
- **File**: `frontend/src/features/extraction/hooks/useExtractionWizard.ts`
- **Lines**: 15 (selectedDataset state), 62-66 (listDatasets query), 146-177 (handleSelectDataset calls loadDatasetForExtraction, sets DataSource type to 'dataset')
- **Current behavior**: Extraction wizard has a "dataset" source type. Users can pick a predefined dataset, which loads its videos via `loadDatasetForExtraction`.
- **What it should do**: Remove dataset source type. Videos come from workspace scan. The `handleSelectDataset` handler should be removed.
- **Priority**: HIGH

---

## Summary: Migration Dependency Order

The migration must proceed bottom-up:

1. **Backend**: Create workspace-aware analysis endpoints (e.g., `/workspace/analysis/concordance` that reads ELAN files from the scanned workspace instead of requiring a dataset loader).

2. **API layer** (`api/index.ts`): Create new workspace-based API functions or modify existing ones to accept workspace path instead of dataset name.

3. **Query keys** (`queryKeys.ts`): Replace dataset-based keys with workspace-based keys.

4. **State** (`appStore.ts`): Remove `DataSourceType = 'dataset'`, `datasetId`/`datasetName` fields, `selectedAnalysisDataset`. Replace with workspace state.

5. **Hooks** (`useLinguistic.ts`, `useQuality.ts`): Update to use workspace context.

6. **Components** (`WorkspaceDatasetSelector`, `WorkspaceVideoSelector`, `DatasetComparison`, etc.): Update to source data from workspace.

7. **Pages** (all analysis pages, extraction wizard): Update to use new hooks and components.

8. **Cleanup**: Remove dead API functions, query keys, routes, and types.

---

## Design Decisions Required

Before implementation, these questions need answers:

1. **CrossDataset analysis**: Does this page survive? In workspace model there is one directory. Should we support scanning multiple directories? Or should cross-dataset mean comparing annotation tiers/signers within one workspace?

2. **DatasetComparison component**: Same question as above.

3. **Backend analysis endpoints**: Should we create new `/workspace/analysis/*` endpoints, or modify existing `/datasets/{name}/analysis/*` to accept a workspace path parameter? The former is cleaner; the latter is less work.

4. **Annotation source**: The old model uses dataset loaders to get annotations. The workspace model discovers ELAN files. Do we parse ELAN files on-the-fly for analysis, or do we convert them to an intermediate format during scan?

5. **Feature discovery**: Features are currently connected per-dataset via the FeatureConnectionWizard. In workspace model, features are auto-discovered during scan. Is the wizard still needed for manual feature path overrides?

6. **Embedding workflow**: Embeddings currently take a `dataset_name`. Should they take a workspace path? Or should the backend internally resolve workspace -> annotations -> embeddings?
