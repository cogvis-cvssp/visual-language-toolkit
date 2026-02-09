# Multi-Workspace + Annotation Display Architecture Plan

Generated: 2026-02-07 by Principal Engineer
Status: DESIGN COMPLETE -- ready for implementation

---

## Table of Contents

1. [Current State Analysis](#1-current-state-analysis)
2. [Architecture Decisions](#2-architecture-decisions)
3. [Feature 1: Multi-Workspace with Video Management](#3-feature-1-multi-workspace-with-video-management)
4. [Feature 2: Annotation Display in Sample Viewer](#4-feature-2-annotation-display-in-sample-viewer)
5. [Feature 3: Ground Truth Annotations in Segmenter](#5-feature-3-ground-truth-annotations-in-segmenter)
6. [Implementation Order and Agent Assignment](#6-implementation-order-and-agent-assignment)
7. [Test Requirements](#7-test-requirements)
8. [Risk Assessment](#8-risk-assessment)

---

## 1. Current State Analysis

### 1.1 Workspace System (Current)

**Backend** (`vltk/api/routers/workspace.py`):
- Single workspace model: one `_workspace_state` dict stored as global module state
- Persisted to `~/.vltk/workspace.json` as a flat JSON blob
- 8 endpoints: scan, status, match, upload, fetch-url, annotator, clear, rescan
- Auto-matching algorithm matches videos to ELAN files by stem
- Supports feature file discovery (H5/HDF5) with type detection
- State structure: `{path, matches, unmatched_videos, unmatched_elan, features, manual_overrides, upload_dir, annotator_id}`

**Frontend** (`frontend/src/stores/workspaceStore.ts`):
- Zustand store with `persist` middleware (key: `vltk-workspace` in localStorage)
- Stores: sourcePath, sourceType, matches, unmatchedVideos, unmatchedElan, features, counts, annotatorId
- `_syncToAppStore()` bridges workspace data to appStore's `dataSource` so existing components work
- On rehydration, syncs to appStore then calls `loadStatus()` from server

**Frontend** (`frontend/src/components/WorkspaceSetup.tsx`):
- Tabs: Directory, Upload, URL
- ResultsPanel shows matched pairs, unmatched items, annotator ID input
- "Use this workspace" button triggers `onComplete` callback

**Frontend** (`frontend/src/pages/Datasets.tsx`):
- Shows `NoWorkspaceView` or `WorkspaceGrid` depending on state
- WorkspaceGrid shows cards with View/Extract/Segment actions
- Cards navigate to viewer/segmenter via `loadInViewer()`/`loadInSegmenter()` from appStore

**Key Limitation**: Only ONE workspace at a time. Switching workspace means scanning a new directory, which replaces all state.

### 1.2 Sample Viewer (Current)

**Page** (`frontend/src/pages/Viewer.tsx`):
- Loads video, pose data (H5), and segments (from extraction, NOT from ELAN annotations)
- `useSegments()` hook loads from H5 segment files, NOT ELAN annotation tiers
- Segments shown in single-tier `Timeline` component at bottom
- Right sidebar shows selected segment properties (label, start, end, tier, confidence)
- NO annotation tier display -- only auto-detected segmentation segments
- When clicking "Segment" from Datasets.tsx, `loadInSegmenter(videoPath, elanPath)` is called but elanPath is used for segmenter, not viewer

**What's Missing**:
- No ELAN annotation loading in the viewer at all
- No multi-tier annotation display
- No way to see the linguistic annotations (gloss, mouthing, translation, etc.) alongside the video

### 1.3 Segmenter (Current)

**Page** (`frontend/src/pages/Segmenter.tsx`):
- Two-track DualTimeline: Ground Truth (top) + Predictions (bottom)
- Ground truth loaded from ELAN file via `useGroundTruthSegmentsApi(elanPath)` which calls `GET /api/segments/load?path=...`
- Backend loads ALL tiers from the ELAN file into the ground truth track
- NO tier selection -- all tiers are dumped into the ground truth lane
- Predictions come from AI segmentation (angles + HaMeR features)
- CompactVideoBar shows selected video + feature badges (ELAN, Angles, HaMeR)
- WorkspaceVideoSelector populates paths from workspace matches

**Backend** (`vltk/api/routers/segments.py`):
- `GET /segments/load?path=...` -- loads ALL segments from ELAN, returns `{metadata, tiers, segments, count}`
- `GET /segments/tiers?path=...` -- returns detailed tier info (tier_id, annotation_count, linguistic_type, parent_ref)
- `GET /segments/elan-info?path=...` -- returns file metadata + tier list + media files
- No endpoint for loading specific tiers (always loads all)

**What's Missing**:
- No tier selector UI -- user cannot choose which tier(s) to use as ground truth
- When a file has many tiers (e.g., gloss-rh, gloss-lh, mouthing, translation, sign-boundary), ALL show as ground truth, which is confusing
- No way to pick one tier as the "reference" for evaluation

### 1.4 ELAN I/O (`vltk/io/elan.py`)

- `read_eaf(path, tiers=None, include_empty=False)` -- already supports tier filtering via `tiers` parameter
- `get_eaf_tiers(path)` -- returns list of tier names
- `get_eaf_tier_info(path)` -- returns detailed tier info (tier_id, linguistic_type, annotation_count, parent_ref, participant)
- `get_eaf_metadata(path)` -- returns full metadata including media files
- Well-designed, safe XML parsing with defusedxml

### 1.5 Data Model

- `Segment(start, end, label, confidence, tier, metadata)` -- core segment type
- `SegmentList` -- collection with `filter_by_tier()`, `tiers` property
- `WorkspaceMatch` -- `{id, video: WorkspaceFileInfo, elan: WorkspaceFileInfo | None, features: [WorkspaceFileInfo]}`
- `WorkspaceScanResponse` -- `{path, matches, unmatched_videos, unmatched_elan, features, counts, annotator_id}`

---

## 2. Architecture Decisions

### AD-1: Multi-Workspace Persistence Model

**Decision**: Named workspaces stored in `~/.vltk/workspaces.json` as a dict keyed by workspace name.

**Rationale**:
- A single JSON file is simpler than multiple files and avoids directory scanning on startup
- Dict keyed by name enables O(1) lookup and natural deduplication
- Migration from current `workspace.json` is straightforward

**Schema**:
```json
{
  "version": 1,
  "active_workspace": "my-project",
  "workspaces": {
    "my-project": {
      "name": "my-project",
      "folder_path": "/home/user/data/sign-language-corpus",
      "created_at": "2026-02-07T10:00:00Z",
      "last_accessed": "2026-02-07T15:30:00Z",
      "annotator_id": "EF",
      "video_refs": [
        {
          "path": "/home/user/data/sign-language-corpus/video1.mp4",
          "detached": false
        },
        {
          "path": "/home/user/data/sign-language-corpus/video2.mp4",
          "detached": true
        }
      ],
      "manual_overrides": {
        "/path/to/video1.mp4": "/path/to/video1.eaf"
      },
      "scan_config": {
        "recursive": true
      }
    }
  }
}
```

**Key Design Points**:
- `video_refs` is a list of `{path, detached}` tuples. When `detached=true`, the video is hidden from the workspace but NOT deleted from the filesystem.
- `folder_path` is the root directory. On startup/rescan, videos found in this directory are merged with `video_refs` (new files discovered get added, detached files stay detached).
- NO file copying or symlinking. All references are absolute paths.
- The `active_workspace` field remembers which workspace was last active.

### AD-2: Video Reference Model (No Copy, No Delete)

**Decision**: Videos are referenced by absolute path. "Detaching" sets `detached: true` on the reference. "Adding" a video from outside the workspace folder creates a reference entry with its absolute path.

**Rationale**:
- Symlinks are filesystem-dependent and fragile across NFS/SMB mounts
- Path references are the simplest model that satisfies the requirements
- The `detached` flag is reversible (user can re-attach)
- The app NEVER deletes or copies files

**Operations**:
- **Scan workspace folder**: Discover videos in `folder_path`, create refs for new ones, respect `detached` flag for existing ones
- **Add external video**: Create a ref with `path` pointing outside `folder_path`, `detached: false`
- **Detach video**: Set `detached: true` on the ref. Video disappears from UI but file is untouched.
- **Re-attach video**: Set `detached: false`. Only works if file still exists at path.
- **Remove reference**: Delete the ref entry entirely. File is untouched.

### AD-3: Annotation Display in Viewer -- Use Existing /segments/load Endpoint

**Decision**: Reuse the existing `GET /api/segments/load?path=...` endpoint, which already returns all segments with tier information, plus optionally filter by tiers with a new query param `GET /api/segments/load?path=...&tiers=gloss,mouthing`.

**Rationale**:
- The `/segments/load` endpoint already parses ELAN files via `read_eaf()` and returns segments with tier info
- Adding an optional `tiers` query parameter is minimal backend work since `read_eaf()` already supports tier filtering
- No new endpoint needed

**Frontend Changes**:
- New `AnnotationPanel` component that renders multi-tier annotation display
- Each tier gets its own row in a timeline-like view below the video
- Viewer page detects when a video has an associated ELAN file (from workspace match) and auto-loads annotations

### AD-4: Segmenter Tier Selection -- Client-Side Filtering

**Decision**: Load all tiers from the ELAN file (as currently done), then let the user select which tier(s) to use as ground truth via a dropdown/checkbox UI. Filter client-side.

**Rationale**:
- ELAN files are typically small (KB to low MB), so loading all tiers is not a performance concern
- Client-side filtering provides instant feedback without round-trips
- The tier list is already available from the `/segments/load` response
- Server-side filtering would require managing state about which tiers are selected

**Flow**:
1. User selects video in segmenter (elanPath gets populated from workspace match)
2. Clicking "Load GT" calls `/segments/load?path=...` -- returns ALL segments with tier info
3. New `TierSelector` component appears showing available tiers with annotation counts
4. User selects desired tier(s) -- default: all tiers
5. `groundTruthSegments` are filtered client-side by selected tiers
6. DualTimeline renders only the filtered segments in the ground truth track
7. Evaluation runs only against selected tier segments

### AD-5: Migration Strategy from Single to Multi-Workspace

**Decision**: On first startup with the new code, migrate `~/.vltk/workspace.json` to `~/.vltk/workspaces.json` automatically. The existing workspace becomes a workspace named "Default".

**Rationale**:
- Seamless upgrade for existing users
- No data loss
- The old file is left in place (not deleted) as a backup

---

## 3. Feature 1: Multi-Workspace with Video Management

### 3.1 Backend Changes

#### 3.1.1 New Data Models (`vltk/api/models.py`)

```python
class VideoRef(BaseModel):
    """Reference to a video file (by path, no copying)."""
    path: str
    detached: bool = False

class WorkspaceConfig(BaseModel):
    """Configuration for a single named workspace."""
    name: str
    folder_path: str
    created_at: str
    last_accessed: str
    annotator_id: str = ""
    video_refs: list[VideoRef] = Field(default_factory=list)
    manual_overrides: dict[str, str | None] = Field(default_factory=dict)
    scan_config: dict[str, Any] = Field(default_factory=lambda: {"recursive": True})

class WorkspacesFile(BaseModel):
    """Top-level structure for ~/.vltk/workspaces.json."""
    version: int = 1
    active_workspace: str | None = None
    workspaces: dict[str, WorkspaceConfig] = Field(default_factory=dict)

class CreateWorkspaceRequest(BaseModel):
    """Request to create a new workspace."""
    name: str
    folder_path: str
    recursive: bool = True

class SwitchWorkspaceRequest(BaseModel):
    """Request to switch to a different workspace."""
    name: str

class DetachVideoRequest(BaseModel):
    """Request to detach (hide) a video from a workspace."""
    video_path: str

class AddVideoRefRequest(BaseModel):
    """Request to add a video reference to the workspace."""
    video_path: str

class WorkspaceListItem(BaseModel):
    """Summary of a workspace for the list endpoint."""
    name: str
    folder_path: str
    video_count: int
    last_accessed: str

class WorkspaceListResponse(BaseModel):
    """Response listing all workspaces."""
    workspaces: list[WorkspaceListItem]
    active_workspace: str | None = None
```

#### 3.1.2 Workspace Router Refactor (`vltk/api/routers/workspace.py`)

Replace the singleton `_workspace_state` dict with a `WorkspacesManager` class that:
- Loads from `~/.vltk/workspaces.json`
- Maintains one "active workspace" at a time
- Delegates to existing `_scan_directory()` and `_auto_match()` functions (these don't change)

**New Endpoints**:
| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/api/workspace/list` | List all workspaces (name, folder, video count, last accessed) |
| `POST` | `/api/workspace/create` | Create a new named workspace from a folder path |
| `POST` | `/api/workspace/switch` | Switch active workspace by name |
| `DELETE` | `/api/workspace/{name}` | Delete a workspace config (NOT files) |
| `POST` | `/api/workspace/detach-video` | Mark a video as detached in active workspace |
| `POST` | `/api/workspace/reattach-video` | Mark a detached video as active again |
| `POST` | `/api/workspace/add-video` | Add an external video ref to active workspace |
| `PUT` | `/api/workspace/rename` | Rename a workspace |

**Modified Endpoints** (keep existing, adjust behavior):
| Method | Path | Change |
|--------|------|--------|
| `POST` | `/api/workspace/scan` | Now scans into the active workspace. If no active workspace, creates "Default". |
| `GET` | `/api/workspace/status` | Returns active workspace status. Response includes `workspace_name` field. |
| `PATCH` | `/api/workspace/match` | Operates on active workspace |
| `POST` | `/api/workspace/upload` | Uploads to active workspace |
| `POST` | `/api/workspace/fetch-url` | Downloads to active workspace |
| `PUT` | `/api/workspace/annotator` | Sets annotator on active workspace |
| `DELETE` | `/api/workspace/clear` | Clears only the active workspace |
| `POST` | `/api/workspace/rescan` | Rescans the active workspace folder |

**Filtering Logic**:
When building the scan response, filter out videos where `video_refs[path].detached == true`. Detached videos are excluded from matches and unmatched_videos lists.

**Migration**:
```python
def _migrate_v0_to_v1():
    """Migrate old workspace.json to new workspaces.json format."""
    old_path = _VLTK_DIR / "workspace.json"
    new_path = _VLTK_DIR / "workspaces.json"

    if new_path.exists() or not old_path.exists():
        return  # Already migrated or nothing to migrate

    with open(old_path) as f:
        old_data = json.load(f)

    workspace_name = "Default"
    new_data = {
        "version": 1,
        "active_workspace": workspace_name,
        "workspaces": {
            workspace_name: {
                "name": workspace_name,
                "folder_path": old_data.get("path", ""),
                "created_at": datetime.now().isoformat(),
                "last_accessed": datetime.now().isoformat(),
                "annotator_id": old_data.get("annotator_id", ""),
                "video_refs": [],  # Will be populated on next scan
                "manual_overrides": old_data.get("manual_overrides", {}),
                "scan_config": {"recursive": True},
            }
        }
    }

    with open(new_path, "w") as f:
        json.dump(new_data, f, indent=2)
```

#### 3.1.3 Response Changes

Add `workspace_name` field to `WorkspaceScanResponse`:
```python
class WorkspaceScanResponse(BaseModel):
    workspace_name: str = ""  # NEW: name of active workspace
    path: str
    matches: list[WorkspaceMatch]
    unmatched_videos: list[WorkspaceFileInfo]
    unmatched_elan: list[WorkspaceFileInfo]
    features: list[WorkspaceFileInfo]
    counts: dict[str, int] = Field(default_factory=dict)
    annotator_id: str = ""
```

### 3.2 Frontend Changes

#### 3.2.1 Workspace Store (`frontend/src/stores/workspaceStore.ts`)

Add multi-workspace state:
```typescript
interface WorkspaceState {
  // Existing fields remain

  // NEW: Multi-workspace state
  workspaces: WorkspaceListItem[]
  activeWorkspaceName: string | null

  // NEW: Actions
  listWorkspaces: () => Promise<void>
  createWorkspace: (name: string, folderPath: string, recursive?: boolean) => Promise<void>
  switchWorkspace: (name: string) => Promise<void>
  deleteWorkspace: (name: string) => Promise<void>
  renameWorkspace: (oldName: string, newName: string) => Promise<void>
  detachVideo: (videoPath: string) => Promise<void>
  reattachVideo: (videoPath: string) => Promise<void>
  addVideoRef: (videoPath: string) => Promise<void>
}
```

Persist `activeWorkspaceName` and `workspaces` in the partialize config.

#### 3.2.2 API Functions (`frontend/src/api/index.ts`)

Add new API functions:
```typescript
export async function listWorkspaces(): Promise<WorkspaceListResponse> { ... }
export async function createWorkspace(name: string, folderPath: string, recursive?: boolean): Promise<WorkspaceScanResponse> { ... }
export async function switchWorkspace(name: string): Promise<WorkspaceScanResponse> { ... }
export async function deleteWorkspace(name: string): Promise<{ status: string }> { ... }
export async function renameWorkspace(oldName: string, newName: string): Promise<{ status: string }> { ... }
export async function detachVideo(videoPath: string): Promise<WorkspaceScanResponse> { ... }
export async function reattachVideo(videoPath: string): Promise<WorkspaceScanResponse> { ... }
export async function addVideoRef(videoPath: string): Promise<WorkspaceScanResponse> { ... }
```

#### 3.2.3 Workspace Selector Component (NEW)

New `WorkspaceSwitcher` component in the top navigation or sidebar:
- Dropdown showing all workspace names with last-accessed time
- "+" button to create new workspace
- Current workspace highlighted
- Clicking a workspace calls `switchWorkspace()` and reloads data

#### 3.2.4 Datasets Page (`frontend/src/pages/Datasets.tsx`)

Changes to `Datasets.tsx`:
- `WorkspaceHeader` shows workspace name + switcher dropdown
- "Clear" button becomes per-workspace (removes workspace from list, does NOT delete files)
- Video cards get a "Detach" action (remove from workspace without deleting)
- New "Add Video" button to reference external videos

#### 3.2.5 Video Card Changes

`WorkspaceItemCard` gets:
- "Detach" action in the action bar (hides from workspace, no file deletion)
- Tooltip clarifying "Remove from workspace (file is not deleted)"
- Visual distinction for externally-referenced videos (not in workspace folder)

---

## 4. Feature 2: Annotation Display in Sample Viewer

### 4.1 Backend Changes

#### 4.1.1 Modify Segments Load Endpoint

Add optional `tiers` query parameter to `GET /api/segments/load`:

```python
@router.get("/load")
async def load_segments(path: str, tiers: str | None = None):
    """Load segments from ELAN file, optionally filtering by tier names.

    Args:
        path: Path to ELAN file
        tiers: Comma-separated tier names to load (all if omitted)
    """
    eaf_path = validate_path(path, must_exist=True)

    tier_filter = None
    if tiers:
        tier_filter = [t.strip() for t in tiers.split(",") if t.strip()]

    from vltk.io.elan import get_eaf_metadata, read_eaf

    metadata = get_eaf_metadata(eaf_path)
    segments = read_eaf(eaf_path, tiers=tier_filter)

    return {
        "metadata": metadata,
        "tiers": metadata.get("tiers", []),  # Always return ALL available tiers
        "segments": [
            SegmentData(
                start=s.start,
                end=s.end,
                label=s.label,
                confidence=s.confidence,
                tier=s.tier,
            )
            for s in segments
        ],
        "count": len(segments),
    }
```

This is backward-compatible -- existing calls without `tiers` continue to work.

### 4.2 Frontend Changes

#### 4.2.1 New Hook: `useAnnotations`

Create `frontend/src/hooks/useAnnotations.ts`:

```typescript
import { useQuery } from '@tanstack/react-query'
import * as api from '@/api'

interface AnnotationData {
  tiers: string[]           // All available tiers
  segments: Segment[]       // Loaded segments (filtered by selected tiers)
  metadata: {
    author?: string
    date?: string
    media_files?: Array<{ url?: string; mime_type?: string }>
  }
  count: number
}

export function useAnnotations(
  elanPath: string | undefined,
  selectedTiers?: string[],
  enabled = true
) {
  const tiersParam = selectedTiers?.join(',')

  return useQuery<AnnotationData>({
    queryKey: ['annotations', elanPath, tiersParam],
    queryFn: async () => {
      if (!elanPath) throw new Error('Path required')
      // Reuse existing endpoint with optional tiers filter
      const params = new URLSearchParams({ path: elanPath })
      if (tiersParam) params.set('tiers', tiersParam)
      const response = await fetch(`/api/segments/load?${params}`)
      if (!response.ok) throw new Error('Failed to load annotations')
      return response.json()
    },
    enabled: enabled && !!elanPath,
    staleTime: 5 * 60 * 1000,
  })
}
```

#### 4.2.2 New Component: `AnnotationTierDisplay`

Create `frontend/src/components/viewer/AnnotationTierDisplay.tsx`:

This component renders annotation tiers as horizontal lanes stacked vertically, similar to ELAN's timeline view:

```
[gloss-rh]     |=HELLO=|    |=WORLD=|        |=THANK=|
[gloss-lh]        |=POINT=|       |=YOU=|
[mouthing]     |=hello=|    |=world=|
[translation]  |====Hello world!====|  |=Thank you=|
```

Design:
- Each tier is a horizontal bar with a label on the left (tier name)
- Segments are colored blocks positioned by start/end time
- Labels shown inside segments when space permits
- Clicking a segment seeks video to that time
- Tier visibility toggles (checkboxes)
- Synchronized with video playhead (vertical line indicator)
- Reuses existing `Timeline` component styling patterns

Props:
```typescript
interface AnnotationTierDisplayProps {
  segments: Segment[]         // All loaded segments (multi-tier)
  tiers: string[]             // Available tier names
  visibleTiers: string[]      // Currently visible tiers
  onVisibleTiersChange: (tiers: string[]) => void
  duration: number
  currentTime: number
  onSeek: (time: number) => void
  zoom?: number
  className?: string
}
```

#### 4.2.3 Viewer Page Changes (`frontend/src/pages/Viewer.tsx`)

1. **Detect ELAN annotations**: When `currentVideoPath` is set, check workspace matches for an associated ELAN file.

2. **Add annotation state**:
```typescript
const [elanPath, setElanPath] = useState<string | undefined>()
const [visibleAnnotationTiers, setVisibleAnnotationTiers] = useState<string[]>([])

// Auto-detect ELAN from workspace
useEffect(() => {
  if (!currentVideoPath) return
  const match = workspaceStore.matches.find(m => m.video.path === currentVideoPath)
  if (match?.elan?.path) {
    setElanPath(match.elan.path)
  }
}, [currentVideoPath])

const { data: annotationData } = useAnnotations(elanPath)

// Initialize visible tiers when data loads
useEffect(() => {
  if (annotationData?.tiers && visibleAnnotationTiers.length === 0) {
    setVisibleAnnotationTiers(annotationData.tiers)
  }
}, [annotationData?.tiers])
```

3. **Add toolbar toggle**: New "ANNOT" button next to existing POSE/SEGS buttons:
```tsx
<Button
  variant={showAnnotations ? 'default' : 'outline'}
  size="sm"
  onClick={() => setShowAnnotations(!showAnnotations)}
  disabled={!elanPath}
>
  <FileText className="w-3 h-3 mr-1" />
  ANNOT
</Button>
```

4. **Render AnnotationTierDisplay** below the video/pose panels, above or alongside the existing Timeline:
```tsx
{showAnnotations && annotationData && (
  <Card variant="technical">
    <CardHeader className="py-2 px-3">
      <CardTitle className="text-xs font-mono flex items-center gap-2">
        <FileText className="w-3 h-3" />
        ANNOTATIONS
        <span className="text-[10px] text-muted-foreground ml-2">
          {annotationData.count} annotations across {annotationData.tiers.length} tiers
        </span>
      </CardTitle>
    </CardHeader>
    <CardContent className="py-3 px-3 overflow-x-auto">
      <AnnotationTierDisplay
        segments={annotationData.segments}
        tiers={annotationData.tiers}
        visibleTiers={visibleAnnotationTiers}
        onVisibleTiersChange={setVisibleAnnotationTiers}
        duration={duration}
        currentTime={currentTime}
        onSeek={handleSeek}
        zoom={timelineZoom}
      />
    </CardContent>
  </Card>
)}
```

---

## 5. Feature 3: Ground Truth Annotations in Segmenter

### 5.1 Backend Changes

None required beyond the `tiers` query parameter added in Feature 2 (section 4.1.1).

### 5.2 Frontend Changes

#### 5.2.1 New Component: `TierSelector`

Create `frontend/src/components/segmenter/TierSelector.tsx`:

A compact dropdown/popover that shows:
- Checkbox list of available tiers
- Each tier shows: name + annotation count
- "Select All" / "Deselect All" buttons
- Appears when ELAN file is loaded

```typescript
interface TierSelectorProps {
  availableTiers: Array<{ name: string; count: number }>
  selectedTiers: string[]
  onSelectedTiersChange: (tiers: string[]) => void
  className?: string
}
```

Design considerations:
- Default selection: ALL tiers (preserves current behavior)
- When only one tier is selected, it becomes the "reference tier" for evaluation
- The selector appears inline in the toolbar, compact enough for the header bar

#### 5.2.2 Segmenter Page Changes (`frontend/src/pages/Segmenter.tsx`)

1. **Add tier selection state**:
```typescript
const [availableTiers, setAvailableTiers] = useState<Array<{ name: string; count: number }>>([])
const [selectedGTTiers, setSelectedGTTiers] = useState<string[]>([])
```

2. **Update ground truth loading**:

When `useGroundTruthSegmentsApi(elanPath)` returns data, extract tier info:
```typescript
// In the onSuccess callback for useGroundTruthSegmentsApi:
onSuccess: (data) => {
  setGroundTruthSegments(data.segments)

  // Build tier info from loaded segments
  const tierCounts = new Map<string, number>()
  data.segments.forEach(s => {
    tierCounts.set(s.tier, (tierCounts.get(s.tier) || 0) + 1)
  })

  const tierInfo = Array.from(tierCounts.entries()).map(([name, count]) => ({
    name,
    count,
  }))
  setAvailableTiers(tierInfo)

  // Default: select all tiers
  setSelectedGTTiers(tierInfo.map(t => t.name))
}
```

3. **Filter ground truth by selected tiers**:
```typescript
const filteredGTSegments = useMemo(() => {
  if (selectedGTTiers.length === 0) return gtSegments
  return gtSegments.filter(s => selectedGTTiers.includes(s.tier))
}, [gtSegments, selectedGTTiers])
```

4. **Pass filtered segments to DualTimeline**:
```tsx
<DualTimeline
  groundTruthSegments={filteredGTSegments}  // Was: gtSegments
  predictionSegments={predSegments}
  ...
/>
```

5. **Add TierSelector to toolbar**:

Place next to the "Load GT" button in the header:
```tsx
{availableTiers.length > 0 && (
  <TierSelector
    availableTiers={availableTiers}
    selectedTiers={selectedGTTiers}
    onSelectedTiersChange={setSelectedGTTiers}
  />
)}
```

6. **Update evaluation to use selected tiers**:

The `handleEvaluate` function should use `filteredGTSegments` instead of `gtSegments` for client-side evaluation.

#### 5.2.3 Auto-Load from Workspace

When a video is selected from WorkspaceVideoSelector and it has an ELAN file paired:
1. Set `elanPath` from the workspace match
2. Automatically trigger "Load GT" (call `refetchGroundTruth()`)
3. Tier selector populates and shows all tiers selected

This makes the flow seamless: select video -> annotations auto-appear in ground truth track.

---

## 6. Implementation Order and Agent Assignment

### Phase 1: Backend Foundation (Backend Engineer)

**Priority: HIGH | Estimated effort: 1 session**

1. **Add `tiers` query param to `/segments/load`** (Feature 2 prereq)
   - File: `vltk/api/routers/segments.py` line 682
   - Minimal change: parse comma-separated `tiers` param, pass to `read_eaf()`
   - Tests: `tests/api/test_segments.py`

2. **Refactor workspace to multi-workspace model**
   - File: `vltk/api/routers/workspace.py` (major refactor)
   - File: `vltk/api/models.py` (new models)
   - New persistence: `~/.vltk/workspaces.json`
   - Migration function for old `workspace.json`
   - All new endpoints (list, create, switch, delete, rename, detach, reattach, add-video)
   - Existing endpoints adapted to operate on "active workspace"
   - Tests: `tests/test_workspace.py` (extend from 84 tests to ~130)

### Phase 2: Frontend - Annotations (Frontend Engineer)

**Priority: HIGH | Estimated effort: 1 session**

3. **Create `useAnnotations` hook**
   - File: `frontend/src/hooks/useAnnotations.ts`
   - Calls `/segments/load?path=...&tiers=...`

4. **Create `AnnotationTierDisplay` component**
   - File: `frontend/src/components/viewer/AnnotationTierDisplay.tsx`
   - Multi-tier horizontal timeline lanes
   - Tier visibility toggles
   - Segment labels, colors, click-to-seek

5. **Integrate annotations into Viewer page**
   - File: `frontend/src/pages/Viewer.tsx`
   - Auto-detect ELAN from workspace match
   - ANNOT toggle button
   - AnnotationTierDisplay below video

6. **Create `TierSelector` component**
   - File: `frontend/src/components/segmenter/TierSelector.tsx`
   - Checkbox list with tier names and counts

7. **Integrate tier selector into Segmenter**
   - File: `frontend/src/pages/Segmenter.tsx`
   - Tier state management
   - Filter ground truth by selected tiers
   - Update evaluation to use filtered segments
   - Auto-load when video selected from workspace

### Phase 3: Frontend - Multi-Workspace (Frontend Engineer)

**Priority: MEDIUM | Estimated effort: 1 session**

8. **Update workspace store for multi-workspace**
   - File: `frontend/src/stores/workspaceStore.ts`
   - New state: workspaces list, active workspace name
   - New actions: list, create, switch, delete, rename, detach, reattach, add-video

9. **Update API functions**
   - File: `frontend/src/api/index.ts`
   - New workspace API functions

10. **Create WorkspaceSwitcher component**
    - New file: `frontend/src/components/WorkspaceSwitcher.tsx`
    - Dropdown in sidebar/nav showing workspaces

11. **Update Datasets page**
    - File: `frontend/src/pages/Datasets.tsx`
    - Workspace name in header
    - Detach/reattach actions on video cards
    - Workspace switcher integration

12. **Update WorkspaceSetup component**
    - File: `frontend/src/components/WorkspaceSetup.tsx`
    - "Workspace Name" input field when creating
    - Validation for duplicate names

### Phase 4: Testing and Polish

**Priority: MEDIUM | Estimated effort: 0.5 session**

13. **Backend tests** (Test Engineer)
    - Multi-workspace CRUD operations
    - Migration from v0 to v1
    - Detach/reattach logic
    - Tier filtering on segments/load

14. **Frontend component tests**
    - AnnotationTierDisplay rendering
    - TierSelector interaction
    - WorkspaceSwitcher behavior

---

## 7. Test Requirements

### 7.1 Backend Tests (extend `tests/test_workspace.py`)

```
# Multi-workspace lifecycle
test_create_workspace_creates_persisted_config
test_create_workspace_scans_folder
test_create_workspace_duplicate_name_error
test_list_workspaces_empty
test_list_workspaces_multiple
test_switch_workspace_updates_active
test_switch_workspace_nonexistent_error
test_delete_workspace_removes_config
test_delete_workspace_does_not_delete_files
test_rename_workspace

# Video management
test_detach_video_hides_from_results
test_detach_video_does_not_delete_file
test_reattach_video_shows_in_results
test_reattach_video_nonexistent_error
test_add_video_ref_external_path
test_add_video_ref_duplicate_ignored
test_scan_respects_detached_flag
test_rescan_discovers_new_videos
test_rescan_preserves_detached_state

# Migration
test_migrate_v0_to_v1_creates_default_workspace
test_migrate_v0_to_v1_preserves_manual_overrides
test_migrate_v0_to_v1_noop_if_already_migrated
test_migrate_v0_to_v1_noop_if_no_old_file

# Persistence
test_workspace_state_survives_restart
test_active_workspace_persists
test_detached_videos_persist

# Existing endpoints work with multi-workspace
test_scan_creates_default_workspace_if_none
test_status_returns_active_workspace
test_match_operates_on_active_workspace
test_clear_clears_only_active_workspace
```

### 7.2 Backend Tests (extend `tests/api/test_segments.py`)

```
# Tier filtering
test_load_segments_all_tiers_by_default
test_load_segments_filter_single_tier
test_load_segments_filter_multiple_tiers
test_load_segments_nonexistent_tier_returns_empty
test_load_segments_tiers_param_empty_string_returns_all
```

### 7.3 Frontend Tests

```
# AnnotationTierDisplay
test_renders_all_tiers
test_tier_visibility_toggle
test_click_segment_seeks_video
test_handles_empty_segments
test_handles_single_tier

# TierSelector
test_renders_all_tiers_with_counts
test_select_all_deselect_all
test_individual_tier_toggle
test_at_least_one_tier_selected

# WorkspaceSwitcher
test_shows_workspace_list
test_switch_workspace
test_create_new_workspace
test_delete_workspace_confirmation
```

---

## 8. Risk Assessment

### 8.1 Risks and Mitigations

| Risk | Severity | Mitigation |
|------|----------|------------|
| Multi-workspace migration corrupts state | HIGH | Migration function writes new file, never deletes old file. Tests cover migration edge cases. |
| Detached videos re-appear after rescan | MEDIUM | Detach state is stored in workspace config, not derived from scan. Rescan explicitly checks detach list. |
| Large ELAN files slow down viewer | LOW | ELAN files are typically KB-sized. If needed, add server-side tier filtering (already designed). |
| Breaking existing workspace behavior | HIGH | All existing endpoints continue to work. Multi-workspace is additive. "Default" workspace created on migration. |
| Frontend state synchronization across stores | MEDIUM | workspaceStore remains the source of truth, bridges to appStore via `_syncToAppStore()`. No new cross-store dependencies. |
| Path references break if files move | LOW | By design -- user is responsible for file locations. Rescan detects missing files and flags them. |

### 8.2 Deferred Concerns

- **Cross-workspace analysis**: Not in scope. Analysis always operates on the active workspace.
- **Workspace sharing/export**: Not in scope. Workspaces are local-only.
- **Video thumbnails**: Not in scope. Could be added later as workspace enhancement.
- **Workspace templates**: Not in scope. Could add preset tier configurations later.

---

## Appendix A: File Change Summary

### Backend Files Modified
| File | Change Type |
|------|-------------|
| `vltk/api/routers/workspace.py` | MAJOR REFACTOR -- multi-workspace support |
| `vltk/api/models.py` | ADD -- new workspace models (~60 lines) |
| `vltk/api/routers/segments.py` | MINOR -- add `tiers` param to `/load` endpoint |
| `tests/test_workspace.py` | EXTEND -- ~45 new tests |
| `tests/api/test_segments.py` | EXTEND -- ~5 new tests |

### Frontend Files Modified
| File | Change Type |
|------|-------------|
| `frontend/src/api/index.ts` | ADD -- 8 new workspace API functions, update types |
| `frontend/src/stores/workspaceStore.ts` | EXTEND -- multi-workspace state and actions |
| `frontend/src/pages/Viewer.tsx` | EXTEND -- annotation display integration |
| `frontend/src/pages/Segmenter.tsx` | EXTEND -- tier selector, auto-load |
| `frontend/src/pages/Datasets.tsx` | EXTEND -- workspace name, detach actions |
| `frontend/src/components/WorkspaceSetup.tsx` | EXTEND -- workspace naming |

### Frontend Files Created
| File | Description |
|------|-------------|
| `frontend/src/hooks/useAnnotations.ts` | Hook for loading ELAN annotations |
| `frontend/src/components/viewer/AnnotationTierDisplay.tsx` | Multi-tier annotation timeline |
| `frontend/src/components/segmenter/TierSelector.tsx` | Tier selection dropdown |
| `frontend/src/components/WorkspaceSwitcher.tsx` | Workspace switching dropdown |

---

## Appendix B: Data Flow Diagrams

### Annotation Display in Viewer

```
User selects video in workspace grid
  -> Datasets.tsx calls loadInViewer(videoPath)
  -> Viewer.tsx receives via pendingNavigation
  -> Viewer checks workspace matches for elanPath
  -> useAnnotations(elanPath) calls GET /segments/load?path=elanPath
  -> Backend: read_eaf(path) returns segments with tier info
  -> AnnotationTierDisplay renders multi-tier timeline
  -> User clicks segment -> video seeks to segment.start
```

### Ground Truth with Tier Selection in Segmenter

```
User selects video in WorkspaceVideoSelector
  -> elanPath auto-populated from workspace match
  -> "Load GT" clicked or auto-triggered
  -> useGroundTruthSegmentsApi(elanPath) calls GET /segments/load?path=elanPath
  -> ALL segments returned with tier info
  -> TierSelector shows available tiers with counts
  -> User selects desired tier(s)
  -> filteredGTSegments = gtSegments.filter(s => selectedTiers.includes(s.tier))
  -> DualTimeline renders filteredGTSegments in ground truth track
  -> Evaluation uses filteredGTSegments only
```

### Multi-Workspace Switching

```
User clicks WorkspaceSwitcher dropdown
  -> Lists workspaces from GET /workspace/list
  -> User clicks workspace name
  -> POST /workspace/switch {name: "corpus-2"}
  -> Backend: sets active_workspace, loads workspace config, scans folder
  -> Returns WorkspaceScanResponse with workspace_name
  -> workspaceStore._applyResponse() updates state
  -> _syncToAppStore() bridges to appStore.dataSource
  -> Datasets page re-renders with new workspace data
```

### Video Detach/Reattach

```
User clicks "Detach" on video card
  -> POST /workspace/detach-video {video_path: "/path/to/video.mp4"}
  -> Backend: sets video_refs[path].detached = true, re-runs matching
  -> Video excluded from matches/unmatched lists
  -> Returns updated WorkspaceScanResponse
  -> UI removes video card (file untouched on disk)

User clicks "Show detached" toggle
  -> Client-side filter shows detached videos with muted styling
  -> "Reattach" button available on detached video cards
  -> POST /workspace/reattach-video {video_path: "/path/to/video.mp4"}
  -> Backend: sets detached = false, file must still exist
  -> Video reappears in normal workspace view
```
