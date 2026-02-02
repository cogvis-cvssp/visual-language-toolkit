# Segmentation Tool Feature Development

## Status: PHASE 2 COMPLETE
**Last Updated:** 2026-02-02
**Feature Lead:** Claude (Agent Orchestrator)

### Phase 1 Status (Design & Initial Implementation)
- **Frontend Agents (10):** ALL COMPLETE
- **Backend Agents (10):** ALL COMPLETE
- **Critic Agent (1):** COMPLETE

### Phase 2 Status (Fix Issues & Integrate)
- **9 Fix/Integration Agents:** 7 COMPLETE, 2 PARTIAL (blocked on bash permissions)
  - BE-1: **COMPLETE** - Fixed CRIT-001, CRIT-002 (session-based segment CRUD, segment IDs)
  - BE-10: **COMPLETE** - Fixed CRIT-003 (path validation in export)
  - FE-8: **COMPLETE** - Fixed MAJ-001, MAJ-002 (state clarification, history persistence)
  - FE-7: PARTIAL - MAJ-004, MAJ-005 (blocked on npm test permissions)
  - FE-4: PARTIAL - MAJ-006, MAJ-007 (blocked on bash permissions)
  - FE-6: **COMPLETE** - Fixed all 12 Minor issues
  - FE-10: **COMPLETE** - Fixed accessibility issues (WCAG 2.1 AA)
  - FE-2: **COMPLETE** - Integrated all components into Segmenter page
  - BE-9: **COMPLETE** - Verification report created

### Final Test Results
- **Backend Tests:** 1072/1075 passed (99.7%)
- **API Tests:** 89/89 passed (100%)
- **TypeScript:** 7 minor warnings (unused imports), no blocking errors

---

## Executive Summary

Building a dedicated **Segmentation Tool** as a standalone workspace tool within VLTK. This tool enables linguists to:
- View existing annotations alongside AI-predicted segments
- Manually adjust, delete, and merge predicted segments
- Export refined segments to ELAN format (as new AI annotation tier, preserving originals)
- Evaluate AI segmentation performance against ground truth

---

## Architecture Overview

### Current State
- **Viewer Page** (`/viewer`): Shows video, poses, and segments in sequence
- **API Endpoints**: `/api/segments/detect`, `/api/segments/evaluate`, `/api/segments/export`, `/api/segments/load`
- **Timeline Components**: `Timeline.tsx`, `MultiTierTimeline.tsx` exist but are view-only

### Target State
```
/tools                    # New Tools Hub
/tools/segmenter          # Segmentation Tool (NEW)
/tools/feature-explorer   # Future: Feature exploration
/tools/pose-editor        # Future: Pose editing
```

---

## Agent Assignments

### Frontend Team (10 Agents)

| Agent ID | Role | Focus Area | Status |
|----------|------|------------|--------|
| FE-1 | Lead UX Designer | Overall tool architecture, user flows | ASSIGNED |
| FE-2 | Component Architect | Component hierarchy, state management | ASSIGNED |
| FE-3 | Timeline Specialist | Interactive timeline with editing | COMPLETE |
| FE-4 | Segment Editor Expert | Drag/resize/merge/delete interactions | COMPLETE |
| FE-5 | ELAN Integration | Export workflow, tier management | COMPLETE |
| FE-6 | Visual Designer | Color schemes, accessibility, polish | COMPLETE |
| FE-7 | Performance Engineer | Large annotation rendering, virtualization | COMPLETE |
| FE-8 | State Manager | Zustand store design, undo/redo | COMPLETE |
| FE-9 | API Integration | React Query hooks, optimistic updates | COMPLETE |
| FE-10 | Testing/QA | Component tests, E2E flows | COMPLETE |

### Backend Team (10 Agents)

| Agent ID | Role | Focus Area | Status |
|----------|------|------------|--------|
| BE-1 | API Architect | Endpoint design, contracts | ASSIGNED |
| BE-2 | Segmentation Expert | Detection algorithm integration | COMPLETE |
| BE-3 | ELAN Specialist | EAF file generation, tier merging | COMPLETE |
| BE-4 | Data Validator | Input validation, error handling | COMPLETE |
| BE-5 | Performance Engineer | Caching, batch operations | COMPLETE |
| BE-6 | File System Expert | Safe file operations, backups | COMPLETE |
| BE-7 | Job Manager | Background segmentation jobs | COMPLETE |
| BE-8 | Metrics Calculator | Evaluation metrics, statistics | COMPLETE |
| BE-9 | Integration Tester | API contract testing | COMPLETE |
| BE-10 | Security Auditor | Path traversal, injection prevention | COMPLETE |

### Critic Agent

| Agent ID | Role | Responsibility |
|----------|------|----------------|
| CRITIC-1 | Design Critic | Challenge UX decisions, find edge cases, code review | COMPLETE |

---

## Feature Requirements

### P0 - Must Have (MVP)

1. **Dual Timeline View**
   - Top bar: Ground truth / existing annotations
   - Bottom bar: AI-predicted segments
   - Synchronized scrolling and zoom

2. **Segment Editing**
   - Drag segment boundaries to adjust timing
   - Click to select segment
   - Delete selected segment
   - Merge adjacent segments

3. **ELAN Export**
   - Export to new `.eaf` file
   - If source ELAN exists: Add as "AI_Segmentation" tier
   - Never overwrite original files (create copies)

4. **Video Sync**
   - Video player synced to timeline
   - Click timeline to seek video
   - Playhead indicator

### P1 - Should Have

5. **Segment Properties Panel**
   - Edit label/gloss
   - View/edit confidence score
   - Add notes/comments

6. **Batch Operations**
   - Select multiple segments
   - Bulk delete/merge
   - Bulk label assignment

7. **Undo/Redo**
   - Full history of edits
   - Keyboard shortcuts (Ctrl+Z, Ctrl+Shift+Z)

8. **Evaluation Metrics**
   - Show precision/recall/F1
   - Boundary tolerance settings
   - Per-segment accuracy coloring

### P2 - Nice to Have

9. **Keyboard Navigation**
   - Arrow keys to move between segments
   - Space to play/pause
   - Enter to split at playhead

10. **Annotation Templates**
    - Pre-defined label sets
    - Auto-suggest based on context

11. **Comparison Mode**
    - Compare two annotation files
    - Highlight differences

---

## Technical Design

### Frontend Components

```
src/
├── pages/
│   └── tools/
│       ├── ToolsHub.tsx           # Tool selector page
│       └── Segmenter/
│           ├── index.tsx          # Main segmenter page
│           ├── SegmenterLayout.tsx
│           ├── components/
│           │   ├── DualTimeline.tsx        # Two-tier timeline
│           │   ├── EditableSegment.tsx     # Draggable segment
│           │   ├── SegmentPropertiesPanel.tsx
│           │   ├── ToolbarActions.tsx      # Delete/merge/export
│           │   ├── VideoSyncPlayer.tsx     # Synced video
│           │   ├── ExportDialog.tsx        # ELAN export options
│           │   ├── MetricsPanel.tsx        # Evaluation metrics
│           │   └── KeyboardShortcuts.tsx
│           ├── hooks/
│           │   ├── useSegmenterState.ts    # Main state hook
│           │   ├── useSegmentEditing.ts    # Edit operations
│           │   ├── useUndoRedo.ts          # History management
│           │   └── useElanExport.ts        # Export logic
│           ├── store/
│           │   └── segmenterStore.ts       # Zustand store
│           └── types.ts
├── stores/
│   └── useSegmenterStore.ts       # Global segmenter state
```

### Backend Endpoints (New/Modified)

```
# Segment Management
PATCH /api/segments/{segment_id}       # Update segment boundaries
DELETE /api/segments/{segment_id}      # Delete segment
POST /api/segments/merge               # Merge multiple segments
POST /api/segments/split               # Split segment at timestamp

# ELAN Export (Enhanced)
POST /api/segments/export/elan         # Export with tier options
GET /api/segments/elan/tiers/{path}    # List tiers in existing file

# Evaluation
POST /api/segments/evaluate            # (existing) Enhanced metrics
GET /api/segments/metrics/summary      # Quick metrics summary
```

### State Management

```typescript
interface SegmenterState {
  // Data
  sourceFile: string | null;
  groundTruthSegments: Segment[];
  predictedSegments: Segment[];

  // Selection
  selectedSegmentIds: string[];

  // Editing
  editHistory: EditAction[];
  historyIndex: number;

  // View
  timelineZoom: number;
  timelineOffset: number;
  playheadPosition: number;

  // Export
  exportConfig: ExportConfig;

  // Actions
  selectSegment(id: string): void;
  updateSegment(id: string, changes: Partial<Segment>): void;
  deleteSegments(ids: string[]): void;
  mergeSegments(ids: string[]): void;
  undo(): void;
  redo(): void;
}
```

---

## Implementation Plan

### Phase 1: Foundation (Current)
- [ ] Create `/tools` route and ToolsHub page
- [ ] Set up Segmenter page structure
- [ ] Create DualTimeline component (view-only)
- [ ] Add basic segment rendering

### Phase 2: Editing
- [ ] Implement segment selection
- [ ] Add drag-to-resize boundaries
- [ ] Implement delete operation
- [ ] Implement merge operation
- [ ] Add undo/redo

### Phase 3: Export
- [ ] Create export dialog
- [ ] Implement ELAN tier detection
- [ ] Add "AI_Segmentation" tier creation
- [ ] Ensure non-destructive saves

### Phase 4: Evaluation
- [ ] Add metrics calculation
- [ ] Create MetricsPanel component
- [ ] Add per-segment accuracy coloring

### Phase 5: Polish
- [ ] Keyboard shortcuts
- [ ] Accessibility audit
- [ ] Performance optimization
- [ ] Documentation

---

## Agent Reports

### FE-1 (Lead UX Designer) Report
*Status: COMPLETE*
**Deliverable:** `/frontend/docs/segmenter-ux-design.md`

**Key Findings:**
- Complete 4-phase user journey: Data Loading -> Review & Comparison -> Editing -> Export
- Detailed wireframe with header, toolbar, workspace, side panel, status bar
- 30+ keyboard shortcuts organized by category
- 5 core design principles: Comparison First, Non-Destructive, Precision, Context, Accessibility
- Error prevention strategies and recovery paths
- Phased implementation priorities (MVP through Polish)

### FE-2 (Component Architect) Report
*Status: COMPLETE*
**Deliverable:** `/frontend/docs/segmenter-component-architecture.md`

**Key Findings:**
- Complete component hierarchy defined (SegmenterPage -> 7 major sub-components)
- Full TypeScript interfaces for all props
- Zustand store design with undo/redo support
- Identified reusable components: VideoPlayer, Timeline, UI primitives
- New components needed: DualTimelineView, TimelineTrack, SegmentHandle, MetricsPanel, ExportPanel
- Three-phase implementation plan: Core -> Editing -> Polish

### BE-1 (API Architect) Report
*Status: COMPLETE*
**Deliverable:** `/docs/api/segmenter-api-spec.md` (891 lines)

**Key Findings:**
- 7 new/enhanced endpoints designed with full OpenAPI-style documentation
- Batch update endpoint for atomic multi-segment edits
- Merge with 4 label strategies (first, last, concatenate, longest)
- Split segment with validation
- ELAN tier management endpoints (list, export, add-tier)
- Quick metrics endpoint for statistics
- Complete Pydantic models and TypeScript interfaces
- Consistent error handling with standardized codes

### CRITIC-1 Report
*Status: COMPLETE*
**Deliverable:** `/CRITIC_REPORT.md`

**Summary of Findings:**

| Severity | Count | Examples |
|----------|-------|----------|
| Critical | 3 | Missing CRUD API endpoints, No segment IDs in backend, Path validation gaps |
| Major | 7 | State duplication, No history persistence, Silent merge failures |
| Minor | 12 | Magic numbers, Zoom not implemented, Missing ARIA labels |

**Critical Issues Requiring Immediate Attention:**

1. **CRIT-001: Missing Segment Persistence API** - Backend lacks PATCH/DELETE/merge/split endpoints. Frontend edits cannot be saved.

2. **CRIT-002: No Segment ID in Backend Model** - `SegmentData` lacks `id` field, causing frontend-backend contract mismatch.

3. **CRIT-003: Unsafe Path Handling** - `/api/segments/export` accepts `output_path` without `validate_path()`.

**Architecture Concerns:**

- State management duplication between `appStore.ts` and domain-specific stores
- Performance utilities exist but aren't integrated into Timeline components
- Keyboard shortcuts defined but not implemented

**Accessibility Gaps (WCAG 2.1 AA):**
- Timeline segments not keyboard accessible
- No visible focus indicators
- Missing ARIA attributes for screen readers

**Recommendations Priority:**

1. **Before Alpha:** Fix 3 critical issues + add save status indication
2. **Before Beta:** Complete store migration, persist undo history, integrate performance utils
3. **Before Release:** Fix all minor issues, accessibility audit, performance testing

**Open Questions for Product Team:**
1. Concurrent editing support needed?
2. Auto-save frequency?
3. Segment overlap policy within same tier?
4. Maximum annotation density target?
5. Offline support requirement?

Full report: `/home/ef0036/Projects/VLT/CRITIC_REPORT.md`

---

## Open Questions

1. Should we support multiple AI prediction tiers (different models)?
2. What's the max annotation density we need to support efficiently?
3. Should keyboard navigation wrap around at timeline ends?
4. How do we handle overlapping segments from different tiers?
5. **(NEW from CRITIC-1)** Should multiple users be able to edit the same annotation file concurrently?
6. **(NEW from CRITIC-1)** How often should auto-save persist changes?
7. **(NEW from CRITIC-1)** Should overlapping segments be allowed within the same tier?
8. **(NEW from CRITIC-1)** Should the tool work offline with local-first sync?

---

## Meeting Notes

### 2026-02-02 - Kickoff
- Agents assigned
- Initial requirements gathered
- Architecture exploration complete

---

## References

- Frontend Architecture: React 18 + TypeScript + Zustand + TanStack Query
- Backend API: FastAPI at `/api/segments/*`
- ELAN Format: XML-based annotation format
- Existing Components: `Timeline.tsx`, `MultiTierTimeline.tsx`, `VideoPlayer.tsx`
