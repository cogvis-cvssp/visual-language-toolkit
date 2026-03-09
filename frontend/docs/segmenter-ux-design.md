# SLTK Segmentation Tool - UX Design Document

**Author:** Lead UX Designer (FE-1)
**Version:** 1.0
**Date:** 2026-02-02
**Status:** Draft for Review

---

## Executive Summary

The Segmentation Tool is a dedicated workspace for linguists to evaluate AI-predicted sign language segmentation against ground truth annotations. This document defines the complete user experience, including user flows, layout specifications, interaction patterns, and design principles.

### Target Users

1. **Sign Language Linguists** - Primary users who evaluate segmentation quality and refine boundaries
2. **Corpus Annotators** - Review AI predictions and correct errors
3. **ML Researchers** - Analyze segmentation model performance metrics

### Core Value Proposition

Enable efficient comparison of AI predictions against ground truth, with tools to:
- Visually compare segment boundaries side-by-side
- Edit and refine AI predictions
- Calculate and display evaluation metrics
- Export refined annotations for training data improvement

---

## 1. User Flow Document

### 1.1 Complete User Journey Map

```
Entry Points:
├── Dashboard "Evaluate Segmentation" quick action
├── Viewer page "Compare Segments" button
├── Analysis > Quality > "Segmentation Evaluation" link
├── Direct navigation: /segmenter
└── URL with params: /segmenter?gt=path&pred=path&video=path

Main Flow:
┌─────────────────────────────────────────────────────────────────┐
│ PHASE 1: DATA LOADING                                           │
│                                                                 │
│  1.1 User arrives at Segmentation Tool                          │
│      └─→ Show empty state with clear data loading options       │
│                                                                 │
│  1.2 Load Ground Truth                                          │
│      ├─→ Option A: Select from connected dataset annotation     │
│      ├─→ Option B: Browse local .eaf/.json file                 │
│      └─→ Option C: Paste file path directly                     │
│                                                                 │
│  1.3 Load AI Predictions                                        │
│      ├─→ Option A: Select from extraction output                │
│      ├─→ Option B: Browse local segment file                    │
│      ├─→ Option C: Run segmentation model on-demand             │
│      └─→ Option D: Paste file path directly                     │
│                                                                 │
│  1.4 Load Video (Optional but recommended)                      │
│      ├─→ Auto-detect from ground truth metadata                 │
│      ├─→ Manual selection from data source                      │
│      └─→ Browse local video file                                │
│                                                                 │
│  1.5 System validates data compatibility                        │
│      ├─→ Check duration alignment                               │
│      ├─→ Check tier compatibility                               │
│      └─→ Show warnings for mismatches                           │
└─────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────┐
│ PHASE 2: REVIEW & COMPARISON                                    │
│                                                                 │
│  2.1 View dual timelines                                        │
│      ├─→ Ground truth on top track                              │
│      ├─→ AI predictions on bottom track                         │
│      └─→ Color-coded boundary alignment indicators              │
│                                                                 │
│  2.2 Navigate through segments                                  │
│      ├─→ Click segment to jump to position                      │
│      ├─→ Use keyboard to step through mismatches                │
│      └─→ Filter view to show only errors                        │
│                                                                 │
│  2.3 View metrics dashboard                                     │
│      ├─→ Boundary F1, Precision, Recall                         │
│      ├─→ Mean IoU per tier                                      │
│      └─→ Error distribution visualization                       │
└─────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────┐
│ PHASE 3: EDITING & REFINEMENT                                   │
│                                                                 │
│  3.1 Select segment to edit                                     │
│      ├─→ Click on prediction segment                            │
│      └─→ Segment details appear in properties panel             │
│                                                                 │
│  3.2 Adjust boundaries                                          │
│      ├─→ Drag segment edges with mouse                          │
│      ├─→ Fine-tune with keyboard (frame-by-frame)               │
│      ├─→ Snap to ground truth boundary (optional)               │
│      └─→ Real-time metric recalculation                         │
│                                                                 │
│  3.3 Merge segments                                             │
│      ├─→ Select multiple adjacent segments                      │
│      ├─→ Click "Merge" or press M                               │
│      └─→ Combined segment inherits first label                  │
│                                                                 │
│  3.4 Split segments                                             │
│      ├─→ Position playhead at split point                       │
│      ├─→ Click "Split" or press S                               │
│      └─→ Creates two segments at playhead position              │
│                                                                 │
│  3.5 Delete segments                                            │
│      ├─→ Select segment and press Delete/Backspace              │
│      └─→ Confirm deletion for segments with labels              │
│                                                                 │
│  3.6 Add new segments                                           │
│      ├─→ Select region on timeline                              │
│      ├─→ Click "Add Segment" or press A                         │
│      └─→ New segment created with default label                 │
│                                                                 │
│  3.7 Edit labels                                                │
│      ├─→ Double-click segment label                             │
│      ├─→ Type new label with autocomplete from ground truth     │
│      └─→ Press Enter to confirm                                 │
└─────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────┐
│ PHASE 4: EXPORT & SAVE                                          │
│                                                                 │
│  4.1 Review changes summary                                     │
│      ├─→ Show count of edits made                               │
│      ├─→ Show before/after metrics comparison                   │
│      └─→ Highlight significant improvements                     │
│                                                                 │
│  4.2 Choose export format                                       │
│      ├─→ ELAN (.eaf) - for annotation workflows                 │
│      ├─→ JSON - for ML training pipelines                       │
│      ├─→ CSV - for spreadsheet analysis                         │
│      └─→ HDF5 - for SLTK integration                            │
│                                                                 │
│  4.3 Configure export options                                   │
│      ├─→ Include/exclude specific tiers                         │
│      ├─→ Apply confidence threshold filter                      │
│      └─→ Set output path                                        │
│                                                                 │
│  4.4 Export and confirm                                         │
│      ├─→ Show success notification with path                    │
│      └─→ Offer to open in Viewer or continue editing            │
└─────────────────────────────────────────────────────────────────┘
```

### 1.2 Error States and Recovery

| State | User Sees | Recovery Action |
|-------|-----------|-----------------|
| No ground truth loaded | Empty state with "Load Ground Truth" CTA | Click to open file browser |
| No predictions loaded | Partial state with GT only, "Load Predictions" CTA | Click to load or run model |
| File load error | Error toast with specific message | Retry or choose different file |
| Duration mismatch | Warning banner with details | Option to trim/pad or ignore |
| Tier name mismatch | Warning with mapping suggestion | Accept auto-map or manual map |
| Unsaved changes | Confirmation dialog on exit | Save, Discard, or Cancel |
| Export failure | Error toast with reason | Retry with different path |

---

## 2. Layout Wireframe

### 2.1 Primary Screen Layout

```
┌──────────────────────────────────────────────────────────────────────────────┐
│ HEADER BAR (48px)                                                            │
│ ┌────────────┬─────────────────────────────────────────┬───────────────────┐ │
│ │ [< Back]   │ SEGMENTATION TOOL                       │ [Settings] [Help] │ │
│ │            │ sample_001.mp4                          │                   │ │
│ └────────────┴─────────────────────────────────────────┴───────────────────┘ │
├──────────────────────────────────────────────────────────────────────────────┤
│ TOOLBAR (40px)                                                               │
│ ┌────────────────────────────────────────────────────────────────────────┐   │
│ │ [GT: file.eaf ▼] [Pred: output.json ▼] | [Run Model] | [Export ▼]     │   │
│ │ Tolerance: [±100ms ▼] | [Show Errors Only] | [Snap to GT] | [Undo][Redo]│   │
│ └────────────────────────────────────────────────────────────────────────┘   │
├────────────────────────────────────────────────────────┬─────────────────────┤
│ MAIN WORKSPACE (flex)                                  │ SIDE PANEL (280px)  │
│ ┌────────────────────────────────────────────────────┐ │ ┌─────────────────┐ │
│ │ VIDEO PLAYER                                       │ │ │ METRICS         │ │
│ │ ┌──────────────────────────────────────────────┐   │ │ │                 │ │
│ │ │                                              │   │ │ │ Boundary F1     │ │
│ │ │                                              │   │ │ │ ████████ 0.84   │ │
│ │ │              [VIDEO FRAME]                   │   │ │ │                 │ │
│ │ │                                              │   │ │ │ Precision       │ │
│ │ │                                              │   │ │ │ ████████░ 0.87  │ │
│ │ │                                              │   │ │ │                 │ │
│ │ └──────────────────────────────────────────────┘   │ │ │ Recall          │ │
│ │                                                    │ │ │ ███████░░ 0.81  │ │
│ │ PLAYBACK CONTROLS                                  │ │ │                 │ │
│ │ ┌──────────────────────────────────────────────┐   │ │ │ Mean IoU        │ │
│ │ │ [|<] [<] [▶/II] [>] [>|] 00:01.234/00:05.678 │   │ │ │ ██████░░░ 0.72  │ │
│ │ │ [J] [K] Frame: 31/142 | Speed: [1x ▼]        │   │ │ │                 │ │
│ │ └──────────────────────────────────────────────┘   │ │ ├─────────────────┤ │
│ │                                                    │ │ │ SELECTED        │ │
│ │ DUAL TIMELINE                                      │ │ │ SEGMENT         │ │
│ │ ┌──────────────────────────────────────────────┐   │ │ │                 │ │
│ │ │ Timescale: |....|....|....|....|....|....|   │   │ │ │ Label: HELLO    │ │
│ │ │            0s   1s   2s   3s   4s   5s       │   │ │ │                 │ │
│ │ ├──────────────────────────────────────────────┤   │ │ │ Start: 0.234s  │ │
│ │ │ GT:  [HELLO][  MY  ][ NAME ][  IS  ][ TOM ]  │   │ │ │ End:   0.567s  │ │
│ │ │      ████████████████████████████████████████│   │ │ │ Duration: 333ms│ │
│ │ ├──────────────────────────────────────────────┤   │ │ │                 │ │
│ │ │ AI:  [HELO ][ MY  ][NAME IS ][ TOM ]         │   │ │ │ Confidence:     │ │
│ │ │      ▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓░░░░░░░░│   │ │ │ ████████░ 0.89  │ │
│ │ ├──────────────────────────────────────────────┤   │ │ │                 │ │
│ │ │ DIFF: ↑early   ↑late    ↑miss   ↑extra       │   │ │ │ Tier: gloss     │ │
│ │ │       ▲        ▼              ●               │   │ │ │                 │ │
│ │ └──────────────────────────────────────────────┘   │ │ │ [Edit] [Delete] │ │
│ │                                                    │ │ │ [Merge] [Split] │ │
│ │ ZOOM CONTROLS                                      │ │ │                 │ │
│ │ [─] ████████████░░░░░░░░ [+] | Fit | 1:1          │ │ └─────────────────┘ │
│ │                                                    │ │ ┌─────────────────┐ │
│ └────────────────────────────────────────────────────┘ │ │ ERROR LIST      │ │
│                                                        │ │                 │ │
│                                                        │ │ ▼ Boundary (12) │ │
│                                                        │ │   @0.2s -50ms   │ │
│                                                        │ │   @1.4s +30ms   │ │
│                                                        │ │   @2.1s -80ms   │ │
│                                                        │ │                 │ │
│                                                        │ │ ▼ Missing (3)   │ │
│                                                        │ │   @3.2s NAME    │ │
│                                                        │ │                 │ │
│                                                        │ │ ▼ Extra (2)     │ │
│                                                        │ │   @4.1s ???     │ │
│                                                        │ │                 │ │
│                                                        │ └─────────────────┘ │
└────────────────────────────────────────────────────────┴─────────────────────┘
│ STATUS BAR (24px)                                                            │
│ [Unsaved changes] | GT: 12 segments | Pred: 14 segments | Edits: 3          │
└──────────────────────────────────────────────────────────────────────────────┘
```

### 2.2 Component Specifications

#### Header Bar (48px height)
- **Back button**: Returns to previous page (Viewer or Dashboard)
- **Title**: "SEGMENTATION TOOL" in mono font (consistent with SLTK style)
- **File indicator**: Shows current video/sample name
- **Utility icons**: Settings, Help, Keyboard shortcuts

#### Toolbar (40px height)
- **Data selectors**: Dropdown menus for GT and Predictions files
- **Actions**: Run Model (if no predictions), Export button
- **Settings**: Tolerance slider, Error filter toggle, Snap mode toggle
- **History**: Undo/Redo buttons with keyboard shortcut hints

#### Video Player Section
- **Aspect ratio**: 16:9 container, video object-contain
- **Overlay**: Optional pose skeleton overlay (toggle in settings)
- **Controls**: Standard transport + frame-by-frame stepping
- **Time display**: Both timecode and frame number

#### Dual Timeline Section
- **Height**: 120px minimum, expandable
- **Track 1 (GT)**: Ground truth segments with label overlays
- **Track 2 (AI)**: Prediction segments, editable
- **Track 3 (Diff)**: Visual indicators for mismatches
- **Playhead**: Red vertical line spanning all tracks
- **Zoom**: Horizontal zoom with mini-map for overview

#### Side Panel (280px width, collapsible)
- **Metrics card**: Real-time evaluation metrics
- **Segment details**: Properties of selected segment
- **Error list**: Categorized list of discrepancies, clickable

#### Status Bar (24px height)
- **Save state**: Indicator for unsaved changes
- **Statistics**: Quick counts of segments and edits
- **Mode indicator**: Current editing mode

### 2.3 Responsive Behavior

| Breakpoint | Layout Adaptation |
|------------|-------------------|
| > 1440px | Full layout as shown |
| 1200-1440px | Side panel width reduced to 240px |
| 1024-1200px | Side panel collapsible, defaults collapsed |
| 768-1024px | Side panel as overlay drawer |
| < 768px | Not recommended - show warning |

---

## 3. Interaction Patterns

### 3.1 Segment Selection

| Action | Mouse | Keyboard | Touch |
|--------|-------|----------|-------|
| Select segment | Single click | Tab to focus, Enter to select | Tap |
| Select multiple | Cmd/Ctrl + Click | Shift + Arrow | Long press + tap |
| Deselect all | Click empty area | Escape | Tap empty area |
| Select next error | - | N | Swipe right |
| Select prev error | - | P | Swipe left |

### 3.2 Boundary Adjustment

#### Mouse Dragging
```
1. Hover over segment edge → cursor changes to ↔ resize
2. Click and hold → edge becomes highlighted
3. Drag → edge follows mouse, snapping to:
   - Ground truth boundaries (if snap enabled)
   - Frame boundaries (always)
   - Other segment edges (visual indicator)
4. Release → edge snaps to final position
5. Metrics recalculate automatically
```

#### Keyboard Fine-Tuning
```
With segment selected:
- [ → Move start earlier by 1 frame
- ] → Move start later by 1 frame
- { → Move end earlier by 1 frame
- } → Move end later by 1 frame
- Shift + above → Move by 10 frames
- Ctrl + above → Move by 100ms
```

#### Numeric Input
```
1. With segment selected, click on Start or End time in properties panel
2. Time field becomes editable
3. Type new time (formats: 1.234, 1:23.4, 0:01:23.456)
4. Press Enter to confirm, Escape to cancel
```

### 3.3 Merge Segments

```
Prerequisites: 2+ adjacent segments selected on same tier

Method 1 - Keyboard:
1. Select first segment (click)
2. Extend selection (Shift + click on last segment)
3. Press M
4. Segments merge, inheriting first segment's label

Method 2 - Context Menu:
1. Select segments as above
2. Right-click → "Merge Segments"
3. Dialog shows preview of merged segment
4. Click "Merge" to confirm

Method 3 - Toolbar:
1. Select segments
2. Click "Merge" button in toolbar (enabled when 2+ selected)
```

### 3.4 Split Segments

```
Prerequisites: Single segment selected, playhead within segment

Method 1 - Keyboard:
1. Position playhead at desired split point
2. Select the segment
3. Press S
4. Segment splits at playhead position

Method 2 - Context Menu:
1. Right-click on segment
2. Choose "Split at Playhead"

Method 3 - Double-Click:
1. Hold Alt/Option
2. Double-click at split point on segment
```

### 3.5 Add New Segment

```
Method 1 - Draw:
1. Hold Shift
2. Click and drag on empty timeline area
3. Release to create segment
4. Type label immediately (input field auto-focused)
5. Press Enter to confirm

Method 2 - At Playhead:
1. Position playhead at start point
2. Press A
3. Dialog appears asking for end time or "draw to end"
4. Click timeline to set end, or type duration

Method 3 - Context Menu:
1. Right-click on empty area
2. Choose "Add Segment Here"
3. Configure in dialog
```

### 3.6 Delete Segments

```
1. Select segment(s)
2. Press Delete or Backspace
3. If segment has label:
   - Confirmation dialog appears
   - "Delete 1 segment with label 'HELLO'?"
   - [Cancel] [Delete]
4. If segment has no label:
   - Immediate deletion (can undo)
```

### 3.7 Keyboard Shortcuts Reference

| Category | Action | Shortcut |
|----------|--------|----------|
| **Playback** | Play/Pause | Space |
| | Previous frame | J |
| | Next frame | K |
| | Skip back 5s | Left Arrow |
| | Skip forward 5s | Right Arrow |
| | Go to start | Home |
| | Go to end | End |
| **Navigation** | Next error | N |
| | Previous error | P |
| | Jump to segment | 1-9 (first 9 segments) |
| | Zoom in timeline | + or = |
| | Zoom out timeline | - |
| | Fit timeline to view | 0 |
| **Editing** | Add segment | A |
| | Split segment | S |
| | Merge segments | M |
| | Delete segment | Delete or Backspace |
| | Edit label | Enter or F2 |
| | Undo | Cmd/Ctrl + Z |
| | Redo | Cmd/Ctrl + Shift + Z |
| **Selection** | Select all | Cmd/Ctrl + A |
| | Deselect all | Escape |
| | Extend selection | Shift + Click |
| | Multi-select | Cmd/Ctrl + Click |
| **System** | Save/Export | Cmd/Ctrl + S |
| | Toggle side panel | Cmd/Ctrl + B |
| | Show shortcuts | ? |
| | Toggle fullscreen | F |

---

## 4. Design Principles

### 4.1 Core Principles

#### Principle 1: Comparison First
> "The interface should make differences immediately visible without requiring interpretation."

- Ground truth and predictions are always visually juxtaposed
- Color coding makes alignment obvious at a glance
- Difference indicators draw attention to discrepancies
- Metrics update in real-time as context for visual inspection

#### Principle 2: Non-Destructive Editing
> "Users should never fear making changes; everything is reversible."

- Unlimited undo/redo stack
- Original files are never modified
- Changes are exported to new files
- Auto-save of session state

#### Principle 3: Precision When Needed
> "Support both quick approximate edits and precise frame-accurate adjustments."

- Mouse dragging for broad adjustments
- Keyboard shortcuts for frame-by-frame precision
- Numeric input for exact timestamps
- Snap-to-grid and snap-to-GT as optional aids

#### Principle 4: Context Preservation
> "Users should always understand where they are and what's loaded."

- Current file names always visible
- Segment counts in status bar
- Visual indication of unsaved changes
- Breadcrumb navigation

#### Principle 5: Accessibility
> "The tool must be usable with keyboard alone and support screen readers."

- Full keyboard navigation
- ARIA labels on all interactive elements
- High contrast mode support
- Focus indicators clearly visible

### 4.2 Visual Design Guidelines

#### Color Palette (extending SLTK theme)

```
Ground Truth Track:
- Background: hsl(210, 100%, 95%)  // Light blue
- Segments: hsl(210, 80%, 50%)     // Blue
- Selected: hsl(210, 80%, 40%)     // Dark blue

Prediction Track:
- Background: hsl(150, 100%, 95%)  // Light green
- Segments: hsl(150, 60%, 45%)     // Green
- Selected: hsl(150, 60%, 35%)     // Dark green

Difference Indicators:
- Early boundary: hsl(45, 100%, 50%)   // Yellow/orange
- Late boundary: hsl(280, 60%, 55%)    // Purple
- Missing segment: hsl(0, 70%, 55%)    // Red
- Extra segment: hsl(0, 70%, 70%)      // Light red

Editing States:
- Hover: Add brightness +10%
- Active/Dragging: Add white outline
- Disabled: Reduce opacity to 50%
```

#### Typography

```
Segment Labels:
- Font: System mono (SF Mono, Consolas, monospace)
- Size: 11px inside segments, 12px in properties panel
- Truncation: Ellipsis with full label on hover

Time Display:
- Font: Tabular numerals (monospace)
- Format: m:ss.mmm (e.g., 1:23.456)

Metrics:
- Values: 24px bold mono for primary metrics
- Labels: 11px uppercase tracking-wide
```

#### Iconography

- Use Lucide icons (consistent with existing SLTK)
- Segment operations: Scissors (split), Link (merge), Plus (add), Trash (delete)
- Navigation: ChevronLeft/Right, Home, ChevronsLeft/Right
- State: Check (saved), AlertCircle (error), Clock (pending)

### 4.3 Feedback and Animation

#### State Transitions
```css
/* All interactive elements */
transition: all 150ms ease-out;

/* Segment drag */
transition: none; /* Immediate response */

/* Panel collapse */
transition: width 200ms ease-in-out;

/* Metrics update */
transition: background-color 300ms ease-out; /* Flash on change */
```

#### Feedback Patterns

| Action | Feedback |
|--------|----------|
| Segment selected | Blue outline, properties panel updates |
| Boundary dragged | Ghost line shows original position |
| Segment merged | Brief animation showing segments joining |
| Segment deleted | Fade out animation |
| Save complete | Success toast, status bar updates |
| Error occurred | Red flash on affected area, toast |
| Metric improved | Green highlight pulse |
| Metric worsened | Yellow highlight pulse |

### 4.4 Error Prevention

1. **Confirm destructive actions** - Delete segments with labels requires confirmation
2. **Validate time inputs** - Prevent negative durations, overlapping segments
3. **Warn on close** - Alert if unsaved changes exist
4. **Prevent invalid states** - Disable merge button if segments non-adjacent
5. **Clear constraints** - Show why actions are disabled (tooltip)

### 4.5 Performance Guidelines

1. **Lazy load video** - Don't buffer entire video upfront
2. **Virtualize timeline** - Only render visible segments
3. **Debounce metrics** - Recalculate max once per 100ms during drag
4. **Optimize drag** - Use CSS transforms, avoid layout thrashing
5. **Background export** - Don't block UI during file save

---

## 5. Technical Integration Notes

### 5.1 API Endpoints Used

```typescript
// Load segments
GET /api/segments/load?path={path}
Response: SegmentsResponse { segments: Segment[], tiers: string[], count: number }

// Evaluate segments
POST /api/segments/evaluate
Body: { predictions_path: string, references_path: string, tolerance_sec: number }
Response: SegmentationMetrics { boundary_precision, boundary_recall, boundary_f1, mean_iou }

// Export segments
POST /api/segments/export
Body: { segments: Segment[], output_path: string, video_path?: string }
Response: { status: string, path: string }

// Run segmentation model (optional)
POST /api/segments/detect
Body: { angle_features_path, hamer_features_path, fps, min_segment_duration, model_path? }
Response: { segments: Segment[], count: number }
```

### 5.2 State Management

```typescript
// Suggested Zustand store structure
interface SegmenterState {
  // Data
  groundTruthPath: string | null;
  predictionsPath: string | null;
  videoPath: string | null;
  groundTruthSegments: Segment[];
  predictionSegments: Segment[];  // This is what we edit

  // Edit history
  editHistory: EditAction[];
  historyIndex: number;

  // UI state
  selectedSegmentIds: string[];
  timelineZoom: number;
  showErrorsOnly: boolean;
  snapToGT: boolean;
  tolerance: number;
  sidePanelOpen: boolean;

  // Metrics (computed)
  metrics: SegmentationMetrics | null;
  errors: SegmentError[];

  // Actions
  loadGroundTruth: (path: string) => Promise<void>;
  loadPredictions: (path: string) => Promise<void>;
  loadVideo: (path: string) => void;
  selectSegment: (id: string, multi?: boolean) => void;
  updateSegment: (id: string, updates: Partial<Segment>) => void;
  mergeSegments: (ids: string[]) => void;
  splitSegment: (id: string, splitTime: number) => void;
  deleteSegments: (ids: string[]) => void;
  addSegment: (segment: Segment) => void;
  undo: () => void;
  redo: () => void;
  export: (format: ExportFormat, path: string) => Promise<void>;
}
```

### 5.3 Component Hierarchy

```
<SegmenterPage>
  <SegmenterHeader>
    <BackButton />
    <Title />
    <FileIndicator />
    <UtilityButtons />
  </SegmenterHeader>

  <SegmenterToolbar>
    <DataSelectors />
    <ActionButtons />
    <SettingsControls />
    <HistoryControls />
  </SegmenterToolbar>

  <SegmenterWorkspace>
    <MainPanel>
      <VideoPlayerCard>
        <VideoPlayer />
        <PlaybackControls />
      </VideoPlayerCard>

      <DualTimeline>
        <TimeScale />
        <GroundTruthTrack />
        <PredictionTrack editable />
        <DifferenceTrack />
        <Playhead />
      </DualTimeline>

      <TimelineControls>
        <ZoomSlider />
        <FitButtons />
      </TimelineControls>
    </MainPanel>

    <SidePanel collapsible>
      <MetricsCard>
        <MetricDisplay metric="f1" />
        <MetricDisplay metric="precision" />
        <MetricDisplay metric="recall" />
        <MetricDisplay metric="iou" />
      </MetricsCard>

      <SegmentDetailsCard>
        <LabelField editable />
        <TimeFields editable />
        <ConfidenceDisplay />
        <ActionButtons />
      </SegmentDetailsCard>

      <ErrorListCard>
        <ErrorCategory type="boundary" />
        <ErrorCategory type="missing" />
        <ErrorCategory type="extra" />
      </ErrorListCard>
    </SidePanel>
  </SegmenterWorkspace>

  <StatusBar>
    <SaveIndicator />
    <Statistics />
    <ModeIndicator />
  </StatusBar>
</SegmenterPage>
```

---

## 6. Implementation Priorities

### Phase 1: Core Viewing (MVP)
1. Data loading (GT + predictions + video)
2. Dual timeline display
3. Basic navigation (click to seek, playhead)
4. Metrics calculation and display
5. Error list with navigation

### Phase 2: Basic Editing
1. Segment selection
2. Boundary dragging
3. Keyboard fine-tuning
4. Undo/redo
5. Export to JSON

### Phase 3: Advanced Editing
1. Merge segments
2. Split segments
3. Add new segments
4. Delete segments
5. Label editing with autocomplete

### Phase 4: Polish
1. Keyboard shortcuts overlay
2. Snap-to-GT mode
3. Additional export formats (ELAN, CSV)
4. Session persistence
5. Performance optimization

---

## Appendix A: Accessibility Checklist

- [ ] All interactive elements have visible focus indicators
- [ ] Color is not the only means of conveying information
- [ ] Sufficient color contrast (WCAG AA minimum)
- [ ] All functionality available via keyboard
- [ ] ARIA labels on custom controls
- [ ] Screen reader announcements for state changes
- [ ] Reduced motion mode support
- [ ] Tooltip text for icon-only buttons

## Appendix B: Glossary

| Term | Definition |
|------|------------|
| Ground Truth (GT) | Human-annotated reference segmentation |
| Prediction | AI model output to be evaluated |
| Segment | Contiguous time interval with label |
| Tier | Category/layer of annotation (e.g., gloss, mouthing) |
| Boundary | Start or end point of a segment |
| IoU | Intersection over Union - overlap metric |
| F1 | Harmonic mean of precision and recall |
| Tolerance | Acceptable deviation for boundary matching |
