# VLT Frontend Design Document

## Executive Summary

The Visual Language Toolkit (VLT) frontend should be a professional research tool for sign language linguists and computational researchers. This document outlines a complete redesign based on user journeys, toolkit capabilities, and best practices.

---

## 1. Project Goals

### Primary Users
1. **Linguistic Researchers** - Study sign language patterns, concordances, vocabulary
2. **ML Researchers** - Extract features, train models, analyze embeddings
3. **Corpus Annotators** - Browse samples, verify annotations, export data
4. **Dataset Curators** - Compare datasets, analyze coverage, quality control

### Core Objectives
- Expose ALL 49 API endpoints through intuitive interfaces
- Support complete workflows from video to analysis
- Provide detailed logging for debugging
- Integrate documentation directly in the application
- Work reliably with all 10 supported datasets

---

## 2. Critical User Journeys

### Journey 1: New User Onboarding
```
Landing → Quick Tour → Select Data Source → View First Sample → Success!
```
**Requirements:**
- Interactive welcome wizard
- Sample data bundled for immediate exploration
- Contextual help throughout
- Progress indicators for long operations

### Journey 2: Pose Extraction Pipeline
```
Select Videos → Configure Extractors → Start Job → Monitor Progress → Review Results
```
**Stages:**
1. Video discovery and selection
2. Extraction configuration (MediaPipe, WiLoR, NLF, segmentation)
3. Background job management with real-time logs
4. Quality assessment of extracted poses
5. Feature computation and export

### Journey 3: Linguistic Analysis
```
Select Dataset → Browse Vocabulary → Concordance Search → N-gram/Collocation Analysis → Export
```
**Tools:**
- KWIC concordance builder
- N-gram extraction (2-5 grams)
- Co-occurrence/PMI analysis
- Duration pattern analysis
- Minimal pair finder
- Signer variation analysis

### Journey 4: Dataset Exploration
```
Browse Datasets → Select Dataset → View Samples → Play Videos → Examine Annotations
```
**Features:**
- Side-by-side dataset comparison
- Vocabulary overlap analysis
- Sample search and filtering
- Video playback with annotation overlay
- Gloss-to-video linking

### Journey 5: Similarity Search
```
Index Dataset → Search by Video/Gloss → View Similar Signs → Cross-Dataset Discovery
```
**Capabilities:**
- Video-level embedding search
- Cross-dataset similarity
- Cluster visualization
- Export similar pairs

### Journey 6: Research Export
```
Select Samples → Configure Export → Generate ML Training Data
```
**Outputs:**
- Training/validation/test splits
- Feature matrices
- Vocabulary mappings
- ELAN/CSV/JSON/Parquet formats

---

## 3. Information Architecture

### Primary Navigation (Sidebar)
```
├── Dashboard          # Overview, quick actions, recent activity
├── Data
│   ├── Datasets       # Browse 10+ supported datasets
│   ├── Local Files    # Work with local videos/poses
│   └── Import         # Upload or link data
├── Extract
│   ├── Pipeline       # Full extraction workflow
│   ├── Jobs           # Job monitoring
│   └── Quality        # Extraction quality metrics
├── Viewer
│   ├── Sample Viewer  # Video + pose + annotations
│   └── Comparison     # Side-by-side comparison
├── Analysis
│   ├── Vocabulary     # Frequency, Zipf's law
│   ├── Concordance    # KWIC search
│   ├── N-grams        # Sequence analysis
│   ├── Collocations   # Co-occurrence/PMI
│   ├── Durations      # Timing analysis
│   ├── Minimal Pairs  # Phonological analysis
│   └── Clusters       # Embedding visualization
├── Search
│   ├── Similarity     # Find similar signs
│   └── Cross-Dataset  # Cross-corpus search
├── Export
│   ├── Training Data  # ML-ready exports
│   ├── Annotations    # ELAN/CSV export
│   └── Reports        # Analysis reports
├── Documentation      # Integrated docs
└── Settings           # Configuration
```

### Secondary Navigation (Context-specific)
- Breadcrumbs for deep navigation
- Tab bars within sections
- Quick actions in headers

---

## 4. Page Designs

### 4.1 Dashboard
**Purpose:** Entry point, status overview, quick actions

**Layout:**
```
┌─────────────────────────────────────────────────────────────┐
│ [Logo] Visual Language Toolkit          [API: ●] [?] [⚙]  │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  Welcome back! Your research workspace.                     │
│                                                             │
│  ┌─────────────┐ ┌─────────────┐ ┌─────────────┐           │
│  │ Quick Start │ │ Recent Work │ │ Active Jobs │           │
│  │             │ │             │ │             │           │
│  │ [Browse     │ │ • BSLCP...  │ │ ● Extract.. │           │
│  │  Dataset]   │ │ • WLASL...  │ │ ○ Index...  │           │
│  │ [Extract    │ │ • Local...  │ │             │           │
│  │  Poses]     │ │             │ │ [View All]  │           │
│  │ [Search     │ │             │ │             │           │
│  │  Similar]   │ │             │ │             │           │
│  └─────────────┘ └─────────────┘ └─────────────┘           │
│                                                             │
│  ┌─────────────────────────────────────────────────────┐   │
│  │ Workflow Guide                                       │   │
│  │ ① Select Data → ② Extract → ③ Analyze → ④ Export   │   │
│  └─────────────────────────────────────────────────────┘   │
│                                                             │
│  System Status                                              │
│  ┌────────────┬────────────┬────────────┬────────────┐     │
│  │ Datasets   │ Extraction │ Search     │ Storage    │     │
│  │ 10 loaded  │ GPU ready  │ 5 indexed  │ 45GB used  │     │
│  └────────────┴────────────┴────────────┴────────────┘     │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

### 4.2 Dataset Browser
**Purpose:** Explore and compare sign language datasets

**Layout:**
```
┌─────────────────────────────────────────────────────────────┐
│ Datasets                                    [Compare] [↻]  │
├─────────────────────────────────────────────────────────────┤
│ Filter: [All Languages ▼] [All Tasks ▼] [Search...]        │
├─────────────────────────────────────────────────────────────┤
│ ┌─────────────────┐ ┌─────────────────┐ ┌─────────────────┐│
│ │ BSLCP           │ │ WLASL           │ │ How2Sign        ││
│ │ BSL • Corpus    │ │ ASL • Isolated  │ │ ASL • Continuous││
│ │ 1,234 samples   │ │ 21,083 samples  │ │ 35,000 samples  ││
│ │ 45.2 hours      │ │ 2,000 glosses   │ │ 79 hours        ││
│ │ [Browse] [Info] │ │ [Browse] [Info] │ │ [Browse] [Info] ││
│ └─────────────────┘ └─────────────────┘ └─────────────────┘│
│ ┌─────────────────┐ ┌─────────────────┐ ┌─────────────────┐│
│ │ Phoenix-2014T   │ │ CSL-Daily       │ │ BOBSL           ││
│ │ DGS • Weather   │ │ CSL • Daily     │ │ BSL • TV        ││
│ │ ...             │ │ ...             │ │ ...             ││
│ └─────────────────┘ └─────────────────┘ └─────────────────┘│
└─────────────────────────────────────────────────────────────┘
```

### 4.3 Sample Browser (within dataset)
**Purpose:** Browse and view individual samples

**Layout:**
```
┌─────────────────────────────────────────────────────────────┐
│ ← BSLCP                              Split: [All ▼] [⚙]    │
├──────────────────────┬──────────────────────────────────────┤
│ Samples (1,234)      │                                      │
│ [Search...]          │  Sample: bslcp_001_hello             │
│ ┌──────────────────┐ │  ┌────────────────────────────────┐  │
│ │ ☐ bslcp_001      │ │  │ [▶ VIDEO PLAYER              ] │  │
│ │   Signer: P01    │ │  │ [━━━━━●━━━━━━━━━━━━━━━━━━━━━] │  │
│ │   2.3s • 4 signs │ │  └────────────────────────────────┘  │
│ ├──────────────────┤ │                                      │
│ │ ☐ bslcp_002      │ │  Annotations                        │
│ │   Signer: P01    │ │  ┌────────────────────────────────┐  │
│ │   3.1s • 6 signs │ │  │ 0.0s─0.4s  HELLO              │  │
│ ├──────────────────┤ │  │ 0.5s─1.2s  MY                 │  │
│ │ ☐ bslcp_003      │ │  │ 1.3s─2.0s  NAME               │  │
│ │   ...            │ │  │ 2.1s─2.3s  [FINGERSPELL]      │  │
│ └──────────────────┘ │  └────────────────────────────────┘  │
│                      │                                      │
│ [◀ Prev] [Next ▶]    │  Glosses: HELLO, MY, NAME, J-O-H-N  │
│                      │  Translation: "Hello, my name is..." │
│                      │                                      │
│                      │  [Analyze Gloss] [Export] [Compare]  │
└──────────────────────┴──────────────────────────────────────┘
```

### 4.4 Extraction Pipeline
**Purpose:** Configure and run pose extraction

**Layout:**
```
┌─────────────────────────────────────────────────────────────┐
│ Extract Poses                                               │
├─────────────────────────────────────────────────────────────┤
│ Step 1: Select Input                                        │
│ ┌─────────────────────────────────────────────────────────┐ │
│ │ ○ Dataset: [BSLCP ▼]  ○ Local: [Browse...]             │ │
│ │ Selected: 156 videos (2.3 GB)                           │ │
│ └─────────────────────────────────────────────────────────┘ │
│                                                             │
│ Step 2: Configure Extractors                                │
│ ┌───────────────┐ ┌───────────────┐ ┌───────────────┐      │
│ │ ☑ MediaPipe   │ │ ☑ WiLoR       │ │ ☐ NLF         │      │
│ │ Body + Hands  │ │ 3D Hands      │ │ Full Body     │      │
│ │ [Configure]   │ │ [Configure]   │ │ [Configure]   │      │
│ └───────────────┘ └───────────────┘ └───────────────┘      │
│                                                             │
│ Step 3: Post-Processing                                     │
│ ┌───────────────┐ ┌───────────────┐                        │
│ │ ☑ Features    │ │ ☑ Segment     │                        │
│ │ Angles+HaMeR  │ │ Auto-segment  │                        │
│ └───────────────┘ └───────────────┘                        │
│                                                             │
│ Output: /data/vltk/output/                                  │
│ Device: [CUDA:0 ▼]  Batch: [32]  ☑ Skip existing           │
│                                                             │
│                            [Cancel]  [Start Extraction →]   │
└─────────────────────────────────────────────────────────────┘
```

### 4.5 Job Monitor
**Purpose:** Track extraction and indexing jobs

**Layout:**
```
┌─────────────────────────────────────────────────────────────┐
│ Jobs                                     [↻ Refresh]        │
├─────────────────────────────────────────────────────────────┤
│ Active Jobs                                                 │
│ ┌─────────────────────────────────────────────────────────┐ │
│ │ ● Extracting BSLCP (156 videos)              [Cancel]   │ │
│ │   ████████████████░░░░░░░░░░  67% (104/156)             │ │
│ │   Stage: WiLoR • ETA: ~12 min • GPU: 85%                │ │
│ │   ┌─────────────────────────────────────────────────┐   │ │
│ │   │ 12:34:56 [INFO] Processing bslcp_105.mp4        │   │ │
│ │   │ 12:34:52 [INFO] Saved bslcp_104_wilor.h5        │   │ │
│ │   │ 12:34:48 [WARN] Low confidence frames: 12-15    │   │ │
│ │   │ 12:34:45 [INFO] Processing bslcp_104.mp4        │   │ │
│ │   └─────────────────────────────────────────────────┘   │ │
│ └─────────────────────────────────────────────────────────┘ │
│                                                             │
│ Completed (Last 24h)                                        │
│ ┌─────────────────────────────────────────────────────────┐ │
│ │ ✓ WLASL Indexing         2h ago    [View Results]       │ │
│ │ ✓ Local extraction       5h ago    [View Results]       │ │
│ │ ✗ Phoenix extraction     8h ago    [View Errors]        │ │
│ └─────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────┘
```

### 4.6 Linguistic Analysis Hub
**Purpose:** Central hub for all linguistic analysis tools

**Layout:**
```
┌─────────────────────────────────────────────────────────────┐
│ Analysis                              Dataset: [BSLCP ▼]    │
├─────────────────────────────────────────────────────────────┤
│ [Vocabulary] [Concordance] [N-grams] [Collocations] [More ▼]│
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  Concordance Search (KWIC)                                  │
│  ┌─────────────────────────────────────────────────────────┐│
│  │ Gloss: [HELLO          ] Context: [5 ▼] [Search]       ││
│  └─────────────────────────────────────────────────────────┘│
│                                                             │
│  Results: 47 occurrences of HELLO                           │
│  ┌─────────────────────────────────────────────────────────┐│
│  │     ...GOOD MORNING    │ HELLO │ MY NAME...      [▶]   ││
│  │     ...COME IN AND     │ HELLO │ HOW ARE...      [▶]   ││
│  │     ...WAVE            │ HELLO │ NICE TO...      [▶]   ││
│  │     ...                │ HELLO │ ...             [▶]   ││
│  └─────────────────────────────────────────────────────────┘│
│                                                             │
│  Statistics                    │  Co-occurrences           │
│  ┌──────────────────────────┐  │  ┌────────────────────┐   │
│  │ Frequency: 47 (0.3%)     │  │  │ MY      → 23 times │   │
│  │ Avg duration: 0.42s      │  │  │ GOOD    → 18 times │   │
│  │ Signers: 12/45           │  │  │ HOW     → 15 times │   │
│  └──────────────────────────┘  │  └────────────────────┘   │
│                                                             │
│  [Export CSV] [View in Samples] [Compare Signers]           │
└─────────────────────────────────────────────────────────────┘
```

### 4.7 Similarity Search
**Purpose:** Find similar signs across datasets

**Layout:**
```
┌─────────────────────────────────────────────────────────────┐
│ Similarity Search                                           │
├─────────────────────────────────────────────────────────────┤
│ Search Mode: ○ By Video  ● By Gloss  ○ Cross-Dataset        │
│                                                             │
│ ┌─────────────────────────────────────────────────────────┐ │
│ │ Gloss: [THANK-YOU      ] Dataset: [All ▼] [Search]      │ │
│ └─────────────────────────────────────────────────────────┘ │
│                                                             │
│ Similar Signs (sorted by similarity)                        │
│ ┌────────┬────────────┬──────────┬───────────┬───────────┐ │
│ │ Score  │ Gloss      │ Dataset  │ Samples   │ Actions   │ │
│ ├────────┼────────────┼──────────┼───────────┼───────────┤ │
│ │ 0.94   │ THANK-YOU  │ WLASL    │ 45        │ [▶] [+]   │ │
│ │ 0.89   │ THANK      │ How2Sign │ 23        │ [▶] [+]   │ │
│ │ 0.82   │ GOOD       │ BSLCP    │ 67        │ [▶] [+]   │ │
│ │ 0.78   │ PLEASE     │ WLASL    │ 52        │ [▶] [+]   │ │
│ └────────┴────────────┴──────────┴───────────┴───────────┘ │
│                                                             │
│ Cluster Visualization                                       │
│ ┌─────────────────────────────────────────────────────────┐ │
│ │                    •THANK-YOU                           │ │
│ │              •THANK    •GOOD                            │ │
│ │         •PLEASE             •NICE                       │ │
│ │    •HELLO                        •WELCOME               │ │
│ │                                                         │ │
│ └─────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────┘
```

---

## 5. Technical Architecture

### 5.1 API Endpoint Mapping

The frontend MUST use the correct API paths. Current backend structure:

| Frontend Section | API Prefix | Notes |
|-----------------|------------|-------|
| Datasets | `/api/datasets/*` | Works |
| Extraction | `/api/extraction/*` | Works |
| Poses | `/api/poses/*` | Works |
| Segments | `/api/segments/*` | Works |
| Video | `/api/video/*` | Works |
| Features | `/api/features/*` | Works |
| **Linguistic** | `/api/linguistic/*` | **NOT `/api/analysis/`** |
| Similarity | `/api/similarity/*` | Works |
| Research | `/api/research/*` | Works |
| Batch | `/api/batch/*` | Works |

**Critical Fix Required:** Update frontend API client to use `/api/linguistic/` for:
- `/api/linguistic/concordance` (POST)
- `/api/linguistic/ngrams` (POST)
- `/api/linguistic/cooccurrence` (POST)
- `/api/linguistic/duration-analysis` (POST)
- `/api/linguistic/minimal-pairs` (POST)
- `/api/linguistic/cooccurrence-matrix` (POST)

### 5.2 Logging System

Implement comprehensive client-side logging:

```typescript
// Log levels
enum LogLevel {
  DEBUG = 0,
  INFO = 1,
  WARN = 2,
  ERROR = 3,
}

// Logger service
class Logger {
  private logs: LogEntry[] = [];
  private maxLogs = 1000;

  log(level: LogLevel, category: string, message: string, data?: any) {
    const entry = {
      timestamp: new Date().toISOString(),
      level,
      category, // e.g., "API", "UI", "EXTRACTION", "ANALYSIS"
      message,
      data,
    };
    this.logs.push(entry);
    if (this.logs.length > this.maxLogs) {
      this.logs.shift();
    }
    // Also send to console based on settings
    this.consoleLog(entry);
  }

  // Export logs for debugging
  exportLogs(): string {
    return JSON.stringify(this.logs, null, 2);
  }
}

// Usage categories:
// - API: All HTTP requests/responses
// - AUTH: Authentication events
// - EXTRACTION: Extraction job events
// - ANALYSIS: Analysis operations
// - UI: User interactions
// - ERROR: All errors with stack traces
```

### 5.3 State Management

```typescript
// Global app state (Zustand store)
interface AppState {
  // User session
  session: {
    dataSource: DataSource | null;
    recentDatasets: string[];
    recentSamples: string[];
  };

  // Active work
  jobs: {
    extraction: ExtractionJob[];
    indexing: IndexingJob[];
  };

  // UI state
  ui: {
    theme: 'light' | 'dark';
    sidebarCollapsed: boolean;
    logLevel: LogLevel;
    showLogs: boolean;
  };

  // Settings
  settings: {
    apiUrl: string;
    extractionPaths: ExtractionPaths;
    defaultDevice: string;
  };
}
```

### 5.4 Error Handling

```typescript
// API error wrapper
async function apiCall<T>(
  endpoint: string,
  options?: RequestInit
): Promise<T> {
  const startTime = Date.now();

  logger.log(LogLevel.DEBUG, 'API', `Request: ${options?.method || 'GET'} ${endpoint}`);

  try {
    const response = await fetch(`${API_BASE}${endpoint}`, {
      headers: { 'Content-Type': 'application/json' },
      ...options,
    });

    const duration = Date.now() - startTime;

    if (!response.ok) {
      const error = await response.json().catch(() => ({ detail: response.statusText }));
      logger.log(LogLevel.ERROR, 'API', `Error ${response.status}: ${error.detail}`, {
        endpoint,
        status: response.status,
        duration,
      });
      throw new ApiError(response.status, error.detail);
    }

    const data = await response.json();
    logger.log(LogLevel.DEBUG, 'API', `Response: ${response.status} (${duration}ms)`, {
      endpoint,
      duration,
    });

    return data;
  } catch (error) {
    logger.log(LogLevel.ERROR, 'API', `Network error: ${error.message}`, {
      endpoint,
      error: error.stack,
    });
    throw error;
  }
}
```

---

## 6. Documentation Integration

### 6.1 In-App Documentation

Integrate MkDocs documentation directly into the app:

**Option A: Embedded iframe**
```typescript
// /docs route loads documentation
<iframe src="/mkdocs/index.html" />
```

**Option B: Parsed markdown**
```typescript
// Load and render markdown files dynamically
const docContent = await fetch('/docs/tutorials/extraction.md');
<MarkdownRenderer content={docContent} />
```

### 6.2 Contextual Help

Every major section should have:
1. **Info icons** - Hover for brief explanation
2. **"Learn more" links** - Direct links to relevant docs
3. **Guided tours** - First-time user walkthroughs
4. **Example buttons** - Load example data/queries

### 6.3 Documentation Site Structure

```
/docs/
├── Getting Started
│   ├── Installation
│   ├── Quick Start
│   ├── Configuration
│   └── Frontend Setup
├── User Guide
│   ├── Dashboard
│   ├── Working with Datasets
│   ├── Extracting Poses
│   ├── Linguistic Analysis
│   ├── Similarity Search
│   └── Exporting Data
├── API Reference
│   ├── REST API Overview
│   ├── Endpoints
│   └── Data Types
├── Tutorials
│   ├── Your First Extraction
│   ├── Concordance Analysis
│   ├── Cross-Dataset Search
│   └── Training Data Export
└── Developer Guide
    ├── Architecture
    ├── Adding Datasets
    └── Custom Extractors
```

---

## 7. Implementation Phases

### Phase 1: Critical Fixes (Immediate)
- [ ] Fix API endpoint paths (`/api/linguistic/*`)
- [ ] Add comprehensive error handling
- [ ] Implement logging system
- [ ] Fix 404 errors for linguistic endpoints

### Phase 2: Core Functionality (Week 1)
- [ ] Redesign Dashboard with status indicators
- [ ] Implement Dataset Browser properly
- [ ] Fix Sample Viewer with video playback
- [ ] Create working Extraction Pipeline UI
- [ ] Add Job Monitor with real-time logs

### Phase 3: Analysis Tools (Week 2)
- [ ] Concordance search (KWIC)
- [ ] N-gram analysis with visualization
- [ ] Co-occurrence/PMI analysis with heatmaps
- [ ] Duration analysis
- [ ] Vocabulary statistics

### Phase 4: Advanced Features (Week 3)
- [ ] Similarity search UI
- [ ] Cross-dataset comparison
- [ ] Cluster visualization
- [ ] Export workflows
- [ ] Research utilities

### Phase 5: Polish (Week 4)
- [ ] Documentation integration
- [ ] Guided tours
- [ ] Keyboard shortcuts
- [ ] Performance optimization
- [ ] Mobile responsiveness

---

## 8. Component Library

### Required UI Components

**Data Display:**
- DataTable (sortable, filterable, paginated)
- Timeline (for annotations)
- Heatmap (for co-occurrence)
- ScatterPlot (for embeddings)
- BarChart, PieChart (for statistics)

**Input:**
- SearchInput (with autocomplete)
- RangeSlider (for thresholds)
- MultiSelect (for datasets)
- FileDropzone (for uploads)

**Feedback:**
- Toast notifications
- Progress bars (determinate/indeterminate)
- Skeleton loaders
- Empty states
- Error states

**Layout:**
- SplitPane (resizable)
- Tabs (with routing)
- Modal dialogs
- Drawer (for logs)
- Collapsible panels

---

## 9. Accessibility & UX

### Keyboard Navigation
- `Cmd/Ctrl + K` - Quick search
- `Cmd/Ctrl + /` - Toggle logs
- `Space` - Play/pause video
- `Arrow keys` - Navigate samples
- `Escape` - Close modals

### Responsive Design
- Desktop: Full layout (1200px+)
- Tablet: Collapsed sidebar (768px-1199px)
- Mobile: Bottom navigation (< 768px)

### Loading States
Every data fetch should show:
1. Skeleton placeholders (not spinners)
2. Progress indication for long operations
3. Graceful error recovery

---

## 10. Success Metrics

### Functional Requirements
- [ ] All 49 API endpoints accessible through UI
- [ ] All 10 datasets browsable
- [ ] Extraction pipeline functional end-to-end
- [ ] All linguistic analysis tools working
- [ ] Similarity search operational
- [ ] Export functionality complete

### Quality Requirements
- [ ] No 404 errors in normal usage
- [ ] Error messages are helpful
- [ ] Logs capture all operations
- [ ] Documentation accessible
- [ ] < 3s initial load time
- [ ] < 500ms API response display

---

## Appendix A: API Endpoint Reference

See `/docs/api/rest-api.md` for complete endpoint documentation.

## Appendix B: Data Type Reference

See `/docs/api/data.md` for complete type definitions.
