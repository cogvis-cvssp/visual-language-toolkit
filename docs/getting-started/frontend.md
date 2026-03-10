# Frontend Application

SLTK includes a web-based frontend for corpus exploration and linguistic analysis. This guide covers installation, configuration, and usage.

## Prerequisites

- **Node.js** 18.0 or higher
- **npm** package manager
- **SLTK API server** running (see [API Setup](#starting-the-backend))

Verify your Node.js installation:

```bash
node --version  # Should be v18.0.0 or higher
npm --version   # Should be v9.0.0 or higher
```

## Installation

```bash
# Navigate to the frontend directory
cd frontend

# Install dependencies
npm install
```

Key dependencies:

- **React 18** — UI framework
- **Vite** — Build tool and dev server
- **TailwindCSS** — Styling
- **React Query** — Data fetching and caching
- **Radix UI** — Accessible UI components
- **Recharts** — Data visualization
- **Zustand** — State management

## Development Server

### Starting the Backend

The frontend requires the SLTK API server:

```bash
# Install API dependencies
pip install "signlangtk[api]"

# Start with auto-reload for development
uvicorn sltk.api.main:app --reload --port 8000
```

### Starting the Frontend

```bash
cd frontend
npm run dev
```

The development server starts at `http://localhost:5173` with hot module replacement and automatic proxy to the backend API at `localhost:8000`.

### Start Both Together

```bash
# From the project root — starts backend + frontend
bash scripts/run_dev.sh
```

### Development URLs

| Service | URL | Description |
|---------|-----|-------------|
| Frontend | `http://localhost:5173` | Web application |
| API | `http://localhost:8000` | REST API server |
| API Docs | `http://localhost:8000/docs` | Interactive API documentation |

## Configuration

### Environment Variables

Create a `.env.local` file in the `frontend` directory:

```bash
# API endpoint (default: http://localhost:8000)
VITE_API_URL=http://localhost:8000
```

### Vite Configuration

The `vite.config.ts` configures the dev server proxy and build output:

```typescript
export default defineConfig({
  plugins: [react()],
  build: {
    outDir: path.resolve(__dirname, '../sltk/api/static'),
    emptyOutDir: true,
  },
  resolve: {
    alias: {
      '@': path.resolve(__dirname, './src'),
    },
  },
  server: {
    port: 5173,
    proxy: {
      '/api': {
        target: 'http://localhost:8000',
        changeOrigin: true,
      },
    },
  },
})
```

Modify `proxy.target` if your backend runs on a different port.

## Application Pages

### Workspaces (`/`)

The main landing page. Manage workspaces (collections of ELAN files), view corpus status, and scan directories for `.eaf` files.

### Dashboard (`/dashboard`)

Corpus overview with summary statistics for the active workspace.

### Process (`/process`)

Video processing interface. Select videos and submit processing jobs (extraction, segmentation, spotting).

### Explore (`/explore`)

Gloss search and corpus exploration. Search for glosses across the corpus, view frequency statistics, and click through to video examples.

### Viewer (`/viewer`)

Video and annotation viewer. Displays video alongside read-only ELAN annotation tiers.

### Analysis (`/analysis/...`)

Linguistic analysis tools, each at a sub-route:

| Route | Page | Description |
|-------|------|-------------|
| `/analysis/vocabulary` | Vocabulary | Frequency distributions and statistics |
| `/analysis/concordance` | Concordance | KWIC (Key Word In Context) views |
| `/analysis/ngrams` | N-grams | N-gram frequency analysis |
| `/analysis/cooccurrence` | Cooccurrence | Sign co-occurrence patterns |
| `/analysis/durations` | Durations | Sign duration analysis |
| `/analysis/minimal-pairs` | Minimal Pairs | Find minimal pair candidates |
| `/analysis/cross-workspace` | Cross-Workspace | Compare across workspaces |
| `/analysis/richness` | Lexical Richness | Type-token ratios and diversity metrics |
| `/analysis/transitions` | Transitions | Sign transition patterns |
| `/analysis/fluency` | Fluency | Fluency metrics |
| `/analysis/signers` | Signer Comparison | Compare signer-level statistics |
| `/analysis/handedness` | Handedness | Handedness analysis |
| `/analysis/multi-tier` | Multi-Tier | Cross-tier alignment analysis |
| `/analysis/nonmanual` | Non-Manual | Non-manual signal analysis |
| `/analysis/constructed-action` | Constructed Action | CA/role-shift detection |
| `/analysis/clauses` | Clauses | Clause-level analysis |
| `/analysis/semantics` | Semantics | Semantic similarity clustering |

### Settings (`/settings`)

Theme selection (light/dark) and application configuration.

## Production Build

### Building

```bash
cd frontend
npm run build
```

This builds optimized assets directly into `sltk/api/static/`, which the FastAPI backend serves automatically.

### Serving in Production

```bash
# Build frontend, then serve everything from FastAPI
cd frontend && npm ci && npm run build && cd ..
sltk serve --host 0.0.0.0 --port 8000
```

The backend serves the built frontend at `/` and the API at `/api/`.

### Preview Build Locally

```bash
npm run preview
```

## Project Structure

```
frontend/
├── src/
│   ├── api/              # API client functions
│   ├── components/       # Reusable UI components
│   │   ├── ui/          # Base UI primitives (Button, Card, etc.)
│   │   ├── common/      # Shared components (ErrorBoundary, etc.)
│   │   ├── explore/     # Explore page components
│   │   ├── chat/        # Chat popup components
│   │   ├── notifications/
│   │   └── Layout.tsx   # App layout with sidebar
│   ├── hooks/           # Custom React hooks
│   │   ├── useCorpus.ts    # Corpus API hooks
│   │   ├── useLinguistic.ts # Analysis hooks
│   │   ├── useSegments.ts
│   │   └── ...
│   ├── pages/           # Page components
│   │   ├── Datasets.tsx     # Workspace management
│   │   ├── ProcessPage.tsx
│   │   ├── ExplorePage.tsx
│   │   ├── ViewerPage.tsx
│   │   ├── DashboardPage.tsx
│   │   ├── analysis/       # Analysis sub-pages
│   │   └── ...
│   ├── stores/          # Zustand state stores
│   ├── lib/             # Utility functions
│   ├── App.tsx          # Root component with routes
│   └── main.tsx         # Entry point
├── public/              # Static assets
├── index.html           # HTML template
├── vite.config.ts       # Vite configuration
├── tailwind.config.js   # Tailwind CSS config
├── tsconfig.json        # TypeScript config
└── package.json         # Dependencies
```

## Development

### Code Style

```bash
# Run linter
npm run lint

# Type check
npx tsc --noEmit
```

### Adding New Pages

1. Create a page component in `src/pages/`:

```tsx
export function MyPage() {
  return (
    <div className="p-6">
      <h1 className="text-2xl font-bold">My Page</h1>
    </div>
  )
}
```

2. Export from `src/pages/index.ts`

3. Add route in `src/App.tsx`:

```tsx
<Route path="my-page" element={<MyPage />} />
```

### Adding API Endpoints

1. Add the API function in `src/api/`:

```typescript
export async function myApiCall(params: MyParams): Promise<MyResponse> {
  const response = await fetch('/api/my-endpoint', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params),
  })
  return response.json()
}
```

2. Use with React Query:

```tsx
import { useQuery } from '@tanstack/react-query'

function MyComponent() {
  const { data, isLoading } = useQuery({
    queryKey: ['my-data', params],
    queryFn: () => myApiCall(params),
  })
}
```

## Troubleshooting

### CORS Errors

If you see CORS errors:

1. Ensure the backend is running on `localhost:8000`
2. Check the Vite proxy is configured correctly in `vite.config.ts`
3. Access the frontend at `localhost:5173` (not `127.0.0.1`)

### API Connection Failed

1. Verify the backend is running: `curl http://localhost:8000/docs`
2. Check the proxy configuration in `vite.config.ts`

### Build Errors

```bash
# Clear cache and reinstall
rm -rf node_modules package-lock.json
npm install

# Clear Vite cache
rm -rf node_modules/.vite
npm run dev
```

## Next Steps

- [Installation Guide](installation.md) — Set up the Python backend
- [Quick Start](quickstart.md) — Load your first dataset
- [Configuration](configuration.md) — Configure SLTK settings
