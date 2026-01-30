# Frontend Application

VLTK includes a web-based frontend for interactive visualization and analysis. This guide covers installation, configuration, and usage.

## Prerequisites

- **Node.js** 18.0 or higher
- **npm** or **yarn** package manager
- **VLTK API server** running (see [API Setup](#starting-the-backend))

Verify your Node.js installation:

```bash
node --version  # Should be v18.0.0 or higher
npm --version   # Should be v9.0.0 or higher
```

## Installation

### Clone and Install Dependencies

```bash
# Navigate to the frontend directory
cd frontend

# Install dependencies
npm install
```

This installs all required packages including:

- **React 18** - UI framework
- **Vite** - Build tool and dev server
- **TailwindCSS** - Styling
- **React Query** - Data fetching and caching
- **Three.js / React Three Fiber** - 3D pose visualization
- **Radix UI** - Accessible UI components

## Development Server

### Starting the Backend

The frontend requires the VLTK API server. Start it first:

```bash
# Using uvicorn (recommended)
uvicorn vltk.api.main:app --host 0.0.0.0 --port 8000

# With auto-reload for development
uvicorn vltk.api.main:app --reload --port 8000
```

Make sure you have the API dependencies installed:

```bash
pip install vltk[api]
# or
pip install fastapi uvicorn
```

### Starting the Frontend

```bash
# From the frontend directory
npm run dev
```

The development server starts at `http://localhost:5173` with:

- Hot module replacement (HMR)
- Automatic proxy to backend API at `localhost:8000`
- TypeScript type checking
- ESLint code linting

### Development URLs

| Service | URL | Description |
|---------|-----|-------------|
| Frontend | `http://localhost:5173` | Web application |
| API | `http://localhost:8000` | REST API server |
| API Docs | `http://localhost:8000/docs` | Interactive API documentation |

## Configuration

### Environment Variables

Create a `.env.local` file in the `frontend` directory for local configuration:

```bash
# API endpoint (default: http://localhost:8000)
VITE_API_URL=http://localhost:8000

# Feature flags
VITE_ENABLE_3D_VIEWER=true
VITE_ENABLE_WILOR=true
```

### Vite Configuration

The `vite.config.ts` configures the development server:

```typescript
export default defineConfig({
  plugins: [react()],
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

Modify the `proxy.target` if your backend runs on a different port.

### Tailwind Configuration

Customize the UI theme in `tailwind.config.js`:

```javascript
module.exports = {
  theme: {
    extend: {
      colors: {
        primary: { /* custom colors */ },
      },
    },
  },
}
```

## Application Pages

The frontend provides these main pages:

### Dashboard (`/`)

The main landing page displays:

- Current data source status
- Quick action cards for common workflows
- Running extraction jobs with progress
- Workflow guide for new users

### Extract (`/extract`)

Feature extraction interface:

- Select videos for processing
- Choose extractors (MediaPipe, WiLoR, NLF)
- Monitor extraction progress
- View extraction results

### Viewer (`/viewer`)

Pose and video visualization:

- Side-by-side video and pose display
- 2D landmark overlay
- Timeline with segment annotations
- Frame-by-frame navigation

### Analysis (`/analysis`)

Data analysis tools:

- Vocabulary statistics
- Duration analysis
- Co-occurrence visualization
- Export options

### Datasets (`/datasets`)

Dataset browser:

- Browse loaded dataset samples
- View sample metadata
- Filter by gloss, signer, or split

### Settings (`/settings`)

Application configuration:

- Theme selection (light/dark)
- API endpoint configuration
- Feature pool path settings

## Production Build

### Building for Production

```bash
# Create optimized production build
npm run build
```

This generates optimized assets in the `dist` directory:

```
dist/
  index.html
  assets/
    index-[hash].js
    index-[hash].css
```

### Preview Production Build

```bash
# Preview the production build locally
npm run preview
```

### Deployment

#### Static Hosting

Deploy the `dist` folder to any static hosting service:

```bash
# Example: Deploy to Netlify
npx netlify deploy --dir=dist --prod

# Example: Deploy to Vercel
npx vercel --prod
```

#### Docker Deployment

Create a `Dockerfile` for containerized deployment:

```dockerfile
FROM node:18-alpine as build
WORKDIR /app
COPY package*.json ./
RUN npm ci
COPY . .
RUN npm run build

FROM nginx:alpine
COPY --from=build /app/dist /usr/share/nginx/html
COPY nginx.conf /etc/nginx/conf.d/default.conf
EXPOSE 80
CMD ["nginx", "-g", "daemon off;"]
```

Example `nginx.conf` for SPA routing:

```nginx
server {
    listen 80;
    root /usr/share/nginx/html;
    index index.html;

    location / {
        try_files $uri $uri/ /index.html;
    }

    location /api {
        proxy_pass http://backend:8000;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
    }
}
```

## Project Structure

```
frontend/
├── src/
│   ├── api/              # API client functions
│   ├── components/       # Reusable UI components
│   │   ├── ui/          # Base UI primitives
│   │   ├── Layout.tsx   # App layout wrapper
│   │   ├── Timeline.tsx # Annotation timeline
│   │   └── ...
│   ├── hooks/           # Custom React hooks
│   │   ├── usePoses.ts  # Pose data fetching
│   │   └── useSegments.ts
│   ├── pages/           # Page components
│   │   ├── Dashboard.tsx
│   │   ├── Extract.tsx
│   │   ├── Viewer.tsx
│   │   └── ...
│   ├── stores/          # Zustand state stores
│   ├── lib/             # Utility functions
│   ├── App.tsx          # Root component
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

The project uses ESLint and TypeScript for code quality:

```bash
# Run linter
npm run lint

# Type check
npx tsc --noEmit
```

### Adding New Pages

1. Create a page component in `src/pages/`:

```tsx
// src/pages/MyPage.tsx
export function MyPage() {
  return (
    <div className="p-6">
      <h1 className="text-2xl font-bold">My Page</h1>
    </div>
  )
}
```

2. Export from `src/pages/index.ts`:

```typescript
export { MyPage } from './MyPage'
```

3. Add route in `src/App.tsx`:

```tsx
<Route path="my-page" element={<MyPage />} />
```

### Adding API Endpoints

1. Add the API function in `src/api/index.ts`:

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
import * as api from '@/api'

function MyComponent() {
  const { data, isLoading } = useQuery({
    queryKey: ['my-data', params],
    queryFn: () => api.myApiCall(params),
  })
}
```

## Troubleshooting

### CORS Errors

If you see CORS errors, ensure:

1. The backend is running on `localhost:8000`
2. The Vite proxy is configured correctly
3. You're accessing the frontend at `localhost:5173` (not `127.0.0.1`)

### API Connection Failed

```
Error: Failed to fetch from /api/...
```

1. Verify the backend is running: `curl http://localhost:8000/health`
2. Check the proxy configuration in `vite.config.ts`
3. Ensure no firewall is blocking the ports

### Build Errors

```bash
# Clear cache and reinstall
rm -rf node_modules package-lock.json
npm install

# Clear Vite cache
rm -rf node_modules/.vite
npm run dev
```

### TypeScript Errors

```bash
# Generate fresh type definitions
npx tsc --noEmit

# Check for missing types
npm install -D @types/missing-package
```

## Next Steps

- [Installation Guide](installation.md) - Set up the Python backend
- [Quick Start](quickstart.md) - Load your first dataset
- [API Reference](../api/overview.md) - Explore the REST API
