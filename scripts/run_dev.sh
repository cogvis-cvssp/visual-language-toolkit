#!/bin/bash
# Development server script
# Runs both the FastAPI backend and the Vite frontend dev server

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

echo "Starting VLTK Development Servers..."
echo "Project root: $PROJECT_ROOT"

# Create a function to cleanup on exit
cleanup() {
    echo "Shutting down servers..."
    kill $BACKEND_PID 2>/dev/null || true
    kill $FRONTEND_PID 2>/dev/null || true
    exit 0
}

trap cleanup SIGINT SIGTERM

# Start the FastAPI backend
echo "Starting FastAPI backend on http://localhost:8000..."
cd "$PROJECT_ROOT"
source .venv/bin/activate 2>/dev/null || true

# Reduce verbose output:
# - TORCHINDUCTOR_CACHE_DIR: Cache compiled kernels to avoid re-autotuning
# - TORCH_LOGS: Reduce PyTorch logging
# - TORCHDYNAMO_VERBOSE: Disable dynamo verbose output
export TORCH_LOGS="-all"
export TORCHDYNAMO_VERBOSE=0
export TORCHINDUCTOR_AUTOTUNE_VERBOSE=0

# Run uvicorn without hot-reload to avoid inotify watch limit issues
# To enable hot-reload, add: --reload --reload-dir vltk --reload-exclude '.venv/*'
python -m uvicorn vltk.api.main:app --host 0.0.0.0 --port 8000 --log-level warning &
BACKEND_PID=$!

# Wait for backend to start
sleep 2

# Start the Vite frontend
echo "Starting Vite frontend on http://localhost:5173..."
cd "$PROJECT_ROOT/frontend"
if [ -d "node_modules" ]; then
    npm run dev &
    FRONTEND_PID=$!
else
    echo "Installing frontend dependencies..."
    npm install
    npm run dev &
    FRONTEND_PID=$!
fi

echo ""
echo "============================================"
echo "VLTK Development Servers Running!"
echo "============================================"
echo "Backend API:  http://localhost:8000"
echo "API Docs:     http://localhost:8000/docs"
echo "Frontend:     http://localhost:5173"
echo ""
echo "Press Ctrl+C to stop both servers"
echo "============================================"

# Wait for both processes
wait
