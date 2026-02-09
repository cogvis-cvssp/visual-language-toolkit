Restart the VLTK development server (FastAPI backend + Vite frontend). Follow these steps exactly:

1. Kill ALL server, extraction, and segmentation processes:
   - `pkill -f "uvicorn|vite|node.*vite|python.*extraction|python.*segmentation|python.*api/main"`

2. Force-kill anything still bound to dev ports:
   - `lsof -ti:8000,5173,5174,3000 | xargs -r kill -9`

3. Clear all caches:
   - `rm -rf frontend/node_modules/.vite frontend/.vite`
   - `find vltk -type d -name __pycache__ -exec rm -rf {} +`

4. Verify ports are free:
   - `lsof -ti:8000` and `lsof -ti:5173` should return nothing

5. Start the dev server in background:
   - `bash scripts/run_dev.sh`

6. Wait 5 seconds, then verify both servers respond with HTTP 200:
   - `curl -s -o /dev/null -w "%{http_code}" http://localhost:8000/docs`
   - `curl -s -o /dev/null -w "%{http_code}" http://localhost:5173/`

7. Report the result: which servers are up and on which ports.
