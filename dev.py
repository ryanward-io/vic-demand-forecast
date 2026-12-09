"""Run the page and API locally without Modal: uv run python dev.py, then open http://localhost:8002/?api=http://localhost:8002
Runs the daily job first so there is something to show. The page and the API share one address here, so the page's
security policy (which only allows its own origin and the live API) needs no localhost exception."""

from pathlib import Path

import uvicorn
from fastapi.staticfiles import StaticFiles

from vicdemand.api import create_app
from vicdemand.pipeline import run_daily

ROOT = Path("data")

if __name__ == "__main__":
    run_daily(ROOT)
    app = create_app(ROOT, allow_local=True)
    app.mount("/", StaticFiles(directory=".", html=True))  # after the API routes, so /forecast still reaches the API
    uvicorn.run(app, host="127.0.0.1", port=8002)
