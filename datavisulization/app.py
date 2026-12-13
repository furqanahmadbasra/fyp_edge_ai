from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

from backend.config import STATIC_DIR
from backend.routers import analytics, audio, datasets
from results_backend.config import RESULTS_STATIC_DIR
from results_backend.router import router as results_router

APP_ROOT = Path(__file__).resolve().parent
PORTAL_STATIC_DIR = APP_ROOT / "portal_static"

app = FastAPI(
    title="Ternary-Diagnostic · Audio Data & Results Workbench",
    description="Unified dual-path workbench: Data Visualization (/datavisualization) & Results Visualization (/resultsvisualization).",
    version="1.0.0",
)


@app.middleware("http")
async def disable_static_cache(request: Request, call_next):
    response = await call_next(request)
    p = request.url.path
    if (
        p in {"/", "/datavisualization", "/resultsvisualization"}
        or p.startswith("/static/")
        or p.startswith("/results-static/")
    ):
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    return response


# 1. Existing Data Visualization static files & API routers (kept cleanly separate)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
app.include_router(datasets.router)
app.include_router(audio.router)
app.include_router(analytics.router)

# 2. Dedicated Results Visualization static files & API router (separate folders)
app.mount("/results-static", StaticFiles(directory=str(RESULTS_STATIC_DIR)), name="results_static")
app.include_router(results_router)


@app.get("/", response_class=HTMLResponse)
def read_portal() -> HTMLResponse:
    portal_path = PORTAL_STATIC_DIR / "index.html"
    return HTMLResponse(portal_path.read_text(encoding="utf-8"))


@app.get("/datavisualization", response_class=HTMLResponse)
@app.get("/datavisualization/", response_class=HTMLResponse)
def read_data_visualization() -> HTMLResponse:
    index_path = STATIC_DIR / "index.html"
    return HTMLResponse(index_path.read_text(encoding="utf-8"))


@app.get("/resultsvisualization", response_class=HTMLResponse)
@app.get("/resultsvisualization/", response_class=HTMLResponse)
def read_results_visualization() -> HTMLResponse:
    index_path = RESULTS_STATIC_DIR / "index.html"
    return HTMLResponse(index_path.read_text(encoding="utf-8"))
