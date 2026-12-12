from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

from backend.config import STATIC_DIR
from backend.routers import analytics, audio, datasets

app = FastAPI(
    title="PulmoScope · FYP Respiratory Raw Data Visualizer",
    description="Modular Python-first visual inspector for unpreprocessed clinical stethoscope datasets.",
    version="0.2.0",
)


@app.middleware("http")
async def disable_static_cache(request: Request, call_next):
    response = await call_next(request)
    if request.url.path == "/" or request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    return response


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
app.include_router(datasets.router)
app.include_router(audio.router)
app.include_router(analytics.router)


@app.get("/", response_class=HTMLResponse)
def read_root() -> HTMLResponse:
    index_path = STATIC_DIR / "index.html"
    return HTMLResponse(index_path.read_text(encoding="utf-8"))
