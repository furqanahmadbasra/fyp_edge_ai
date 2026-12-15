from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from results_backend.config import (
    DATASET_PAPER_BENCHMARKS,
    MODELS_BY_ID,
    MODELS_CATALOG,
    PAPER_BENCHMARKS,
    PREBUILT_COMPARISONS,
    PROPOSAL_GATES,
)
from results_backend.parser import (
    list_model_plots,
    parse_patient_predictions,
    parse_training_curves,
    serialize_model_summary,
)

router = APIRouter(prefix="/api/results", tags=["results"])


@router.get("/overview")
def api_results_overview() -> dict[str, Any]:
    """Returns full executive overview, model catalog, proposal gates, and pre-built comparisons."""
    return {
        "final_model": serialize_model_summary(MODELS_BY_ID["stage5b_ternary"]),
        "teacher_model": serialize_model_summary(MODELS_BY_ID["stage3_teacher"]),
        "proposal_gates": PROPOSAL_GATES,
        "models": [serialize_model_summary(m) for m in MODELS_CATALOG],
        "comparisons": PREBUILT_COMPARISONS,
        "paper_benchmarks": PAPER_BENCHMARKS,
        "dataset_paper_benchmarks": DATASET_PAPER_BENCHMARKS,
    }


@router.get("/models/{model_id}")
def api_model_detail(model_id: str) -> dict[str, Any]:
    """Returns full model metrics + live parsed Train/Val curves + patient CSV + saved PNG plots."""
    model = MODELS_BY_ID.get(model_id)
    if not model:
        raise HTTPException(status_code=404, detail=f"Model '{model_id}' not found.")

    return {
        "model": serialize_model_summary(model),
        "training_curves": parse_training_curves(model_id),
        "patients": parse_patient_predictions(model_id),
        "plots": list_model_plots(model_id),
    }


@router.get("/comparisons/{comp_id}")
def api_comparison_detail(comp_id: str) -> dict[str, Any]:
    """Returns a curated pre-built comparison with full model details and training curves."""
    comp = next((c for c in PREBUILT_COMPARISONS if c["id"] == comp_id), None)
    if not comp:
        raise HTTPException(status_code=404, detail=f"Comparison '{comp_id}' not found.")

    models = [serialize_model_summary(MODELS_BY_ID[mid]) for mid in comp["model_ids"] if mid in MODELS_BY_ID]
    curves = {mid: parse_training_curves(mid) for mid in comp["model_ids"] if mid in MODELS_BY_ID}
    return {
        "comparison": comp,
        "models": models,
        "training_curves": curves,
    }


@router.get("/models/{model_id}/plot/{rel_path:path}")
def api_serve_model_plot(model_id: str, rel_path: str) -> FileResponse:
    """Safely serves a real saved PNG plot from a model's verified output folder."""
    model = MODELS_BY_ID.get(model_id)
    if not model:
        raise HTTPException(status_code=404, detail=f"Model '{model_id}' not found.")

    out_dir: Path = model["output_dir"].resolve()
    target = (out_dir / rel_path).resolve()
    if not str(target).startswith(str(out_dir)) or not target.is_file() or target.suffix.lower() != ".png":
        raise HTTPException(status_code=404, detail="Plot image not found.")

    return FileResponse(str(target), media_type="image/png")
