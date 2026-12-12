from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query

from backend.services.cohort_analytics import (
    get_class_welch_psd,
    get_cohort_overview,
    get_slaney_disease_comparison,
    get_tsne_embedding,
)

router = APIRouter(prefix="/api/analytics", tags=["analytics"])


@router.get("/cohort")
def api_cohort_overview() -> dict:
    try:
        return get_cohort_overview()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/psd-by-class")
def api_psd_by_class() -> dict:
    try:
        return get_class_welch_psd()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/logmel-comparison")
def api_logmel_comparison(
    sample_idx: int = Query(0, ge=0, le=500),
    hop_length: int = Query(128),
) -> dict:
    try:
        return get_slaney_disease_comparison(sample_idx=sample_idx, hop_length=hop_length)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/tsne")
def api_tsne_embedding(perplexity: int = Query(25, ge=5, le=50)) -> dict:
    try:
        return get_tsne_embedding(perplexity=perplexity)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
