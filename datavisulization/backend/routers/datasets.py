from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query

from backend.config import DATASET_CONFIGS, VALID_CLASS_FILTERS
from backend.services.audio_extractor import extract_raw_waveform_payload
from backend.services.dataset_index import (
    get_dataset_class_counts,
    get_dataset_entries,
    list_datasets_summary,
)

router = APIRouter(prefix="/api/datasets", tags=["datasets"])


@router.get("")
def api_list_datasets() -> dict:
    return {"datasets": list_datasets_summary()}


@router.get("/{dataset_id}/waveforms")
def api_dataset_waveforms(
    dataset_id: str,
    offset: int = Query(0, ge=0),
    limit: int = Query(10, ge=1, le=100),
    max_items: int | None = Query(None, ge=1),
    class_filter: str = Query("all"),
) -> dict:
    if dataset_id not in DATASET_CONFIGS:
        raise HTTPException(status_code=404, detail=f"Dataset '{dataset_id}' not found.")

    norm_filter = class_filter.strip().lower()
    if norm_filter not in VALID_CLASS_FILTERS:
        raise HTTPException(status_code=400, detail=f"Invalid class_filter '{class_filter}'.")

    all_entries = get_dataset_entries(dataset_id)
    class_counts = get_dataset_class_counts(all_entries)
    filtered_entries = (
        all_entries
        if norm_filter == "all"
        else [e for e in all_entries if e.clinical_class == norm_filter]
    )

    total_files = len(filtered_entries)
    target_total = min(max_items, total_files) if max_items is not None else total_files

    if offset >= target_total:
        return {
            "dataset_id": dataset_id,
            "dataset_name": DATASET_CONFIGS[dataset_id]["name"],
            "class_filter": norm_filter,
            "class_counts": class_counts,
            "total_files": total_files,
            "total_dataset_files": len(all_entries),
            "target_total": target_total,
            "offset": offset,
            "items": [],
            "has_more": False,
        }

    end = min(offset + limit, target_total)
    items = [extract_raw_waveform_payload(entry) for entry in filtered_entries[offset:end]]

    return {
        "dataset_id": dataset_id,
        "dataset_name": DATASET_CONFIGS[dataset_id]["name"],
        "class_filter": norm_filter,
        "class_counts": class_counts,
        "total_files": total_files,
        "total_dataset_files": len(all_entries),
        "target_total": target_total,
        "offset": offset,
        "items": items,
        "has_more": end < target_total,
    }
