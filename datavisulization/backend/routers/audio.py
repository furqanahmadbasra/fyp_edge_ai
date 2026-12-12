from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse

from backend.config import DATASET_CONFIGS
from backend.services.audio_extractor import extract_raw_dft_payload, extract_raw_samples_slice
from backend.services.dataset_index import get_dataset_entries
from backend.services.signal_dsp import (
    extract_bandpass_comparison,
    extract_slaney_logmel_payload,
    extract_stft_spectrogram,
)

router = APIRouter(prefix="/api/audio", tags=["audio"])


@router.get("/{dataset_id}/{index}")
def api_stream_audio(dataset_id: str, index: int) -> FileResponse:
    if dataset_id not in DATASET_CONFIGS:
        raise HTTPException(status_code=404, detail=f"Dataset '{dataset_id}' not found.")
    entries = get_dataset_entries(dataset_id)
    if index < 0 or index >= len(entries):
        raise HTTPException(status_code=404, detail=f"Audio index {index} out of range.")
    entry = entries[index]
    if not entry.abs_path.exists():
        raise HTTPException(status_code=404, detail="Audio file not found on disk.")
    return FileResponse(path=str(entry.abs_path), media_type="audio/wav", filename=entry.filename)


@router.get("/{dataset_id}/{index}/samples")
def api_raw_audio_samples(
    dataset_id: str,
    index: int,
    offset: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=500),
) -> dict:
    if dataset_id not in DATASET_CONFIGS:
        raise HTTPException(status_code=404, detail=f"Dataset '{dataset_id}' not found.")
    entries = get_dataset_entries(dataset_id)
    if index < 0 or index >= len(entries):
        raise HTTPException(status_code=404, detail=f"Audio index {index} out of range.")
    entry = entries[index]
    if not entry.abs_path.exists():
        raise HTTPException(status_code=404, detail="Audio file not found on disk.")
    return extract_raw_samples_slice(entry, offset=offset, limit=limit)


@router.get("/{dataset_id}/{index}/dft")
def api_raw_audio_dft(
    dataset_id: str,
    index: int,
    bins: int = Query(360, ge=64, le=1024),
) -> dict:
    if dataset_id not in DATASET_CONFIGS:
        raise HTTPException(status_code=404, detail=f"Dataset '{dataset_id}' not found.")
    entries = get_dataset_entries(dataset_id)
    if index < 0 or index >= len(entries):
        raise HTTPException(status_code=404, detail=f"Audio index {index} out of range.")
    entry = entries[index]
    if not entry.abs_path.exists():
        raise HTTPException(status_code=404, detail="Audio file not found on disk.")
    return extract_raw_dft_payload(entry, num_bins=bins)


@router.get("/{dataset_id}/{index}/bandpass")
def api_bandpass_comparison(dataset_id: str, index: int) -> dict:
    if dataset_id not in DATASET_CONFIGS:
        raise HTTPException(status_code=404, detail=f"Dataset '{dataset_id}' not found.")
    entries = get_dataset_entries(dataset_id)
    if index < 0 or index >= len(entries):
        raise HTTPException(status_code=404, detail=f"Audio index {index} out of range.")
    entry = entries[index]
    if not entry.abs_path.exists():
        raise HTTPException(status_code=404, detail="Audio file not found on disk.")
    return extract_bandpass_comparison(entry)


@router.get("/{dataset_id}/{index}/stft")
def api_stft_spectrogram(dataset_id: str, index: int) -> dict:
    if dataset_id not in DATASET_CONFIGS:
        raise HTTPException(status_code=404, detail=f"Dataset '{dataset_id}' not found.")
    entries = get_dataset_entries(dataset_id)
    if index < 0 or index >= len(entries):
        raise HTTPException(status_code=404, detail=f"Audio index {index} out of range.")
    entry = entries[index]
    if not entry.abs_path.exists():
        raise HTTPException(status_code=404, detail="Audio file not found on disk.")
    return extract_stft_spectrogram(entry)


@router.get("/{dataset_id}/{index}/logmel")
def api_slaney_logmel(dataset_id: str, index: int, hop_length: int = Query(128)) -> dict:
    if dataset_id not in DATASET_CONFIGS:
        raise HTTPException(status_code=404, detail=f"Dataset '{dataset_id}' not found.")
    entries = get_dataset_entries(dataset_id)
    if index < 0 or index >= len(entries):
        raise HTTPException(status_code=404, detail=f"Audio index {index} out of range.")
    entry = entries[index]
    if not entry.abs_path.exists():
        raise HTTPException(status_code=404, detail="Audio file not found on disk.")
    return extract_slaney_logmel_payload(entry, hop_length=hop_length)
