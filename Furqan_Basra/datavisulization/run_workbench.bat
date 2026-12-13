@echo off
cd /d "D:\0_fyp\datavisulization"
echo ============================================================
echo   Ternary-Diagnostic Audio Data ^& Results Workbench
echo   Portal  : http://127.0.0.1:8000/
echo   Data    : http://127.0.0.1:8000/datavisualization
echo   Results : http://127.0.0.1:8000/resultsvisualization
echo ============================================================
start "" "http://127.0.0.1:8000/"
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -m uvicorn app:app --reload --host 127.0.0.1 --port 8000
) else if exist "venv\Scripts\python.exe" (
    "venv\Scripts\python.exe" -m uvicorn app:app --reload --host 127.0.0.1 --port 8000
) else (
    python -m uvicorn app:app --reload --host 127.0.0.1 --port 8000
)
pause
