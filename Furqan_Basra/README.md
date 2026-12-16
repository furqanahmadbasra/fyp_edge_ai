# Ternary-Diagnostic — 1.58-Bit Multimodal Edge Intelligence for Rural Healthcare (Audio Branch)

**Repository:** `fyp_edge_ai` (`main` branch)  
**Final Audio Model:** `1.58-Bit Ternary CompactStudentMamba` (`1.21M` params · **`0.438 MB`** real 2-bit packed · **`105.3 ms`** laptop CPU / `47.7 ms` Colab · **`77.37%`** 3-Class Accuracy · **`0.6784`** Macro-F1 · **`0.8625`** AUROC across `190` unseen patients from `ICBHI + KAUH + BRACETS`)

---

## Repository Map (Where Everything Is)

| Folder / File | What Is Inside |
|---|---|
| **`datavisulization/`** | **Web Dashboard** (FastAPI + HTML/JS) for inspecting raw lung audio signals, dataset cohorts, model results, NFRs, and paper comparisons. |
| **`project_fyp/nfr_benchmark_suite/`** | **Live Laptop CPU NFR Benchmark Suite** (`run_nfr_benchmarks.py`, `NFR_MASTER_SUMMARY.txt`, and per-model `.txt` reports in `reports/`). |
| **`project_fyp/Understand_furqan_audio_pipline/`** | **Complete Plain-English Documentation (`00`–`15`)** covering preprocessing, architecture, distillation, `1.58-bit` QAT, problems faced, and paper comparisons. |
| **`project_fyp/Understand_furqan_audio_pipline/furqan_fyp_audio_research_papers/`** | **16 Research Papers** (`13` full PDFs + `16` plain-English `.md` guides with exact PDF page/table citations). |
| **`project_fyp/audio_pipeline/`** | **Notebooks, Clean `4 kHz` Dataset (`data_processed_combined_4khz_clean.zip`), Trained Checkpoints & Plug-and-Play Inference (`actual_usage_plug_and_play/`).** |
| **`fyp_uni_rules/`** | University FYP evaluation rubrics and mid-defence guidelines. |

---

## 1. How to Run the Web Visualization Dashboard

```powershell
cd D:\0_fyp\datavisulization
.\.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8000 --reload
```

Open in your browser:
- **Hub:** `http://127.0.0.1:8000`
- **Data Visualization** (Waveforms, DFT, Bandpass, Spectrograms, Cohort Audits): `http://127.0.0.1:8000/datavisualization`
- **Results & Benchmarks** (8/8 NFRs, Models, Comparisons, Us vs Papers, BRACETS Dataset Papers): `http://127.0.0.1:8000/resultsvisualization`

---

## 2. How to Run the Laptop CPU NFR Benchmark Suite

```powershell
python D:\0_fyp\project_fyp\nfr_benchmark_suite\run_nfr_benchmarks.py
```

- Tests saved models on **30 real 5.0-second clips** (`10 ICBHI + 10 KAUH + 10 BRACETS`) from `data_processed_combined_4khz_clean.zip`.
- Saves results to:
  - `project_fyp/nfr_benchmark_suite/NFR_MASTER_SUMMARY.txt`
  - `project_fyp/nfr_benchmark_suite/reports/*.txt`

---

## 3. Key Documentation Quick Links

- **Start Here Roadmap:** `project_fyp/Understand_furqan_audio_pipline/00_START_HERE_COMPLETE_PIPELINE_ROADMAP.md`
- **Actual Problems Faced & Solutions:** `project_fyp/Understand_furqan_audio_pipline/actual_problems_faced_and_solutions.md`
- **Our Model vs. Research Papers:** `project_fyp/Understand_furqan_audio_pipline/our_final_model_vs_research_papers_comparison.md`
- **All Paper PDFs & Page Numbers:** `project_fyp/Understand_furqan_audio_pipline/furqan_fyp_audio_research_papers/RESEARCH_PAPERS_BENCHMARKS_AND_PAGES.md`
- **Plug-and-Play Inference API:** `project_fyp/audio_pipeline/final_organized_ipynb_pipelines/outputs_of_those_ipynb_files/actual_usage_plug_and_play/audio_inference.py`
