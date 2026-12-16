# Mid Defense documents: sources and builders

**The finished documents are no longer in this folder.** They are in [`../../Mid_Defense/`](../../Mid_Defense/README.md)
at the repository root, which is the one place to open, present and submit from:

| Folder | Contents |
|---|---|
| `Mid_Defense/1_Documents/` | SRS, SDS, Test Plan, Baseline/MVS report (v1.4) and the Literature-to-Design study (v1.0), each as .docx and .pdf |
| `Mid_Defense/2_Presentation/` | Deck (.html to present, .pdf and .pptx backups) and `media/` (simulation film and poster) |
| `Mid_Defense/3_Deep_Dives/` | One pipeline deep dive per member |
| `Mid_Defense/4_Supporting/` | Datasets summary, preparation guide, rubric playbook, defense Q&A log |
| `Mid_Defense/LITERATURE_TO_DESIGN.md` | The literature-to-design tables, readable on GitHub |

This folder keeps what produces them:

| Path | What it is |
|---|---|
| `build/` | The generators. Every number comes from `build/spec.py`, which reads the run reports, the test report and `evidence/` |
| `build/paths.py` | Where the outputs go (`Mid_Defense/1_Documents`, `2_Presentation`, `3_Deep_Dives`, `4_Supporting`) |
| `evidence/` | Raw evidence: `edge/edge_benchmark.json` (TC-P05), `tc_s01/` (interface test) |
| `figures/` | Figures generated for the documents |
| `archive/` | v1.1–v1.3 and the superseded Coral and pptxgenjs decks. Kept for history only; **do not present** |

## Rebuilding

Run from `build/`. The .docx files are generated, so change the builder and rebuild rather than editing a .docx by hand.

```
python figures.py                                   # figures (once, or after data changes)
python build_srs.py; python build_sds.py; python build_test_plan.py; python build_baseline_mvs.py
python build_lit_design.py                          # Literature-to-Design study (.docx + Mid_Defense/LITERATURE_TO_DESIGN.md)
python build_deep_dives.py                          # three pipeline deep dives
python build_deck_daylight.py                       # the HTML deck (15 main + 13 backup slides)
python export_deck.py                               # deck PDF and PPTX (film embedded), using headless Edge or Chrome
powershell -File export_docs.ps1                    # update fields and export the document PDFs with Word
powershell -File export_docs.ps1 -Dir <repo>\Mid_Defense\3_Deep_Dives -Filter "*_PIPELINE_DEEP_DIVE.docx"
```

`build_deck_html.py` (Coral) and `build_deck.js` (pptxgenjs) are superseded and now write to `archive/` only.

## Where the numbers come from

- Tests: `build/junit_2026-12-15.xml`, 258 tests (`python -m pytest --junitxml=...` from `../implementation/`);
  the 13 Dec (233) and 4 Dec (227) runs are kept.
- Audio: Furqan's run outputs under `Furqan_Basra/project_fyp/audio_pipeline/`.
- Text: `../runs_clean_2026_12_13/` (selected run `s_v2_nolayer`) and `../runs_pneumonia_2026_12_13/`.
- X-ray: `Malik_Hassaan/image_pipeline/results/`.
- Edge benchmark: `evidence/edge/edge_benchmark.json`, made with `../implementation/tools/edge_benchmark.py`.
