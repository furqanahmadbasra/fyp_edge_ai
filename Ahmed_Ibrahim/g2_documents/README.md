# Mid Defense document set (version 1.0, 4 December 2026)

| Document | Pages | Covers |
|---|---|---|
| Ternary_Diagnostic_SRS_and_Literature_Review_v1.0 | 25 | SRS (SEECS Annex-B layout), literature review, change log since the Proposal Defense, TBD list |
| Ternary_Diagnostic_SDS_v1.0 | 20 | Architecture, class/data/sequence/deployment design, design decisions against alternatives, requirement-to-component matrix |
| Ternary_Diagnostic_Test_Plan_v1.0 | 20 | Strategy, test cases linked to FR/NFR ids, executed results (227 tests), coverage matrix, defect log |
| Ternary_Diagnostic_Baseline_MVS_Report_v1.0 | 11 | Baseline verification, initial modules, MVS and fallbacks, milestones, individual contributions |
| Ternary_Diagnostic_Mid_Defense (.html, .pdf, .pptx) | 25 slides | Main presentation ("Daylight clinic" design), built around the one research gap, with three slides on the breadth and evolution of the literature review and how it set the milestones. The HTML is the one to present: it works offline because the fonts are embedded. The PDF is a backup. The PPTX has one picture per slide plus speaker notes naming each presenter |
| Ternary_Diagnostic_Mid_Defense_Coral.html | 21 slides | Same content in the earlier "Coral poster" design |
| Ternary_Diagnostic_Mid_Defense_Slides (.pptx, .pdf) | 20 slides | Earlier editable PowerPoint version (older design) |

## Rubric map (Mid Defense, CS/DS)

| Criterion | Where |
|---|---|
| Requirements | SRS 4 and 5 (priority, source, measurable target), SRS Appendix C (change log) |
| Architecture and design | SDS 2 to 7, decisions table, requirement-to-component matrix, design vs MVS |
| Test strategy and traceability | Test Plan 3 to 8, coverage matrix, defect log, Appendix A inventory |
| MVS and technical feasibility | Baseline/MVS report 4 and 5, Test Plan system and performance cases |
| Progress and individual contribution | Baseline/MVS report 6 |
| Documentation quality | All: shared terminology, captioned figures and tables, IEEE references, revision history, AI-use disclosure |

## Rebuilding

The documents are generated from `build/` so that every number comes from the test report and the run reports.

```
cd build
python figures.py
python build_srs.py; python build_sds.py; python build_test_plan.py; python build_baseline_mvs.py
```

The HTML deck (built with the MIT-licensed frontend-slides skill; "Daylight clinic" design):

```
python build_deck_daylight.py   # writes ../Ternary_Diagnostic_Mid_Defense.html
python export_deck.py           # PDF and PPTX from it, rendered with headless Edge or Chrome
python build_deck_html.py       # optional: the earlier Coral version, ../Ternary_Diagnostic_Mid_Defense_Coral.html
```

Presenting the HTML: use the arrow keys, Space, or a click to move between slides. N shows the speaker notes and F switches to full screen.

The older PowerPoint deck: `NODE_PATH=<node_modules with pptxgenjs, react-icons, react, react-dom, sharp> node build_deck.js <path to apply_theme.js>`.

Then open each .docx in Word, press Ctrl+A and F9 to update the contents and page fields, and save or export to PDF.
The test results come from `build/junit_2026-12-04.xml`
(`python -m pytest --junitxml=../g2_documents/build/junit_<date>.xml` from `implementation/`).
