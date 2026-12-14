# Mid Defense document set (version 1.3, 14 December 2026)

Version 1.3 checks the set against the department's document structure (the SDS and report layouts of earlier SEECS projects) and the Mid Defense rubric. It adds to the SDS the design methodology and process model, assumptions and apportioning of requirements, activity, state-transition and Level-1 data-flow diagrams, and a user interface section with real screenshots and a screen-objects table; to the SRS, written use-case descriptions (UC-1 to UC-9) and the relevance to the UN Sustainable Development Goals; to the Test Plan, the executed interface test TC-S01 (8 of 8 cases, evidence in `evidence/tc_s01/`) and defect D-14; and a Reviewed By table to every document. Versions 1.1 and 1.2 are kept for reference only; present and submit v1.3.

| Document | Pages | Covers |
|---|---|---|
| Ternary_Diagnostic_SRS_and_Literature_Review_v1.3 | 29 | SRS (SEECS Annex-B template, FYP-SRS.pdf), use-case descriptions, SDG relevance, literature review, change log since the Proposal Defense, TBD list |
| Ternary_Diagnostic_SDS_v1.3 | 31 | Methodology and process model, architecture, class/data/sequence/deployment design, activity, state and data-flow models, UI design with screens, design decisions against alternatives, requirement-to-component matrix |
| Ternary_Diagnostic_Test_Plan_v1.3 | 22 | Strategy, test cases linked to FR/NFR ids, executed results (233 tests; interface test TC-S01; audio, text and radiograph results), coverage matrix, defect log |
| Ternary_Diagnostic_Baseline_MVS_Report_v1.3 | 13 | Baseline verification, initial modules, MVS and fallbacks, milestones, individual contributions |
| Ternary_Diagnostic_Mid_Defense (.html, .pdf, .pptx) | 25 slides | Main presentation ("Daylight clinic" design), built around the one research gap, with three slides on the breadth and evolution of the literature review and how it set the milestones. The HTML is the one to present: it works offline because the fonts are embedded. The PDF is a backup. The PPTX has one picture per slide plus speaker notes naming each presenter |
| Ternary_Diagnostic_Mid_Defense_Coral.html | 21 slides | Earlier "Coral poster" design. **Superseded:** not updated after 4 December (old commit counts and defect wording); do not present it |
| Ternary_Diagnostic_Mid_Defense_Slides (.pptx, .pdf) | 20 slides | Earlier editable PowerPoint version (older design). **Superseded** for the same reason |

## Rubric map (Mid Defense, CS/DS)

| Criterion | Where |
|---|---|
| Requirements | SRS 2.2 (use cases, Table 1), SRS 2.3 (stakeholder input, Table 3), SRS 4 and 5 (priority, source, measurable target), SRS 6.2 (constraint validation, Table 11), SRS 6.4 (SDG relevance), SRS Appendix C (change log) |
| Architecture and design | SDS 1.5 (methodology, process model), SDS 2 to 7 (including activity, state and data-flow models in 5.8 to 5.10 and UI design in 6.4 to 6.5), decisions table, requirement-to-component matrix, design vs MVS |
| Test strategy and traceability | Test Plan 3 to 8 (interface test executed: 6.4), coverage matrix, defect log, Appendix A inventory |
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

Then update the fields and export the PDFs with Word: `powershell -File export_docs.ps1` (or open each .docx, press Ctrl+A and F9 twice, and export to PDF).

Where the numbers come from: test counts from the JUnit file below; audio results from
`Furqan_Basra/project_fyp/audio_pipeline/code/audio/output_of_runnings/`; earlier-cohort text results from
`runs_sweep/`. The clean-cohort text results (0.458 / 0.447) come from the Colab run of 14 October 2026, whose
report files are still only on Colab (see `../AUDIT_2026-10-14.md`); save them into the repository and update
`build/spec.py` if they differ.
The test results come from `build/junit_2026-12-04.xml`
(`python -m pytest --junitxml=../g2_documents/build/junit_<date>.xml` from `implementation/`).
