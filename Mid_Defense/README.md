# Mid Defense: everything in one place

Branch: **`integration/mid-defense`** · Last updated 17 December 2026

**Online, nothing to install:**
[Live simulation](https://furqanahmadbasra.github.io/fyp_edge_ai/pipeline_explorer/) · [Slides](https://furqanahmadbasra.github.io/fyp_edge_ai/Mid_Defense/2_Presentation/Ternary_Diagnostic_Mid_Defense.html) · [Full walkthrough video, 7 min](https://furqanahmadbasra.github.io/fyp_edge_ai/Mid_Defense/2_Presentation/media/Ternary_Diagnostic_Simulation_Full_Walkthrough.mp4)

Start here. Everything we submit or show for the Mid Defense is in this folder. The code that produced it lives in
each member's folder (links below).

## 1. What to open, in order

| # | What | File | Use it for |
|---|---|---|---|
| 1 | **Presentation** | [2_Presentation/Ternary_Diagnostic_Mid_Defense.html](2_Presentation/Ternary_Diagnostic_Mid_Defense.html) | Present this one. It works offline in any browser. **Arrow keys / Space** move between slides, **N** shows speaker notes, **F** goes full screen. 21 slides: 20 for the talk (about 15 min: pitch, goal, architecture, one slide per pipeline, lung-sound architectures compared, results, requirements, testing, MVS, demo, challenges, risks, our work September to now with the active milestones and who is on them, roadmap, task division) + 1 reference slide. No backup slides |
| | Presentation backups | [.pdf](2_Presentation/Ternary_Diagnostic_Mid_Defense.pdf) · [.pptx](2_Presentation/Ternary_Diagnostic_Mid_Defense.pptx) | PDF if the browser fails. The PPTX has one picture per slide, the speaker notes, and the film built into the Demo slide (15) |
| 2 | **Simulation film** | [2_Presentation/media/Ternary_Diagnostic_Simulation_Film.mp4](2_Presentation/media/Ternary_Diagnostic_Simulation_Film.mp4) (3 min 27 s) · [1.5× version](2_Presentation/media/Ternary_Diagnostic_Simulation_Film_1.5x.mp4) (2 min 18 s) | Guided tour: one patient through all 21 components, recorded 17 Dec 2026. Built into the Demo slide (15) |
| | **Full simulation walkthrough** | [2_Presentation/media/Ternary_Diagnostic_Simulation_Full_Walkthrough.mp4](2_Presentation/media/Ternary_Diagnostic_Simulation_Full_Walkthrough.mp4) (7 min) | Every part of the simulation in one video: the guided tour, the pipeline diagram with components opened, the patient simulator run end to end, the 1.58-bit internals, the results and the engineering evidence |
| | **Live simulation** | [Online](https://furqanahmadbasra.github.io/fyp_edge_ai/pipeline_explorer/) · [offline copy](2_Presentation/simulation/index.html) | Interactive pipeline explorer. The "Open the live simulation" button on slides 14 and 15 opens the online version (GitHub Pages), so it works when the slides are run from the portal. The offline copy in `2_Presentation/simulation` is a fallback |
| 3 | **SRS + literature review** | [1_Documents/Ternary_Diagnostic_SRS_and_Literature_Review_v1.4.pdf](1_Documents/Ternary_Diagnostic_SRS_and_Literature_Review_v1.4.pdf) | Requirements (FR/NFR with targets), use cases, literature review (Section 7), change log |
| 4 | **SDS** | [1_Documents/Ternary_Diagnostic_SDS_v1.4.pdf](1_Documents/Ternary_Diagnostic_SDS_v1.4.pdf) | Architecture, every branch step by step (5.11), edge deployment (5.6), design decisions vs alternatives (8) |
| 5 | **Test Plan** | [1_Documents/Ternary_Diagnostic_Test_Plan_v1.4.pdf](1_Documents/Ternary_Diagnostic_Test_Plan_v1.4.pdf) | Test cases linked to requirements, 272 automated tests, edge benchmark TC-P05, members' pipelines in the engine (TC-S06), coverage matrix, defect log |
| 6 | **Baseline / MVS report** | [1_Documents/Ternary_Diagnostic_Baseline_MVS_Report_v1.4.pdf](1_Documents/Ternary_Diagnostic_Baseline_MVS_Report_v1.4.pdf) | What runs today, fallbacks, milestones, individual contributions |
| 7 | **Literature-to-Design study (new)** | [LITERATURE_TO_DESIGN.md](LITERATURE_TO_DESIGN.md) (read on GitHub) · [1_Documents/…Literature_to_Design_v1.0.pdf](1_Documents/Ternary_Diagnostic_Literature_to_Design_v1.0.pdf) | For every step of every pipeline: which paper, what it showed, what we took, what we did **not** take and why, plus the alternatives we measured |
| 8 | **Rubric coverage matrix (new)** | [1_Documents/Ternary_Diagnostic_Rubric_Coverage_v1.0.pdf](1_Documents/Ternary_Diagnostic_Rubric_Coverage_v1.0.pdf) | Every criterion of the Mid Defense rubric (6) and the Proposal Defense rubric (10): what the top levels ask for, where the evidence is (section, table, slide) and its status, with the open items stated plainly |
| 9 | **Pipeline deep dives** | [3_Deep_Dives/](3_Deep_Dives/) | One per member, for defense Q&A: [Furqan (audio)](3_Deep_Dives/FURQAN_PIPELINE_DEEP_DIVE.pdf) · [Hassaan (X-ray)](3_Deep_Dives/HASSAAN_PIPELINE_DEEP_DIVE.pdf) · [Ahmed (text + engine)](3_Deep_Dives/AHMED_PIPELINE_DEEP_DIVE.pdf) |
| 10 | Supporting material | [4_Supporting/](4_Supporting/) | Datasets summary, [presentation script](4_Supporting/Ternary_Diagnostic_Mid_Defense_Presentation_Script.docx) (who says what on each slide, why, and the likely questions; Hassaan opens), preparation guide, rubric playbook, defense Q&A log, [project tracker](4_Supporting/PROJECT_TRACKER.md) (milestones, open items, owners), [stakeholder interview form](4_Supporting/Stakeholder_Interview_Form.md) (TBD-4) |

Every document has a `.docx` (editable) next to the `.pdf`.

## 2. Literature-to-Design at a glance

The full tables are in [LITERATURE_TO_DESIGN.md](LITERATURE_TO_DESIGN.md). In short:

| Pipeline | Owner | Papers that set the design | What we deliberately did **not** take |
|---|---|---|---|
| Lung sound | Furqan | ICBHI/KAUH/BRACETS data, patient-level leakage paper (0.98 → 0.50), device confound paper, log-Mel input (AST, Patch-Mix), Mamba, DASS teacher + distillation, BitNet b1.58, Bi-Mamba/Quamba precision rules | The 87 M-parameter AST transformer (too big); SincNet (close to log-Mel from scratch, but 4.8× slower on CPU and does not match the distillation teacher); OPERA as the model (0.470) |
| Chest X-ray | Hassaan | ChestX-ray14/Kermany/TBX11K data, CLAHE, ViT + DeiT-Tiny shape, ViT-1.58b and BitMedViT for ternary ViTs | CheXNet/ResNet as the deployed model (baseline only); DeiT pre-training not done yet (Semester 8) |
| Triage record | Ahmed | NHAMCS data, WHO IMCI checklist → 16 tokens, Bio_ClinicalBERT teacher, TernaryBERT + Hinton distillation | MIMIC (no credentialed access); medical LLMs (billions of parameters); TinyBERT layer matching (lower on validation) |
| Fusion and edge | Ahmed + all | Missing-modality survey, Deep Sets, ModDrop, prototypes, calibration, WHO ethics, bitnet.cpp | Zero-filled concatenation (baseline only); Dempster-Shafer fusion (alternative); inventing missing inputs |

## 3. Rubric map: where each criterion is answered

| Rubric criterion | Slides | Documents |
|---|---|---|
| Requirements | Problem and gap, requirements slide | SRS 2–6, Appendix C (20 dated changes); clinician review form for TBD-4 |
| Architecture and design | Architecture, decisions, RQ1 | SDS 2–9 (5.11 branch by branch), Literature-to-Design study |
| Test strategy and traceability | Testing slide | Test Plan 3–8, coverage matrix, defect log |
| MVS and technical feasibility | MVS, edge benchmark, film (B1) | Baseline/MVS report 4–5, Test Plan TC-P05 and TC-S06 (members' pipelines in the engine) |
| Progress and individual contribution | Work so far (slide 18), roadmap, team slides | Baseline/MVS report 6, deep dives, project tracker |
| Documentation quality | — | All: revision history, IEEE references, captions, AI-use disclosure |

Full rubric: [../fyp_uni_rules/FYPD_Mid_Defence_Evaluation_Rubrics.md](../fyp_uni_rules/FYPD_Mid_Defence_Evaluation_Rubrics.md).

## 4. Code and evidence behind the documents

| What | Where |
|---|---|
| Audio pipeline (Furqan) | [../Furqan_Basra/project_fyp/](../Furqan_Basra/project_fyp/) (start with its README) |
| X-ray pipeline (Hassaan) | [../Malik_Hassaan/image_pipeline/](../Malik_Hassaan/image_pipeline/) |
| Text branch and shared engine (Ahmed) | [../Ahmed_Ibrahim/implementation/](../Ahmed_Ibrahim/implementation/) · app: `python -m ternary_diagnostic app --package <exported .pt>`; with the members' pipelines: `... app --members --audio-checkpoint <audio .pt> --image-checkpoint <image .pt> --package <text .pt>` |
| Pipeline explorer (interactive, offline) | [../pipeline_explorer/index.html](../pipeline_explorer/index.html): open in a browser; `#tour` plays the guided film |
| Edge benchmark (TC-P05) | [../Ahmed_Ibrahim/g2_documents/evidence/edge/edge_benchmark.json](../Ahmed_Ibrahim/g2_documents/evidence/edge/edge_benchmark.json) |
| Test run (272 tests, 17 Dec) | [../Ahmed_Ibrahim/g2_documents/build/junit_2026-12-17.xml](../Ahmed_Ibrahim/g2_documents/build/junit_2026-12-17.xml) |
| Members' pipelines in the engine (TC-S06; Furqan's trained audio file; noise probe, D-18) | [../Ahmed_Ibrahim/g2_documents/evidence/tc_s06/](../Ahmed_Ibrahim/g2_documents/evidence/tc_s06/) |
| Furqan's audit of the audio documents (16 Dec) and its fixes | [../Furqan_Basra/project_fyp/Understand_furqan_audio_pipline/ibrahim_git_docs_reports/](../Furqan_Basra/project_fyp/Understand_furqan_audio_pipline/ibrahim_git_docs_reports/) |
| Project status and open issues | [../Ahmed_Ibrahim/PROJECT_STATUS.md](../Ahmed_Ibrahim/PROJECT_STATUS.md) |
| University rules (SOP, rubric, SRS template) | [../fyp_uni_rules/](../fyp_uni_rules/) |

Trained model files (`*.pt`) are not in git (see `.gitignore`); they are shared on Drive.

## 5. How these files are made

All documents, the deck and the study are generated by scripts in
[../Ahmed_Ibrahim/g2_documents/build/](../Ahmed_Ibrahim/g2_documents/build/), so every number comes from a run
report or the test report. The scripts write straight into this folder (`build/paths.py`). Please **do not edit the
.docx files here by hand**; change the builder and rebuild, or the change will be lost. See
[../Ahmed_Ibrahim/g2_documents/README.md](../Ahmed_Ibrahim/g2_documents/README.md) for the commands.

Older versions (v1.1–v1.3, earlier deck designs) are kept in
[../Ahmed_Ibrahim/g2_documents/archive/](../Ahmed_Ibrahim/g2_documents/archive/). Do not present them.
