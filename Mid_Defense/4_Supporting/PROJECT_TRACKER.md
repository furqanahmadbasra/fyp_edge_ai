# Project Tracker: Milestones, Open Work and Owners

The project plan, kept under version control: every change to this file is a dated commit, so `git log -p` on it
shows how the plan moved. This file is the source for the GitHub issues and milestones; the commands at the end
create them.

**Last updated:** 16 Dec 2026. **Sources:** proposal Table 8 (milestones), Test Plan Section 8 (defects), SRS
Appendix B (TBD items), SRS Appendix C (change log).

## 1. Milestones (proposal Table 8)

| ID | Milestone | Planned | State on 16 Dec 2026 | Evidence |
|---|---|---|---|---|
| M1 | Proposal, dataset access, label ontology | Sem 7, Weeks 1-4 | Done | Proposal defended; `data/ontology.py` and its tests |
| M2 | FP32 teachers and baselines; ternary encoders | Sem 7, Weeks 5-12 | Text done (13 Dec); audio done (9 Dec); radiograph teacher and ternary student (16 Dec, one seed; branch `image-pipeline`) | `runs_clean_2026_12_13/`, audio pipeline outputs, `Malik_Hassaan/image_pipeline/results/` |
| M3 | MVS; SRS, SDS, Test Plan; repository | Sem 7, Weeks 13-17 | Documents done; interface tested (TC-S01, 14 Dec); members' pipelines run in the engine (TC-S06, 16 Dec); trained audio file (16 Dec) and trained radiograph student (17 Dec) in the repository and running in the engine | `Mid_Defense/`, `g2_documents/evidence/` |
| M4 | Alignment, reliability heads, fusion | Sem 8, Weeks 1-8 | Implemented and tested; training pending | `tests/test_fusion_and_system.py` |
| M5 | Evaluation, CPU benchmarking, application | Sem 8, Weeks 9-11 | Benchmark and interface implemented | TC-P01 to TC-P05 |
| M6 | Industrial evaluation | Sem 8, Week 12 | Not started | - |
| M7 | Final report and reproducibility guide | Sem 8, Weeks 13-16 | Notebooks and READMEs started | Repository |

## 2. Open work items

| # | Item | Type | Owner | Due | Linked IDs | State |
|---|---|---|---|---|---|---|
| 1 | Hand over the trained audio file `best_ternary_1_58bit_audio_encoder_packed.pt` (0.438 MB) | Integration | Furqan | Before the Mid Defense | M3, TC-S06 | Done (committed 16 Dec; runs in the engine, TC-S06) |
| 2 | Hand over the trained radiograph checkpoint `image_best.pt` on the team Drive | Integration | Hassaan | Before the Mid Defense | M3, TC-S06 | Done (pushed 17 Dec; runs in the engine, TC-S06) |
| 3 | Run the interface with `--members` and the three trained files; repeat TC-S01 and TC-P02 | Test | All | Mid Defense, Weeks 14-15 | TC-S01, TC-P02 | Open |
| 4 | D-16: align the plug-and-play audio preprocessing with training (band-pass order, loudness) | Defect | Furqan | Mid Defense | D-16, FR-02 | Open |
| 5 | D-17: choose the audio referral cut-off on the validation folds, report once on test | Defect | Furqan | Mid Defense | D-17, FR-21 | Open |
| 6 | D-10: re-run the radiograph evaluation with the tuned thresholds | Defect | Hassaan | Mid Defense | D-10, TC-E03 | Done (superseded by the 16 Dec run) |
| 7 | D-11: remove the children-vs-adults dataset shortcut (DeiT, ChestX-ray14 pre-training) | Defect | Hassaan | Semester 8 | D-11, TBD-6 | Open |
| 8 | D-07: agree the pneumonia operating point of the text student | Defect | Ahmed | Mid Defense | D-07, NFR-04 | Investigated |
| 9 | TBD-4: clinician review of the requirements (`Stakeholder_Interview_Form.md`) | Requirements | All | Semester 8, Week 2 | TBD-4 | Open |
| 10 | TBD-5: members confirm the class order and the referral flag used by `export/members.py` | Integration | All | Mid Defense | TBD-5, FR-18 | Implemented, awaiting confirmation |
| 11 | Hassaan: confirm 3-class (dump mode) vs 4-class radiograph model for the final system | Design | Hassaan | Mid Defense | FR-18, TBD-6 | Open |
| 12 | Code reviews: from now on, every change to another member's folder goes through a pull request reviewed by that member | Process | All | From 16 Dec | - | Started |
| 13 | TC-S05: full test suite on Linux (Colab) | Test | Ahmed | Semester 8 | NFR-11 | Planned |
| 14 | TC-E04 fusion training and evaluation; TC-E06 export of the trained system | Evaluation | All | Semester 8, Weeks 1-8 | M4, NFR-05, FR-15 | Planned |
| 15 | D-18: add a lung-sound check so noise and other non-lung sounds are referred, not classified | Defect | Furqan, Ahmed | Mid Defense | D-18, FR-07 | Open |

## 3. Moving this to GitHub (needs write access to the repository)

Install the GitHub CLI (`winget install GitHub.cli`), run `gh auth login`, then from the repository root:

```bash
for m in "M3 MVS and Mid Defense" "M4 Fusion training" "M5 Evaluation and application" "M6 Industrial evaluation" "M7 Final report"; do
  gh api repos/furqanahmadbasra/fyp_edge_ai/milestones -f title="$m"
done
gh issue create --title "D-18: refer non-lung sounds instead of classifying them" --assignee furqanahmadbasra --milestone "M3 MVS and Mid Defense" --body "See Mid_Defense/4_Supporting/PROJECT_TRACKER.md item 15"
# ...one gh issue create per row of Section 2
```

When the issues exist, close each row here by linking its issue number.
