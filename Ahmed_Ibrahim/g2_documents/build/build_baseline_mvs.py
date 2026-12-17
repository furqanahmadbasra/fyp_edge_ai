"""Baseline verification, initial modules, minimum viable solution and project execution report."""

from __future__ import annotations

from docgen import Doc, cite_only_used
from spec import EDGE, EDGE_BASELINE_MB, EDGE_DEVICE, EDGE_HEADERS, EDGE_ROWS, EDGE_SYSTEM_MS, AUDIO_COMPRESSION, AUDIO_FP32, AUDIO_STATS, CHANGES, IMAGE_RESULTS, TEXT_PNEUMONIA, LATENCY_ROWS, N_TESTS, REFS, SIZE_ROWS, SUITE_SECONDS, TEXT_RESULTS, by_file, load_tests

tests = load_tests()
files = by_file(tests)


def count(*names: str) -> int:
    return sum(len(files.get(n, [])) for n in names)


doc = Doc("BV", "Baseline Verification, MVS and Project Execution Report")
doc.contents(figures=False)
doc.revision_history([
    ["Team Ternary-Diagnostic", "2026-12-04", "First version for the Mid Defense.", "1.0"],
    ["Team Ternary-Diagnostic", "2026-12-10", "Aligned with SRS 1.1; list of tables corrected.", "1.1"],
    ["Team Ternary-Diagnostic", "2026-12-13", "Results of 9-13 December (text reproduced, pneumonia experiments, audio "
     "intervals, first radiograph model); baselines, modules, milestones and contributions updated; one repository "
     "branch with a folder per member.", "1.2"],
    ["Team Ternary-Diagnostic", "2026-12-14", "Local interface demonstrated with the trained text student (TC-S01, 8 of "
     "8 cases); demonstration steps and milestone M3 updated; Reviewed By table.", "1.3"],
    ["Team Ternary-Diagnostic", "2026-12-15", "MVS reports an answer-or-refer decision and the quality of each input; "
     "258 automated tests (271 on 16 Dec, with TC-S06); audio results of 13-15 Dec (calibration, referral gate); edge footprint of the members' "
     "pipelines on the team laptop (Section 5). 16 Dec: results summarised in one table with the full tables kept in the Test Plan only; commit counts updated; members' pipelines run in the engine (Section 4.2, TC-S06), with Furqan's trained audio file; D-18. 17 Dec: radiograph teacher-student result of 16 Dec; audio paragraph of Section 2 corrected (the trained audio model runs in the engine). Worked example of one diagnosis added to Section 4.2. 17 Dec (later): Hassaan's trained radiograph student runs in the engine; worked example re-run with the three trained models; 272 tests.", "1.4"],
])
doc.review_table()
doc.start_body()

# ================================================================ 1
doc.h1("1. Introduction")
doc.p("The Mid Defense asks for baseline implementation verification, initial module implementation, a minimum viable "
      "solution (MVS) and a version-controlled repository, besides the SRS, the System Design Specification (SDS) and the "
      "Test Plan [59]. This report covers those items and the execution of the project: what was planned, what is done, "
      "who did it, and what remains. Requirement identifiers are those of the SRS; test cases are those of the Test Plan.")

# ================================================================ 2
doc.h1("2. Baseline Implementation and Verification")
doc.h2("2.1 Baselines")
doc.p("The proposal names one baseline per aspect of the system [60]. All of them are implemented in the repository and "
      "run on the same split files and with the same metric code as the proposed model, so that every comparison is made "
      "on the same patients. Table 1 gives the state of each.")
doc.table(["Aspect", "Baseline", "Implementation", "Verification of correctness", "Result on real data"], [
    ["Precision", "Same network in FP32 (teacher)", "teachers phase", "End-to-end test of all phases; teacher and student "
     "share code", "Text: Bio_ClinicalBERT 0.458 macro-F1 (clean cohort). Audio: DASS-Small teacher 0.672 (190 patients). Radiograph: FP32 "
     "teacher 0.464 (16 Dec, one seed)"],
    ["Precision", "INT8 post-training quantization of the teacher", "baselines/ptq.py", "INT8 round-trip test; runs in the "
     "end-to-end test", "Text: 0.439 macro-F1 (teacher at INT8, clean cohort). Audio (INT8 student): 0.621 at 1.75 MB. "
     "Radiograph: not run"],
    ["Audio", "Log-Mel ResNet-18 [45]; published AST / Patch-Mix [7], [8]", "baselines/logmel.py", "Runs in the "
     "end-to-end test", "Log-Mel ResNet-18 not run; pretrained OPERA-CE CNN [50] in the audio pipeline: 0.470 macro-F1 "
     "(190 patients); literature: ICBHI score 62.37 % (Patch-Mix, official split)"],
    ["Audio", "FP32 log-Mel Mamba student of the audio pipeline, distilled from Audio DASS", "Furqan_Basra/project_fyp/audio_pipeline", "Patient-"
     "grouped 5-fold cross-validation by the audio pipeline", "Macro-F1 0.657, accuracy 75.3 %, AUROC 0.849 "
     "(FP32 student, 190 patients, 3 classes)"],
    ["Radiograph", "ResNet-18 and DenseNet-121, ImageNet start [45], [14]", "baselines/cnn.py", "Runs in the image-only "
     "end-to-end test", "Not run yet"],
    ["Clinical data", "Fine-tuned Bio_ClinicalBERT [19]", "text teacher", "Selected by validation macro-F1 in a sweep",
     "0.458 macro-F1, AUROC 0.771 (clean cohort)"],
    ["Clinical data", "Gradient-boosted trees on the same fields [46]", "baselines/tabular.py", "Runs in the end-to-end "
     "test", "0.448 macro-F1 (clean cohort, same split), level with the ternary student"],
    ["Fusion", "Zero-imputation concatenation; probability averaging; product of experts", "baselines/fusion.py, "
     "evaluation", "Product-of-experts test with known answers; concatenation in the end-to-end test", "Pending trained "
     "branches (TC-E04)"],
], widths=[2.0, 3.6, 3.0, 3.8, 3.6], caption="Baselines and their verification", size=8)
doc.h2("2.2 How Correctness Was Verified")
doc.bullets([
    "**Shared metric code:** accuracy, macro-F1, sensitivity, specificity, AUROC and ECE are checked against hand-computed "
    "values and against scikit-learn (test_metrics_against_hand_computed_values, test_metrics_match_scikit_learn).",
    "**Shared splits:** baselines read the split files written by the main workflow, and tests confirm that no patient "
    "appears in two splits and that extra training data never changes validation or test.",
    "**End-to-end execution:** test_all_phases_end_to_end trains every phase and every baseline on miniature datasets and "
    "checks that each produces its report; the radiograph baselines also run in the image-only test.",
    "**Plausibility on real data:** the FP32 text teacher reaches the same macro-F1 range as gradient-boosted trees on the "
    "same fields. A teacher far below the trees would point to a bug; agreement shows the teacher pipeline is sound and "
    "that the limit is the information in a triage record.",
    "**Independent implementation:** the audio FP32 baseline comes from a separate code base (the audio pipeline), which "
    "gives an independent reference for the ternary audio branch on the same datasets.",
])
doc.h2("2.3 Results to Date")
doc.p("The table below gives one line per branch. The complete result tables (cohorts, seeds, folds, intervals, "
      "calibration and the earlier development runs) are kept in one place only, Test Plan Sections 6.2 and 6.3, so "
      "that each number is reported once.")
_tb, _ab, _ib = EDGE["branches"]["text"], EDGE["branches"]["audio"], EDGE["branches"]["image"]
doc.table(["Branch (owner)", "Model and data", "Headline result", "Size on disk", "Against the requirements",
           "Full tables"], [
    ["Triage record (Ahmed)", "Six-layer ternary student distilled from Bio_ClinicalBERT; NHAMCS clean cohort, "
     "1,416 test visits", "Macro-F1 0.447 against 0.458 for the teacher; pneumonia found in 58 of 128 visits against 67",
     f"{_tb['measured_packed_file_mb']:.2f} MB", "NFR-03 met (1.1-point drop); NFR-04 not yet met (D-07)",
     "Test Plan 6.3"],
    ["Lung sound (Furqan)", "1.58-bit Mamba student distilled from Audio DASS-Small; 190 patients in five "
     "patient-grouped folds", "Macro-F1 0.678 against 0.672 for the teacher; pneumonia found in 9 of 17 patients",
     f"{_ab['measured_packed_file_mb']:.3f} MB (teacher 112.7 MB)", "NFR-03 and NFR-04 met; the pneumonia figure "
     "rests on 17 patients", "Test Plan 6.3"],
    ["Chest X-ray (Hassaan)", "Ternary ViT student distilled from an FP32 teacher pre-trained on ChestX-ray14; "
     "26,650 test images from ChestX-ray14, Kermany and TBX11K; one seed (16 Dec)",
     "Macro-F1 0.482 against 0.464 for the teacher; pneumonia 75.1 % against 75.9 %, but 6 of 285 on adult images",
     "1.25 MB (packed file)", "NFR-03 and NFR-04 met on one seed; dataset shortcut remains (D-11)", "Test Plan 6.3"],
    ["All three on the edge device", "Each member's own pipeline in deployment form on a team laptop (TC-P05)",
     f"{EDGE_SYSTEM_MS:.0f} ms for one patient with all three inputs",
     f"{EDGE['system']['packed_mb_three_branches']:.2f} MB in total", "Within the 500 ms target", "Test Plan 6.2"],
], widths=[2.6, 3.6, 3.6, 2.2, 2.6, 1.4], caption="Results at a glance", size=8)
doc.p("The ternary student gives up 1.1 macro-F1 points against its teacher, well inside the five-point "
      "limit of NFR-03, but it finds nine fewer pneumonia visits, which breaks the three-point limit of NFR-04 (D-07). "
      "A paired McNemar test does not find this gap significant (p = 0.078), the two models are level on validation, "
      "and giving pneumonia more weight in the loss raises its recall above the teacher's while macro-F1 stays inside "
      "the limit. The clean-cohort run of 14 October was repeated on 13 December with identical numbers.", bold_lead="Text.")
doc.p("Five folds over 190 patients, with no patient in two folds, show that the 1.58-bit student (93.7 % of its "
      "1.21 M weights ternary, packed at two bits per weight) loses nothing against the FP32 teacher: each model gets "
      "15 patients right that the other misses (McNemar p = 1.00). With only 17 pneumonia patients that class is "
      "treated as exploratory. This student is built on a 64-band log-Mel input and, since 16 December, runs in the "
      "integrated engine through Furqan's own pipeline (Section 4.2, TC-S06).", bold_lead="Audio.")
doc.p("On 16 December the branch was retrained in three stages: an encoder pre-trained on ChestX-ray14, an FP32 "
      "four-class teacher, and a ternary student distilled from it. On one seed the student is 1.8 macro-F1 points above "
      "the teacher, which one seed cannot show to be real. Split by source, it still recognises pneumonia on children's "
      "images but almost never on adults', so the dataset shortcut remains (D-11); a run trained on ChestX-ray14 only, "
      "with Kermany as an external test, is the next step.", bold_lead="Chest X-ray.")
doc.h1("3. Initial Module Implementation")
doc.p("The module IDs M0 to M5 below are those of proposal Table 5. They are separate from the milestone IDs M1 to M7 of "
      "proposal Table 8, which Section 6.1 uses.")
doc.table(["Module (proposal Table 5)", "Implemented", "Automated tests", "Trained on real data", "Owner"], [
    ["M0 Data and label ontology", "Readers for ICBHI, KAUH, ChestX-ray14, Kermany, NHAMCS, MIMIC-IV-ED and the audio "
     "chunks; ontology; patient-level splits; cross-validation folds", str(count("test_data", "test_ontology_and_splits",
     "test_nhamcs")), "Used by every run", "All (each for their modality)"],
    ["M1 Audio encoder", "Log-Mel Mamba pipeline: Audio DASS teacher, FP32, INT8 and 1.58-bit students, 5-fold CV, "
     "ablations (audio pipeline); SincNet reference encoder, chunk adapter, cross-validation and shortcut controls "
     "(integration package)", str(count("test_ssm", "test_audio_branch")),
     "FP32: yes. Ternary: yes (0.678 macro-F1, 0.438 MB)", "Furqan Ahmad Basra"],
    ["M2 Radiograph encoder", "Six-step image pipeline with ternary ViT, manifest builder and tests (image pipeline); "
     "ternary ViT with ImageNet start and ChestX-ray14 pre-training (integration package)", str(count("test_image_branch")),
     "First model from scratch (12 Dec); re-evaluation pending (D-10)", "Malik Muhammad Hassaan"],
    ["M3 Clinical text encoder", "Cohort built from NHAMCS; 16-token encoder of the triage form; fine-tuned "
     "Bio_ClinicalBERT teacher; distilled ternary student; hyper-parameter sweep; answer-or-refer on confidence", str(count("test_tokenizer")), "Yes", "Ahmed Ibrahim"],
    ["M4 Integration and fusion", "Projectors, prototypes, reliability heads, temperature scaling, set fusion, conflict "
     "warning, fusion baselines", str(count("test_fusion_and_system", "test_losses_and_metrics")), "Pending three branches",
     "All"],
    ["M5 Application and evaluation", "Engine, command line, local interface, model package, reports, MVS assembly tool",
     str(count("test_export_and_size", "test_system_requirements", "test_selective", "test_reporting")),
     "Runs with random and partly trained weights", "All"],
], widths=[3.2, 6.2, 1.8, 2.6, 2.2], caption="Initial modules", size=8)
doc.p(f"Shared infrastructure (quantization, encoders, training loop, end-to-end pipeline) is covered by a further "
      f"{count('test_quantization', 'test_encoders', 'test_training', 'test_pipeline')} tests. In total {N_TESTS} automated "
      f"tests pass in {SUITE_SECONDS:.0f} seconds.")

# ================================================================ 4
doc.h1("4. Minimum Viable Solution")
doc.h2("4.1 Definition")
doc.p("In the proposal, the MVS is a set of three quantized encoders whose separate diagnoses are averaged, all "
      "running offline behind a local interface. The core use case is FR-01 with FR-12 and FR-13: a health worker gives any "
      "combination of a recording, a radiograph and a triage record and receives the result report on the laptop, without "
      "a network.")
doc.h2("4.2 What Works Today")
doc.bullets([
    "The complete inference path runs end to end for all seven input combinations, from files to the result report, on a "
    "CPU (TC-F01, TC-F12, TC-F14). This is shown with real input formats (WAV, PNG, JPEG and typed vital signs), not with "
    "hard-coded outputs.",
    "The riskiest technical component, a ternary encoder that keeps the accuracy of its FP32 teacher, works for two "
    "branches: the 1.58-bit audio student is level with its 112.7 MB teacher on 190 patients (0.678 vs 0.672, McNemar "
    "p = 1.00) at 0.438 MB, and the ternary text student is within 1.1 macro-F1 points of Bio_ClinicalBERT.",
    "The trained text student runs in the browser demonstration (pipeline_explorer), checked against PyTorch.",
    "The local interface (FR-13) was started from an exported package holding the trained text student and driven "
    "through all seven input combinations and an empty request on 14 December 2026 (TC-S01, 8 of 8 cases passed; "
    "screenshots in SDS Section 6.4).",
    "The radiograph branch runs end to end with its first trained model; a teacher-student run followed on 16 December "
    "(Section 2.3).",
    "The members' own pipelines run inside the engine (16 December 2026): MemberPipelineEngine passes the recording "
    "to Furqan's audio predictor and the radiograph to Hassaan's six-step pipeline, both unchanged, maps their classes "
    "into the engine order, averages the available branches with the text branch and applies the referral rules. "
    "TC-S06 (14 automated tests) checks that each branch output equals the member's own output and that the result "
    "is their average. Furqan's trained 0.438 MB audio file is in the repository since 16 December and runs in the "
    "engine, and Hassaan's trained ternary radiograph student is in the repository and runs in the engine since 17 "
    "December, so all three branches run with trained models. A probe with noise found that the audio model answers some non-lung sounds (D-18).",
    "The MVS assembly tool (tools/build_mvs_package.py) joins three separately trained student checkpoints into one "
    "package with equal fusion weights, i.e. averaging, and is covered by an automated test.",
    "Size, latency and memory meet their targets with the deployment configuration (Section 5).",
])
doc.p("One diagnosis through the engine, step by step (TC-S06, run on 17 December 2026 with the three trained models). The engine was started from the "
      "command line with --members and given all three inputs. The triage record was typed: a 67-year-old man, "
      "respiratory rate 26, SpO2 91 %, temperature 38.4 \u00b0C, heart rate 108, systolic pressure 132, complaint "
      "\"cough and shortness of breath\". The recording (20 s) and the radiograph (1024 x 1024) are synthetic files, so "
      "this example shows how the engine joins the branches and decides, not how accurate it is; the radiograph branch "
      "is synthetic, while all three models are the trained ones. Table 4 gives the report the engine returned (file "
      "g2_documents/evidence/tc_s06/result.json).", bold_lead="Worked example. ")
doc.table(["Step", "Normal", "Pneumonia", "COPD", "Other", "What happened"], [
    ["Input check", "", "", "", "", "All three inputs rated good: recording 20 s, no clipping or silence; radiograph "
     "1024 x 1024; 7 of 7 triage fields present"],
    ["Audio branch (trained, Furqan)", "0.78", "0.01", "0.21", "0.00", "Reads the synthetic sound as normal"],
    ["Radiograph branch (trained, Hassaan)", "0.11", "0.29", "0.53", "0.08", "Reads the synthetic image as COPD"],
    ["Text branch (trained student)", "0.05", "0.66", "0.20", "0.09", "Fever, fast breathing and low SpO2 point "
     "to pneumonia"],
    ["Average (weights 1/3 each)", "0.31", "0.32", "0.31", "0.06", "Top class pneumonia, but far below 0.50"],
    ["Decision", "", "", "", "", "Refer: \"after averaging the inputs no class reaches 0.50 (top: pneumonia 0.32)\"; "
     "255 ms on the laptop CPU"],
], widths=[3.6, 1.3, 1.6, 1.2, 1.2, 7.1], caption="One diagnosis through the engine (TC-S06 evidence)", size=8.5)
doc.p("The example shows the behaviour the design asks for when the inputs disagree: the text branch points to "
      "pneumonia, the audio branch to normal and the radiograph branch to COPD, no class is clear after averaging, and the engine refers the "
      "case instead of giving a weak answer (FR-21). With learned fusion in Semester 8 the weights will follow the "
      "reliability of each input instead of being equal; with a real patient's recording and radiograph the rows "
      "will carry real evidence. The same command is used for the live demonstration (Section 4.3, step 3).")
doc.h2("4.3 Steps to the Live Demonstration")
doc.table(["Step", "Action", "Owner", "Evidence produced"], [
    ["1", "Trained files in the repository: audio (best_ternary_1_58bit_audio_encoder_packed.pt, 0.438 MB, 16 Dec) "
     "and radiograph (Malik_Hassaan/image_pipeline/trained/student_s0_best.pt, 17 Dec). Done", "Furqan, Hassaan",
     "Both files run in the engine (TC-S06)"],
    ["2", "python tools/build_demo_package.py <text student> text.pt (trained text branch)", "Ahmed",
     "Package with reload check"],
    ["3", "pip install gradio; python -m ternary_diagnostic app --members --audio-checkpoint <audio file> "
     "--image-checkpoint <image file> --package text.pt", "All", "Local interface on 127.0.0.1 with the three "
     "trained branches"],
    ["4", "Later, one package: tools/build_mvs_package.py once the branches are retrained in the engine format",
     "All", "Single-file package"],
    ["5", "Demonstrate all seven combinations, a conflict case, an empty request and the timing with Wi-Fi off",
     "All", "TC-S01, TC-S02, TC-P02 with trained weights"],
], widths=[1.2, 7.8, 3.0, 4.0], caption="Steps to the MVS demonstration", size=8.5)
doc.h2("4.4 Remaining Technical Risks and Tested Fallbacks")
doc.table(["Risk", "Fallback", "Fallback tested by"], [
    ["Ternary audio state-space student loses accuracy", "INT8 step-size/B/C projections; original Mamba scan; FP32 "
     "(quantization off)", "test_int8_side_projection_option, test_bidirectional_layer_sees_both_directions[mamba], "
     "test_quantization_can_be_switched_off"],
    ["Learned fusion not ready in time", "Averaging of branch outputs (the MVS definition)",
     "test_mvs_package_averages_three_trained_branches"],
    ["Members' models cannot be converted into one engine package in time", "Run their pipelines unchanged inside the "
     "engine (MemberPipelineEngine, --members)", "test_all_three_member_pipelines_run_end_to_end and the other TC-S06 "
     "tests"],
    ["Latency above 500 ms", "Window cap (2, or 1 on slow laptops)", "test_window_cap_is_evenly_spaced; TC-P02"],
    ["Ternary model below target", "INT8 post-training quantization of the teacher", "INT8 tests; end-to-end baseline run"],
    ["Dataset shortcut in audio", "Leave-one-dataset-out as headline; adversarial head",
     "test_audio_cross_validation_end_to_end, test_adversarial_head_trains_and_is_not_deployed"],
], widths=[4.4, 5.4, 6.2], caption="Remaining risks and their tested fallbacks", size=8)

# ================================================================ 5
doc.h1("5. Measured System Properties")
doc.p(f"The edge device the system targets is an ordinary team laptop ({EDGE_DEVICE}). On {EDGE['date'][:10]} each "
      "member's own pipeline, with its own preprocessing and in deployment form, was timed there in fresh processes "
      f"(Test Plan TC-P05). A patient with a 20-second recording, a radiograph and a triage record needs "
      f"{EDGE_SYSTEM_MS:.0f} ms in total, every five-second chunk of the recording included. Stored at 1.58 bits, the "
      f"three branches occupy {EDGE['system']['packed_mb_three_branches']:.2f} MB, against "
      f"{EDGE['system']['fp32_mb_three_branches']:.1f} MB at full precision. The largest process peaks at "
      f"{max(v['process_peak_mb'] for v in EDGE['branches'].values()):.0f} MB, and {EDGE_BASELINE_MB:.0f} MB of that is "
      "Python and PyTorch before any model loads. Ternary weights therefore pay off in size and memory now; faster "
      "inference needs a dedicated ternary kernel, planned for Semester 8. Per-branch timings, memory and the earlier "
      "4 December measurement of the integration package are tabulated in Test Plan Section 6.2.",
      bold_lead="Members' pipelines on the edge device.")
doc.figure("pipe_edge_budget.png", "Edge budget of the three branch pipelines on the team laptop", 16.0)

# ================================================================ 6
doc.h1("6. Project Execution")
doc.h2("6.1 Planned and Completed Milestones")
doc.table(["Milestone (proposal Table 8)", "Planned", "State on 16 Dec 2026", "Evidence"], [
    ["M1 Proposal, dataset access, label ontology", "Sem 7, Weeks 1-4", "Done", "Proposal defended; ontology module and "
     "tests"],
    ["M2 FP32 teachers and baselines; ternary encoders", "Sem 7, Weeks 5-12", "Text done (reproduced 13 Dec); audio teacher, FP32, "
     "INT8 and ternary done (9 Dec); radiograph teacher and ternary student (16 Dec, one seed)", "runs_clean_2026_12_13/, "
     "runs_pneumonia_2026_12_13/, audio pipeline outputs, image results; tests"],
    ["M3 MVS; SRS, SDS, test plan; repository", "Sem 7, Weeks 13-17", "Documents done; repository on GitHub; interface "
     "tested with the trained text package (14 Dec); the members' pipelines run in the engine (16 Dec, TC-S06); "
     "trained audio file (16 Dec) and trained radiograph student (17 Dec) in the repository and running", "This document set; commits; MVS tool"],
    ["M4 Alignment, reliability heads, fusion", "Sem 8, Weeks 1-8", "Implemented and tested; training pending", "Tests"],
    ["M5 Evaluation, CPU benchmarking, application", "Sem 8, Weeks 9-11", "Benchmark and interface implemented", "Section 5; "
     "Test Plan 6.2"],
    ["M6 Industrial evaluation", "Sem 8, Week 12", "Not started", "-"],
    ["M7 Final report and reproducibility guide", "Sem 8, Weeks 13-16", "Notebooks and READMEs started", "Repository"],
], widths=[4.6, 2.6, 5.2, 3.6], caption="Planned and completed milestones", size=8.5)
doc.h2("6.2 Individual Contributions")
doc.table(["Member", "Branch / folder", "Version-control evidence", "Main contributions"], [
    ["Furqan Ahmad Basra", "Furqan_Basra/ (from branch main)", "58 commits, 4 Oct to 16 Dec 2026", "Audio "
     "preprocessing for ICBHI, KAUH and BRACETS at 4 kHz; SincNet, transformer and OPERA-CE comparisons; Audio DASS teacher; "
     "log-Mel Mamba student with distillation; INT8 and 1.58-bit students (0.438 MB); front-end ablations; audio "
     "documentation and data-access requests; audio data dashboard"],
    ["Malik Muhammad Hassaan", "Malik_Hassaan/image_pipeline; branch image-pipeline", "12 commits, 29 Nov to 17 Dec "
     "2026 (the last 2 on branch image-pipeline)", "Six-step radiograph pipeline (input, quality check, CLAHE preprocessing, ternary ViT, decision rule, "
     "output); manifest builder with patient-level splits for ChestX-ray14, Kermany and TBX11K; GPU training with class "
     "weights; first trained model; validation threshold tuning; evaluation; ChestX-ray14 pre-training, FP32 teacher and distilled "
     "ternary student with a packed 1.25 MB file (16 Dec); tests"],
    ["Ahmed Ibrahim", "Ahmed-ibrahim; Ahmed_Ibrahim/", "104 commits, 24 Nov to 17 Dec 2026 (earlier work, September to "
     "November, was kept outside version control until 24 November)", "Text branch end to end (NHAMCS cohort, tokenizer, "
     "teacher, ternary student, sweep, pneumonia experiments); integration package (quantization, fusion, export, engine, evaluation); Colab "
     "notebooks; Mid Defense documents"],
], widths=[3.0, 3.6, 3.8, 5.6], caption="Individual contributions", size=8)
doc.p("Every member can run the whole system from the repository and the notebooks. The branch interface contract in "
      "SDS Section 6.1 and the class-order adapter (FR-18) are the points where the members' pipelines meet; agreeing on "
      "them is item TBD-5 of the SRS.")
doc.h2("6.3 Re-planning and Coordination")
doc.p("The plan changed several times after the Proposal Defense. SRS Appendix C dates every change; the six that "
      "moved the schedule most are summarised below.")
doc.table(["Date", "Decision", "Why it was needed"], [
    ["2026-10-06", "Text branch moved from MIMIC-IV-ED to the public CDC NHAMCS survey",
     "No credentialed MIMIC access; NHAMCS offers the same triage fields openly"],
    ["2026-10-09", "Survey years 2016-2017 used for training only", "More training visits while validation and test "
     "visits stay fixed"],
    ["2026-10-14", "Token vocabulary grown from 32 to 50 with narrower vital-sign bands", "Tree experiments lost 3 to 4 "
     "macro-F1 points with the coarse bands"],
    ["2026-10-14", "Cohort limited to visits with a respiratory complaint; COVID-19 never counted as normal",
     "Closes a label shortcut in the first cohort"],
    ["2026-11-26", "X-ray teacher to start from ImageNet DeiT-Tiny and ChestX-ray14 pre-training", "A small ViT "
     "trained from scratch is weak, as the proposal already noted"],
    ["2026-12-01", "Audio: one 100-2000 Hz band, patient-balanced sampling, patient-level folds and "
     "leave-one-dataset-out testing", "One recording device dominates ICBHI, and the earlier test set held only 24 "
     "patients"],
], widths=[2.0, 7.2, 6.8], caption="Main re-planning decisions", size=8)
doc.bullets([
    "**Progress tracking:** milestones are tracked in this report, in the monthly progress reports and in "
    "Mid_Defense/4_Supporting/PROJECT_TRACKER.md, which lists every open item (defects, TBD items, checkpoints) with "
    "an owner, a due date and its requirement or defect IDs. The tracker is under version control, so its history "
    "shows how the plan moved; it is to be mirrored as GitHub issues and milestones. Work is versioned on GitHub in "
    "one branch per member.",
    "**Coordination:** the members' pipelines meet at two agreed points, the interface contract (SDS Section 6.1) and "
    "the class order (FR-18), which the member engine now uses in code (TC-S06). Changes to another member's folder "
    "have so far been made directly, without a review step; from 16 December they go through pull requests "
    "reviewed by the folder's owner.",
    "**Contingencies:** Colab session limits (results saved to Drive after every phase), unavailable credentialed data "
    "(open NHAMCS used), too few pneumonia recordings (exact intervals, data requests drafted), slow fusion training "
    "(averaging as the MVS fusion).",
])

# ================================================================ 7
doc.h1("7. Repository and Reproducibility")
doc.table(["Item", "Location"], [
    ["Repository", "github.com/furqanahmadbasra/fyp_edge_ai"],
    ["Branches", "integration/mid-defense: every member's work in their own folder (Ahmed_Ibrahim/, Furqan_Basra/, "
     "Malik_Hassaan/), merged on 13 Dec 2026 with the history of main (audio) and image-pipeline (radiograph) kept"],
    ["Integration package", "Ahmed_Ibrahim/implementation (ternary_diagnostic, configs, tools, tests, colab)"],
    ["Reproduce", "pip install -r requirements.txt; python -m pytest; then the three notebooks in colab/"],
    ["Documents", "Ahmed_Ibrahim/g2_documents (built from build/ by scripts, so numbers come from the test and run reports)"],
], widths=[3.6, 12.4], caption="Repository", size=9)

doc.ai_disclosure("Appendix A:")

used = cite_only_used(doc.d, REFS)
doc.h1("References")
doc.references(used)
print(doc.save("Ternary_Diagnostic_Baseline_MVS_Report_v1.4.docx"))
