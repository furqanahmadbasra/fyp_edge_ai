"""Baseline verification, initial modules, minimum viable solution and project execution report."""

from __future__ import annotations

from docgen import Doc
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
     "258 automated tests; audio results of 13-15 Dec (calibration, referral gate); edge footprint of the members' "
     "pipelines on the team laptop (Section 5).", "1.4"],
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
     "share code", "Text: Bio_ClinicalBERT 0.458 macro-F1 (clean cohort). Audio: DASS-Small teacher 0.672 (190 patients). Radiograph: no "
     "FP32 teacher yet (first model trained from scratch)"],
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
doc.table(["Cohort", "Model", "Macro-F1", "Accuracy", "AUROC", "Pneumonia recall"], TEXT_RESULTS,
          widths=[4.6, 4.4, 1.7, 1.8, 1.6, 1.9], caption="Text branch: FP32 teacher and ternary student (NHAMCS test split)",
          size=8.5)
doc.p("On the clean cohort the ternary student loses 1.1 macro-F1 points against its FP32 teacher, within the 5-point "
      "target of NFR-03. Its pneumonia recall is 7.0 points lower on test (58 vs 67 of 128), outside the 3-point target of "
      "NFR-04 (defect D-07). The 13 December experiments (Table 3) show that the gap is not significant (paired McNemar "
      "p = 0.078), that the student is level with the teacher on validation, and that weighting pneumonia in the label "
      "loss lifts recall above the teacher's within the macro-F1 limit. The clean-cohort figures were first measured on 14 October 2026 and "
      "reproduced exactly by the text notebook on 13 December 2026 (14,127 visits; report files in "
      "Ahmed_Ibrahim/runs_clean_2026_12_13/).")
doc.table(["Text model (test, 1,416 visits)", "Macro-F1", "F1 drop", "Pneumonia caught", "Pneumonia precision"],
          TEXT_PNEUMONIA, widths=[5.4, 2.4, 1.8, 3.6, 2.8], caption="Text branch: pneumonia recall experiments "
          "(Ahmed_Ibrahim/runs_pneumonia_2026_12_13)", size=8.5)
doc.table(["Run (FP32, 3 classes)", "Macro-F1", "Accuracy", "AUROC", "Macro-F1, validated threshold"], AUDIO_FP32,
          widths=[6.4, 2.2, 2.2, 2.2, 3.0], caption="Audio FP32 development runs of the audio pipeline (pooled out-of-fold)",
          size=9)
doc.p("These earlier development runs (29 November to 4 December; up to 193 patients, against 190 in the final runs below) "
      "chose the architecture; the 3-fold runs cover fewer patients and the transformer variant is a different network.")
doc.table(["Audio model (5-fold, 190 patients)", "Disk (MB)", "CPU ms per 5 s", "Accuracy", "Macro-F1", "AUROC",
           "Pneumonia sens."], AUDIO_COMPRESSION, widths=[5.6, 1.6, 1.8, 1.7, 1.7, 1.5, 2.1],
          caption="Audio branch: teacher, FP32, INT8 and 1.58-bit ternary students (pooled out-of-fold, argmax)", size=8)
doc.p("These runs of the audio pipeline (7 and 9 December 2026) use the same five patient-grouped folds over 190 "
      "patients, checked for zero patient overlap. The 1.58-bit student, packed at 2 bits per weight (0.438 MB, 93.7 % of "
      "its 1.21 M parameters ternary), keeps the accuracy of its FP32 teacher and FP32 student, so NFR-03 and NFR-04 are "
      "met for audio; with 17 pneumonia patients the pneumonia figure is exploratory. CPU time is per 5-second window on "
      "a Colab CPU. This student reads a 64-bin log-Mel spectrogram, not the SincNet filters of the integration "
      "package's audio encoder, and it is not yet loaded into the integrated engine; that is the next audio step.")
doc.table(["Audio model (190 patients)", "Macro-F1 (95 % CI)", "Pneumonia (95 % CI)", "ECE"], AUDIO_STATS,
          widths=[5.6, 3.8, 3.8, 2.8], caption="Audio branch: intervals and calibration", size=9)
doc.p("Paired on the same 190 patients, the ternary student and the teacher each get 15 patients right that the other "
      "gets wrong (McNemar p = 1.00): no loss from 1.58-bit quantization, and no proven gain.")
doc.table(["Radiograph result (image pipeline, 12 Dec)", "Macro-F1", "Referral", "Per-class evidence"], IMAGE_RESULTS,
          widths=[6.6, 1.8, 1.8, 5.8], caption="Radiograph branch: first trained model", size=8.5)
doc.p("The radiograph branch runs end to end with a first ternary model trained from scratch. Its saved test summaries "
      "used placeholder thresholds and are being re-run (D-10); per dataset, pneumonia is recognised on children's images "
      "but not on adults' (D-11), which the pre-trained design of SDS Section 5.3.2 addresses.")

# ================================================================ 3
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
    ["M3 Clinical text encoder", "NHAMCS cohort, tokenizer, Bio_ClinicalBERT teacher, ternary student, sweep and "
     "selective prediction", str(count("test_tokenizer")), "Yes", "Ahmed Ibrahim"],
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
doc.p("The proposal defines the MVS as three quantized encoders, each giving its own diagnosis, combined by averaging and "
      "running offline in a local interface. The core use case is FR-01 with FR-12 and FR-13: a health worker gives any "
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
    "The radiograph branch runs end to end with a first trained model (Section 2.3).",
    "The MVS assembly tool (tools/build_mvs_package.py) joins three separately trained student checkpoints into one "
    "package with equal fusion weights, i.e. averaging, and is covered by an automated test.",
    "Size, latency and memory meet their targets with the deployment configuration (Section 5).",
])
doc.h2("4.3 Steps to the Live Demonstration")
doc.table(["Step", "Action", "Owner", "Evidence produced"], [
    ["1", "Run the text, radiograph and audio Colab notebooks (trial mode first, then full)", "Ahmed, Hassaan, Furqan",
     "Reports with intervals; student checkpoints on Drive"],
    ["2", "Download the three student checkpoints", "All", "text, image and audio student files"],
    ["3", "python tools/build_mvs_package.py --audio ... --image ... --text ... --out mvs.pt", "Ahmed",
     "Package with reload check"],
    ["4", "pip install gradio; python -m ternary_diagnostic app --package mvs.pt", "All", "Local interface on 127.0.0.1"],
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
    ["Latency above 500 ms", "Window cap (2, or 1 on slow laptops)", "test_window_cap_is_evenly_spaced; TC-P02"],
    ["Ternary model below target", "INT8 post-training quantization of the teacher", "INT8 tests; end-to-end baseline run"],
    ["Dataset shortcut in audio", "Leave-one-dataset-out as headline; adversarial head",
     "test_audio_cross_validation_end_to_end, test_adversarial_head_trains_and_is_not_deployed"],
], widths=[4.4, 5.4, 6.2], caption="Remaining risks and their tested fallbacks", size=8)

# ================================================================ 5
doc.h1("5. Measured System Properties")
doc.table(["Component", "Parameters", "Ternary share", "FP32 (MB)", "Deployed (MB)"], SIZE_ROWS,
          widths=[5.0, 2.8, 2.6, 2.6, 3.0], caption="Model size, deployment configuration", size=9)
doc.table(["Scenario (6 threads)", "Median (ms)", "95th percentile (ms)"], LATENCY_ROWS, widths=[10.0, 3.0, 3.0],
          caption="Latency", size=9)
doc.p("Peak memory of the inference process during a full diagnosis was 425 MB. These measurements were taken on 4 "
      "December 2026 with the integration package, whose audio and radiograph encoders are the untrained reference "
      "designs.")
doc.p(f"On {EDGE['date'][:10]} the members' own pipelines were measured on a team laptop, the edge device the system "
      f"targets ({EDGE_DEVICE}), each with its own preprocessing and in deployment form (Test Plan TC-P05). One patient "
      f"with all three inputs takes {EDGE_SYSTEM_MS:.0f} ms, every chunk of a 20 s recording included; the three "
      f"1.58-bit branches take {EDGE['system']['packed_mb_three_branches']:.2f} MB against "
      f"{EDGE['system']['fp32_mb_three_branches']:.1f} MB in FP32; the highest process peak is "
      f"{max(v['process_peak_mb'] for v in EDGE['branches'].values()):.0f} MB, of which {EDGE_BASELINE_MB:.0f} MB is "
      "Python and PyTorch. The 1.58-bit weights save size and memory today; a speed-up needs a ternary kernel "
      "(Semester 8).", bold_lead="Members' pipelines on the edge device.")
doc.table(EDGE_HEADERS, EDGE_ROWS, widths=[3.4, 1.9, 1.4, 1.4, 1.9, 2.2, 2.2, 1.6],
          caption="Edge footprint of the members' pipelines on the team laptop (TC-P05)", size=7.5)
doc.figure("pipe_edge_budget.png", "Edge budget of the three branch pipelines on the team laptop", 16.0)

# ================================================================ 6
doc.h1("6. Project Execution")
doc.h2("6.1 Planned and Completed Milestones")
doc.table(["Milestone (proposal Table 8)", "Planned", "State on 13 Dec 2026", "Evidence"], [
    ["M1 Proposal, dataset access, label ontology", "Sem 7, Weeks 1-4", "Done", "Proposal defended; ontology module and "
     "tests"],
    ["M2 FP32 teachers and baselines; ternary encoders", "Sem 7, Weeks 5-12", "Text done (reproduced 13 Dec); audio teacher, FP32, "
     "INT8 and ternary done (9 Dec); radiograph first model (12 Dec), FP32 teacher pending", "runs_clean_2026_12_13/, "
     "runs_pneumonia_2026_12_13/, audio pipeline outputs, image results; tests"],
    ["M3 MVS; SRS, SDS, test plan; repository", "Sem 7, Weeks 13-17", "Documents done; repository on GitHub; interface "
     "tested with the trained text package (14 Dec); one package with all three trained branches waits for the "
     "adapters that load the audio (C12) and radiograph (C13) models into the engine", "This document set; commits; MVS tool"],
    ["M4 Alignment, reliability heads, fusion", "Sem 8, Weeks 1-8", "Implemented and tested; training pending", "Tests"],
    ["M5 Evaluation, CPU benchmarking, application", "Sem 8, Weeks 9-11", "Benchmark and interface implemented", "Tables "
     "11-12"],
    ["M6 Industrial evaluation", "Sem 8, Week 12", "Not started", "-"],
    ["M7 Final report and reproducibility guide", "Sem 8, Weeks 13-16", "Notebooks and READMEs started", "Repository"],
], widths=[4.6, 2.6, 5.2, 3.6], caption="Planned and completed milestones", size=8.5)
doc.h2("6.2 Individual Contributions")
doc.table(["Member", "Branch / folder", "Version-control evidence", "Main contributions"], [
    ["Furqan Ahmad Basra", "Furqan_Basra/ (from branch main)", "44 commits, 4 Oct to 13 Dec 2026", "Audio "
     "preprocessing for ICBHI, KAUH and BRACETS at 4 kHz; SincNet, transformer and OPERA-CE comparisons; Audio DASS teacher; "
     "log-Mel Mamba student with distillation; INT8 and 1.58-bit students (0.438 MB); front-end ablations; audio "
     "documentation and data-access requests; audio data dashboard"],
    ["Malik Muhammad Hassaan", "Malik_Hassaan/image_pipeline (from branch image-pipeline)", "4 commits, 29 Nov to 12 Dec "
     "2026", "Six-step radiograph pipeline (input, quality check, CLAHE preprocessing, ternary ViT, decision rule, "
     "output); manifest builder with patient-level splits for ChestX-ray14, Kermany and TBX11K; GPU training with class "
     "weights; first trained model; validation threshold tuning; evaluation; tests"],
    ["Ahmed Ibrahim", "Ahmed-ibrahim; Ahmed_Ibrahim/", "54 commits, 24 Nov to 13 Dec 2026 (earlier work, September to "
     "November, was kept outside version control until 24 November)", "Text branch end to end (NHAMCS cohort, tokenizer, "
     "teacher, ternary student, sweep, pneumonia experiments); integration package (quantization, fusion, export, engine, evaluation); Colab "
     "notebooks; Mid Defense documents"],
], widths=[3.0, 3.6, 3.8, 5.6], caption="Individual contributions", size=8)
doc.p("Every member can run the whole system from the repository and the notebooks. The branch interface contract in "
      "SDS Section 6.1 and the class-order adapter (FR-18) are the points where the members' pipelines meet; agreeing on "
      "them is item TBD-5 of the SRS.")
doc.h2("6.3 Re-planning and Coordination")
doc.p("The plan was revised several times since the Proposal Defense; every change is dated in SRS Appendix C. Table 16 "
      "lists the main ones and what they cost.")
doc.table(["Date", "Change", "Reason"], [[c[0], c[1], c[2]] for c in CHANGES[:6]], widths=[2.0, 7.6, 6.4],
          caption="Main re-planning decisions", size=8)
doc.bullets([
    "**Progress tracking:** milestones are tracked in this report and in the monthly progress reports; work is versioned "
    "on GitHub in one branch per member. Open defects (Test Plan Section 8) and TBD items (SRS Appendix B) are to be "
    "entered as GitHub issues so that every item has an owner and a date.",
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

def cite_only_used(document) -> list[str]:
    """Renumber citations in order of first use and keep only the references this report cites."""
    import re
    runs = [r for p in document.paragraphs for r in p.runs]
    runs += [r for t in document.tables for row in t.rows for c in row.cells for p in c.paragraphs for r in p.runs]
    order: list[int] = []
    for run in runs:
        for n in re.findall(r"\[(\d+)\]", run.text):
            if int(n) not in order:
                order.append(int(n))
    new = {old: i for i, old in enumerate(order, start=1)}
    for run in runs:
        if "[" in run.text:
            run.text = re.sub(r"\[(\d+)\]", lambda m: f"[{new[int(m.group(1))]}]", run.text)
    return [REFS[n - 1] for n in order]


used = cite_only_used(doc.d)
doc.h1("References")
doc.references(used)
print(doc.save("Ternary_Diagnostic_Baseline_MVS_Report_v1.4.docx"))
