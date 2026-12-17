"""Test Plan (structure after ISO/IEC/IEEE 29119-3), with executed results and traceability."""

from __future__ import annotations

import pipeline_figures
import tp_figures
from docgen import Doc, cite_only_used
from spec import (EDGE_IMAGE_NOTE, AUDIO_BASELINES, AUDIO_COMPRESSION, AUDIO_FP32, AUDIO_PAIRED, AUDIO_STATS, DEFECTS, IMAGE_HEADERS, IMAGE_RESULTS, TEXT_BASELINES, TEXT_PNEUMONIA, EDGE, EDGE_BASELINE_MB, EDGE_DEVICE, EDGE_HEADERS, EDGE_ROWS, EDGE_SYSTEM_MS, ENV, FR, LATENCY_ROWS, NFR, REFS, SIZE_ROWS, TEXT_RESULTS, by_file, load_tests,
                  suite_summary, tests_for)

tp_figures.v_model()
tests = load_tests()
summary = suite_summary()
N, T = int(summary["tests"]), float(summary["time"])
FAILED = int(summary["failures"]) + int(summary["errors"])

# Short procedure and expected result for the test case of each functional requirement.
PROC = {
    "FR-01": ("Run the system and the engine with each of the seven input combinations and with no input.",
              "A result for every non-empty combination; an error message for an empty request."),
    "FR-02": ("Feed signals at 4 kHz and 16 kHz, stereo and mono, longer and shorter than 5 s; check spectrum and windows.",
              "Mono 16 kHz, peak 0.95, more than 90 % of energy in 100-2000 Hz, correct window starts and counts."),
    "FR-03": ("Ask for 4 windows out of 10.", "Windows 0, 3, 6, 9 are selected; no cap keeps all."),
    "FR-04": ("Load 8-bit and 16-bit images of odd sizes; apply preprocessing and augmentation.",
              "224 x 224 output, aspect ratio kept, values normalised, quality features in [0, 1]."),
    "FR-05": ("Tokenise records with values on every band edge, Fahrenheit temperatures, implausible and missing values.",
              "Each value lands in the band of Table 8 of the proposal; implausible or missing values give no token."),
    "FR-06": ("Tokenise and serialise complaints that name diagnoses.", "Diagnosis words are absent from tokens and from "
              "the teacher's text."),
    "FR-07": ("Compute quality features on clipped and clean signals; check normal, short, silent and clipped recordings, "
              "normal, small, blank, over-exposed and colour images, and complete, child, non-respiratory and sparse records.",
              "Six values in [0, 1]; good inputs are good; each bad input is poor with the right reason; missing or "
              "implausible values are notes, not failures."),
    "FR-08": ("Run each encoder; compare the chunked scan with the step-by-step recurrence; load DeiT weights.",
              "256-D embeddings; 1,000 audio tokens per window; scan error below tolerance; causal; weights load exactly."),
    "FR-09": ("Fuse with random masks, permuted modality order and changed values of missing inputs.",
              "Weights are a softmax over available modalities only; order-invariant; missing inputs have no effect."),
    "FR-10": ("Fit a temperature to over-confident logits; train reliability losses with missing modalities.",
              "Temperature above 1 recovered; losses ignore unavailable modalities."),
    "FR-11": ("Present one, two and three confident branches that agree or disagree.",
              "Warning only when two or more confident branches disagree."),
    "FR-12": ("Diagnose with the engine and the command line; print the interface summary.", "All report fields "
              "present, including decision, reasons and input quality; probabilities and weights sum to 1; the decision "
              "comes first; packages saved before the change still load."),
    "FR-14": ("Run the diagnose command with files and with no input.", "JSON report printed; error for an empty request."),
    "FR-15": ("Pack, unpack, export and reload; compare integer and fake-quantized outputs.",
              "Exact round trip; probability difference below 0.05; training-only head absent."),
    "FR-16": ("Run every phase end to end on synthetic data; check trainer, warm-up, early stopping, schedule and losses.",
              "Every phase writes its checkpoint and report; losses decrease; switches happen once."),
    "FR-17": ("Split synthetic patients; scan subsets; build folds; reuse split files.",
              "No patient in two splits; same assignment from any subset; every patient tested once per repeat."),
    "FR-18": ("Map every source label of every dataset.", "Each maps to the class of Table 5 of the SDS; COPD and pneumonia "
              "never swapped by the chunk adapter."),
    "FR-19": ("Read miniature copies of every dataset format.", "Records, labels, patients and cycles parsed correctly; "
              "duplicates skipped; cohort policy applied."),
    "FR-20": ("Compare metrics with hand-computed values and scikit-learn; run intervals and a full cross-validation.",
              "Identical metrics; intervals contain the truth in controlled cases; pooled report complete."),
    "FR-21": ("Run selective prediction on synthetic data; diagnose with good and poor inputs, with a referral threshold "
              "in the package and with each rule switched off.", "Accuracy rises as coverage falls; thresholds come from "
              "validation only; a poor input or low confidence gives REFER with the reason; inputs are never dropped."),
    "FR-22": ("Run all baselines in the end-to-end test; check product-of-experts on known inputs.",
              "Every baseline reports; product-of-experts equals the single expert when one input is present."),
    "FR-23": ("Check gradient reversal, the adversarial head, patient weights and the cross-validation probe.",
              "Gradient sign flipped; head absent after export; equal class and patient weights; probe reported."),
    "FR-24": ("Mix waveforms, drop fields and modalities, build pseudo-sets.", "Label mass kept; complaint kept; at least "
              "one modality kept; sets class-consistent and reproducible."),
}
LEVEL = {"FR-01": "System", "FR-12": "System", "FR-14": "System", "FR-15": "Integration", "FR-16": "Integration",
         "FR-20": "Integration", "FR-22": "Integration", "FR-23": "Integration"}

doc = Doc("TP", "Test Plan")
doc.contents()
doc.revision_history([
    ["Team Ternary-Diagnostic", "2026-12-04", f"First test plan for the Mid Defense, with the results of the automated "
     "suite (227 tests) and of the performance measurements.", "1.0"],
    ["Team Ternary-Diagnostic", "2026-12-10", "Aligned with SRS 1.1 (constraint checks reference their test cases); list of tables corrected.", "1.1"],
    ["Team Ternary-Diagnostic", "2026-12-13", "Results of 9-13 December: clean text run reproduced, pneumonia experiments, "
     "audio intervals and paired tests, first radiograph run; defects D-10 to D-13; evaluation states updated.", "1.2"],
    ["Team Ternary-Diagnostic", "2026-12-14", "TC-S01 executed (interface, 8 of 8 cases; Section 6.4); defect D-14; "
     "FR-13 verified; Reviewed By table.", "1.3"],
    ["Team Ternary-Diagnostic", "2026-12-15", "Section 1.4 (what this plan is and how it meets the rubric); V-model, "
     "traceability heat map, results and status charts; input-quality and referral tests (258 tests); TC-S01 repeated; "
     "defects D-15 to D-17; TC-P05 edge footprint of the members' pipelines on the team laptop (Section 6.2). 16 Dec: "
     "TC-S06, the members' pipelines run end to end in the engine, repeated with Furqan's trained audio file "
     "(271 tests); defect D-18; superseded 16 kHz runs marked (Table 14); audio comparison models added; TC-E07 "
     "run for audio. 17 Dec: radiograph teacher-student results of 16 Dec (Table of TC-E03, verified against the results file); D-10 closed; D-11 evidence updated. 17 Dec (later): TC-S06 re-run with Hassaan's trained radiograph student (14 tests; 272 in total).", "1.4"],
])
doc.review_table()
doc.start_body()

# ================================================================ 1
doc.h1("1. Introduction")
doc.h2("1.1 Purpose")
doc.p("This plan defines how Ternary-Diagnostic is tested: the test levels, the test cases and their link to the "
      "requirements of the SRS version 1.4, the pass and fail criteria, the environment, and the results recorded so far. "
      "Its structure follows ISO/IEC/IEEE 29119-3 [58].")
doc.h2("1.2 Scope")
doc.p("In scope: every functional requirement (FR-01 to FR-24) and every non-functional requirement (NFR-01 to NFR-13). "
      "Out of scope: clinical validation on patients, usability studies with health workers in the field, and hardware "
      "certification; these need ethical approval and are outside an undergraduate project.")
doc.h2("1.3 Test Items")
doc.table(["Item", "Version", "Location"], [
    ["ternary_diagnostic package and tools", "Branch Ahmed-ibrahim, December 2026", "Ahmed_Ibrahim/implementation"],
    ["Automated test suite", f"{N} tests", "Ahmed_Ibrahim/implementation/tests"],
    ["Colab notebooks (text, radiograph, audio)", "December 2026", "Ahmed_Ibrahim/implementation/colab"],
    ["Model package", "Format version 1", "Produced by the export phase"],
], widths=[5.6, 4.6, 5.8], caption="Test items")
doc.h2("1.4 What This Document Is and Why It Is Needed")
doc.p("A test plan answers four questions before and while the system is built: what will be tested, how it will be "
      "tested, how a pass is decided, and what happened when the tests were run. It is the third document of the Mid "
      "Defense set: the SRS says what the system must do, the SDS says how it is built, and this plan shows that each "
      "requirement is checked. The FYDP-I Mid Defense notice lists 'Test Plan definitions' among the required "
      "deliverables, and the evaluation rubric grades 'Test Strategy and Traceability' separately (row 3).")
doc.figure("tp_v_model.png", "Where testing sits: each design level is verified by a test level", 15.5)
doc.table(["Rubric row 3 asks for", "Where it is in this plan"], [
    ["Test levels (unit, integration, system)", "Section 2.1 (test levels table and figure)"],
    ["Test cases for core functionality, each linked to a requirement ID", "Section 5.1 (TC-F01 to TC-F24)"],
    ["Test cases for non-functional requirements", "Section 5.2 (TC-S, TC-P) and 5.3 (TC-E)"],
    ["Tests already executed with results recorded", "Section 6 (automated suite, measurements, evaluation, TC-S01)"],
    ["Pass and fail criteria", "Section 3"],
    ["Requirement-to-test coverage matrix", "Section 7 and the traceability heat map"],
    ["Defects tracked and fixed", "Section 8 (defect log D-01 to D-18)"],
], widths=[7.5, 8.5], caption="How the plan covers the Test Strategy and Traceability rubric", size=9)

# ================================================================ 2
doc.h1("2. Test Strategy")
doc.h2("2.1 Test Levels")
doc.figure("fig_test_levels.png", "Test levels", 12.0)
doc.table(["Level", "What is tested", "How", "When"], [
    ["Unit", "Quantizers, encoders, tokenizer, label ontology, splits, metrics, losses", "pytest, synthetic inputs with "
     "known answers, comparison with reference implementations", "Every change"],
    ["Integration", "Training phases, fusion, export and reload, cross-validation", "pytest end-to-end runs on miniature "
     "datasets", "Every change"],
    ["System", "Engine, command line, offline and privacy behaviour, interface", "pytest system tests; manual "
     "demonstration of the interface", "Before each defense"],
    ["Performance", "Size, latency, memory", "Measurement scripts on the target-class laptop", "Before each defense"],
    ["Evaluation (acceptance)", "Accuracy, sensitivity, calibration, missing-input behaviour against targets and baselines",
     "Colab runs on real data with patient-level splits and intervals", "After each training round"],
], widths=[2.6, 5.0, 5.8, 2.6], caption="Test levels", size=9)
doc.h2("2.2 Test Design Techniques")
doc.bullets([
    "**Known-answer tests:** metrics are compared with hand-computed values and with scikit-learn; the chunked "
    "state-space scan is compared with a step-by-step recurrence.",
    "**Boundary values:** every vital-sign band edge of the tokenizer is tested on both sides.",
    "**Equivalence classes:** all seven input combinations; every source label of every dataset.",
    "**Metamorphic properties:** fusion must not change when modalities are reordered or when the values of a missing "
    "input change; the integer path must equal the fake-quantized path.",
    "**Leakage checks:** no patient may appear in two splits; adding training data must not change validation or test.",
    "**Statistical acceptance:** evaluation targets are judged with patient-level bootstrap intervals and exact binomial "
    "intervals [55]; a paired bootstrap gives met, not met or inconclusive for drops against the teacher.",
])
doc.h2("2.3 Tools")
doc.table(["Tool", "Use"], [
    ["pytest 8, JUnit XML report", "Automated unit, integration and system tests"],
    ["Python measurement scripts (time.perf_counter, psutil)", "Latency and memory"],
    ["Google Colab (T4) and the three notebooks", "Evaluation runs on real data"],
    ["tools/audio_cv.py, tools/image_report.py, tools/selective_report.py", "Evaluation reports with intervals"],
    ["Git and GitHub", "Version control; every test run refers to a commit"],
], widths=[7.0, 9.0], caption="Test tools")

# ================================================================ 3
doc.h1("3. Pass and Fail Criteria")
doc.bullets([
    "**Automated tests:** a test passes when all its assertions hold. The suite passes when no test fails, errors or is "
    "skipped.",
    "**Performance tests:** pass when the measured median meets the target of the requirement (NFR-01, NFR-02, NFR-10).",
    "**Evaluation tests:** a target is met when the point estimate meets it and, where a paired bootstrap is available, the "
    "upper end of the 95 % interval of the drop is within the allowed drop. If the interval contains the threshold the "
    "result is reported as inconclusive, not as met.",
    "**Entry criteria:** code at a tagged commit; datasets available; configuration file saved with the run.",
    "**Exit criteria:** all automated tests pass; every High requirement has an executed test case; open defects are "
    "recorded with a response.",
    "**Suspension:** testing stops if a data-leakage check fails; results produced before the fix are discarded.",
])

# ================================================================ 4
doc.h1("4. Test Environment")
doc.table(["Item", "Configuration"], [
    ["Development and target-class laptop", ENV],
    ["Training and evaluation", "Google Colab, NVIDIA T4 GPU, Linux, Python 3, PyTorch with CUDA; Google Drive for results"],
    ["Data", "Public datasets of SRS Section 6.1; miniature synthetic datasets for automated tests"],
], widths=[4.6, 11.4], caption="Test environment", size=9)

# ================================================================ 5
doc.h1("5. Test Cases")
doc.h2("5.1 Functional Test Cases (automated)")
doc.p("Each test case verifies one functional requirement through the automated tests named in Appendix A. The result is "
      f"taken from the run of {summary['timestamp'][:10]}.")
rows = []
for r in FR:
    if not r[7]:
        continue
    mapped = tests_for(r[7], tests)
    result = "Pass" if mapped and all(t["result"] == "Pass" for t in mapped) else "Fail"
    proc, expected = PROC[r[0]]
    rows.append([f"TC-F{r[0][3:]}", r[0], LEVEL.get(r[0], "Unit"), proc, expected, str(len(mapped)), result])
doc.table(["TC", "Req.", "Level", "Procedure", "Expected result", "Tests", "Result"], rows,
          widths=[1.4, 1.4, 1.7, 5.2, 4.7, 1.0, 1.2], caption="Functional test cases", size=8)
doc.h2("5.2 System and Non-Functional Test Cases")
nfr_tc = [
    ["TC-S01", "FR-13, NFR-09", "Start the interface with a package; diagnose all seven input combinations and an empty "
     "request in the browser.", "Results, evidence table and disclaimer shown; plain-language message for an empty "
     "request; server on 127.0.0.1 only.", "Pass (14 Dec, 8 of 8; repeated 15 Dec with the decision line, 8 of 8)"],
    ["TC-S02", "NFR-07", "Block all socket connections and run a full diagnosis (automated); repeat with Wi-Fi off "
     "(manual).", "No connection attempt; diagnosis completes.", "Pass (automated); manual planned"],
    ["TC-S03", "NFR-08", "Watch file writes during a diagnosis.", "No file opened for writing; folder unchanged.", "Pass"],
    ["TC-S04", "NFR-09", "Check the interface disclaimer text.", "States decision support, review by a health worker and "
     "no treatment advice.", "Pass"],
    ["TC-S05", "NFR-11", "Run the full suite on Linux (Colab).", "All tests pass.", "Planned"],
    ["TC-S06", "FR-01, FR-08, FR-09, FR-14, FR-18, FR-21, NFR-08", "Run the members' own pipelines in the engine "
     "(MemberPipelineEngine, --members): Furqan's audio predictor with his trained 0.438 MB checkpoint and "
     "Hassaan's four-class radiograph pipeline with his trained ternary student (17 Dec), both unchanged, plus the "
     "trained text package; files and in-memory inputs; an unusable radiograph; an empty request; five non-lung sounds (14 "
     "automated tests).", "Branch outputs equal the members' own outputs, mapped to the engine class order; the "
     "result is their average; referral follows each branch's own rule, the quality check, the conflict rule and "
     "the majority rule; nothing written to disk.", "Pass (16 Dec, 13 of 13; log: g2_documents/evidence/tc_s06/); "
     "the noise probe found D-18"],
    ["TC-P01", "NFR-01", "Size report and package export in the deployment configuration.", "< 4 MB and >= 10x smaller "
     "than FP32.", "Pass (3.44 MB, 11.6x)"],
    ["TC-P02", "NFR-02, FR-03", "Median time of a diagnosis with a 20 s recording, a 1024 x 1024 radiograph and a record, "
     "6 threads, after 2 warm-up runs.", "Median < 500 ms with at most 2 windows.", "Pass (462 ms); 4 windows fail (D-01)"],
    ["TC-P03", "NFR-10", "Peak process memory during a full diagnosis.", "< 2 GB.", "Pass (425 MB)"],
    ["TC-P04", "NFR-13", "Run time of the automated suite.", "< 5 minutes.", f"Pass ({T:.0f} s)"],
    ["TC-P05", "NFR-01, NFR-02, NFR-10", "Edge footprint of the members' own branch pipelines on a team laptop, CPU "
     "only (tools/edge_benchmark.py): size, end-to-end time for one input of each kind, peak memory; "
     f"{EDGE['method']['sessions']} sessions x {EDGE['method']['runs_per_session']} runs.", "Three 1.58-bit branches "
     "< 4 MB together; one patient < 500 ms; peak < 2 GB.",
     f"Pass ({EDGE['system']['packed_mb_three_branches']:.2f} MB; {EDGE_SYSTEM_MS:.0f} ms; "
     f"{max(b['process_peak_mb'] for b in EDGE['branches'].values()):.0f} MB)"],
]
doc.table(["TC", "Req.", "Procedure", "Expected result", "Result"], nfr_tc, widths=[1.5, 2.2, 5.4, 4.3, 3.2],
          caption="System, performance and other non-functional test cases", size=8)
doc.h2("5.3 Evaluation Test Cases (real data)")
doc.table(["TC", "Req.", "Data and protocol", "Pass criterion", "Status"], [
    ["TC-E01", "NFR-03, NFR-04, NFR-06", "Text: NHAMCS clean cohort, splits by emergency department and year; FP32 "
     "Bio_ClinicalBERT teacher vs ternary student on the held-out test split", "Macro-F1 drop <= 5 points; pneumonia "
     "sensitivity drop <= 3 points; ECE <= 0.10", "Run (14 Oct, reproduced 13 Dec): F1 drop 1.1 met; ECE 0.051 met; pneumonia drop 7.0 on the pre-planned run, not "
     "significant (p = 0.078); met by the pneumonia-weighted operating point (D-07)"],
    ["TC-E02", "NFR-03, NFR-04, FR-20, FR-23", "Audio: ICBHI + KAUH (+ BRACETS through the audio pipeline), 5-fold "
     "patient-level cross-validation, teacher and ternary student; leave-one-dataset-out; dataset probe",
     "Macro-F1 drop <= 5 points (paired bootstrap); pneumonia recall reported with exact interval; probe and LOSO "
     "reported", "Run in the audio pipeline (9 Dec, 5 folds, 190 patients): no macro-F1 drop (p = 1.00), pneumonia 9/17 "
     "(31-74 %), ECE 0.047; leave-one-dataset-out and probe not yet run"],
    ["TC-E03", "NFR-03, NFR-04", "Radiograph: ternary ViT student distilled from a four-class FP32 teacher pre-trained on "
     "ChestX-ray14; ChestX-ray14 + Kermany + TBX11K, patient split (image pipeline)", "Same as "
     "TC-E01, verdict from the paired bootstrap; results per dataset", "Run 16 Dec, one seed: macro-F1 0.482 vs teacher "
     "0.464; pneumonia 75.1 % vs 75.9 %, but 6 of 285 on adults (D-11); seeds 1 and 2 and bootstrap pending"],
    ["TC-E04", "NFR-05", "Fusion: test pseudo-sets for the seven input combinations; learned fusion vs concatenation, "
     "probability averaging and product-of-experts", "Above concatenation and not below the best single branch in all six "
     "incomplete combinations", "Planned (needs TC-E01 to E03)"],
    ["TC-E05", "FR-22", "Baselines on the same splits (INT8 post-training quantization, log-Mel ResNet-18, ResNet-18, "
     "DenseNet-121, gradient-boosted trees)", "Every baseline reported beside the proposed model", "Run for text (INT8 0.439, trees 0.448) and audio (INT8 0.621, "
     "OPERA-CE 0.470); radiograph CNNs not run"],
    ["TC-E06", "FR-15", "Export and reload the trained system", "Probability difference < 0.05", "Planned"],
    ["TC-E07", "FR-21", "Selective prediction with validation thresholds", "Accuracy rises as coverage falls; full-"
     "coverage row reported", "Run for text (clean cohort): 50.9 % at full coverage, 60.4 % at 62 %, 63.9 % at 52 %. "
     "Audio (190 patients): 77.4 % at full coverage, 82.9 % at 80 %, 86.7 % at 71 %; its cut-offs were read on test "
     "patients (D-17)"],
], widths=[1.4, 2.6, 5.8, 3.6, 3.2], caption="Evaluation test cases", size=8)

# ================================================================ 6
doc.h1("6. Test Execution Results")
doc.h2("6.1 Automated Suite")
doc.p(f"The suite was run on {summary['timestamp'][:10]} at {summary['timestamp'][11:16]} in the environment of Table 5: "
      f"{N} tests, {FAILED} failures or errors, {summary['skipped']} skipped, {T:.1f} seconds.")
files = by_file(tests)
doc.table(["Test file", "Tests", "Passed", "Time (s)"],
          [[name, len(items), sum(t["result"] == "Pass" for t in items), f"{sum(t['time'] for t in items):.1f}"]
           for name, items in files.items()] + [["Total", N, sum(t["result"] == "Pass" for t in tests), f"{T:.1f}"]],
          widths=[7.0, 2.5, 2.5, 2.5], caption="Results of the automated suite by file", size=9)
doc.figure(tp_figures.results_by_file([(n, len(i), sum(t["result"] == "Pass" for t in i)) for n, i in files.items()]),
           "Automated tests per file", 14)
doc.h2("6.2 Performance Measurements")
doc.table(["Component", "Parameters", "Ternary share", "FP32 (MB)", "Deployed (MB)"], SIZE_ROWS,
          widths=[5.0, 2.8, 2.6, 2.6, 3.0], caption="Model size (TC-P01)", size=9)
doc.table(["Scenario (6 threads)", "Median (ms)", "95th percentile (ms)"], LATENCY_ROWS, widths=[10.0, 3.0, 3.0],
          caption="Latency (TC-P02)", size=9)
_e = EDGE["branches"]
_peak = max(b["process_peak_mb"] for b in _e.values())
doc.p("Tables 10 and 11 were measured on 4 December with the integration package, whose audio and radiograph "
      "encoders are the untrained reference designs. TC-P05 measures what the members actually built: each member's "
      "own preprocessing and model, in the form in which it is deployed, on a team laptop. The laptop is the target "
      "device class of the project: a CPU-only consumer computer that works offline. Latency and memory depend on the "
      "architecture and the input size, not on the weight values, so the audio and radiograph models were timed with "
      "random weights (the trained checkpoints were not yet in the repository on 15 December); the text branch used "
      "the trained student.",
      bold_lead="Edge footprint of the members' pipelines (TC-P05).")
doc.table(EDGE_HEADERS, EDGE_ROWS, widths=[3.4, 1.9, 1.4, 1.4, 1.9, 2.2, 2.2, 1.6],
          caption=f"Edge footprint on the team laptop ({EDGE_DEVICE}; TC-P05)", size=7.5)
doc.p(EDGE_IMAGE_NOTE, bold_lead="Note.")
doc.figure(pipeline_figures.edge_budget(), "Edge budget of the three branch pipelines on the team laptop (TC-P05)", 16.0)
doc.bullets([
    f"One patient with all three inputs takes {EDGE_SYSTEM_MS:.0f} ms (sessions: "
    f"{', '.join(f'{v:.0f}' for v in EDGE['system']['session_values_ms'])} ms), under the 500 ms target, with every "
    "chunk of a 20 s recording analysed. The two-window cap of D-01 was needed for the reference SincNet encoder, not "
    "for Furqan's log-Mel model.",
    f"Furqan's model takes {_e['audio']['latency_model_one_chunk_ms']['median_ms']:.0f} ms per 5 s chunk on this "
    "laptop (sessions " + ", ".join(f"{v:.0f}" for v in _e['audio']['latency_model_one_chunk_ms']['session_medians_ms'])
    + " ms); his 47.7 ms was measured on a Colab CPU. The README's '< 50 ms on a laptop CPU' is therefore not "
    "confirmed on our laptop; both values are far inside the budget.",
    f"Hassaan's layers re-quantize their weights on every call. Quantizing them once gives identical outputs "
    f"(largest logit difference {_e['image']['deployment_vs_as_written_max_logit_diff']:.0f}) and reduces the X-ray "
    f"branch from {_e['image']['as_written_latency']['end_to_end_ms']['median_ms']:.0f} to "
    f"{_e['image']['latency_end_to_end_ms']['median_ms']:.0f} ms; a deployment loader should do this.",
    f"Memory: Python with PyTorch and the libraries takes {EDGE_BASELINE_MB:.0f} MB before any model is loaded; the "
    f"highest process peak with a model running is {_peak:.0f} MB, so the models and their data add at most "
    f"{max(b['process_peak_mb'] - EDGE_BASELINE_MB for b in _e.values()):.0f} MB. The next memory saving is a smaller "
    "runtime (for example ONNX Runtime), not a smaller model.",
    "Speed: the 1.58-bit weights are stored in 2 bits but multiplied as floating-point numbers, because PyTorch has "
    "no ternary kernel. The gain today is size (11x to 16x smaller) and memory; a speed-up needs a ternary or integer "
    "kernel (for example the bitnet.cpp approach), planned for Semester 8.",
])
doc.h2("6.3 Evaluation Results to Date")
doc.table(["Cohort", "Model", "Macro-F1", "Accuracy", "AUROC", "Pneumonia recall"], TEXT_RESULTS,
          widths=[4.6, 4.4, 1.7, 1.8, 1.6, 1.9], caption="Text branch on the NHAMCS held-out test split (earlier cohort: 1,916 test visits; clean "
          "cohort: 1,416 test visits)", size=8.5)
doc.p("The clean-cohort figures were measured on 14 October 2026 and reproduced exactly by the text notebook on 13 December "
      "2026 (report files in Ahmed_Ibrahim/runs_clean_2026_12_13/). Gradient-boosted trees on the same split reached a "
      "macro-F1 of 0.448, level with the ternary student (0.447), which shows that the limit is the information in the "
      "record rather than quantization.")
doc.table(["Run (FP32, 3 classes)", "Macro-F1", "Accuracy", "AUROC", "Macro-F1, validated threshold"], AUDIO_FP32,
          widths=[6.4, 2.2, 2.2, 2.2, 3.0], caption="Superseded 16 kHz audio development runs (patient-level, pooled "
          "out-of-fold)", size=9)
doc.p("These earlier development runs (29 November to 4 December) are superseded and are not comparable with the final "
      "results: they used 16 kHz audio, at which KAUH (recorded at 4 kHz) had an empty upper band that identified the "
      "hospital, and up to 193 patients, including three KAUH patients removed later (two with heart failure, one "
      "duplicate). The 3-fold runs also cover fewer patients, and the transformer variant is a different network. They "
      "are kept as the record of how the architecture was chosen.")
doc.table(["Audio model (5-fold, 190 patients)", "Disk (MB)", "CPU ms per 5 s", "Accuracy", "Macro-F1", "AUROC",
           "Pneumonia sens."], AUDIO_COMPRESSION + AUDIO_BASELINES, widths=[5.6, 1.6, 1.8, 1.7, 1.7, 1.5, 2.1],
          caption="Audio branch: teacher, students and comparison models (pooled out-of-fold, argmax)", size=8)
doc.p("These runs of the audio pipeline (7 and 9 December 2026) use the same five patient-grouped folds over 190 "
      "patients, checked for zero patient overlap. The 1.58-bit student, packed at 2 bits per weight (0.438 MB, 93.7 % of "
      "its 1.21 M parameters ternary), keeps the accuracy of its FP32 teacher and FP32 student, so NFR-03 and NFR-04 are "
      "met for audio; with 17 pneumonia patients the pneumonia figure is exploratory. CPU time is per 5-second window on "
      "a Colab CPU. This student reads a 64-bin log-Mel spectrogram, not the SincNet filters of the integration "
      "package's audio encoder; since 16 December it runs in the integrated engine unchanged (TC-S06).")
doc.table(["Audio model (190 patients)", "Macro-F1 (95 % CI)", "Pneumonia (95 % CI)", "ECE"], AUDIO_STATS,
          widths=[5.6, 3.8, 3.8, 2.8], caption="Audio branch: intervals and calibration (patient bootstrap, Wilson)", size=9)
doc.table(["Pair", "Only first right", "Only second right", "McNemar p", "Macro-F1 difference (95 % CI)"], AUDIO_PAIRED,
          widths=[4.4, 2.6, 2.6, 2.2, 4.2], caption="Audio branch: paired comparison on the same 190 patients", size=9)
doc.p("The 1.58-bit student is statistically level with its FP32 teacher and FP32 student; the data support 'no loss "
      "from 1.58-bit quantization', not 'better than full precision'.")
doc.table(["Text model (test, 1,416 visits)", "Macro-F1", "F1 drop", "Pneumonia caught", "Pneumonia precision"],
          TEXT_PNEUMONIA, widths=[5.4, 2.4, 1.8, 3.6, 2.8], caption="Text branch: pneumonia recall (D-07), 13 December 2026",
          size=8.5)
doc.p("The pre-planned rule (highest validation macro-F1 among runs within 3 points of the teacher's validation "
      "pneumonia recall) keeps the selected student, which is level with the teacher on validation (53.2 % vs 52.5 %). "
      "On test its 7.0-point gap is not significant (paired McNemar p = 0.078; 95 % interval -14.1 to 0.0) and lies within "
      "the spread of identical runs (58 to 68 of 128). Weighting pneumonia in the label loss raises recall above the "
      "teacher's while staying inside the 5-point macro-F1 limit, at the cost of more false alarms; it is reported as an "
      "alternative operating point because it was chosen after the test results were seen.")
doc.table(["Text baseline or rule (test)", "Macro-F1", "Accuracy", "AUROC"], TEXT_BASELINES, widths=[8.4, 2.4, 2.4, 2.8],
          caption="Text branch: baselines and selective prediction on the same split", size=9)
doc.table(IMAGE_HEADERS, IMAGE_RESULTS,
          widths=[6.0, 2.0, 1.8, 6.2], caption="Radiograph branch: FP32 teacher and ternary student (16 Dec, one seed)", size=8.5)
doc.p("Hassaan's run of 16 December (branch image-pipeline, results_s0/comparison.json) trains the radiograph branch in "
      "three stages: an FP32 encoder pre-trained on the 14 ChestX-ray14 findings, an FP32 four-class teacher, and a ternary "
      "student distilled from it. The student is 1.8 macro-F1 points above its teacher and its pneumonia sensitivity is 0.7 "
      "points lower, so NFR-03 and NFR-04 are met on this seed; with one seed the gain is not shown to be real. The pooled "
      "pneumonia figure comes mostly from the Kermany children's images: on adult ChestX-ray14 images the student finds 6 "
      "of 285, so the dataset shortcut (D-11) remains.")
doc.h2("6.4 Interface System Test (TC-S01)")
import json as _json  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
_S01 = _json.loads((_Path(__file__).resolve().parents[1] / "evidence" / "tc_s01" / "tc_s01_log.json").read_text(encoding="utf-8"))
_NAMES = {"audio": "recording", "image": "radiograph", "text": "triage record"}


def _time(summary: str) -> str:
    for part in summary.split(". "):
        if part.startswith("Time:"):
            return part.split(":")[1].strip().rstrip(".")
    return "-"


doc.p("TC-S01 was executed on 14 December 2026 on the development laptop. The interface was started with "
      "python -m ternary_diagnostic app on 127.0.0.1:7860 and driven by a browser script (tools/interface_test.py, "
      "Playwright with Microsoft Edge; package from tools/build_demo_package.py) "
      "that fills the form and presses Diagnose, once for an empty request and once for each of the seven input "
      "combinations. A case passes only if the 'Inputs used' line names exactly the inputs given, a prediction is shown "
      "and the disclaimer is present; the empty request passes if the plain-language message is shown and no result is "
      "produced. The package held the trained text student and untrained reference audio and radiograph encoders, and the "
      "recording (10 s) and radiograph were synthetic files, so the test verifies the interface and the engine, not "
      "accuracy. Times are single runs measured by the engine.")
doc.table(["Inputs given", "Inputs used (shown)", "Engine time", "Result"],
          [[" + ".join(_NAMES[m] for m in e["inputs"] if m in _NAMES) or "none (empty request)",
            ", ".join(_NAMES[m.strip()] for m in e["inputs_used"].split(",") if m.strip()) or "message: at least one "
            "input is required", _time(e["summary"]), "Pass" if e["pass"] else "Fail"] for e in _S01],
          widths=[5.0, 5.4, 2.6, 2.0], caption="Results of TC-S01 (log: g2_documents/evidence/tc_s01/)", size=9)
doc.p(f"{sum(e['pass'] for e in _S01)} of {len(_S01)} cases passed. The first run of the script reported a false pass "
      "for the combinations with both a recording and a radiograph; the cause was the test script, not the product, "
      "and is logged as D-14. The screenshots are in SDS Section 6.4. TC-S01 will be repeated with the trained package "
      "at the demonstration.")

# ================================================================ 7
doc.h1("7. Requirement-to-Test Coverage Matrix")
tc_of = {r[0]: [f"TC-F{r[0][3:]}"] for r in FR if r[7]}
extra = {"FR-01": ["TC-S01", "TC-S06"], "FR-08": ["TC-S06"], "FR-09": ["TC-S06"], "FR-14": ["TC-S06"], "FR-18": ["TC-S06"], "FR-03": ["TC-P02"], "FR-13": ["TC-S01"], "FR-15": ["TC-E06"], "FR-20": ["TC-E02"],
         "FR-21": ["TC-E07", "TC-S06"], "FR-22": ["TC-E05"], "FR-23": ["TC-E02"],
         "NFR-01": ["TC-P01", "TC-P05"], "NFR-02": ["TC-P02", "TC-P05"], "NFR-03": ["TC-E01", "TC-E02", "TC-E03"],
         "NFR-04": ["TC-E01", "TC-E02", "TC-E03"], "NFR-05": ["TC-E04"], "NFR-06": ["TC-E01"], "NFR-07": ["TC-S02"],
         "NFR-08": ["TC-S03", "TC-S06"], "NFR-09": ["TC-S01", "TC-S04"], "NFR-10": ["TC-P03", "TC-P05"], "NFR-11": ["TC-S05"],
         "NFR-12": ["TC-F17"], "NFR-13": ["TC-P04"]}
state = {r[0]: ("Pass" if r[7] else "Planned") for r in FR}
state.update({"FR-13": "Pass (TC-S01, 14 and 15 Dec)"})
state.update({r[0]: r[7] for r in NFR})
matrix = []
for rid in [r[0] for r in FR] + [r[0] for r in NFR]:
    tcs = tc_of.get(rid, []) + extra.get(rid, [])
    autos = next((x[7] for x in FR if x[0] == rid), None) or next((x[8] for x in NFR if x[0] == rid), [])
    matrix.append([rid, ", ".join(tcs), str(len(tests_for(autos, tests))) if autos else "-", state[rid]])
doc.table(["Requirement", "Test cases", "Automated tests", "Current state"], matrix, widths=[2.4, 5.6, 2.6, 5.4],
          caption="Coverage of every requirement by test cases", size=8.5)
covered = sum(1 for row in matrix if row[1])
doc.p(f"All {len(matrix)} requirements have at least one test case ({covered} of {len(matrix)}). The functional "
      "requirements are executed by automated tests, except FR-13 (the interface), which was verified by the "
      "browser-driven demonstration TC-S01 on 14 December 2026. The open non-functional items depend on the real-data training runs of TC-E01 to TC-E04.")
_LEV = {"TC-F": None, "TC-S": "System", "TC-P": "Performance", "TC-E": "Evaluation"}


def _levels(rid: str, tcs: str) -> list[str]:
    out = []
    for tc in [t.strip() for t in tcs.split(",") if t.strip()]:
        out.append(LEVEL.get(rid, "Unit") if tc.startswith("TC-F") else _LEV[tc[:4]])
    return sorted(set(out))


def _state(text: str) -> str:
    t = text.lower()
    if "partly" in t or "partial" in t or "inconclusive" in t or "met for" in t or (
            "met" in t and ("open" in t or "pending" in t or "planned" in t)):
        return "Partly"
    if t.startswith("pass") or t.startswith("met"):
        return "Pass"
    if "not met" in t or "open" in t or "fail" in t:
        return "Open"
    return "Planned"


doc.figure(tp_figures.traceability([(r[0], _levels(r[0], r[1]), _state(r[3])) for r in matrix]),
           "Traceability heat map: requirement by test level", 16)
_groups = {"Functional (TC-F)": {}, "System and performance (TC-S, TC-P)": {}, "Evaluation (TC-E)": {}}
for _r in rows:
    _groups["Functional (TC-F)"][_state(_r[-1])] = _groups["Functional (TC-F)"].get(_state(_r[-1]), 0) + 1
for _r in nfr_tc:
    _k = _state(_r[-1])
    _groups["System and performance (TC-S, TC-P)"][_k] = _groups["System and performance (TC-S, TC-P)"].get(_k, 0) + 1
for _st in ["Partly", "Partly", "Partly", "Planned", "Partly", "Planned", "Pass"]:
    _groups["Evaluation (TC-E)"][_st] = _groups["Evaluation (TC-E)"].get(_st, 0) + 1
doc.figure(tp_figures.case_status(_groups), "State of every test case on 16 December 2026", 14)
doc.p("Evaluation cases are counted as partly done when they have run for some branches only: TC-E01 (text, run; one "
      "target not met on the pre-planned run), TC-E02 (audio cross-validation run; leave-one-dataset-out not run), TC-E03 "
      "(radiograph run on one seed; more seeds pending), TC-E05 (baselines run for text and audio only); TC-E07 has run for text and audio.")

# ================================================================ 8
doc.h1("8. Defect Log")
doc.table(["ID", "Found", "Defect", "Severity", "Action", "State"], DEFECTS, widths=[1.2, 2.0, 5.4, 1.6, 4.6, 1.6],
          caption="Defects found and their state", size=8)

# ================================================================ 9
doc.h1("9. Schedule, Responsibilities and Risks")
doc.table(["Activity", "Owner", "When"], [
    ["Automated suite on every change; system tests", "All members (author of the change)", "Continuous"],
    ["TC-E01 text evaluation and baselines", "Ahmed Ibrahim", "Done 13 Dec; pneumonia operating point to be agreed"],
    ["TC-E02 audio cross-validation; LOSO and dataset probe", "Furqan Ahmad Basra", "Cross-validation done 9 Dec; LOSO and "
     "probe before the final defense"],
    ["TC-E03 radiograph teacher and student (one seed, 16 Dec); seeds 1 and 2, ChestX-ray14-only run for D-11",
     "Malik Muhammad Hassaan", "Semester 8, Weeks 1-4"],
    ["TC-S01 interface test (done 14 Dec, 8 of 8) repeated with the trained package; TC-P02 with trained weights", "All members", "Mid Defense, Weeks 14-15"],
    ["TC-E04 fusion, TC-E06 export, TC-S05 Linux run", "All members", "Semester 8, Weeks 1-8"],
], widths=[7.4, 4.6, 4.0], caption="Test schedule and responsibilities", size=9)
doc.table(["Risk", "Contingency"], [
    ["Colab session limits interrupt long runs", "Results and checkpoints saved to Drive after every phase; folds resume"],
    ["Too few pneumonia patients for audio", "Report exact intervals; treat audio pneumonia as exploratory; pending data "
     "requests"],
    ["Evaluation shows a dataset shortcut", "Use leave-one-dataset-out as the headline; enable the adversarial head"],
    ["A target is inconclusive", "Report the interval; add repeats (three seeds) before drawing a conclusion"],
], widths=[6.4, 9.6], caption="Testing risks", size=9)

# ================================================================ Appendices
doc.h1("Appendix A: Automated Test Inventory")
doc.p(f"Every automated test with its requirement and result from the run of {summary['timestamp'][:10]}.")
req_of = {}
for r in FR:
    for t in tests_for(r[7], tests):
        req_of.setdefault(t["name"], []).append(r[0])
for r in NFR:
    for t in tests_for(r[8], tests):
        req_of.setdefault(t["name"], []).append(r[0])
for name, items in files.items():
    doc.h3(name.replace("test_", "", 1).replace("_", " ").capitalize() + f" ({name}.py)")
    doc.table(["Test", "Requirements", "Result"],
              [[t["name"], ", ".join(dict.fromkeys(req_of.get(t["name"], ["-"]))), t["result"]] for t in items],
              widths=[10.4, 3.8, 1.8], size=7.5)
doc.ai_disclosure("Appendix B:")
used = cite_only_used(doc.d, REFS)
doc.h1("References")
doc.references(used)
print(doc.save("Ternary_Diagnostic_Test_Plan_v1.4.docx"))
