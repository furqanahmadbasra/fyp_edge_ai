"""Software Requirements Specification with Literature Review (SEECS Annex-B FYP SRS template, FYP-SRS.pdf)."""

from __future__ import annotations

from docgen import Doc, cite_only_used
from spec import CHANGES, FR, NFR, REF_BRACETS, REF_DASS, REF_TBX11K, REFS, load_tests, tests_for

tests = load_tests()
doc = Doc("SRS", "Software Requirements Specification")
doc.contents()
doc.revision_history([
    ["Team Ternary-Diagnostic", "2026-10-01", "Requirements as stated in the FYP-1 proposal (Proposal Defense).", "0.9"],
    ["Team Ternary-Diagnostic", "2026-12-04", "Full SRS for the Mid Defense: requirement IDs, priorities, verification "
     "methods, literature review, change log since the Proposal Defense.", "1.0"],
    ["Team Ternary-Diagnostic", "2026-12-10", "Stakeholder-input table (Section 2.3); validation of the project constraints with test evidence (Section 6.2); list of tables corrected.", "1.1"],
    ["Team Ternary-Diagnostic", "2026-12-13", "Data requirements as built (TBX11K, three-class audio cohort of 190 "
     "patients); literature review states the trained audio design; NFR measurements of 9-13 December; TBD-2, TBD-5 "
     "updated, TBD-6 and TBD-7 added; change log extended to 13 December.", "1.2"],
    ["Team Ternary-Diagnostic", "2026-12-14", "Use-case descriptions UC-1 to UC-9 (Section 2.2); relevance to the UN "
     "Sustainable Development Goals (Section 6.4); FR-13 verified by demonstration (TC-S01); Reviewed By table.", "1.3"],
    ["Team Ternary-Diagnostic", "2026-12-15", "FR-07, FR-12 and FR-21 extended and implemented: input-quality status per "
     "input and an answer-or-refer decision with reasons; FR-04 states both resize rules; test counts from the run of "
     "15 Dec (258 tests); defects D-15 to D-17. 16 Dec: glossary extended (class names, radiograph, MVS, packed "
     "size, edge device); hardware constraint states the measured footprint; change log entry for the members' "
     "pipelines in the engine (271 tests); FR-21 adds the majority rule for averaged inputs; defect D-18. 17 Dec: NFR-03 and NFR-04 updated with the radiograph teacher-student run of 16 Dec; TBD-6 and change log updated. Feature descriptions of Section 4 expanded (priority, rationale, referral step). 17 Dec (later): change log entry for the trained radiograph student in the engine; class count stated consistently (four system classes; audio three, radiograph and text four).", "1.4"],
])
doc.review_table()
doc.start_body()

# ================================================================ 1
doc.h1("1. Introduction")
doc.h2("1.1 Purpose")
doc.p("This document specifies the software requirements of Ternary-Diagnostic, version 1.0, an offline respiratory "
      "triage aid for primary care. It covers the complete system: the three input branches (lung sounds, chest "
      "radiographs and structured triage records), the fusion of whatever inputs are present, the local user interface, "
      "the model package and the training and evaluation workflow that produces it. It is the requirements baseline for "
      "the System Design Specification and the Test Plan submitted with it, which use the same requirement identifiers.")
doc.h2("1.2 Document Conventions")
doc.bullets([
    "Each requirement has a unique identifier: FR-nn for functional and NFR-nn for non-functional requirements. The "
    "design and test documents refer to these identifiers.",
    "Priority is High (needed for the minimum viable solution or for a claim in the proposal), Medium (needed for the "
    "final system) or Low. A detailed requirement inherits the priority of its feature unless it states its own.",
    "Status records the state on the date of this version: Implemented (code and automated tests exist), Partial or "
    "Planned. Verification names the method: Test, Measurement, Inspection or Demonstration.",
    "\"Shall\" marks a binding requirement and \"should\" a desirable one. Class names are written in the order used by "
    "the system: normal, pneumonia, COPD, other respiratory.",
])
doc.h2("1.3 Intended Audience and Reading Suggestions")
doc.p("The evaluation committee and the advisors should read Sections 1, 2, 4 and 5 for scope and requirements and "
      "Section 7 for the position of the work in the literature. Developers should read Sections 3 and 4 together with "
      "the System Design Specification. Testers should start from the verification column of Sections 4 and 5, which the "
      "Test Plan expands into test cases. Appendix C lists every change to the requirements since the Proposal Defense.")
doc.h2("1.4 Product Scope")
doc.p("Pneumonia killed about 740,000 children under five in 2019 [1], and COPD causes more than three million deaths "
      "each year [2]. In rural Pakistan, where about 61 percent of the population lives [3], the first contact is usually a "
      "Basic Health Unit with no radiologist, no pulmonologist and an unreliable internet connection. Auscultation is the "
      "main bedside tool there, yet when 185 doctors and medical students were tested on recorded lung sounds, only the "
      "lung specialists scored clearly above the rest [4].")
doc.p("Ternary-Diagnostic gives a health worker an objective second opinion on such a visit. It works with whatever the "
      "worker has, in any combination: a digital-stethoscope recording, a chest X-ray, and the triage form of vital signs "
      "and complaints. Its answer "
      "is a probability for each of four outcomes (normal, pneumonia, COPD, other respiratory), together with what each "
      "input contributed and an alert if the inputs point in different directions. It runs entirely on a CPU-only laptop because every encoder uses ternary "
      "weights {-1, 0, +1} with 8-bit activations, which keeps the whole model under 4 MB (3.44 MB measured for the integration package). The product is decision "
      "support: the health worker makes the decision, and the system never generates treatment advice.")
doc.p("Objectives (from the proposal [60]): build three ternary encoders; align them in one four-class space using only "
      "unpaired public datasets; fuse any of the seven input combinations; deliver an offline application and evaluate it "
      "against the baselines and targets of Section 5.")
doc.h2("1.5 References")
doc.p("This SRS follows the SEECS FYP SRS Document Template (Annex-B), which is based on IEEE Std 830 [56]: every "
      "section of the template is kept in its order, and Sections 6.1 to 6.4, 7 and Appendices C and D are added. It refers to the FYP-1 "
      "proposal [60], the FYDP Policy and SOP v1.5 [59], the companion System Design Specification and Test Plan (version "
      "1.4, December 2026) and the public datasets [5], [6], [12], [13], [23]. The project repository is "
      "github.com/furqanahmadbasra/fyp_edge_ai (branch Ahmed-ibrahim for the integrated implementation). The full "
      "bibliography is at the end of the document.")

# ================================================================ 2
doc.h1("2. Overall Description")
doc.h2("2.1 Product Perspective")
doc.p("Ternary-Diagnostic is a new, self-contained product. It is not a replacement for an existing clinical system and "
      "does not connect to one. Figure 1 shows its context: the health worker and the measuring devices supply inputs, "
      "the system returns a structured result, and the development team supplies the trained model package once, from a "
      "training environment that is separate from the clinic. The design of the software is described in the System Design "
      "Specification.")
doc.figure("fig_context.png", "Context of Ternary-Diagnostic")
doc.h2("2.2 Product Functions")
doc.bullets([
    "**Collect inputs:** read a lung-sound recording, a radiograph and a triage record; any of them may be missing.",
    "**Prepare inputs:** resample and band-limit audio, enhance and resize radiographs, turn vital signs into tokens, "
    "remove diagnosis words, measure input quality.",
    "**Analyse each input:** a ternary encoder per modality gives an embedding and class probabilities.",
    "**Fuse the evidence:** weight the available inputs by their estimated reliability; never invent a missing input.",
    "**Report:** class probabilities, confidence, per-input evidence, fusion weights, a conflict warning and a disclaimer.",
    "**Build and check the model (developers):** train, distil, calibrate, evaluate against baselines with patient-level "
    "splits and intervals, and export a compact package.",
])
doc.figure("fig_use_cases.png", "Use cases of the two user classes", 15.0)
doc.p("Table 1 describes each use case of Figure 2. UC-1 to UC-3 are optional steps; UC-4 needs at least one of them. "
      "The flows are those of the implemented system; the SDS gives the matching activity diagram (SDS Figure 9).")
doc.table(["Use case", "Actor", "Pre-condition", "Main flow", "Alternative flows and exceptions", "Post-condition",
           "Req."], [
    ["UC-1 Record or load a lung-sound recording", "Health worker", "Interface open; stethoscope recording or WAV file",
     "Record from the microphone or upload a WAV; play it back", "No recording: the case continues without audio",
     "Recording attached to the case", "FR-02, FR-03"],
    ["UC-2 Load a chest radiograph", "Health worker", "Interface open; PNG or JPEG file", "Upload, paste or capture "
     "the image; view it", "Blank or very small image: flagged by the quality check (the radiograph pipeline refers it "
     "for review); no image: case continues without it", "Radiograph attached", "FR-04, FR-07"],
    ["UC-3 Enter a triage record", "Health worker", "Interface open", "Type age, sex and vital signs; tick complaints; "
     "optionally type the chief complaint", "Empty or implausible values are treated as missing; diagnosis words in "
     "the free text are removed", "Record attached", "FR-05, FR-06"],
    ["UC-4 Request a diagnosis", "Health worker", "At least one of UC-1 to UC-3 done", "Press Diagnose; each present "
     "input is prepared and analysed; branches are fused", "No input: plain-language message, no result (FR-01); two "
     "confident branches disagree: conflict warning", "Result report shown", "FR-01, FR-08 to FR-12"],
    ["UC-5 Review evidence, confidence and warnings", "Health worker; referral clinician", "UC-4 finished",
     "Read the class probabilities, each input's prediction, confidence and weight, and the summary", "Conflict "
     "warning or low confidence: refer the case", "Decision taken by the health worker", "FR-12, FR-21, NFR-09"],
    ["UC-6 Train branch models", "Developer", "Datasets and configuration on Colab", "Run the phases (teacher, "
     "students, alignment, calibration, fusion) with one command each", "Session ends: resume from the last "
     "checkpoint; student below target: fallback (SDS Section 11)", "Checkpoints and JSON reports on Drive",
     "FR-16 to FR-19, FR-24"],
    ["UC-7 Evaluate and report", "Developer", "Trained checkpoints; split files", "Run evaluation on the test patients",
     "-", "Report with intervals, per class and per dataset", "FR-20, FR-21, FR-23"],
    ["UC-8 Export a model package", "Developer", "Final students", "Export the 2-bit package and reload it",
     "Export report gives the largest probability difference after reload; "
     "above 0.05 the package is not released", "Package copied to the clinic laptop", "FR-15"],
    ["UC-9 Run baselines", "Developer", "Same split files as UC-6", "Train and evaluate each baseline", "-",
     "Baseline rows in the report", "FR-22"],
], widths=[2.6, 1.8, 2.2, 3.2, 3.2, 2.0, 1.6], caption="Use-case descriptions", size=7.5)
doc.h2("2.3 User Classes and Characteristics")
doc.table(["User class", "Characteristics", "Functions used", "Importance"], [
    ["Frontline health worker (medical officer, lady health worker)", "Clinical training; limited computer experience; "
     "works under time pressure; may use the system several times a day", "UC-1 to UC-5", "Primary"],
    ["Supervising or referral clinician", "Reads the result and the evidence when a case is referred", "UC-5 (reads results)",
     "Secondary"],
    ["Developer / researcher", "Python and machine-learning skills; trains and evaluates models on a GPU service",
     "UC-6 to UC-9", "Secondary (not in the clinic)"],
    ["Evaluator / advisor", "Checks claims, reports and reproducibility", "Reports, tests, repository", "Secondary"],
], widths=[4.0, 6.0, 3.3, 2.7], caption="User classes")
doc.p("Table 3 shows where each stakeholder's needs came from and which requirements they produced. Every requirement "
         "in Sections 4 and 5 also names its source in its own row.")
doc.table(["Stakeholder", "What they need", "How their input was obtained", "Requirements derived"], [
    ["Frontline health worker", "A result from whatever evidence is at hand, fast, offline, on an ordinary laptop, in plain "
     "words", "WHO IMCI chart booklet [21] and the TIMCI trial, which added pulse oximeters and decision support to primary clinics [22] "
     "(documented health-worker workflows); census data on rural access [3]", "FR-01, FR-05, FR-13, NFR-02, NFR-07, NFR-11"],
    ["Patient", "Privacy; not being wrongly reassured; a referral when in doubt", "WHO guidance on ethics and governance of "
     "AI for health [49]", "NFR-08, NFR-09, FR-11, FR-21"],
    ["Referral clinician", "To see what each input said, how confident it was and whether the inputs disagree",
     "Proposal Section 4.2 (result report); direct clinician review is item TBD-4 (interview form: Mid_Defense/4_Supporting/Stakeholder_Interview_Form.md)", "FR-11, FR-12, NFR-06"],
    ["Supervisor and evaluation panel", "Honest evaluation against baselines, on patient-disjoint data, with every change "
     "recorded", "Proposal Defense and the monthly progress reviews", "FR-17, FR-20, FR-22, FR-23, Appendix C"],
    ["Dataset providers", "Use within the published terms, with attribution and no re-identification", "Terms of each "
     "dataset (Table 10)", "FR-19, Section 6.2"],
    ["Developers and maintainers", "One command per training phase, repeatable runs, a regression suite", "Team "
     "retrospectives after each training run", "FR-16, NFR-12, NFR-13"],
], widths=[3.0, 4.4, 5.4, 3.2], caption="Stakeholders and the input behind the requirements", size=8.5)
doc.h2("2.4 Operating Environment")
doc.bullets([
    "**Inference:** a laptop with an Intel Core i5-class CPU and 8 GB RAM, Windows 10/11 or Linux, Python 3.10 or later, "
    "PyTorch 2.1 or later (CPU build). No GPU and no network connection are required.",
    "**Peripherals:** an electronic stethoscope that saves WAV files, a source of digital radiographs (PNG or JPEG), and a "
    "pulse oximeter, thermometer and blood-pressure cuff whose readings are typed in.",
    "**Training:** Google Colab with an NVIDIA T4 GPU and Google Drive for checkpoints and reports.",
])
doc.h2("2.5 Design and Implementation Constraints")
doc.bullets([
    "Only public, de-identified datasets may be used; no new patient data is collected. Dataset terms apply: NHAMCS data may "
    "be used for statistical analysis only and must not be linked with other datasets [23]; ChestX-ray14 and ICBHI require "
    "attribution [5], [12].",
    "No dataset contains the same patient in more than one modality, so fusion can only be trained on class-consistent "
    "pseudo-sets; every fused result must state this.",
    "The encoders use the BitNet b1.58 quantization scheme [25]; recurrence parameters, normalisation layers and the small "
    "integration layer stay at higher precision.",
    "The state-space blocks are written in plain PyTorch so that the system runs on Windows and on CPUs without custom kernels.",
    "The deployed model must stay under 4 MB (NFR-01) and answer within 500 ms (NFR-02).",
    "The product is decision support (computer-aided triage); generated free text and treatment advice are out of scope.",
])
doc.h2("2.6 User Documentation")
doc.bullets([
    "A one-page quick guide for health workers: starting the application, the meaning of the probabilities, the conflict "
    "warning and the referral rule (to be written for the final defense).",
    "Repository README files, the branch guides (radiograph and audio) and three Colab notebooks that reproduce training "
    "and evaluation.",
    "This SRS, the System Design Specification, the Test Plan and the Baseline and MVS report.",
])
doc.h2("2.7 Assumptions and Dependencies")
doc.bullets([
    "Public datasets stay available at the documented sources, and Google Colab remains usable for training.",
    "Recordings come from electronic stethoscopes similar to those in ICBHI, KAUH and BRACETS; other devices may shift the "
    "audio distribution (see FR-23 and the risks in the design document).",
    "Training data is from the United States, Portugal, Greece, Jordan and China and covers both children (Kermany) and "
    "adults. No Pakistani data is available, so performance in Pakistani clinics is untested and must be validated before "
    "any clinical use.",
    "Third-party packages: PyTorch, NumPy, SciPy, pandas, Pillow, OpenCV, scikit-learn, XGBoost, Hugging Face Transformers "
    "(training only), timm (training only) and Gradio.",
])

# ================================================================ 3
doc.h1("3. External Interface Requirements")
doc.h2("3.1 User Interfaces")
doc.p("The interface is a single browser page served on the local machine. The left column takes the recording and the "
      "radiograph; the right column takes age, sex, respiratory rate, SpO2, temperature, heart rate, systolic blood pressure, "
      "a checklist of complaints (cough, shortness of breath, fever, chest pain, wheeze, sputum, haemoptysis, sore throat, "
      "confusion) and an optional free-text complaint. Every field is optional. One button starts the analysis. The result "
      "area shows the class probabilities as bars, a table with each input's prediction, confidence and fusion weight, and a "
      "summary with the inputs used, the processing time, the conflict warning when raised and the decision-support "
      "disclaimer. Errors (for example, no input given) are shown in the summary box in plain language.")
doc.h2("3.2 Hardware Interfaces")
doc.p("The system reads files only. Stethoscope recordings arrive as WAV files of any sample rate and channel count (the "
      "stethoscope vendor's software or USB transfer produces them). Radiographs arrive as PNG or JPEG files of 8 or 16 bits. "
      "Vital signs are typed in. There is no direct device driver, which keeps the product independent of a particular "
      "stethoscope or oximeter model.")
doc.h2("3.3 Software Interfaces")
doc.table(["Interface", "Direction", "Data", "Purpose"], [
    ["Model package (.pt, PyTorch serialisation)", "In", "2-bit ternary weights, INT8 matrices, FP16 parameters, "
     "configuration", "Loads the trained model"],
    ["Python API DiagnosisEngine.diagnose()", "In / out", "audio, image, triage record -> DiagnosisResult", "Used by the "
     "interface, the command line and tests"],
    ["Command line (python -m ternary_diagnostic)", "In / out", "train, size, benchmark, diagnose, app, cohort, compare",
     "Developer and batch use"],
    ["Configuration (YAML / JSON + key=value overrides)", "In", "Every model and training setting", "Reproducible runs"],
    ["Reports (JSON) and split files (JSON)", "Out", "Metrics, intervals, patient assignments", "Evaluation and audit"],
    ["Dataset files", "In", "ICBHI, KAUH, ChestX-ray14, Kermany, NHAMCS, audio chunk metadata", "Training only"],
], widths=[4.6, 1.7, 5.4, 4.3], caption="Software interfaces")
doc.h2("3.4 Communications Interfaces")
doc.p("At inference the only communication is HTTP between the browser and the local server on 127.0.0.1; the server "
      "does not listen on external interfaces and public sharing is disabled. No other network communication takes place "
      "(NFR-07). Training uses the network only on the training node, to download datasets and pretrained weights.")

# ================================================================ 4
doc.h1("4. System Features")
doc.p("Requirements are grouped by feature. Table 5 lists every functional requirement with its priority, origin, status "
      "and verification; the number of automated tests that verify it, all of which passed on 16 December 2026, is given in "
      "the last column. The Test Plan maps each requirement to its test cases.")
features = [
    ("4.1 Diagnosis of one patient", ["FR-01", "FR-12", "FR-13", "FR-14"],
     "Priority: High. This is the core use case of the proposal. A health worker at a Basic Health Unit supplies whichever "
     "inputs the visit produced (a stethoscope recording, a chest radiograph, a triage record, or any combination of them) and "
     "receives one structured result: the decision (answer or refer) first, then the class, its confidence, each branch's "
     "own answer and the quality of each input. The feature is reached through the local browser interface (FR-13) or the "
     "command line (FR-14) and works without a network. It is High because every other feature exists to serve it: "
     "without it there is no diagnosis to show. It depends on features 4.2 to 4.4 and on a model package from feature 4.5.",
     ["The health worker opens the interface, adds a recording and/or a radiograph and/or fills in the record, and presses "
      "Diagnose.", "The system checks that at least one input is present; otherwise it shows a message and stops.",
      "The system prepares each input, runs the matching branch, fuses the evidence and shows the result with the evidence "
      "table and any warning."]),
    ("4.2 Input preparation and quality", ["FR-02", "FR-03", "FR-04", "FR-05", "FR-06", "FR-07"],
     "Priority: High. Raw inputs arrive in many forms: recordings at different sample rates and lengths, radiographs of any "
     "size and bit depth, and hand-typed vital signs with missing or impossible values. This feature turns each of them into "
     "exactly the form its branch was trained on, removes diagnosis words that would leak the label (FR-06), and measures "
     "the quality of each input with fixed rules (FR-07). It is High because a model fed data that differs from its "
     "training data gives confident but wrong answers; defect D-16, a difference between the audio training and "
     "inference scripts, shows the risk. Poor inputs are not rejected silently: they are reported and lead to referral.",
     ["A recording of any rate is converted, band-limited and cut into windows; at most N windows are analysed.",
      "A radiograph is converted to grey scale, enhanced with CLAHE and letterboxed.",
      "A triage record is cleaned; implausible values and diagnosis words are dropped."]),
    ("4.3 Branch analysis", ["FR-08"],
     "Priority: High. Each input type has its own ternary encoder, built and trained by one team member: lung sound "
     "(Furqan Ahmad Basra), chest radiograph (Malik Muhammad Hassaan) and triage record (Ahmed Ibrahim). Each branch "
     "returns a 256-value embedding and its own class probabilities, so a single input already gives a prediction and the "
     "branches can be developed, tested and replaced separately. The main layers use ternary weights and 8-bit "
     "activations, which is what makes the whole system fit in a few megabytes (NFR-01). It is High because it answers "
     "RQ1: whether such encoders keep the accuracy of their full-precision teachers.",
     ["The engine passes each prepared input to the branch of its modality.",
      "The ternary encoder returns a 256-value embedding and the branch head returns class probabilities.",
      "The probabilities and the branch's fusion weight appear in the evidence table."]),
    ("4.4 Evidence fusion and safety output", ["FR-09", "FR-10", "FR-11"],
     "Priority: High. This feature combines the branches that are present and leaves out the ones that are not: a missing "
     "input is never replaced by zeros or imputed values (FR-09). In the final design each branch is weighted by a learned "
     "reliability score; in the minimum viable solution the available branches are averaged. When two confident branches "
     "disagree, the result carries a conflict warning (FR-11), and the referral rules of FR-21 decide whether the case is "
     "answered or sent to a clinician. It is High because it answers RQ2, and because a system that hides disagreement "
     "between its inputs would be unsafe in a clinic.",
     ["Missing inputs get weight zero; the others are weighted by reliability (averaged in the minimum viable solution).",
      "If two confident branches disagree, the result carries a conflict warning.",
      "The referral rules (FR-21) then decide whether the case is answered or referred, and the reason is stated."]),
    ("4.5 Model packaging", ["FR-15"], "Priority: High. This feature turns the trained models into the file that is installed on the clinic laptop: ternary "
     "weights packed at 2 bits, other matrices at INT8, and training-only parts such as the distillation heads removed. "
     "The package is then reloaded and its probabilities are compared with the trained model's, so that compression "
     "cannot change a diagnosis unnoticed (FR-15). It is High because the size, speed and memory targets (NFR-01, NFR-02, "
     "NFR-10) are measured on this package, and because the edge deployment is one of the three parts of the research gap.",
     ["The developer runs the export phase on the final model.",
      "The system packs ternary weights at 2 bits and other matrices at INT8, removes training-only heads and writes "
      "the package.",
      "The package is reloaded into the integer path and the largest probability difference to the trained model is "
      "reported."]),
    ("4.6 Training, evaluation and baselines (developer features)",
     ["FR-16", "FR-17", "FR-18", "FR-19", "FR-20", "FR-21", "FR-22", "FR-23", "FR-24"],
     "Priority: High. These features are used by the team, not by the health worker, and they produce the evidence for "
     "every claim in the documents: one command per training phase (FR-16), patient-level splits written once and reused "
     "(FR-17), one class order for all datasets (FR-18), the dataset readers (FR-19), evaluation with intervals and per-"
     "dataset results (FR-20), selective prediction (FR-21), baselines on the same splits (FR-22) and checks against "
     "dataset shortcuts (FR-23). They are High because results that leak patients between splits or that rest on a "
     "dataset shortcut would be wrong, however good they look: per-dataset reporting is how the X-ray shortcut (D-11) "
     "was found. FR-24 (training-data augmentation) is Medium.",
     ["The developer runs a training phase with one command and a configuration file.",
      "The system reads the split files (written once), trains, and writes a checkpoint and a JSON report.",
      "Evaluation reports metrics with intervals, per class and per dataset; baselines run on the same splits."]),
]
for title, ids, description, sequence in features:
    doc.h2(title)
    num = title.split()[0]
    doc.h3(f"{num}.1 Description and Priority")
    doc.p(description)
    doc.h3(f"{num}.2 Stimulus/Response Sequences")
    for k, step in enumerate(sequence, start=1):  # explicit numbers: Word would continue one list across features
        doc.p(f"{k}. {step}", align_left=True)
    doc.h3(f"{num}.3 Functional Requirements")
    rows = [r for r in FR if r[0] in ids]
    doc.bullets([f"**{r[0]}** ({r[3]}): {r[2]}" for r in rows])

doc.h2("4.7 Summary of Functional Requirements")
doc.table(["ID", "Feature", "Priority", "Source", "Status", "Verification", "Tests"],
          [[r[0], r[1], r[3], r[4], r[5], r[6], str(len(tests_for(r[7], tests))) if r[7] else "manual"] for r in FR],
          widths=[1.4, 2.8, 1.5, 4.4, 2.1, 2.3, 1.5], caption="Functional requirements: priority, origin, status and "
          "verification", size=8.5)

# ================================================================ 5
doc.h1("5. Other Nonfunctional Requirements")
doc.p("Each non-functional requirement has a measurable target. Measured values were taken on 4 December 2026 on the "
      "development laptop described in the Test Plan, unless the row names a Colab run.")
groups = [("5.1 Performance Requirements", ["NFR-01", "NFR-02", "NFR-03", "NFR-05", "NFR-06", "NFR-10"]),
          ("5.2 Safety Requirements", ["NFR-04", "NFR-09"]),
          ("5.3 Security Requirements", ["NFR-07", "NFR-08"]),
          ("5.4 Software Quality Attributes", ["NFR-11", "NFR-12", "NFR-13"])]
intros = {
    "5.1 Performance Requirements": "The size and latency targets come from the proposal; they follow from running on an "
    "ordinary clinic laptop. Accuracy is stated relative to the full-precision version of each branch because the "
    "contribution of the project is that ternary encoders keep the accuracy of their teachers.",
    "5.2 Safety Requirements": "A wrong \"normal\" can delay the referral of a child with pneumonia, so pneumonia sensitivity "
    "has its own target, and the system must make its uncertainty visible. The system follows the WHO guidance on AI for "
    "health [49]: it supports the health worker and never acts on its own.",
    "5.3 Security Requirements": "The product handles patient information, so it works without a network and keeps nothing "
    "after a diagnosis. There is no user account because the application runs only on the clinic's own laptop.",
    "5.4 Software Quality Attributes": "Correctness and reproducibility are preferred over training speed, and usability "
    "for a non-technical health worker is preferred over configurability.",
}
for title, ids in groups:
    doc.h2(title)
    doc.p(intros[title])
    rows = [r for r in NFR if r[0] in ids]
    doc.table(["ID", "Requirement", "Target", "Priority", "Measured", "Status"],
              [[r[0], r[2], r[3], r[4], r[6], r[7]] for r in rows], widths=[1.4, 4.3, 3.3, 1.5, 3.9, 1.6],
              caption=f"{title[4:]}", size=8.5)
doc.h2("5.5 Business Rules")
doc.bullets([
    "Only the health worker decides on treatment or referral; the system's result is advice.",
    "A case with a conflict warning, or with confidence below the referral threshold chosen on validation data (FR-21), "
    "should be referred for clinical review.",
    "Model packages are produced only by the development team from the documented pipeline; a package that fails the "
    "reload check (FR-15) is not released.",
    "Results that come from pseudo-sets are always reported with the statement that they are not real multimodal patients.",
])

# ================================================================ 6
doc.h1("6. Other Requirements")
doc.h2("6.1 Data Requirements")
doc.table(["Dataset", "Modality", "Size", "Classes used", "Access and terms"], [
    ["ICBHI 2017 [5]", "Lung sounds", "920 recordings, 126 patients", "normal, pneumonia (incl. LRTI), COPD, other",
     "Open; cite the database paper"],
    ["KAUH [6]", "Lung sounds", "About 112 subjects", "normal, pneumonia, COPD, other (heart failure excluded)",
     "Open (Mendeley Data)"],
    ["BRACETS [" + str(REF_BRACETS) + "]", "Lung sounds", "78 patients (audio pipeline metadata)", "normal, COPD, "
     "pneumonia (infection), other", "Open (Mendeley Data); used through the audio pipeline's chunks"],
    ["NIH ChestX-ray14 [12]", "Radiographs", "112,120 images, 30,805 patients", "14 findings (pre-training); normal, "
     "pneumonia, COPD (emphysema), other", "Open; attribution required"],
    ["Kermany paediatric [13]", "Radiographs", "5,856 images", "normal, pneumonia", "Open (Kaggle / Mendeley)"],
    ["TBX11K [" + str(REF_TBX11K) + "]", "Radiographs", "About 11,200 images", "healthy (normal); sick and tuberculosis "
     "(class 'others', learned since 16 December)", "Open; use in the radiograph pipeline awaits supervisor approval (TBD-6)"],
    ["NHAMCS ED 2016-2022 [23]", "Triage records", "18,274 visits; 14,127 after the cohort policy", "From ICD-10 "
     "discharge codes", "Open (CDC); statistical use only, no linkage"],
], widths=[3.0, 2.2, 3.6, 4.2, 3.0], caption="Datasets", size=8.5)
doc.p("As trained on 13 December 2026, the audio branch uses 190 patients in three classes (ICBHI 96, KAUH 48, BRACETS 46; "
      "17 with pneumonia, where BRACETS 'infection' counts as pneumonia) and leaves the 'other' recordings out, so its "
      "'other respiratory' probability is 0 in the system's four classes. Since 16 December the radiograph branch trains "
      "all four classes ('others' is learned from the other ChestX-ray14 findings and TBX11K), and the text branch uses "
      "all four classes. The system therefore always reports four classes: normal, pneumonia, COPD, other respiratory.")
doc.h2("6.2 Legal, Ethical and Regulatory Requirements")
doc.bullets([
    "Only de-identified public data is used; no attempt shall be made to identify individuals or hospitals.",
    "The product is positioned as computer-aided triage and decision support, not as a diagnostic device; clinical use "
    "would need local validation and regulatory approval, which are outside the project.",
    "Every report states the populations and datasets behind a number, because children and adults, and United States and "
    "Pakistani patients, differ.",
])
doc.p("The project-specific constraints are not only stated; each one is checked, mostly by an automated test that "
         "runs with the suite (Test Plan, Section 6). Table 11 lists the check behind each constraint and its result.")
_T = load_tests()
def _res(names):
    got = [t for t in _T if any(t["name"].startswith(n) for n in names)]
    return "Pass" if got and all(t["result"] == "Pass" for t in got) else "Not run"
_CROWS = [
    ["Patient data never leaves the laptop", "Privacy, security", "Automated test: no socket is opened during a full "
     "diagnosis; interface bound to 127.0.0.1 with sharing off", "test_inference_makes_no_network_connection (TC-S02)",
     _res(["test_inference_makes_no_network_connection"])],
    ["Inputs are not stored", "Privacy", "Automated test: no file is opened for writing during a diagnosis",
     "test_inference_writes_no_files (TC-S03)", _res(["test_inference_writes_no_files"])],
    ["Decision support only, with a visible disclaimer", "Safety, ethics", "Automated test of the interface text",
     "test_interface_carries_the_decision_support_disclaimer", _res(["test_interface_carries_the_decision_support_disclaimer"])],
    ["Disagreeing inputs are reported, not hidden", "Safety", "Automated test of the conflict rule",
     "test_conflict_needs_two_confident_disagreeing_branches", _res(["test_conflict_needs_two_confident_disagreeing_branches"])],
    ["The model cannot read the diagnosis from free text", "Ethics, validity", "Automated tests on the sanitiser and on "
     "both text models", "test_diagnosis_words_are_removed_from_complaints, test_neither_model_can_read_the_diagnosis",
     _res(["test_diagnosis_words_are_removed_from_complaints", "test_neither_model_can_read_the_diagnosis"])],
    ["No patient appears in two splits", "Research integrity", "Automated test of the split builder",
     "test_group_split_is_patient_disjoint_stratified_and_deterministic",
     _res(["test_group_split_is_patient_disjoint_stratified_and_deterministic"])],
    ["Dataset terms are respected", "Legal", "Manual review of each dataset's terms (Table 10); only de-identified public "
     "data; NHAMCS used for statistics only, without linkage", "Table 10; data/nhamcs/README.md", "Reviewed"],
    ["Runs on a CPU-only laptop within 4 MB", "Hardware", "Automated size test and CPU measurement",
     "test_default_model_meets_the_size_targets; integration package 3.44 MB, 462 ms; members' pipelines 2.45 MB, 389 ms (TC-P05)",
     _res(["test_default_model_meets_the_size_targets"])],
] 
for _r in _CROWS: _r[3] = _r[3].replace("_", "_​")
doc.table(["Constraint", "Type", "How it is checked", "Evidence", "Result"], _CROWS, widths=[3.2, 2.0, 4.6, 4.8, 1.4], caption="Validation of the project constraints", size=8.5)
doc.h2("6.3 Requirements Traceability to Objectives")
doc.table(["Objective (proposal 4.1)", "Requirements"], [
    ["1. Three ternary encoders", "FR-02 to FR-08, FR-15, NFR-01, NFR-03"],
    ["2. Shared four-class space from unpaired data", "FR-16, FR-18, FR-24"],
    ["3. Valid prediction for all seven input combinations", "FR-01, FR-09 to FR-11, NFR-05"],
    ["4. Offline CPU application, evaluated against baselines", "FR-12 to FR-14, FR-20 to FR-23, NFR-02, NFR-04, NFR-06 to NFR-10"],
], widths=[7.0, 9.0], caption="Objectives and the requirements that serve them")
doc.h2("6.4 Relevance to the UN Sustainable Development Goals")
doc.table(["Goal and target", "How the project contributes", "Requirements"], [
    ["SDG 3 Good health and well-being; target 3.2 (end preventable deaths of children under five) and 3.8 (universal "
     "health coverage)", "Pneumonia is a leading infectious cause of death in children under five [1]; the system gives "
     "first-contact staff an evidence-based triage aid where no radiologist or pulmonologist is available, and flags cases "
     "for referral", "FR-01, FR-11, FR-21, NFR-04"],
    ["SDG 9 Industry, innovation and infrastructure; target 9.5 (research and technological capability)",
     "Shows that 1.58-bit multimodal models run on an ordinary CPU laptop without a network, and releases the code, "
     "notebooks and evaluation protocol for reuse", "NFR-01, NFR-02, NFR-11, NFR-12"],
    ["SDG 10 Reduced inequalities; target 10.2 (inclusion irrespective of location)", "Targets rural Basic Health "
     "Units, where about 61 percent of Pakistanis live [3]; works offline with whatever inputs a clinic has, without "
     "paid cloud services", "FR-01, FR-09, NFR-07"],
], widths=[4.6, 8.4, 3.0], caption="Contribution to the Sustainable Development Goals", size=9)
doc.p("These are intended contributions. The system has not been validated on Pakistani patients (Section 6.2), so no "
      "health outcome is claimed.", italic=True)

# ================================================================ 7 Literature review
doc.h1("7. Literature Review")
doc.p("This review covers the four areas the system combines: machine analysis of each modality, extreme low-bit "
      "networks, multimodal learning when inputs are missing or unpaired, and the evaluation pitfalls that decide whether a "
      "reported number can be trusted. For each area it states what is established, what remains open, and what the "
      "requirements of this SRS take from it.")
doc.h2("7.1 Lung-Sound Analysis")
doc.p("The ICBHI 2017 database is the common benchmark: 920 recordings from 126 patients with 6,898 annotated breathing "
      "cycles and an official 60/40 split that keeps patients apart [5]. Most strong methods turn audio into log-Mel "
      "spectrograms and fine-tune image or audio transformers. The Audio Spectrogram Transformer reaches its accuracy through "
      "large-scale pretraining [7], and Patch-Mix contrastive learning on top of it reported an ICBHI score of 62.37 percent "
      "on the official split [8]. A 2025 comparison found that general-purpose audio foundation models reach the ICBHI "
      "baseline when used as fixed feature extractors [53], and the OPERA benchmark released respiratory-specific models "
      "pretrained on about 136,000 samples (over 400 hours of audio) [50]. These models are accurate but large, from tens to hundreds of millions of "
      "parameters, and none is designed for a CPU-only clinic laptop.")
doc.p("Raw-waveform front ends offer a smaller alternative. SincNet learns band-pass filters with two parameters each [9], "
      "so the first layer adapts to the frequencies of crackles and wheezes instead of fixing a spectrogram resolution in "
      "advance. Selective state-space models such as Mamba process long sequences in linear time [10], and Mamba-3 adds an "
      "exponential-trapezoidal update and complex-valued state tracking [11]. The proposal combined a SincNet front end, a "
      "ternary convolutional stage and state-space blocks, and that design is implemented in the integration package. The "
      "trained audio branch kept the state-space backbone but replaced the learned front end by a fixed log-Mel "
      "spectrogram restricted to the lung band at 4 kHz, after controlled comparisons on the same patients, and learns "
      "from Audio DASS [" + str(REF_DASS) + "], a state-space audio model pretrained on AudioSet, by knowledge distillation "
      "(SDS Sections 5.3.1 and 8).")
doc.p("Two findings shape the audio requirements. First, ICBHI is confounded by recording device: 122 of its 126 patients "
      "were recorded with a single device, so a model may end up telling devices apart "
      "instead of diseases, as the authors who found this point out [52]. Second, the dataset is small at the patient level: it has six "
      "pneumonia and two LRTI patients [51]. Requirements FR-02 (one band for every dataset), FR-23 (per-dataset results, "
      "leave-one-dataset-out, a dataset probe) and NFR-04 (pneumonia sensitivity treated as exploratory for audio) follow "
      "directly from these two facts.")
doc.h2("7.2 Chest-Radiograph Analysis")
doc.p("NIH ChestX-ray14 provides 112,120 frontal radiographs of 30,805 patients with 14 findings mined from reports [12], "
      "and the Kermany set provides 5,856 paediatric radiographs labelled normal or pneumonia [13]. CheXNet showed that a "
      "DenseNet-121 trained on ChestX-ray14 can detect pneumonia at a level comparable with radiologists on that dataset "
      "[14]. Vision transformers need either very large datasets [15] or distillation and strong augmentation [16] to work "
      "well; DeiT-Tiny, with 192 dimensions and 3 heads, is the smallest standard configuration and matches the shape of the "
      "radiograph encoder used here. ViT-1.58b showed that ternary vision transformers stay close to full precision on "
      "ImageNet [17], and BitMedViT reached 86 percent average accuracy on MedMNIST with a 43-fold smaller model [18]. "
      "Neither combines radiographs with other clinical inputs. The radiograph requirements (FR-04, FR-08) and the design "
      "decision to pre-train the teacher on ChestX-ray14 follow from this work.")
doc.h2("7.3 Structured Triage Data")
doc.p("Clinical text models such as Bio_ClinicalBERT (110 million parameters) [19] and medical small language models with "
      "7 to 8 billion parameters [20] are built for free text. At a rural facility, however, the record is a short checklist "
      "of vital signs and danger signs, as in the WHO IMCI chart booklet [21] and the TIMCI evaluation of pulse oximetry and "
      "decision support in primary care [22]. The system therefore represents a record as at most 16 tokens from a fixed "
      "vocabulary and distils a fine-tuned Bio_ClinicalBERT into a six-layer ternary transformer, using logit distillation "
      "[32] and layer matching in the style of TinyBERT [33]. Training uses the NHAMCS emergency-department files [23], which "
      "contain triage vital signs and ICD-10 diagnoses and are openly available; MIMIC-IV-ED [24] was planned but requires "
      "credentialed access.")
doc.h2("7.4 Extreme Low-Bit Networks")
doc.p("Rounding has no useful gradient, so training at very low precision passes the gradient straight through the "
      "rounding step during quantization-aware training [28]. "
      "TernaryBERT showed that distillation keeps a ternary BERT close to full precision [29]. BitNet b1.58 constrains "
      "weights to {-1, 0, +1} with an absolute-mean scale and quantizes activations to 8 bits per token; its 3-billion-parameter "
      "model performed on par with a full-precision LLaMA of the same size, and matrix multiplication was estimated to use "
      "71.4 times less energy [25]. The later 2B4T report uses SubLN normalisation, removes all bias terms and trains from "
      "scratch with a two-stage learning-rate schedule [26]. Optimised CPU kernels give 1.37 to 5.07 times speed-ups on ARM and "
      "2.37 to 6.17 times on x86 [27]. For state-space models the picture is less settled: Bi-Mamba keeps the recurrence "
      "parameters at higher precision while binarising projections [30], and post-training work on Mamba finds that methods "
      "built for transformers transfer poorly, largely because of outliers in the output of the state-space scan [31]. These results set the precision map of the "
      "design (NFR-01) and motivate the option to keep the step-size and state projections at 8 bits.")
doc.h2("7.5 Multimodal Learning with Missing or Unpaired Inputs")
doc.p("Multimodal medical AI combines complementary evidence [44], but most methods assume that every input is present "
      "and degrade when one is missing [34]. Three ideas recur in the fixes: "
      "randomly hiding inputs while training [37], models that take an unordered set of any size [38], and per-class "
      "prototypes that pull the encoders into one space [39]. Learning without "
      "paired data is more recent: Gupta et al. found that when encoders share weights, unpaired "
      "data of one kind can still help a model of another kind, and they named the combination with missing modalities as future work [35]; Kim and Kim predict "
      "the embedding of a missing modality from separately trained unimodal models [36]. Trusted multi-view classification "
      "fuses per-view evidence with Dempster-Shafer theory and provides per-view uncertainty [41]. The two systems closest "
      "to ours are respiratory: RespLLM feeds breathing audio, patient details and symptoms into a large language model "
      "[42], while MultiSense-Pneumo merges cough and speech audio, symptoms and chest X-rays using weights chosen by "
      "hand [43].")
doc.p("Because the public datasets share no patients, fusion here is trained on pseudo-sets of same-class samples from "
      "different patients. Such sets satisfy, by construction, the assumption that the inputs are independent given the "
      "class, which is exactly the assumption of a naive-Bayes or product-of-experts combination. FR-22 therefore adds that "
      "parameter-free rule as a baseline, and NFR-05 requires the learned fusion to be compared with it.")
doc.h2("7.6 Evaluation Practice")
doc.p("A 2026 benchmark showed how much evaluation design matters: splitting ICBHI by breathing cycle let recordings of "
      "the same patient appear in training and test sets and produced near-perfect scores, while patient-level folds "
      "reduced the macro-F1 of the same model from 0.98 to 0.50 [51]. Its protocol (patients of each class dealt to five folds, "
      "repeated with three seeds, patient-level averaging, patient-level bootstrap intervals) is the protocol adopted by FR-17 "
      "and FR-20. Temperature scaling [40] is the standard post-hoc calibration, and exact binomial intervals [55] are used for "
      "class recalls measured on few patients.")
doc.h2("7.7 Comparison and Research Gap")
doc.table(["Work", "Modalities", "Precision / size", "Missing inputs", "Limitation for this setting"], [
    ["AST, Patch-Mix [7], [8]", "Audio", "FP32, about 87 M parameters", "n/a", "Too large for a CPU-only laptop"],
    ["OPERA [50], foundation models [53]", "Audio", "FP32, large", "n/a", "Large; respiratory data only"],
    ["CheXNet [14]", "Radiograph", "FP32 DenseNet-121", "n/a", "Single modality, server-class model"],
    ["ViT-1.58b [17], BitMedViT [18]", "Image", "Ternary", "n/a", "Images only"],
    ["Bio_ClinicalBERT [19], Meerkat [20]", "Clinical text", "110 M to 8 B parameters", "n/a", "Free text; too large"],
    ["BitNet b1.58 [25], [26]", "Language", "Ternary", "n/a", "Not applied to clinical audio or structured data"],
    ["Unpaired learning [35], [36]", "General", "FP32", "Partly", "Missing inputs at test time left open"],
    ["RespLLM [42]", "Audio + text", "LLM", "Partly", "No radiographs; large"],
    ["MultiSense-Pneumo [43]", "Cough, speech, symptoms, radiograph", "Laptop-class", "Yes", "Hand-set fusion weights"],
    ["This project", "Lung sounds, radiograph, triage record", "Ternary, about 3.4 MB", "Yes, learned reliability",
     "Fusion learned on pseudo-sets (stated)"],
], widths=[3.6, 2.9, 3.0, 2.3, 4.2], caption="Existing work and the gap addressed", size=8.5)
doc.p("No published system combines lung auscultation, chest radiographs and structured triage data in one compact model "
      "that runs offline, accepts any subset of inputs and is trained only on separate public datasets. Two research "
      "questions remain open and are the subject of this project: whether ternary encoders keep the accuracy of their "
      "full-precision teachers on clinical audio, radiographs and structured data (RQ1), and how to combine such encoders "
      "when each was trained on a different dataset and any input may be absent at diagnosis time (RQ2).")

# ================================================================ Appendices
doc.h1("Appendix A: Glossary")
doc.table(["Term", "Meaning"], [
    ["BHU / RHC", "Basic Health Unit / Rural Health Centre, the first public care level in rural Pakistan"],
    ["Ternary weights, W1.58A8", "Weights in {-1, 0, +1} (log2 3 = 1.58 bits) with 8-bit activations"],
    ["QAT", "Quantization-aware training: the network is trained with the quantizer in the forward pass"],
    ["Teacher / student", "Full-precision model / ternary model trained to imitate it (distillation)"],
    ["Branch", "The encoder and classifier of one input modality"],
    ["Pseudo-set", "One sample per modality of the same class, drawn from different patients, used to train fusion"],
    ["Macro-F1", "Mean of the per-class F1 scores, so each class counts equally"],
    ["AUROC, ECE", "Area under the ROC curve; expected calibration error"],
    ["ICBHI score", "Mean of sensitivity and specificity over the four cycle classes of ICBHI 2017"],
    ["Leave-one-dataset-out", "Training on all datasets but one and testing on the one left out"],
    ["CLAHE", "Contrast-limited adaptive histogram equalisation [47]"],
    ["NHAMCS", "National Hospital Ambulatory Medical Care Survey (US CDC)"],
    ["Radiograph / chest X-ray", "The same input; the documents use both words. The X-ray branch is owned by Hassaan"],
    ["Class names", "The system always reports four classes. Audio branch: Healthy, COPD, Pneumonia (three classes; Others is 0). X-ray branch: Healthy, COPD, Pneumonia, Others (four, all learned since 16 December). Text branch and engine: normal, pneumonia, COPD, other respiratory. Healthy = normal; Others = other respiratory; the order adapter is FR-18"],
    ["Answer or refer", "The system gives a class only when its confidence passes the class threshold; otherwise it refers the patient to a clinician"],
    ["MVS", "Minimum viable solution: the smallest working system that runs the core use case end to end"],
    ["State-space model, Mamba", "A sequence model that reads its input step by step through a learned recurrence, in linear time; Mamba makes the recurrence input-dependent"],
    ["Packed size", "File size with ternary weights stored at 2 bits each (four weights per byte)"],
    ["Edge device", "The computer at the clinic that runs the system offline; here an ordinary team laptop without a GPU"],
], widths=[4.0, 12.0], caption="Glossary")
doc.h1("Appendix B: To Be Determined List")
doc.numbered([
    "TBD-1: Referral threshold of FR-21 for the full system, to be chosen on validation data after fusion training.",
    "TBD-2: Measured values of NFR-03 and NFR-04 for the radiograph branch, which needs an FP32 radiograph teacher; "
    "audio was measured on 9 December 2026 and text on 13 December 2026.",
    "TBD-3: NFR-05 results for the six incomplete input combinations (needs the three trained branches).",
    "TBD-4: Review of the requirements by a practising clinician (medical officer or pulmonologist), to confirm the input "
    "fields and the referral rule. Planned for Semester 8.",
    "TBD-5: Agreement within the team on how each member's branch pipeline exposes the interface of FR-18 (class order and "
    "256-dimensional embedding). Proposed on 13 December 2026: one class order (normal, pneumonia, COPD, other), "
    "the audio branch (three classes) maps to it with 'other' set to 0, and the referral flag kept separate from the class. "
    "Implemented in the engine on 16 December 2026 (export/members.py, TC-S06); the members still have to confirm it.",
    "TBD-6: Radiograph design for the final system. ChestX-ray14 pre-training with a teacher was done on 16 December "
    "2026 (one seed); still open: removing the dataset shortcut (D-11), whether to add ImageNet (DeiT) initialisation, "
    "and supervisor approval for TBX11K.",
    "TBD-7: Audio input rate at integration: the trained audio branch reads 4 kHz audio while FR-02 states 16 kHz for "
    "the integration package. Since 16 December 2026 the engine passes the recording at its own rate to the audio "
    "pipeline, which resamples it to 4 kHz (TC-S06); FR-02 is to be revised to 4 kHz when the audio branch is "
    "retrained in the engine format.",
])
doc.h1("Appendix C: Change Log since the Proposal Defense")
doc.table(["Date", "Change", "Reason", "Affected"], CHANGES, widths=[2.0, 6.6, 5.4, 2.0],
          caption="Changes to requirements since the Proposal Defense", size=8.5)
doc.ai_disclosure("Appendix D:")
used = cite_only_used(doc.d, REFS)
doc.h1("References")
doc.references(used)
print(doc.save("Ternary_Diagnostic_SRS_and_Literature_Review_v1.4.docx"))
