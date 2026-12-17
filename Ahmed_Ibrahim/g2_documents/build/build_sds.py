"""System Design Specification (structure after IEEE Std 1016)."""

from __future__ import annotations

from docgen import Doc, cite_only_used
from pipelines import AUDIO as PIPE_AUDIO, ENGINE as PIPE_ENGINE_ROOT, ENGINE_STEPS as PIPE_ENGINE_STEPS, IMAGE as PIPE_IMAGE, TEXT as PIPE_TEXT
from spec import EDGE_IMAGE_NOTE, EDGE, EDGE_BASELINE_MB, EDGE_DEVICE, EDGE_HEADERS, EDGE_ROWS, EDGE_SYSTEM_MS, FR, N_TESTS, NFR, REF_BRACETS, REF_DASS, REF_LOGIT_ADJ, REF_TBX11K, REFS, SIZE_ROWS

doc = Doc("SDS", "System Design Specification")
doc.contents()
doc.revision_history([
    ["Team Ternary-Diagnostic", "2026-10-01", "High-level architecture in the FYP-1 proposal (proposal Figure 1).", "0.9"],
    ["Team Ternary-Diagnostic", "2026-12-04", "Complete design for the Mid Defense: components, detailed design, "
     "interfaces, decisions and alternatives, traceability to the SRS.", "1.0"],
    ["Team Ternary-Diagnostic", "2026-12-10", "Aligned with SRS 1.1; list of tables corrected.", "1.1"],
    ["Team Ternary-Diagnostic", "2026-12-13", "Audio and radiograph branches described as built and trained (Section "
     "5.3, components C12 and C13, decisions, MVS table); engine encoders marked as untrained reference encoders.", "1.2"],
    ["Team Ternary-Diagnostic", "2026-12-14", "Checked against the department's SDS structure: design methodology and "
     "process model (1.5), assumptions and apportioning of requirements (2.2, 2.3), activity, state-transition and "
     "data-flow models (5.8 to 5.10), user interface design with screens and screen objects (6.4, 6.5); figure "
     "numbers updated; Reviewed By table added.", "1.3"],
    ["Team Ternary-Diagnostic", "2026-12-15", "Section 5.11 added: the three branch pipelines and the engine step by step as built, "
     "with step diagrams; run-time input-quality checks and referral decision (5.11.5); architecture figure shows "
     "the trained branch designs; Section 5.6 rewritten as performance and edge design with the members' pipelines "
     "measured on the team laptop (Section 5.6). 16 Dec: the members' pipelines run in the engine "
     "(MemberPipelineEngine, component C7, Sections 5.11.4 and 10); after Furqan's audit: distillation weights per "
     "stage (5.3.1), BRACETS in Table 5, audio trade-off in Section 8, C12 traced to FR-21, NFR-02, NFR-06; "
     "Furqan's trained audio file runs in the engine. 17 Dec: radiograph teacher-student run of 16 Dec (Section 5.3.2, decisions, MVS table). Diagrams of Sections 3.3, 3.4, 4.1, 4.2 and 5.1 explained in full; data model figure redrawn. Hassaan's trained radiograph student runs in the engine (17 Dec); radiograph branch described as the four-class model (Section 5.3.2, its pipeline table, decisions).", "1.4"],
])
doc.review_table()
doc.start_body()

# ================================================================ 1
doc.h1("1. Introduction")
doc.h2("1.1 Purpose")
doc.p("This document describes how Ternary-Diagnostic is built to meet the requirements in the Software Requirements "
      "Specification (SRS) version 1.4. It gives the architecture, the detailed design of each component, the interfaces "
      "between them and the reasons for the main design decisions. Requirement identifiers (FR-nn, NFR-nn) are those of the "
      "SRS; the Test Plan uses the same identifiers.")
doc.h2("1.2 Scope")
doc.p("The design covers the inference system that runs in the clinic (input preparation, the three ternary encoders, "
      "the integration layer, the runtime engine and the local interface) and the training and evaluation system that "
      "produces the model package. The structure of this document follows IEEE Std 1016 [57].")
doc.h2("1.3 Definitions")
doc.p("Terms are defined in Appendix A of the SRS. In addition: an embedding z_m is the 256-dimensional output of the "
      "encoder of modality m; the availability mask a_m is 1 when modality m is present and 0 otherwise; a phase is one step "
      "of the training workflow run by one command.")
doc.h2("1.4 Design Overview")
doc.p("The system is a set of independent modality branches that meet in one integration layer. Each branch turns one raw "
      "input into an embedding and its own class probabilities, so the system can answer with any subset of inputs. All "
      "heavy layers use ternary weights and 8-bit activations, which keeps the model under 4 MB (3.44 MB measured for the integration package with the reference encoders; about 3.1 MB estimated with the trained 0.438 MB audio model) and lets it run on a "
      "CPU. The same Python package holds the training workflow, so the code that is evaluated is the code that is deployed.")
doc.p("Each member develops their branch in their own pipeline, and the branch is designed here as it was built and "
      "trained. On 13 December 2026: the text branch (Ahmed Ibrahim) is trained inside the integration package; the audio "
      "branch (Furqan Ahmad Basra) is trained in its own pipeline (component C12) with a log-Mel front end; the radiograph "
      "branch (Malik Muhammad Hassaan) has a first model trained in its own pipeline (C13), and on 16 December a teacher "
      "and a distilled ternary student in his branch. The integration package also "
      "contains a SincNet audio encoder (C2) and a DeiT-initialised radiograph encoder (C3); they implement the proposal's "
      "original branch designs, are fully tested, and have not been trained. The trained branch models join the "
      "integration layer through the interface of Section 6.1.")
doc.h2("1.5 Design Methodology and Software Process Model")
doc.p("The software is designed with object-oriented methods. Every model part is a class with one "
      "responsibility (an encoder, a quantized layer, a fusion module, a tokenizer), built from PyTorch modules, and the "
      "classes meet through small, typed interfaces: the branch interface contract of Section 6.1, the DiagnosisResult "
      "record and the model-package format. Encapsulation lets a branch be retrained or replaced without changing its "
      "callers; inheritance is used only where behaviour is shared (BitLinear and BitConv1d share the quantizer; the three "
      "encoders expose the same embed() method). Section 4.1 gives the class diagram.", bold_lead="Design methodology.")
doc.p("Development follows an iterative and incremental model (Figure 1). The proposal's seven milestones (M1 to M7) "
      "fix what each semester delivers; inside a milestone, each member repeats a short cycle on their own branch: plan "
      "the increment, implement it with unit tests, train on Colab, evaluate into a JSON report, then review and re-plan. "
      "The three branches meet at the interface contract rather than through shared code; when they were merged into "
      "one integration branch on 13 December 2026, the full automated suite was run on the merged code (" + str(N_TESTS) +
      " tests, 0 failures). The model was chosen over a sequential (waterfall) process because training results decide "
      "the next step: the audio branch moved from the proposal's 16 kHz SincNet to a 4 kHz log-Mel front end after "
      "fold-1 ablations (Section 8), the text cohort was rebuilt after a label shortcut was found (14 October), and the "
      "class scope of each branch was fixed after the three- and four-class audio comparison (13 December). Every such "
      "change is dated in the SRS change log (Appendix C).", bold_lead="Software process model.")
doc.figure("fig_process_model.png", "Process model: milestones and the increment cycle run on each branch")

# ================================================================ 2
doc.h1("2. Design Goals and Constraints")
doc.h2("2.1 Design Goals")
doc.table(["Goal", "Driving requirements", "How the design meets it"], [
    ["Small model", "NFR-01", "Ternary weights packed at 2 bits; only 1-D parameters and the small integration layer at "
     "higher precision (Section 5.2)"],
    ["Fast CPU inference", "NFR-02, NFR-10", "Compact encoders; at most 2 audio windows; encoders run only for inputs that "
     "are present (Section 5.6)"],
    ["Any input combination", "FR-01, FR-09, NFR-05", "Independent branches, availability mask, set fusion without "
     "imputation (Section 5.5)"],
    ["Accuracy close to full precision", "NFR-03, NFR-04", "Quantization-aware training with distillation from FP32 "
     "teachers; teachers pre-trained where data allows (Section 5.4)"],
    ["Trustworthy evidence", "FR-17, FR-20, FR-23", "Patient-level splits written once; patient-level cross-validation and "
     "dataset-shortcut checks (Section 5.7)"],
    ["Offline and private", "NFR-07, NFR-08", "Local server on 127.0.0.1; no storage of inputs (Section 7)"],
    ["Portable", "NFR-11", "Plain PyTorch implementation of the state-space scan; no custom CUDA kernels"],
], widths=[3.2, 3.2, 9.6], caption="Design goals", size=9)
doc.h2("2.2 Constraints, Assumptions and Dependencies")
doc.bullets([
    "**Hardware:** the clinic laptop has a CPU only and 8 GB of memory; training runs on a free or paid Colab T4 GPU "
    "with sessions that can end at any time, so every phase must be restartable (Section 3.4).",
    "**Data:** only public datasets are used; no dataset pairs the three modalities for the same patient, so fusion is "
    "trained on class-consistent pseudo-sets (FR-24) and its results carry that caveat. Credentialed MIMIC-IV-ED access "
    "was not available, so the text branch uses NHAMCS (SRS change log, 6 October).",
    "**Populations:** the datasets come from different countries and age groups (Kermany is paediatric; NHAMCS is "
    "from the United States), so field accuracy in Pakistan is unknown until local validation (Section 11).",
    "**Regulatory and ethical:** the system is decision support only and never prescribes treatment (NFR-09); no "
    "patient data leave the laptop (NFR-07, NFR-08).",
    "**Dependencies:** Python 3.10 or later, PyTorch, NumPy, SciPy, pandas, Pillow and PyYAML at inference; Gradio for the interface; "
    "transformers, timm and scikit-learn for training only. The members' pipelines (C12, C13) depend on the shared "
    "class order and interface contract (Section 6.1).",
])
doc.h2("2.3 Apportioning of Requirements")
doc.p("Requirements are assigned to increments by priority and by what the Mid Defense must show. All 24 functional "
      "requirements are implemented in code; what remains is training, packaging and evaluation with real data.")
doc.table(["Increment", "Requirements", "Content", "State on 14 Dec 2026"], [
    ["1. Minimum viable solution (FYDP-I, Mid Defense)", "FR-01 to FR-08, FR-11 to FR-20, FR-22, FR-23; NFR-01, "
     "NFR-02, NFR-07 to NFR-13", "Input preparation, three ternary branches, averaging fusion, local interface, command "
     "line, package, splits, evaluation with intervals, baselines", "Implemented and tested; trained text and audio "
     "students; first radiograph model; interface demonstration TC-S01 passed"],
    ["2. Learned fusion (FYDP-II, M4)", "FR-09, FR-10, FR-24; NFR-05, NFR-06", "Alignment, calibration, reliability "
     "heads, set fusion trained on pseudo-sets", "Implemented and tested with random and partly trained weights; "
     "training after the three branches are final"],
    ["3. Evaluation and safety (FYDP-II, M5, M6)", "FR-21; NFR-03, NFR-04 on more seeds for the radiograph", "Selective "
     "prediction on every branch, CPU benchmark with trained weights, industrial evaluation", "Selective prediction "
     "done for text (FR-21 partial); rest planned"],
    ["Future (outside FYDP)", "-", "Local clinical validation, MIMIC-IV-ED if access is granted, paired multimodal data",
     "Not planned within the project"],
], widths=[3.6, 3.8, 4.8, 3.8], caption="Apportioning of requirements to increments", size=8.5)

# ================================================================ 3
doc.h1("3. Architectural Design")
doc.h2("3.1 Architectural Style")
doc.p("The inference system follows a pipe-and-filter style inside each branch (load, prepare, encode) and a layered "
      "style overall: input preparation, encoders, integration, presentation. Branches are plug-in components behind one "
      "interface (Section 6.1), so a branch can be retrained or replaced without touching the others. The training system "
      "is a sequence of phases that communicate only through files (checkpoints, split files and reports), which makes "
      "every phase restartable and auditable. Figure 2 shows the inference path.")
doc.figure("fig_architecture.png", "Architecture of the inference path")
doc.h2("3.2 Components")
doc.table(["ID", "Component", "Responsibility", "Code (ternary_diagnostic/)"], [
    ["C1", "Input preparation", "Read and convert audio, radiographs and triage records; quality features", "preprocessing/, models/text/tokenizer.py"],
    ["C2", "Audio reference encoder (untrained)", "SincNet, ternary 1D CNN, state-space blocks, pooling", "models/audio/"],
    ["C3", "Radiograph reference encoder (untrained)", "Ternary vision transformer; ImageNet / ChestX-ray14 initialisation",
     "models/image/"],
    ["C4", "Text encoder", "Ternary transformer over triage tokens; Bio_ClinicalBERT teacher", "models/text/"],
    ["C5", "Quantization", "Ternary and INT8 layers, integer path, 2-bit packing, size accounting", "quantization/"],
    ["C6", "Integration and fusion", "Projectors, shared adapter, prototypes, temperatures, reliability heads, set fusion, "
     "conflict detection", "models/fusion/, models/system.py"],
    ["C7", "Runtime and interface", "DiagnosisEngine; MemberPipelineEngine (runs the members' own pipelines, C12 and "
     "C13); Gradio interface; command line", "export/runtime.py, export/members.py, app/, cli.py"],
    ["C8", "Model package", "Export and reload of the deployable model", "export/package.py"],
    ["C9", "Data and splits", "Dataset readers, label ontology, patient-level splits, cross-validation folds, pseudo-sets",
     "data/"],
    ["C10", "Training workflow", "Phases, losses, trainer, configuration", "pipelines/, losses/, training/, config.py"],
    ["C11", "Evaluation and baselines", "Metrics, intervals, reports, baselines, dataset probe", "evaluation/, baselines/, tools/"],
    ["C12", "Audio pipeline (trained branch)", "4 kHz preprocessing, log-Mel front end, Mamba student, teacher "
     "distillation, 1.58-bit QAT, 5-fold evaluation", "Furqan_Basra/project_fyp/audio_pipeline"],
    ["C13", "Radiograph pipeline (trained branch)", "Six-step pipeline: input, quality flags, CLAHE, ternary ViT, "
     "decision rule with referral, output", "Malik_Hassaan/image_pipeline"],
], widths=[1.0, 3.2, 7.0, 4.8], caption="Components (C1 to C11 in Ahmed_Ibrahim/implementation/ternary_diagnostic)", size=8.5)
doc.h2("3.3 Deployment View")
doc.p("Two nodes are involved (Figure 3). Training runs on Google Colab with a T4 GPU; checkpoints, split files and reports "
      "are kept on Google Drive. The clinic laptop receives one file, the model package, and runs the engine and the "
      "interface locally. The two nodes are never connected during clinical use.")
doc.figure("fig_deployment.png", "Deployment view")
doc.p("The left node holds everything needed to train: the ternary_diagnostic package with its pipelines and "
      "configuration files, the public datasets (Kaggle, NIH, CDC and Mendeley) and Google Drive, where every phase saves "
      "its checkpoints, reports and split files so that a lost Colab session can resume. The right node is the clinic "
      "laptop: a CPU-only machine with 8 GB of memory and no network. It holds the model package (about 3.4 MB, ternary "
      "weights at 2 bits), the DiagnosisEngine and the Gradio interface, which listens only on http://127.0.0.1:7860 and "
      "is never shared. The stethoscope is connected by USB, radiographs arrive as files and the triage record is typed "
      "in. The only link between the nodes is one copy of the package, by USB stick or download, before the laptop is "
      "used; updating the model means replacing that one file. Because no patient data leaves the laptop, the offline "
      "requirement (NFR-07) and the privacy constraints of SRS Section 6.2 follow from this deployment, and the offline "
      "test (TC-S02) checks it by blocking every network socket during a diagnosis.")
doc.h2("3.4 Training Workflow")
doc.p("Figure 4 shows the phases. Each phase is started with python -m ternary_diagnostic train --phase <name>, reads the "
      "previous phase's checkpoint and writes its own checkpoint and a JSON report. Baselines and the audio "
      "cross-validation use the same split files as the main workflow.")
doc.figure("fig_training_workflow.png", "Training and evaluation workflow")
doc.p("The nine phases run from left to right. Pretrain teaches the image encoder the 14 findings of ChestX-ray14, "
      "because a small vision transformer learns poorly from a few thousand labelled images. Teachers trains the "
      "full-precision models (Bio_ClinicalBERT for text). Students trains the ternary encoders with quantization-aware "
      "training and distillation from those teachers (Section 5.4). Alignment maps the three embeddings into one shared "
      "space with class prototypes; calibration fits a temperature per branch and the reliability heads on validation "
      "data; fusion trains the set fusion on pseudo-sets; finetune runs a short end-to-end pass with the quantizers on; "
      "evaluate writes metrics with confidence intervals for all seven input subsets; and export writes the 2-bit "
      "package and reloads it to check that its probabilities match (FR-15). The two dashed branches reuse the same "
      "split files: the baselines start from the teacher phase, and the audio cross-validation from the student phase. "
      "On 16 December 2026 the teacher and student phases had run for all three branches (text in this workflow, audio "
      "and radiograph in the members' pipelines, C12 and C13); alignment, calibration of the reliability heads, fusion "
      "and finetune are implemented and tested and wait for the final branch models.")

# ================================================================ 4
doc.h1("4. Detailed Design: Structure and Data")
doc.h2("4.1 Class Design")
doc.p("Figure 5 shows the main classes. UnimodalModel joins an encoder with its classifier head (and, for audio, the "
      "breathing-cycle head used for the ICBHI score and a training-only dataset head). TernaryDiagnostic owns the three "
      "branches and the integration layer. DiagnosisEngine wraps a loaded TernaryDiagnostic for one-patient use. Every "
      "ternary layer is a BitLinear or BitConv1d.")
doc.figure("fig_class_diagram.png", "Class diagram of the main components")
doc.p("Read from the bottom up. BitLinear and BitConv1d are the only ternary layer types: they quantize weights with "
      "absmean to {-1, 0, +1}, activations with absmax to 8 bits, and freeze() switches them to the integer path used "
      "after export. The three encoders are built from them: AudioEncoder (SincNet front end, ternary CNN, four "
      "state-space layers and attentive statistics pooling), ImageEncoder (an INT8 patch embedding and eight ternary "
      "transformer blocks with a class token) and TextEncoder (an INT8 embedding table, six ternary blocks and masked "
      "mean pooling). Each encoder is wrapped by a UnimodalModel with its classifier head; the audio model also has the "
      "breathing-cycle head for the ICBHI score and a source head that is used only in training. TernaryDiagnostic holds "
      "the three UnimodalModels and the integration parts: projectors and the order adapter, class prototypes, three "
      "ReliabilityHeads, the TemperatureScaler and AvailabilityAwareFusion, whose weights follow the reliability scores "
      "and the availability mask (beta is chosen on validation data). Its integrate() method is the single entry point "
      "of fusion. DiagnosisEngine is what the interface and the command line call: it holds the model and the "
      "ClinicalTokenizer (vocabulary v1 with 32 tokens, v2 with 50), prepares each input and returns a DiagnosisResult. "
      "MemberPipelineEngine (export/members.py, Section 5.11.4) offers the same diagnose() call but runs the members' "
      "own audio and radiograph pipelines instead of the reference encoders, so the interface works with either engine.")
doc.h2("4.2 Data Model")
doc.p("Figure 6 shows the records the system works with. Every record carries a patient (or group) identifier, which is "
      "the unit of every split, and a label in the system-wide class order.")
doc.figure("fig_data_model.png", "Data model")
doc.p("Patient / group is the centre of the model because it is the unit of every split (FR-17): a patient, or for "
      "NHAMCS an emergency department in one year, belongs to exactly one of train, validation and test, so no record of "
      "the same person can appear on both sides of an evaluation. Each input type has its own record. An AudioRecord "
      "keeps the file, the label, the source dataset, the duration and the annotated breathing cycles with crackle and "
      "wheeze flags. An ImageRecord keeps the official split of its dataset and the 14 ChestX-ray14 findings; an image "
      "without a four-class label, used only for pre-training, carries -100, the index the loss ignores. A TriageRecord "
      "is one row of the NHAMCS cohort: age, sex, six vital signs, complaints, the ICD-10 codes the label comes from and "
      "the survey year. A ChunkRecord is a five-second piece of a recording from the audio pipeline, with its number of "
      "real (not padded) samples. Every label uses the one class order printed under the figure, and split files are "
      "written once to runs/<name>/splits/<modality>.json and read by every phase and baseline. DiagnosisResult is the "
      "only record produced at run time; it is not stored, because nothing about a patient is kept after the report is "
      "shown.")
doc.h2("4.3 Data Dictionary")
doc.table(["Item", "Type / shape", "Meaning"], [
    ["waveform", "float32 [W, 80000]", "Integration package: W windows of 5 s at 16 kHz, peak-normalised, band 100-2000 Hz. "
     "Trained audio branch (C12): [W, 20000], 5 s at 4 kHz, RMS-normalised, band 100-1,950 Hz (TBD-7)"],
    ["image", "float32 [1, 224, 224]", "CLAHE-enhanced grey-scale radiograph, normalised as (x - 0.5) / 0.25"],
    ["ids, mask", "int64 [L], bool [L]", "Triage tokens (L <= 16) from a 50-token vocabulary and their mask"],
    ["quality", "float32 [3, 6]", "Six quality features per modality, zeros for a missing modality"],
    ["available", "bool [3 modalities]", "Availability mask in the order audio, image, text"],
    ["z_m", "float32 [256]", "Embedding of modality m"],
    ["probabilities", "float32 [4 classes]", "Order: normal, pneumonia, COPD, other respiratory"],
    ["fusion_weights", "float [M]", "Weight of each available modality; sums to 1"],
    ["conflict_warning", "bool", "True when two confident branches disagree (FR-11)"],
    ["splits/<modality>.json", "{train, val, test: [patient ids]}", "Written once per run and reused (FR-17)"],
    ["reports/<name>.json", "JSON", "Metrics, intervals and configuration of each phase"],
    ["package (.pt)", "dict", "format_version, configuration, class names, packed tensors, buffers (Section 6.3)"],
], widths=[3.4, 4.4, 8.2], caption="Data dictionary", size=8.5)
doc.h2("4.4 Label Ontology")
doc.table(["Source", "normal (0)", "pneumonia (1)", "COPD (2)", "other respiratory (3)", "excluded"], [
    ["ICBHI", "Healthy", "Pneumonia, LRTI", "COPD", "URTI, bronchiectasis, bronchiolitis, asthma", "-"],
    ["KAUH", "N (normal)", "Pneumonia", "COPD", "Asthma, bronchitis/BRON, pleural effusion, lung fibrosis",
     "Heart failure (KAUH_005, KAUH_007 also have COPD); KAUH_076 (copy of KAUH_077)"],
    ["BRACETS", "Healthy", "Infection (a broad proxy)", "COPD", "-", "Other diagnoses (audio branch, 46 patients kept)"],
    ["ChestX-ray14", "No Finding", "Pneumonia, Consolidation", "Emphysema", "Effusion, Infiltration, Atelectasis, "
     "Fibrosis", "Only other findings"],
    ["Kermany", "NORMAL", "PNEUMONIA (bacterial, viral)", "-", "-", "-"],
    ["NHAMCS (ICD-10)", "Respiratory complaint, no J code", "J12-J18, J22", "J43, J44", "Other J codes; COVID-19 "
     "(U07) labelled normal", "No respiratory complaint"],
], widths=[2.4, 2.6, 2.7, 1.8, 4.3, 2.2], caption="Mapping of source labels to the system's four classes", size=8)
doc.p("Multi-label radiographs take the highest-priority class (pneumonia, then COPD, then other). Pipelines that number "
      "the classes differently are converted by an adapter; the audio-chunk adapter maps healthy, COPD, pneumonia, other "
      "(0-3) to 0, 2, 1, 3.")

# ================================================================ 5
doc.h1("5. Detailed Design: Behaviour and Algorithms")
doc.h2("5.1 Diagnosis Sequence")
doc.p("Figure 7 shows one diagnosis. The engine prepares each available input, runs only the encoders whose input is "
      "present, and passes the embeddings, the availability mask and the quality features to the integration layer. A "
      "missing input receives a zero embedding and availability 0, so its fusion weight is exactly zero.")
doc.figure("fig_sequence_diagnosis.png", "Sequence of one diagnosis")
doc.p("The figure follows one request from left to right and back. (1) The health worker gives any subset of the "
      "three inputs to the Gradio interface, which calls diagnose(audio, image, record). (2) The engine asks the "
      "preprocessing functions to prepare each input that is present: windows for the recording, CLAHE and resizing for "
      "the radiograph, tokens for the triage record. They return tensors and the quality features of FR-07. (3) The "
      "engine calls embed() only on the branches whose input exists, and each returns a 256-value embedding. (4) "
      "integrate() receives the embeddings, the availability mask and the quality features, and returns the class "
      "probabilities, the fusion weights and the conflict flag. (5) The engine adds the processing time, applies the "
      "referral rules of FR-21 (low confidence, poor input, conflict, or no class reaching a majority) and returns the "
      "DiagnosisResult, which the interface shows with the decision first, then the probabilities, the evidence table "
      "and any warning. A missing input never enters steps 2 to 4 as data: it is represented only by availability 0, "
      "so its weight is exactly zero.")
doc.h2("5.2 Quantization Design")
doc.p("Every ternary layer stores full-precision latent weights during training and uses their ternary version in the "
      "forward pass; gradients pass through the rounding with the straight-through estimator [28]. For a weight matrix W "
      "with n x m entries and an activation vector x (one token):")
doc.equation("gamma = (1 / nm) * sum |W_ij| ;   W_q = RoundClip(W / (gamma + eps), -1, +1)", "1")
doc.equation("x_q = Clip(Round(127 * x / max|x|), -128, 127)", "2")
doc.equation("y = (W_q . x_q) * (max|x| / 127) * gamma", "3")
doc.p("Equation (3) is the frozen integer path used after export: the product of a ternary matrix and an 8-bit vector "
      "needs only additions and subtractions, followed by one rescaling. Table 6 lists the storage precision of each kind "
      "of parameter; the size report and the exporter read the same rules, so the reported size equals the file content.")
doc.table(["Parameter kind", "Precision", "Examples"], [
    ["Weights of BitLinear / BitConv1d", "Ternary, 2 bits", "Attention and MLP projections, ternary CNN, SSM in/out projections"],
    ["Other 2-D weights", "INT8 per output channel", "Patch embedding, token embeddings, projectors, classifier heads, "
     "optional SSM step-size/B/C projection"],
    ["1-D parameters and scales", "FP16", "Biases, normalisation weights, SincNet cut-offs, A, D, dt bias, rotation phase"],
], widths=[4.6, 3.6, 7.8], caption="Precision map", size=9)
doc.table(["Component", "Parameters", "Ternary share", "FP32 (MB)", "Deployed (MB)"], SIZE_ROWS,
          widths=[5.0, 2.8, 2.6, 2.6, 3.0], caption="Model size in the deployment configuration (measured 4 Dec 2026)", size=9)
doc.h2("5.3 Branch Designs")
doc.h3("5.3.1 Audio branch")
doc.p("Recordings of ICBHI [5], KAUH [6] and BRACETS [" + str(REF_BRACETS) + "] are "
      "resampled to 4 kHz (KAUH is recorded at 4 kHz, so a higher rate would leave an empty band that identifies the "
      "hospital), band-passed at 100-1,950 Hz with a zero-phase Butterworth filter, cut into 5 s windows (20,000 samples, "
      "zero-padded with a validity mask) and RMS-normalised. The front end has no learned parameters: a 64-bin Slaney "
      "log-Mel spectrogram over 50-2,000 Hz with a 64 ms Hann window gives 64 x 157 values, with 25 Hz bins below 1 kHz "
      "where crackles and wheezes lie. A two-layer Conv1d stem with GroupNorm (148,224 parameters) halves the time axis to "
      "79 steps of 192 channels; four Mamba blocks [10] alternate forward and backward direction (1,007,616 parameters); "
      "masked pooling (0.7 x mean + 0.3 x mean of the top 8 steps) ignores padding; a linear layer gives the 256-value "
      "embedding and a head the three classes normal, COPD and pneumonia (in the system's four classes, other "
      "respiratory is 0 for this branch). A recording's logits are averaged from window to "
      "channel to recording to patient. The FP32 student (1.21 M parameters, 4.66 MB) is distilled per fold from an Audio "
      "DASS-Small teacher [" + str(REF_DASS) + "] (29.5 M parameters, AudioSet-pretrained, 112.71 MB) with 0.50 x "
      "logit-adjusted cross-entropy [" + str(REF_LOGIT_ADJ) + "] + 0.50 x KL divergence (T = 3) + 0.30 x cosine feature "
      "alignment and a 0.20-weighted crackle/wheeze auxiliary head; the 1.58-bit stage shifts the weights to 0.45 x "
      "cross-entropy + 0.55 x KL. Quantization-aware training then moves 93.7 % of the "
      "weights to {-1, 0, +1} over a four-epoch ramp, with 8-bit activations; the 2-bit packed file is 0.438 MB.", bold_lead="As built and trained (C12).")
doc.p("This is the proposal's original raw-waveform "
      "design, kept implemented and tested as the fallback and for the comparison with the trained branch:", bold_lead="Reference encoder in the integration package (C2, not trained).")
doc.p("A 5 s window (80,000 samples) enters 80 SincNet band-pass filters (kernel 251, stride 10) whose cut-offs are "
      "learned [9]. Three ternary residual blocks (96, 128 and 192 channels, stride 2 each) reduce the window to 1,000 "
      "steps; a ternary projection maps them to 256 dimensions. Four state-space layers follow, each run forwards and on "
      "the reversed sequence with shared weights. The layer is a chunked Mamba-2-style scan (state size 16, head size 64, "
      "expansion 2) with two changes taken from Mamba-3 [11]: the exponential-trapezoidal update and a rotary phase on the "
      "state. MIMO and the removal of the short convolution are not implemented, so the block is not the full Mamba-3; a "
      "test checks the chunked scan against a step-by-step recurrence. Attentive statistics pooling (mean and standard "
      "deviation over time) gives the 256-dimensional embedding. The recurrence parameters stay at FP16, and an option keeps "
      "the step-size, B and C projections at INT8 because the recurrence is the part of state-space models that low-bit "
      "quantization disturbs most [30], [31]. A recording is cut into windows; at most two are analysed and their "
      "embeddings averaged.")
doc.h3("5.3.2 Radiograph branch")
doc.p("A PNG or JPEG radiograph is read as 8-bit grey scale; a quality step flags images "
      "smaller than 256 pixels or blank (standard deviation below 5) and sends them to review, never to 'normal'. CLAHE "
      "[47] is applied, the image is resized to 224 x 224 (the aspect ratio is not kept) and scaled to [-1, 1]. A ternary "
      "ViT (16 x 16 patches, 8 blocks, 192 dimensions, 3 heads, MLP ratio 4) uses absmean ternary weights and 8-bit "
      "activations in its attention and MLP layers, with the patch embedding, normalisation, position embedding, projection "
      "and classifier in full precision; a projection gives the 256-value embedding and a linear head four probabilities: "
      "normal, COPD (from the emphysema finding), pneumonia and 'Others' (any other finding, including TB), all four "
      "learned. The decision is the most probable class; only an image that fails the quality step is referred by the "
      "branch, and the out-of-distribution check is a placeholder. Data: ChestX-ray14 [12], Kermany [13] and TBX11K "
      "[" + str(REF_TBX11K) + "], split by patient (fold 0 test, fold 1 validation). Training has three stages: the FP32 "
      "encoder is pre-trained on the 14 ChestX-ray14 findings, an FP32 teacher learns the four classes, and the ternary "
      "student starts from the teacher, switches to ternary weights over three rounds and learns from the labels and the "
      "teacher (weights 0.5 and 0.5, temperature 2). The packed file holds the ternary weights at 2 bits and the rest at "
      "16 bits: 1.25 MB, 11.8 times smaller than FP32. Since 17 December the trained student is in "
      "Malik_Hassaan/image_pipeline and runs in the engine (TC-S06); results and limits are in the Test Plan (TC-E03, "
      "D-11). The first model (12 December) was trained from scratch on three classes and referred the rest by per-class "
      "thresholds; it is superseded.", bold_lead="As built and trained (C13).")
doc.p("The target design, which addresses the "
      "weaknesses of training a small ViT from scratch:", bold_lead="Reference encoder in the integration package (C3, not trained).")
doc.p("The radiograph is enhanced with CLAHE [47] and letterboxed to 224 x 224. A 16 x 16 patch embedding (INT8) feeds "
      "eight pre-norm transformer blocks with 192 dimensions, 3 heads and a 768-wide MLP; the query, key, value, output and "
      "MLP weights are ternary. The class token passes through a final normalisation and a projection to 256 dimensions. "
      "The shape is that of DeiT-Tiny [16], so the FP32 teacher starts from DeiT-Tiny's ImageNet weights; the loader splits "
      "the fused query-key-value matrix, sums the three colour filters of the patch embedding and keeps the first eight "
      "blocks (verified against the reference model: cosine similarity 1.00000 after blocks 1, 4 and 8). The teacher is then "
      "pre-trained on the 14 findings of ChestX-ray14 and fine-tuned on the four classes; the ternary student is distilled "
      "from it. The blocks carry biases because the pretrained weights depend on them (+15 K parameters, about 30 KB).")
doc.h3("5.3.3 Text branch")
doc.p("A triage record becomes at most 16 tokens: age band, sex, banded respiratory rate, SpO2, temperature, heart rate "
      "and systolic pressure, then complaint tokens. The 50-token vocabulary keeps every cut-off of the original 32-token "
      "design and adds finer bands. Diagnosis words are removed from free text before tokenisation (FR-06). The encoder has "
      "an INT8 embedding table and six ternary transformer layers (256 dimensions, 4 heads, FFN 512) without positional "
      "embeddings, because each token already names its field, followed by masked mean pooling. It is distilled from a "
      "fine-tuned Bio_ClinicalBERT [19] that reads a text version of the same record with the raw values.")
doc.h2("5.4 Training Design")
doc.table(["Phase", "Trains", "Loss and data", "Output"], [
    ["pretrain (image)", "FP32 radiograph encoder", "Binary cross-entropy over 14 ChestX-ray14 findings; ImageNet start",
     "teachers/image_pretrain.pt"],
    ["teachers", "FP32 branch models", "Cross-entropy (label smoothing 0.05); audio adds the cycle head and waveform mixing; "
     "text fine-tunes Bio_ClinicalBERT", "teachers/<m>.pt"],
    ["students", "Ternary branch models", "Start from the teacher, FP32 warm-up, then ternary; cross-entropy + "
     "distillation (T = 2) + embedding or layer matching [32], [33]", "students/<m>.pt"],
    ["alignment", "Projectors, adapter, prototypes, heads", "Shared-head and prototype losses plus variance and covariance "
     "terms on alternating single-modality batches; encoders frozen [39]", "system/aligned.pt"],
    ["calibration", "Temperatures, reliability heads", "Temperature by LBFGS on validation logits [40]; reliability heads "
     "learn whether each branch is correct (validation data)", "system/calibrated.pt"],
    ["fusion", "Shared classifier, beta", "Cross-entropy on pseudo-sets with modality dropout 0.4 and 15 % conflicting "
     "sets [37]; beta chosen on validation", "system/fused.pt"],
    ["finetune", "Whole system", "Short ternary fine-tune on pseudo-sets, then recalibration", "system/final.pt"],
    ["evaluate, export", "-", "Metrics, intervals, size, latency; 2-bit package with reload check", "reports/, export/"],
], widths=[2.5, 3.2, 7.2, 3.1], caption="Training phases", size=8.5)
doc.h2("5.5 Fusion Algorithm")
doc.p("For each modality the integration layer computes a shared-space embedding e_m (projector, then the shared "
      "adapter), the calibrated branch logits l_m and a reliability score r_m from e_m, the quality features and the entropy "
      "and top probability of l_m. With the availability mask a_m:")
doc.equation("alpha_m = a_m * exp(r_m) / sum_k a_k * exp(r_k)", "4")
doc.equation("e = sum_m alpha_m * e_m ;   logits = beta * C(e) + (1 - beta) * sum_m alpha_m * l_m", "5")
doc.p("C is the shared classifier and beta is chosen on validation data. A conflict is raised when at least two available "
      "branches have a top probability of at least 0.7 for different classes. Because a missing modality has a_m = 0, "
      "its weight is exactly zero; no imputed value enters the result (FR-09).")
doc.h2("5.6 Performance and Edge Design")
doc.p("The system is designed for edge devices: the CPU-only laptops and desktops found in rural clinics, working "
      "offline. Four design choices serve this. (1) 1.58-bit weights stored in 2 bits, so every branch is 11 to 16 "
      "times smaller than in FP32 and the whole package stays under 4 MB (NFR-01). (2) Small inputs chosen per "
      "modality: 4 kHz audio (a quarter of the samples of 16 kHz), 224 x 224 radiographs and at most 16 text tokens. "
      "(3) Encoders run only for the inputs that are present. (4) No GPU, network or disk writes at inference time "
      "(NFR-07, NFR-08).")
doc.p("Profiling of the integration package on 4 December showed that its reference audio encoder (raw-waveform "
      "SincNet at 16 kHz) cost about 230 ms per 5 s window, so the engine analyses at most two evenly spaced windows "
      "(462 ms per patient with all three inputs, against 1,176 ms with four; D-01).")
doc.p(f"The members' own pipelines were measured on a team laptop on {EDGE['date'][:10]} ({EDGE_DEVICE}) with "
      "tools/edge_benchmark.py, each in its deployment form (table and Figure "
      "8 below). One patient with all three inputs takes {ms:.0f} ms with every chunk of a 20 s recording "
      "analysed, so Furqan's log-Mel model does not need the two-window cap. Python with PyTorch takes {base:.0f} MB "
      "before any model is loaded and the highest process peak is {peak:.0f} MB, so the runtime, not the models, "
      "dominates memory.".format(ms=EDGE_SYSTEM_MS, base=EDGE_BASELINE_MB,
                                 peak=max(v["process_peak_mb"] for v in EDGE["branches"].values())),
      bold_lead="Measured on the edge device.")
doc.table(EDGE_HEADERS, EDGE_ROWS, widths=[3.4, 1.9, 1.4, 1.4, 1.9, 2.2, 2.2, 1.6],
          caption="Edge footprint of the members' pipelines on the team laptop (Test Plan TC-P05)", size=7.5)
doc.p(EDGE_IMAGE_NOTE, bold_lead="Note.")
doc.figure("pipe_edge_budget.png", "Edge budget of the three branch pipelines on the team laptop", 16.0)
doc.p("The 2-bit weights are unpacked to floating point when the package is loaded and multiplied with ordinary "
      "PyTorch kernels, because PyTorch has no ternary kernel. The design therefore saves storage and download size "
      "now; the speed-up that 1.58-bit weights allow (additions instead of multiplications, Section 5.2) needs a "
      "ternary or integer kernel and is planned for Semester 8, together with a smaller runtime (for example ONNX "
      "Runtime) to cut the memory of the runtime itself.", bold_lead="Limit stated openly.")
doc.h2("5.7 Evaluation Design")
doc.p("Split files are written once per run and reused by every phase and baseline. ICBHI and ChestX-ray14 keep their "
      "official test patients; ChestX-ray14 assigns the remaining patients by a hash of the patient identifier, so the "
      "pre-training and four-class stages agree on every patient. Kermany and KAUH are split by patient, NHAMCS by "
      "emergency department and year. Because the audio datasets are small, audio is evaluated by patient-level "
      "cross-validation (patients of each class dealt round-robin to five folds) and by leave-one-dataset-out, following "
      "the leakage-free protocol of [51]; a linear probe on the embeddings measures how well the dataset can be recognised. "
      "Reports give macro-F1 with patient-level bootstrap intervals and per-class recall with exact intervals [55].")
doc.h2("5.8 Activity Models")
doc.p("Figure 9 is the activity diagram of the core use case (SRS UC-1 to UC-5). After the request is checked, the "
      "three branches run as parallel flows between a fork and a join bar; a branch whose input is absent takes the "
      "dashed path and contributes a zero embedding with availability 0, which is how FR-09 is met without imputation. "
      "The decision after integration implements the conflict rule of FR-11; both outcomes end in the same result "
      "report (FR-12), the conflicting one with a referral warning. The empty-request path implements the rejection of "
      "FR-01.")
doc.figure("fig_activity_diagnosis.png", "Activity diagram: diagnosis of one patient", 15.0)
doc.p("Figure 10 is the activity diagram of training one branch (UC-6 to UC-8). The decision node applies the accuracy "
      "retention target of NFR-03 (macro-F1 within 5 points of the FP32 teacher); a student below the target takes the "
      "tested fallback of Section 11 and is trained again, and the shortfall is recorded in the Test Plan's defect log.")
doc.figure("fig_activity_training.png", "Activity diagram: training, evaluating and exporting one branch")
doc.h2("5.9 State-Transition Models")
doc.p("Figure 11 gives the states of the inference system as the health worker sees it. The engine is usable only "
      "after the package passes its reload check (FR-15); a missing or mismatched file leaves it in 'Load failed' "
      "and no result can be produced. 'Validating' is where an empty request is rejected (FR-01); 'Analysing' is "
      "stateless with respect to patients, so nothing about one patient survives into the next (NFR-08).")
doc.figure("fig_state_session.png", "State-transition diagram of a diagnosis session")
doc.p("Figure 12 gives the states of a branch model from initialisation to deployment. Only the last two states "
      "leave the training node; 'Frozen integer path' is the state in which Equation (3) is used and in which the "
      "export check of FR-15 compares probabilities with the trained model.")
doc.figure("fig_state_model.png", "State-transition diagram of a branch model's life cycle")
doc.h2("5.10 Data-Flow Models")
doc.p("The context diagram of the SRS (Figure 1 there) is the Level-0 data-flow diagram: one process, the health worker, "
      "the input devices, the referral pathway and the development team. Figures 13 and 14 refine it to Level 1. In the "
      "inference system (Figure 13) the only data store is the read-only model package D1, and no flow writes to disk, "
      "which is the design-level form of NFR-08. In the training system (Figure 14) the split files D2 are written once "
      "by process 5.0 and only read afterwards (FR-17), and every result reaches the reports D4 through process 7.0.")
doc.figure("fig_dfd_inference.png", "Level-1 data-flow diagram of the inference system")
doc.figure("fig_dfd_training.png", "Level-1 data-flow diagram of the training and evaluation system")
doc.h2("5.11 Branch Pipelines Step by Step (as built)")
doc.p("Section 5.3 summarises each branch. This section lists every step of each member's pipeline in the order in "
      "which it runs on one patient, as verified against the code on 15 December 2026. The figures and tables are "
      "generated from one source file (g2_documents/build/pipelines.py), the same one used by the three pipeline "
      "deep-dive reports and the Pipeline Explorer, so the three documents cannot disagree. Each figure is read left to "
      "right and top to bottom; the colour of a box gives its stage (input, preprocessing, model, decision).")
for _sub, _pipe, _fig in [("5.11.1", PIPE_AUDIO, "pipe_audio_inference.png"),
                          ("5.11.2", PIPE_IMAGE, "pipe_image_inference.png"),
                          ("5.11.3", PIPE_TEXT, "pipe_text_inference.png")]:
    doc.h3(f"{_sub} {_pipe['title']} ({_pipe['owner']})")
    doc.p(_pipe["one_line"])
    doc.figure(_fig, f"{_pipe['title']}: inference steps in execution order", 16.0)
    doc.table(["#", "Step", "Stage", "What happens", "Output"],
              [[str(s["n"]), s["name"], s["group"], s["what"], s["out"]] for s in _pipe["inference"]],
              widths=[0.7, 2.8, 2.0, 7.5, 3.0], caption=f"{_pipe['title']}: steps, stages and outputs", size=8)
doc.h3("5.11.4 Integration engine at run time")
doc.p("The engine receives whatever inputs the clinic has and runs the seven steps of Figure "
      "18 in order. Steps 4 and 5 use the untrained reliability heads with equal weights until the members' trained "
      "encoders are loaded into the package (Section 10).")
doc.p("A second engine, MemberPipelineEngine (export/members.py, 16 December 2026), runs the members' own code without "
      "changing it: the recording goes through Furqan Ahmad Basra's TernaryAudioPredictor (C12) and the radiograph "
      "through Malik Muhammad Hassaan's four-class ImagePipeline (C13); the triage record "
      "goes through the text branch of the package. Each branch's classes are mapped into the engine order (FR-18), "
      "the available branches are averaged, which is the MVS rule of the proposal, and the case is referred when a "
      "branch's own safety rule refers it, an input fails the quality check, two confident branches disagree or no "
      "class reaches half of the averaged probability. It returns the same result report, so the interface and the "
      "command line use it with the option --members. TC-S06 tests it end to end with the three trained "
      "models: Furqan's 0.438 MB audio checkpoint (in the repository since 16 December), Hassaan's ternary radiograph "
      "student (since 17 December) and the text student; a probe with non-lung sounds found defect D-18.",
      bold_lead="Members' pipelines in the engine.")
doc.figure("pipe_engine_runtime.png", "Integration engine: run-time steps from inputs to the answer or referral", 16.0)
doc.table(["#", "Step", "What happens", "Code"],
          [[str(s["n"]), s["name"], s["what"], s["src"].replace(PIPE_ENGINE_ROOT, "")] for s in PIPE_ENGINE_STEPS],
          widths=[0.7, 3.0, 8.3, 4.0], caption="Integration engine: run-time steps", size=8)
doc.h3("5.11.5 Run-time input quality and referral")
doc.p("Every input is checked by fixed rules before any model is trusted (export/input_quality.py). The rules do "
      "not depend on a trained model, so they work today. An input that fails a rule is marked 'poor' and the reason "
      "is shown; it is never silently dropped.")
doc.table(["Input", "Marked poor when", "Source of the threshold"], [
    ["Recording", "Shorter than one 5 s analysis window; silent (RMS below 1e-4, about -80 dBFS); more than 1 % of "
     "samples at full scale (clipped); more than half of the 25 ms frames 50 dB below the loudest frame",
     "Physical failure limits; not yet checked on real stethoscope recordings"],
    ["Radiograph", "Smaller side below 256 pixels; pixel standard deviation below 5 (blank); more than 80 % of pixels "
     "almost black or white; colour image (channel difference above 10)",
     "Image pipeline's own quality step (256, 5) plus two added checks"],
    ["Triage record", "Age below 18; no respiratory complaint; fewer than 4 of the 7 structured fields usable",
     "NHAMCS cohort policy; only 314 of 14,127 training visits (2.2 %) had fewer than 4 fields"],
], widths=[2.6, 8.4, 5.0], caption="Run-time input-quality rules", size=8.5)
doc.p("The engine then returns a decision, 'answer' or 'refer', with every reason listed (export/runtime.py). A "
      "case is referred when any input is poor, when the top fused probability is below the referral threshold, or "
      "when two confident branches disagree (Section 5.5). The threshold is not hand-picked: the demonstration package "
      "takes it from the text student's selective-prediction report, the probability at which 80 % of the validation "
      "split is answered (0.4155), and records that source in every referral message. A threshold of 0 switches the "
      "rule off. The rules are covered by tests/test_input_quality.py (FR-07, FR-12, FR-21).")

# ================================================================ 6
doc.h1("6. Interface Design")
doc.h2("6.1 Branch Interface Contract")
doc.p("Each team member develops one branch. Any branch implementation, including the members' own pipelines, plugs into "
      "the integration layer if it meets this contract:")
doc.table(["Item", "Contract"], [
    ["Input", "One raw input of its modality, prepared as in Section 5.3"],
    ["Embedding", "float32 vector of 256 values per input"],
    ["Class probabilities", "Four values in the order normal, pneumonia, COPD, other respiratory; a branch trained on "
     "another order or on three classes supplies an adapter that maps to this order"],
    ["Quality", "Six features in [0, 1] (zeros if not computed)"],
    ["Patient identifier", "Prefixed with the dataset name, so identifiers of different datasets cannot collide"],
    ["Precision", "Main layers ternary with 8-bit activations, from the shared quantization component (C5) or an "
     "equivalent implementation (the audio and radiograph pipelines use their own BitLinear layers)"],
], widths=[3.6, 12.4], caption="Branch interface contract", size=9)
doc.h2("6.2 User and Command Interfaces")
doc.table(["Command", "Purpose"], [
    ["python -m ternary_diagnostic app --package <file>", "Starts the local interface on 127.0.0.1:7860"],
    ["python -m ternary_diagnostic diagnose --package <file> --audio ... --image ... --age ... --complaint ...",
     "Diagnoses one patient and prints the result as JSON"],
    ["python -m ternary_diagnostic train --config <yaml> --phase <names> --modality <m> --set key=value",
     "Runs training phases"],
    ["python -m ternary_diagnostic size | benchmark", "Size report; CPU latency"],
    ["python tools/audio_cv.py --mode kfold|loso", "Audio patient-level cross-validation"],
    ["python tools/image_report.py", "Radiograph report: intervals, targets, integer-model check, dataset probe"],
], widths=[8.6, 7.4], caption="Command interface", size=8.5)
doc.h2("6.3 Model Package Format")
doc.p("The package is a PyTorch-serialised dictionary: format version, package version, creation time, the full "
      "configuration, class and modality names, and one entry per parameter. A ternary entry stores the 2-bit packed codes "
      "(four values per byte), the shape and an FP16 scale; an INT8 entry stores values and per-channel FP16 scales; other "
      "parameters are FP16. Training-only heads are removed. After export the package is reloaded into the integer path and "
      "its probabilities are compared with the trained model (FR-15).")
doc.h2("6.4 User Interface Design")
doc.p("The system has two screens for two audiences. The clinic interface (FR-13) is a single-page Gradio application "
      "served on 127.0.0.1:7860 with sharing disabled; it is the screen a health worker uses. The Pipeline Explorer is a "
      "static web page for the defense and for teaching; it runs offline in a browser and is not part of the clinical "
      "system.")
doc.p("The clinic interface follows the order of a consultation: inputs on top (recording and radiograph on the "
      "left, the triage form on the right), one 'Diagnose' button, then the answer from general to detailed: class "
      "probabilities, the evidence of each input with its fusion weight, and a summary that repeats the prediction, the "
      "inputs used, the processing time and the disclaimer. Every input is optional, so the health worker enters only "
      "what the clinic has. The disclaimer is shown above the form and again in every summary (NFR-09). Plain-language "
      "messages replace errors: Figure 20 shows the answer to an empty request (FR-01). Numeric fields left empty, or "
      "holding values outside physiological ranges (for example SpO2 below 50 %), are treated as missing rather than "
      "rejected (FR-05).", bold_lead="Clinic interface.")
doc.p("Figures 19 and 20 were captured on 14 December 2026 while running test case TC-S01. The package held the "
      "trained text student and the untrained reference audio and radiograph encoders, and the recording and radiograph "
      "were synthetic test files, so only the text branch's output has clinical meaning in these screenshots; they show "
      "the layout and the behaviour, not accuracy.", italic=True)
doc.figure("fig_ui_app_result.png", "Clinic interface after a diagnosis with all three inputs (TC-S01)", 13.5)
doc.figure("fig_ui_app_empty.png", "Clinic interface: plain-language answer to an empty request (FR-01)", 14.0)
doc.p("The explorer has six tabs: a guided film, the pipeline (Figure 21: every component, coloured by whether it is "
      "trained on real data, implemented and tested, or measured), a patient run (Figure 22), the inside of a 1.58-bit "
      "layer, results and engineering evidence. In the patient run the triage record is read by the real trained ternary "
      "text student, exported from PyTorch and checked against it; the audio and radiograph outputs are simulated and "
      "labelled 'Simulated, editable' on screen, because only the text student has been exported to run in the "
      "browser (the trained audio model runs in the Python engine, TC-S06). The run tab names the checkpoint file its text weights come from.", bold_lead="Pipeline Explorer.")
doc.figure("fig_ui_explorer_pipeline.png", "Pipeline Explorer: the pipeline tab", 15.0)
doc.figure("fig_ui_explorer_run.png", "Pipeline Explorer: running one patient (text branch: real ternary model)", 15.0)
doc.h2("6.5 Screen Objects and Actions")
doc.table(["Screen object", "Type", "Description", "Actions"], [
    ["Lung sound recording", "Audio upload / recorder", "WAV recording from a digital stethoscope; optional",
     "Upload a file or record from a microphone; play, trim, remove"],
    ["Chest radiograph", "Image upload", "PNG or JPEG radiograph, read as grey scale; optional", "Upload, paste or "
     "capture from a webcam; remove"],
    ["Age, sex, respiratory rate, SpO2, temperature, heart rate, systolic BP", "Number fields, radio buttons",
     "Triage vital signs; empty or implausible values count as missing", "Type values; choose sex"],
    ["Complaints and danger signs", "Check boxes (9)", "Cough, shortness of breath, fever, chest pain, wheeze, sputum, "
     "haemoptysis, sore throat, confusion", "Tick any number"],
    ["Chief complaint", "Text field", "Optional free text; diagnosis words are removed before the model reads it (FR-06)",
     "Type"],
    ["Diagnose", "Button", "Starts one diagnosis with the inputs present", "Click"],
    ["Class probabilities", "Label chart", "The four classes, most likely first, with percentages", "Read"],
    ["Evidence from each input", "Table", "Per input: branch prediction, confidence and fusion weight", "Read; copy; "
     "full screen"],
    ["Summary", "Text box", "Prediction, confidence, inputs used, time, conflict warning when raised, disclaimer",
     "Read; copy"],
], widths=[3.8, 2.8, 5.6, 3.8], caption="Screen objects and actions of the clinic interface", size=8.5)

# ================================================================ 7
doc.h1("7. Design for Non-Functional Requirements")
doc.table(["Requirement", "Design measures"], [
    ["NFR-01 Size", "Ternary 2-bit weights in all heavy layers; size report computed from the same precision rules as the "
     "exporter"],
    ["NFR-02 Latency, NFR-10 Memory", "Small encoders, window cap, inference only on present inputs, no GPU dependency; "
     "425 MB peak memory measured"],
    ["NFR-03, NFR-04 Accuracy", "Teachers pre-trained where data allows; QAT with FP32 warm-up and distillation; class-"
     "balanced and patient-balanced sampling"],
    ["NFR-05 Missing inputs", "Availability mask and reliability weights; modality dropout during fusion training; "
     "concatenation and product-of-experts baselines in the evaluation"],
    ["NFR-06 Calibration", "Per-branch temperature scaling on validation data"],
    ["NFR-07 Offline, NFR-08 Privacy", "Interface bound to 127.0.0.1 with sharing disabled; no network call and no file "
     "write in the inference path"],
    ["NFR-09 Safety", "Structured outputs only; disclaimer; conflict warning; selective-prediction thresholds from validation"],
    ["NFR-11 Portability", "Plain PyTorch (no custom kernels); optional libraries imported only where used"],
    ["NFR-12 Reproducibility", "Configuration saved with every run; seeds; split files; JSON reports; notebooks"],
    ["NFR-13 Maintainability", f"One module per concern; {N_TESTS} automated tests"],
], widths=[4.4, 11.6], caption="How the design addresses the non-functional requirements", size=9)

# ================================================================ 8
doc.h1("8. Design Decisions and Alternatives")
doc.table(["Decision", "Alternatives considered", "Reason for the choice", "Requirements"], [
    ["Audio: 4 kHz log-Mel front end, Conv1d stem, bidirectional Mamba, distilled from Audio DASS", "16 kHz raw-waveform "
     "SincNet (proposal); fixed 4 kHz SincNet; dual-window STFT; transformer of equal size; OPERA-CE CNN; AST [7]",
     "From scratch on the same 37 fold-1 patients the front ends were close (Transformer: log-Mel 0.750 vs SincNet "
     "0.660 macro-F1; Mamba: SincNet 0.652 vs log-Mel 0.553, AUROC level); log-Mel runs 4.8x faster on CPU, has no "
     "learned front end and matches the teacher's input. With distillation log-Mel reached 0.832 (dual-window STFT "
     "0.814). Same teacher, 190 patients: Mamba student 0.657 vs Transformer student 0.636. OPERA-CE 0.470; AST about "
     "87 M parameters", "FR-08, NFR-01, NFR-03"],
    ["Audio predicts three classes ('other respiratory' = 0); radiograph and text predict all four",
     "Four trained classes in the audio branch too",
     "A four-class audio model learned 'other' above chance but lowered normal and COPD recall; few 'other' patients per "
     "disease in the audio datasets", "FR-08, FR-18, FR-21"],
    ["Radiograph: ChestX-ray14 pre-training without ImageNet initialisation; four learned classes", "DeiT + ImageNet "
     "initialisation (C3); the first, three-class model (12 Dec)", "A teacher and student exist since 16 December; the dataset shortcut (D-11) "
     "remains and is the next target, ahead of ImageNet initialisation", "FR-08, NFR-03"],
    ["State-space scan in plain PyTorch", "Official Mamba CUDA kernels", "Runs on Windows and CPU; slower training is "
     "acceptable", "NFR-11"],
    ["Ternary weights (BitNet b1.58) [25]", "FP32; INT8 or INT4 post-training quantization", "About 11.6x smaller than "
     "FP32 against about 4x for INT8; INT8 post-training quantization kept as a baseline", "NFR-01, RQ1"],
    ["Recurrence, normalisation and integration at higher precision", "Everything ternary", "Small share of parameters; "
     "low-bit recurrence is fragile [30], [31]", "NFR-03"],
    ["Checklist tokens and a small transformer for text", "Free-text language model", "Matches what a BHU records; small; "
     "lets diagnosis words be removed", "FR-05, FR-06, NFR-01"],
    ["Bio_ClinicalBERT teacher for text", "Gradient-boosted trees as the only text model", "Gives soft labels and layer "
     "targets for distillation; trees reach similar accuracy and are kept as a baseline", "NFR-03, FR-22"],
    ["DeiT-Tiny-shaped ViT, ImageNet + ChestX-ray14 pre-training", "ViT from scratch; CNN encoder", "Small ViTs need "
     "pretraining; keeps the ternary ViT of the plan", "FR-08, NFR-03"],
    ["Availability-aware set fusion with reliability heads", "Concatenation with zero imputation; product of experts; "
     "Dempster-Shafer fusion [41]", "No imputation, learned reliability; the alternatives remain as baselines", "FR-09, NFR-05"],
    ["Pseudo-sets for fusion training", "Paired patient data", "No public dataset pairs the three modalities", "FR-24"],
    ["Patient-level cross-validation for audio", "One fixed split", "A single test fold holds about 24 patients and 2 "
     "with pneumonia", "FR-20, FR-23"],
    ["Local Gradio interface", "Desktop application; web service", "Offline, runs in the same Python process, quick to "
     "build", "FR-13, NFR-07"],
    ["Own 2-bit package format", "ONNX export", "ONNX has no 2-bit ternary storage; a reload check guards the format", "FR-15"],
    ["At most 2 audio windows at inference", "All windows", "Measured 462 ms against 1,176 ms for four windows", "FR-03, NFR-02"],
], widths=[3.9, 3.6, 6.2, 2.3], caption="Design decisions and the alternatives considered", size=8)

# ================================================================ 9
doc.h1("9. Requirements Traceability to Components")
comps = ["C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8", "C9", "C10", "C11", "C12", "C13"]
trace = {
    "FR-01": ["C6", "C7"], "FR-02": ["C1", "C12"], "FR-03": ["C7"], "FR-04": ["C1", "C13"], "FR-05": ["C1", "C4"], "FR-06": ["C1", "C4"],
    "FR-07": ["C1"], "FR-08": ["C2", "C3", "C4", "C5", "C12", "C13"], "FR-09": ["C6"], "FR-10": ["C6", "C10"], "FR-11": ["C6"],
    "FR-12": ["C7"], "FR-13": ["C7"], "FR-14": ["C7"], "FR-15": ["C5", "C8"], "FR-16": ["C10"], "FR-17": ["C9"],
    "FR-18": ["C9"], "FR-19": ["C9"], "FR-20": ["C11"], "FR-21": ["C7", "C11", "C12", "C13"], "FR-22": ["C11"], "FR-23": ["C2", "C9", "C11", "C12"],
    "FR-24": ["C9", "C10"], "NFR-01": ["C5", "C8", "C12"], "NFR-02": ["C2", "C7", "C12"], "NFR-03": ["C5", "C10", "C12", "C13"], "NFR-04": ["C10", "C11", "C12"],
    "NFR-05": ["C6", "C11"], "NFR-06": ["C6", "C12"], "NFR-07": ["C7"], "NFR-08": ["C7"], "NFR-09": ["C6", "C7"],
    "NFR-10": ["C7"], "NFR-11": ["C2", "C10"], "NFR-12": ["C9", "C10"], "NFR-13": ["C11"],
}
rows = [[rid] + ["x" if c in trace[rid] else "" for c in comps] for rid in [r[0] for r in FR] + [r[0] for r in NFR]]
doc.table(["Req."] + comps, rows, widths=[1.6] + [1.1] * 13, caption="Requirements (rows) realised by components "
          "(columns, see Table 3)", size=8)

# ================================================================ 10
doc.h1("10. Correspondence between Design and the Minimum Viable Solution")
doc.p("Every component in this design is implemented in the repository and covered by automated tests. The minimum "
      "viable solution demonstrated at the Mid Defense runs the core use case end to end: a health worker gives any "
      "combination of the three inputs and receives the result report through the local interface. The table states which "
      "parts run with trained weights on the date of this version.")
doc.table(["Part", "Implemented", "Trained / measured", "Plan"], [
    ["Text branch (C1, C4)", "Yes", "Yes: teacher and ternary student on the clean NHAMCS cohort (reproduced 13 Dec); "
     "runs in the browser demonstration", "Pneumonia-weighted operating point; package with the other branches"],
    ["Audio branch (C12)", "Yes", "Yes: teacher, FP32, INT8 and 1.58-bit students (5-fold CV, 190 patients)",
     "Trained 0.438 MB file in the repository; runs in the engine unchanged through MemberPipelineEngine (16 Dec, "
     "TC-S06); add a lung-sound check (D-18)"],
    ["Audio reference encoder (C2)", "Yes", "No (fallback)", "Kept for comparison"],
    ["Radiograph branch (C13)", "Yes", "First model (12 Dec); teacher and ternary student (16 Dec, one seed, branch image-pipeline)",
     "Trained student in the repository (17 Dec); runs in the engine unchanged through MemberPipelineEngine (TC-S06); "
     "remove the dataset shortcut (D-11)"],
    ["Integration, fusion, engine, interface (C6, C7)", "Yes", "Runs end to end with any input combination (random and "
     "partly trained weights); interface test TC-S01 passed on 14 Dec (8 of 8 cases); the members' pipelines run end "
     "to end in the engine with the MVS averaging rule (TC-S06, 16 Dec)", "Fusion training after the three branches"],
    ["Package, size, latency (C5, C8)", "Yes", "3.44 MB; 462 ms; 425 MB memory", "Repeat with trained weights"],
], widths=[3.8, 2.2, 5.6, 4.4], caption="Design and the minimum viable solution", size=8.5)

# ================================================================ 11
doc.h1("11. Design Risks")
doc.table(["Risk", "Effect", "Response"], [
    ["Dataset or device shortcuts in audio", "Accuracy that does not transfer", "Common band, dataset probe, "
     "leave-one-dataset-out, adversarial head; report per dataset"],
    ["Different populations per modality (children vs adults; United States vs Pakistan)", "Class prototypes mix "
     "populations; field performance unknown", "Report per dataset; state the limitation; local validation needed before use"],
    ["Fusion trained on pseudo-sets", "Fused gains look better than on real patients", "Product-of-experts baseline; "
     "caveat on every fused number"],
    ["Ternary recurrence loses accuracy", "Audio student below its teacher", "INT8 step-size/B/C option; fallback to the "
     "original Mamba scan or FP16 recurrence"],
    ["Latency on slower laptops", "Over 500 ms", "Window cap of 1; batched directions"],
    ["Trained branches built in separate pipelines", "Different input rates, class orders and quantization code at "
     "integration", "Interface contract (Section 6.1), class-order adapter (FR-18), one repository with a folder per member"],
    ["Radiograph dataset shortcut (children vs adults)", "Pneumonia recognised only on Kermany images", "Per-dataset "
     "reporting; ImageNet and ChestX-ray14 pre-training (C3)"],
], widths=[4.6, 4.2, 7.2], caption="Design risks and responses", size=8.5)

doc.ai_disclosure("Appendix A:")
used = cite_only_used(doc.d, REFS)
doc.h1("References")
doc.references(used)
print(doc.save("Ternary_Diagnostic_SDS_v1.4.docx"))
