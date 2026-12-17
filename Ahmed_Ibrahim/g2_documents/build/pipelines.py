"""Single source for the three branch pipelines and the integration engine, step by step in execution order.

Every step names the file it was verified against (15 Dec 2026). The deep-dive reports, their diagrams and the
consistency checks read from here, so a number changed here changes everywhere.

Abbreviations used in the shapes: B = batch, N = number of 5-second chunks, T = time frames.
"""

from __future__ import annotations

FURQAN_ROOT = "Furqan_Basra/project_fyp/audio_pipeline/"
FURQAN_OUT = FURQAN_ROOT + "final_organized_ipynb_pipelines/outputs_of_those_ipynb_files/"
FURQAN_PLUG = FURQAN_OUT + "actual_usage_plug_and_play/"
FURQAN_PRE = FURQAN_ROOT + "code_and_outputs/preprocessing*/"
HASSAAN = "Malik_Hassaan/image_pipeline/"
ENGINE = "Ahmed_Ibrahim/implementation/ternary_diagnostic/"

# ---------------------------------------------------------------------------------------------------------- audio
AUDIO = {
    "key": "audio",
    "title": "Lung-sound branch",
    "owner": "Furqan Ahmad Basra",
    "colour": "#B4492D",
    "tint": "#F6E4DD",
    "one_line": ("A stethoscope recording is cleaned to 4 kHz, cut into 5-second chunks, turned into a log-mel "
                 "picture and read by a 1.58-bit Mamba model that outputs healthy / COPD / pneumonia and a "
                 "256-number embedding."),
    "classes": ["Healthy", "COPD", "Pneumonia"],
    "inference": [
        dict(n=1, name="Read the recording", group="Input",
             what="The WAV file from the electronic stethoscope is read as mono floating-point audio at its own "
                  "sample rate (any rate is accepted: 44.1, 48, 16, 8 or 4 kHz).",
             detail=["Two-channel files are averaged to one channel.",
                     "NaN and infinite samples are replaced by 0 (np.nan_to_num)."],
             out="waveform [S] at the file's rate", why="Hospitals record at different rates and with different "
             "stethoscopes; the pipeline must accept all of them.",
             src=FURQAN_PLUG + "audio_inference.py: preprocess_raw_wav_to_chunks"),
        dict(n=2, name="Resample to 4,000 Hz", group="Preprocessing",
             what="Every recording is resampled to 4,000 samples per second with an anti-aliased polyphase filter.",
             detail=["4 kHz keeps every frequency up to 2,000 Hz (Nyquist).",
                     "Breath sounds (100-1,000 Hz), crackles and wheezes lie below 2,000 Hz; Furqan's FFT audit "
                     "found 99.95-99.99 % of lung-sound energy below 2 kHz.",
                     "KAUH is recorded at 4 kHz natively, so a higher common rate would leave an empty band that "
                     "identifies the hospital."],
             out="waveform [S'] at 4 kHz", why="Removes a hospital shortcut and cuts compute by 4x against 16 kHz.",
             src=FURQAN_PRE + "config.py (TARGET_SR = 4000); audio_inference.py (resample_poly)"),
        dict(n=3, name="Band-pass 100-1,950 Hz", group="Preprocessing",
             what="A zero-phase Butterworth band-pass keeps 100-1,950 Hz.",
             detail=["Below 100 Hz: heartbeat, friction and hum are removed.",
                     "1,950 Hz instead of 2,000 Hz: the exact Nyquist edge is numerically unstable.",
                     "Zero phase (forward and backward pass) moves no sound in time.",
                     "Order: 5 in the training preprocessing; 4 in the plug-and-play inference script "
                     "(see the consistency note)."],
             out="filtered waveform at 4 kHz", why="Strong heart sounds would otherwise mask faint crackles.",
             src=FURQAN_PRE + "audio_processor.py (butter(5, ...)); audio_inference.py (butter(4, ...))"),
        dict(n=4, name="Cut into 5-second chunks", group="Preprocessing",
             what="The recording is cut into non-overlapping 5.0-second chunks of 20,000 samples; the last short "
                  "chunk is zero-padded and its number of real samples (valid_samples) is stored.",
             detail=["Training: ICBHI keeps a chunk only if at least 30 % of it overlaps annotated breathing "
                     "cycles; KAUH and BRACETS are cut continuously; tails shorter than 1 s are dropped.",
                     "Inference: tails shorter than 0.5 s are dropped once one full chunk exists.",
                     "Padding is zeros for every hospital (the old cross-fade looping of KAUH was removed)."],
             out="[N, 1, 20000] + valid_samples [N]",
             why="5 s holds one to two full breaths and keeps every input the same size.",
             src=FURQAN_PRE + "audio_processor.py (pad_chunk); audio_inference.py"),
        dict(n=5, name="Normalise loudness", group="Preprocessing",
             what="Each chunk is divided by its RMS level measured on the real (unpadded) samples and clipped to "
                  "[-10, 10].",
             detail=["Measuring only the real samples stops a short, padded chunk from being over-amplified.",
                     "Clipping limits stethoscope pops.",
                     "The inference script instead z-scores the whole recording before chunking "
                     "(see the consistency note)."],
             out="normalised chunks [N, 1, 20000]",
             why="Stethoscope gain and pressure vary; the model should see breath patterns, not loudness.",
             src=FURQAN_PRE + "audio_processor.py (rms_normalize)"),
        dict(n=6, name="Log-mel front end", group="Model",
             what="Inside the model, each chunk becomes a 64 x 157 log-mel picture: a short-time Fourier "
                  "transform (256-sample window, hop 128), 64 Slaney mel bands from 50 to 2,000 Hz, decibels, "
                  "then each chunk is standardised to mean 0 and standard deviation 1.",
             detail=["No learned weights (0 parameters).", "SpecAugment masks (up to 8 bands, 12 frames) are "
                     "applied only during training."],
             out="log-mel [N, 64, 157]",
             why="Fixed, cheap on a CPU and exportable to ONNX; trained from scratch, log-mel and SincNet were "
                 "close (Section 5.3), and log-mel matches the teacher's input, which distillation needs.",
             src=FURQAN_PLUG + "ternary_mamba_model.py: StudentLogMelFrontend"),
        dict(n=7, name="Convolutional stem", group="Model",
             what="Two 1-D convolutions turn the 64 mel bands into 192 features per frame and halve the number "
                  "of frames.",
             detail=["Conv1d 64->192, kernel 3 (not ternary; stored in 16-bit) + GroupNorm(8) + GELU.",
                     "BitConv1d 192->192, kernel 3, stride 2 (ternary weights, 8-bit activations) + GroupNorm + "
                     "GELU."],
             out="features [N, 79, 192]", why="Finds short local events such as crackles before the sequence model.",
             src=FURQAN_PLUG + "ternary_mamba_model.py: TernaryStudentMamba.stem"),
        dict(n=8, name="Four ternary Mamba blocks", group="Model",
             what="Four selective state-space (Mamba) blocks read the 79 frames in linear time; blocks 2 and 4 "
                  "read the sequence backwards, so the stack sees both directions.",
             detail=["d_model 192, inner width 384 (expand 2), state size 16, step-size rank 12, causal "
                     "depthwise convolution of width 4.",
                     "Projections in_proj, x_proj, dt_proj (12->384, then softplus) and out_proj are BitLinear: "
                     "weights in {-1, 0, +1} with one scale, activations in 8 bits.",
                     "State update: h_t = exp(delta_t * A) * h_(t-1) + delta_t * B_t * u_t ; y_t = C_t . h_t + D * u_t, "
                     "gated by SiLU(z).", "Each block is residual with a LayerNorm in front."],
             out="sequence [N, 79, 192]",
             why="Linear-time sequence modelling with a fixed-size state: cheap on a CPU and no attention matrix.",
             src=FURQAN_PLUG + "ternary_mamba_model.py: TernaryMambaBlock"),
        dict(n=9, name="Masked pooling", group="Model",
             what="The frames are summarised into one vector per chunk: 0.7 x the mean plus 0.3 x the mean of "
                  "the 8 largest values, counting only frames that hold real (unpadded) audio.",
             detail=["Final LayerNorm first.", "valid_frames = ceil(valid_samples / 256)."],
             out="pooled [N, 192]",
             why="The mean captures the overall sound; the top-8 term keeps short, rare events such as crackles.",
             src=FURQAN_PLUG + "ternary_mamba_model.py: _masked_mean_topk_pool"),
        dict(n=10, name="Embedding (256 numbers)", group="Model",
             what="A ternary linear layer, LayerNorm and GELU map the pooled vector to the 256-number audio "
                  "embedding used for fusion.",
             detail=["BitLinear 192->256."], out="embedding [N, 256]",
             why="256 is the shared embedding size of all three branches.",
             src=FURQAN_PLUG + "ternary_mamba_model.py: emb_proj"),
        dict(n=11, name="Classifier", group="Model",
             what="An ordinary (not ternary) linear layer gives three scores (logits): healthy, COPD, pneumonia.",
             detail=["Linear 256->3, stored in 16-bit like the rest of the 6.3 % non-ternary weights."],
             out="logits [N, 3]", why="The last layer is small and sensitive, so it is not quantised.",
             src=FURQAN_PLUG + "ternary_mamba_model.py: classifier"),
        dict(n=12, name="Chunk -> recording -> patient", group="Decision",
             what="Logits are averaged over the chunks of a recording, then over the recordings of a patient; the "
                  "embeddings are averaged the same way.",
             detail=["Results are reported per patient (190 patients), never per chunk."],
             out="logits [3 classes] + embedding [256]",
             why="A diagnosis belongs to a patient; chunk-level scores would count long recordings many times.",
             src=FURQAN_PLUG + "audio_inference.py: predict_patient"),
        dict(n=13, name="Calibrated probabilities", group="Decision",
             what="Softmax turns the logits into probabilities. The calibration audit recommends the raw softmax "
                  "(temperature 1.0): its expected calibration error is 0.0466.",
             detail=["Temperature scaling (mean T* = 1.197, fitted out of fold) was tried and is optional: "
                     "ECE 0.0565, so the raw softmax is kept.",
                     "The script loads a temperature only if the audit recommends temperature scaling."],
             out="probabilities [3 classes]", why="Probabilities must mean what they say before a threshold is applied.",
             src=FURQAN_OUT + "stage5b_part2_calibration_and_ece_audit/results/calibration_ece_report.txt"),
        dict(n=14, name="Referral gate", group="Decision",
             what="If the top probability is below 0.60 the result is UNCERTAIN_REFER_TO_DOCTOR; independently, "
                  "a pneumonia probability of 0.35 or more raises a pneumonia alert.",
             detail=["At 0.60: 152 of 190 patients diagnosed (80 %), accuracy 82.89 %, macro-F1 0.6905.",
                     "At 0.65: 135 diagnosed (71 %), accuracy 86.67 %, macro-F1 0.7452 (the figure in Furqan's "
                     "README headline).",
                     "Both cut-offs were read from the same 190 out-of-fold test patients, so these accuracies "
                     "are optimistic."],
             out="diagnosis or REFER + embedding",
             why="A wrong confident answer is worse than a referral in a clinic without a specialist.",
             src=FURQAN_PLUG + "audio_inference.py (confidence_threshold 0.60, pneumonia_alert_threshold 0.35)"),
    ],
    "training": [
        dict(n=1, name="Build the clean 4 kHz dataset", what="ICBHI, KAUH and BRACETS are cleaned, resampled, "
             "chunked and merged: 190 patients, 1,601 recordings, 7,434 three-class chunks.",
             out="combined 4 kHz dataset, 679.3 MB zip",
             src=FURQAN_ROOT + "code_and_outputs/preprocessing_combined/build_combined_dataset.py"),
        dict(n=2, name="Patient-level 5-fold split", what="StratifiedGroupKFold (5 folds, split seed 0; seed 42 "
             "is the training seed), grouped by patient, stratified by hospital + class. Fold k tests, fold k+1 validates, three folds train.",
             out="5 folds, 35-40 test patients each, 0 shared patients",
             src="stage5b_part2 notebook: build_patient_disjoint_folds"),
        dict(n=3, name="Stage 3: FP32 teacher", what="Audio DASS-Small (AudioSet pre-trained, 29.5 M parameters, "
             "112.71 MB) fine-tuned on each fold.", out="77.37 % accuracy, macro-F1 0.6716, AUROC 0.8680",
             src=FURQAN_OUT + "outputs_our_fyp_pipline/fyp_audio_mamba3_complete_results_12_6_9_22_pm_v3_run15"),
        dict(n=4, name="Stage 5A: FP32 student by distillation", what="The 1.21 M-parameter Mamba student learns "
             "from the labels and from the teacher's softened probabilities.",
             out="75.26 % accuracy, macro-F1 0.6570, 4.66 MB",
             src=FURQAN_OUT + "outputs_our_fyp_pipline/stage5_output_distilation"),
        dict(n=5, name="Stage 5B-1: INT8 post-training quantisation", what="Dynamic 8-bit weights, no "
             "retraining.", out="70.00 % accuracy, macro-F1 0.6208, 1.75 MB",
             src=FURQAN_OUT + "outputs_our_fyp_pipline/stage5b_part1_int8_ptq_5fold_results_2026_12_07_21_07"),
        dict(n=6, name="Stage 5B-2: 1.58-bit QAT + distillation", what="Ternary weights trained with a "
             "straight-through estimator and the teacher's guidance; 93.7 % of weights ternary, packed 2 bits "
             "per weight.", out="77.37 %, macro-F1 0.6784, AUROC 0.8625, 0.438 MB",
             src=FURQAN_OUT + "outputs_our_fyp_pipline/stage5b_part2_ternary_1_58bit_5fold_results_2026_12_09_09_59"),
        dict(n=7, name="Calibration audit and referral table", what="ECE, Brier score and the selective-"
             "prediction table on the 190 out-of-fold patients.", out="ECE 0.0466; gate 0.60 in the script",
             src=FURQAN_OUT + "stage5b_part2_calibration_and_ece_audit"),
        dict(n=8, name="Plug-and-play package", what="Packed checkpoint + preprocessing + gate as one CPU module.",
             out="predict_audio_patient(wav) -> diagnosis, probabilities, referral, 256-d embedding",
             src=FURQAN_PLUG + "audio_inference.py"),
    ],
    "results": [  # name, accuracy %, macro-F1, AUROC, size MB (None = not reported), source folder (outputs_*)
        ("Audio DASS-Small teacher (FP32)", 77.37, 0.6716, 0.8680, 112.71, "our: ..._v3_run15"),
        ("OPERA-CE baseline (FP32)", 53.16, 0.4700, 0.6886, 15.32, "comparison: stage4_opera_ce"),
        ("Mamba from scratch (FP32, no teacher)", 72.11, 0.5693, 0.8448, None, "our: mamba_v2 scratch"),
        ("Transformer student (FP32, distilled)", 73.16, 0.6358, 0.8369, 4.61, "comparison: transformer_v2 student"),
        ("Mamba student (FP32, distilled)", 75.26, 0.6570, 0.8492, 4.66, "our: stage5_output_distilation"),
        ("Mamba student INT8 (PTQ)", 70.00, 0.6208, 0.8411, 1.75, "our: stage5b_part1"),
        ("Mamba student 1.58-bit (QAT + KD)", 77.37, 0.6784, 0.8625, 0.438, "our: stage5b_part2"),
    ],
    "params": {"ternary": 1_130_496, "other": 76_419, "total": 1_206_915, "ternary_pct": 93.7, "packed_mb": 0.438,
               "cpu_ms": 47.67},
    "notes": [
        "Train-serve mismatch: training uses a 5th-order band-pass and per-chunk RMS normalisation; the "
        "plug-and-play script uses a 4th-order band-pass and z-scores the whole recording. Re-run the six demo "
        "files through both and confirm the probabilities agree, or align the script with training.",
        "Referral cut-off: the script uses 0.60, Furqan's README headline quotes 0.65. Both were read from the "
        "test patients themselves; choose one on validation folds and quote that one only.",
        "4-class comparison (Others as a fourth class): the 4-class teacher on folds 1-4 (249 patients) reached "
        "62.65 % accuracy, macro-F1 0.5584, AUROC 0.8251 (fold 5 stopped at epoch 7); a scratch Mamba on 3 folds "
        "(185 patients) reached 51.35 %, macro-F1 0.4552. These are other patient sets than the 190-patient "
        "3-class results, so they are not a like-for-like drop.",
        "Non-lung sounds (D-18): pink noise is answered as COPD at 0.98 and 4 Hz-modulated noise as healthy at "
        "0.96; nothing checks that a recording is a lung sound before it is classified.",
    ],
}

# ---------------------------------------------------------------------------------------------------------- image
IMAGE = {
    "key": "image",
    "title": "Chest X-ray branch",
    "owner": "Malik Muhammad Hassaan",
    "colour": "#2F5D8A",
    "tint": "#E1E9F2",
    "one_line": ("A chest X-ray is checked, contrast-enhanced, resized to 224 x 224 and read by a ternary vision "
                 "transformer that outputs four probabilities (healthy, COPD, pneumonia, others), a 256-number "
                 "embedding and the most probable class as its decision."),
    "classes": ["Healthy", "COPD", "Pneumonia", "Others"],
    "inference": [
        dict(n=1, name="Read the image", group="Input",
             what="A PNG or JPEG is read as an 8-bit greyscale array (0-255).", detail=["DICOM is not supported."],
             out="image [H, W] uint8", why="Radiographs are greyscale; one channel is enough.",
             src=HASSAAN + "step1_input/input.py"),
        dict(n=2, name="Quality check", group="Input",
             what="The image is flagged if its smaller side is under 256 pixels or its pixel standard deviation "
                  "is under 5 (blank). A flagged image always goes to Others with reason 'poor_quality'.",
             detail=["The check only flags; it never drops an image silently."],
             out="flags {too_small, blank, usable}", why="A blank or tiny image must never be called healthy.",
             src=HASSAAN + "step2_quality/quality.py"),
        dict(n=3, name="CLAHE contrast", group="Preprocessing",
             what="Contrast-limited adaptive histogram equalisation (clip limit 2.0, 8 x 8 tiles) evens out "
                  "exposure between hospitals and machines.", detail=["OpenCV createCLAHE."],
             out="enhanced image [H, W]", why="X-ray exposure differs between sites; CLAHE brings out lung "
             "texture without over-amplifying noise.", src=HASSAAN + "step3_preprocess/preprocess.py"),
        dict(n=4, name="Resize and scale", group="Preprocessing",
             what="The image is resized to 224 x 224 (area interpolation) and scaled to [-1, 1].",
             detail=["The aspect ratio is not kept (square resize)."], out="tensor [1, 224, 224]",
             why="The vision transformer expects a fixed 224 x 224 input.",
             src=HASSAAN + "step3_preprocess/preprocess.py"),
        dict(n=5, name="Patch embedding", group="Model",
             what="The image is cut into 14 x 14 = 196 patches of 16 x 16 pixels; a convolution turns each into a "
                  "192-number vector, a learned class token is added in front and learned position embeddings are "
                  "added.", detail=["Conv2d 1->192, kernel 16, stride 16 (full precision)."],
             out="tokens [197, 192]", why="Lets the transformer read the X-ray like a sentence of patches.",
             src=HASSAAN + "step4_encoder/model.py: TernaryViTEncoder"),
        dict(n=6, name="Eight ternary transformer blocks", group="Model",
             what="Eight blocks of multi-head self-attention (3 heads) and a feed-forward layer (192->768->192) "
                  "relate every patch to every other patch.",
             detail=["All four linear layers per block are BitLinear: ternary weights, 8-bit activations.",
                     "3,538,944 of 3,697,092 parameters (95.7 %) are ternary."],
             out="tokens [197, 192]", why="Attention can relate distant regions of both lungs.",
             src=HASSAAN + "step4_encoder/model.py: Block"),
        dict(n=7, name="Embedding (256 numbers)", group="Model",
             what="The class token is normalised and projected to the 256-number image embedding.",
             detail=["LayerNorm + Linear 192->256 (full precision)."], out="z_img [256]",
             why="Same embedding size as the other branches, for fusion.", src=HASSAAN + "step4_encoder/model.py"),
        dict(n=8, name="Classifier", group="Model", what="A linear layer gives four logits; softmax gives "
             "probabilities for Healthy, COPD, Pneumonia and Others.", detail=["Linear 256->4 (full precision)."],
             out="probs [4 classes]",
             why="Others (any other finding, including TB) is a trained class since 16 Dec, so all four classes "
                 "of the system are learned.",
             src=HASSAAN + "step4_encoder/model.py: ImageBranch"),
        dict(n=9, name="Decision: most probable class", group="Decision",
             what="The decision is the class with the highest of the four probabilities (argmax). An image that "
                  "failed the quality check (Step 2) is set to Others with reason 'poor_quality' before the model "
                  "runs.",
             detail=["The first model (12 Dec, three classes) instead accepted the top class only above a per-class "
                     "threshold and referred the rest; with Others learned, no threshold is needed.",
                     "An out-of-distribution score is part of the result but is a placeholder (0.0)."],
             out="decision (0-3) + reason", why="Others is a real class, so the branch can answer 'another finding' "
             "without a confidence rule; uncertainty is handled by the engine's fusion and referral rule.",
             src=HASSAAN + "step5_decision/decision.py: decide_argmax"),
        dict(n=10, name="Result object", group="Decision", what="Embedding, probabilities, OOD score, decision, "
             "reason and quality flags are returned as one JSON-ready object for fusion.",
             detail=["Checks: embedding of 256 values, probabilities summing to 1."], out="ImageResult",
             why="A fixed contract between the branch and the fusion step.", src=HASSAAN + "step6_output/output.py"),
    ],
    "training": [
        dict(n=1, name="Build the manifest", what="One row per image from ChestX-ray14, Kermany and TBX11K with "
             "its class (Healthy, COPD, Pneumonia, Others) and patient.", out="data/manifest.csv (not in the repository)",
             src=HASSAAN + "data_prep/build_manifest.py"),
        dict(n=2, name="Patient-level split", what="StratifiedGroupKFold (5 folds, seed 42): fold 0 test, fold 1 "
             "validation, folds 2-4 train.", out="test 26,650 images, validation 24,169 images",
             src=HASSAAN + "data_prep/manifest.py"),
        dict(n=3, name="Pre-train the encoder", what="FP32 encoder trained on the 14 ChestX-ray14 findings "
             "(multi-label), ChestX-ray14 training rows only.", out="encoder.pt (not in the repository)",
             src=HASSAAN + "train/pretrain_nih.py"),
        dict(n=4, name="FP32 teacher, four classes", what="The pre-trained encoder is fine-tuned on Healthy, COPD, "
             "Pneumonia and Others.", out="teacher: test macro-F1 0.464 (one seed)",
             src=HASSAAN + "train/train.py --fp32"),
        dict(n=5, name="Distil the ternary student", what="The student starts from the teacher, switches to ternary "
             "weights over 3 warm-up epochs and learns from the labels and the teacher's softened probabilities "
             "(alpha 0.5, temperature 2.0).", out="trained/student_s0_best.pt: test macro-F1 0.482 (one seed)",
             src=HASSAAN + "train/train.py, train/distill.py"),
        dict(n=6, name="Pack and check", what="Ternary weights packed at 2 bits; the packed model agrees with the "
             "PyTorch model on 64 of 64 test images.", out="deploy_s0/model_ternary.npz (1.25 MB)",
             src=HASSAAN + "deploy/"),
    ],
    "params": {"ternary": 3_538_944, "total": 3_697_092, "ternary_pct": 95.7},
    "notes": [
        "12 Dec model (three classes): pneumonia is found in Kermany children (95 %) but in only 1 of 261 adult ChestX-ray14 test images, and "
        "COPD (emphysema) in 18 of 449: the model has learned the Kermany image style, not pneumonia in general.",
        "12 Dec model: summary_val.json and summary_test.json were made with the placeholder thresholds; no overall number is quoted "
        "from them.",
        "16 December, branch image-pipeline: the same ViT trained in three stages (ChestX-ray14 pre-training, FP32 "
        "four-class teacher, distilled ternary student). On 26,650 test images, one seed: student macro-F1 0.482 vs "
        "teacher 0.464; pneumonia 97.7 % on Kermany children but 6 of 285 on ChestX-ray14 adults, so the shortcut "
        "remains (D-11). Since 17 December this code and the trained student are in the repository and the student "
        "runs in the engine.",
        "Training-split counts and the training log of the 12 Dec model are not in the repository.",
    ],
}

# ---------------------------------------------------------------------------------------------------------- text
TEXT = {
    "key": "text",
    "title": "Triage-record (text) branch",
    "owner": "Ahmed Ibrahim",
    "colour": "#2E7D5B",
    "tint": "#DFEFE7",
    "one_line": ("A short triage record (age, sex, five vital signs and complaints) becomes at most 16 tokens from "
                 "a fixed 50-token vocabulary and is read by a 1.58-bit transformer distilled from "
                 "Bio_ClinicalBERT."),
    "classes": ["normal", "pneumonia", "COPD", "other respiratory"],
    "inference": [
        dict(n=1, name="Triage record", group="Input",
             what="Age, sex, respiratory rate, SpO2, temperature, heart rate, systolic blood pressure, a complaint "
                  "checklist and optional free text.", detail=["Any field may be missing."],
             out="TriageRecord", why="What a rural health worker can collect in minutes with a pulse oximeter.",
             src=ENGINE + "models/text/tokenizer.py: TriageRecord"),
        dict(n=2, name="Clean the values", group="Preprocessing",
             what="Values outside plausible ranges are dropped (for example SpO2 outside 50-100 %); Fahrenheit "
                  "temperatures are converted to Celsius.", detail=["A dropped value simply emits no token."],
             out="cleaned values", why="Typing errors must not become evidence.",
             src=ENGINE + "models/text/tokenizer.py: clean_value"),
        dict(n=3, name="Find complaints", group="Preprocessing",
             what="Checklist items are taken as they are; free text is searched with fixed patterns (for example "
                  "'trouble breathing' -> shortness_of_breath). Diagnosis words such as 'pneumonia' or 'COPD' are "
                  "removed first.", detail=["9 complaint tokens + other_complaint."],
             out="complaint tokens", why="The model must judge from symptoms, never from a diagnosis typed in.",
             src=ENGINE + "models/text/tokenizer.py: sanitize_complaint, detect_complaints"),
        dict(n=4, name="Tokenise (scheme v2)", group="Preprocessing",
             what="Each value becomes one band token (for example spo2_90_92) and each complaint one token: at most "
                  "16 tokens from a fixed vocabulary of 50.", detail=["Bands: age 30/40/50/65/75; respiratory rate "
                  "12/16/21/25/30; SpO2 88/90/92/94/96; temperature 36.0-39.0; heart rate 60-115; systolic BP "
                  "90-160.", "The tokenizer is rule-based, not trained."],
             out="token ids [<=16]", why="A tiny fixed vocabulary makes the student small and the input auditable.",
             src=ENGINE + "models/text/tokenizer.py: V2_EDGES, build_vocab"),
        dict(n=5, name="Input-quality check", group="Preprocessing",
             what="Poor if the patient is under 18, has no respiratory complaint, or fewer than 4 of 7 fields are "
                  "usable (the training population); missing or implausible values are reported as notes.",
             detail=["Only 2.2 % of the 14,127 training visits had fewer than 4 fields."], out="quality report",
             why="A record outside the training population is referred rather than trusted.",
             src=ENGINE + "export/input_quality.py: check_record"),
        dict(n=6, name="Token embedding", group="Model", what="Each token id becomes a 256-number vector. There "
             "are no position embeddings: each token already names its field, so the record is an unordered set.",
             detail=["nn.Embedding(50, 256)."], out="[L, 256]", why="Order of fields carries no meaning.",
             src=ENGINE + "models/text/encoder.py"),
        dict(n=7, name="Six ternary transformer blocks", group="Model",
             what="Six blocks of self-attention (4 heads) and feed-forward layers (256->512->256) with ternary "
                  "weights and 8-bit activations.", detail=["3,165,184 parameters, 99.4 % ternary."],
             out="[L, 256]", why="Attention lets the model combine, for example, low SpO2 with fever and cough.",
             src=ENGINE + "models/text/encoder.py; models/transformer.py"),
        dict(n=8, name="Masked mean pooling", group="Model", what="The token vectors are averaged (padding "
             "excluded) after a LayerNorm into the 256-number text embedding.", detail=[], out="z_text [256]",
             why="One vector per record, the shared size of all branches.", src=ENGINE + "models/text/encoder.py"),
        dict(n=9, name="Head and probabilities", group="Decision", what="A small head gives four logits; softmax "
             "gives probabilities for normal, pneumonia, COPD and other respiratory.",
             detail=["Student ECE on the test split: 0.051."], out="probs [4 classes]",
             why="Four classes: 'other respiratory' is a real trained class in the text branch.",
             src="Ahmed_Ibrahim/runs_clean_2026_12_13/RESULTS.md"),
        dict(n=10, name="Referral (selective prediction)", group="Decision",
             what="If the top probability is below 0.4155 the case is referred; the threshold was chosen on the "
                  "validation split for 80 % coverage.",
             detail=["Test: 1,160 of 1,416 visits answered (81.9 %), accuracy 55.3 % against 50.9 % for all."],
             out="answer or refer + reasons", why="Fewer, more reliable answers; the rest go to a clinician.",
             src="runs_clean_2026_12_13/results/s_v2_nolayer/reports/selective_text.json"),
    ],
    "training": [
        dict(n=1, name="Extract the cohort", what="NHAMCS ED 2016-2022 (123,040 records): adults with a "
             "respiratory complaint or J code.", out="18,274 visits", src=ENGINE + "data/nhamcs.py"),
        dict(n=2, name="Cohort policy and labels", what="Respiratory complaint required; COVID-coded normal "
             "visits relabelled other; labels from ICD-10 J codes.", out="14,127 visits",
             src=ENGINE + "data/text_datasets.py; data/ontology.py"),
        dict(n=3, name="Split by emergency department and year", what="2018-2022 grouped 70/15/15 (seed 42); "
             "2016-2017 added to training only.", out="train 11,188 / val 1,523 / test 1,416",
             src=ENGINE + "pipelines/data.py: text_frames"),
        dict(n=4, name="Fine-tune the teacher", what="Bio_ClinicalBERT (110 M parameters) on the records written as "
             "sentences; lr 2e-5, 4 epochs.", out="macro-F1 0.458 (test)",
             src="runs_clean_2026_12_13/results/t_lr2e-5_4ep"),
        dict(n=5, name="Distil the ternary student", what="Quantisation-aware training with the teacher's "
             "softened probabilities (T = 2) and the labels; no layer matching in the selected run; selection by "
             "validation macro-F1.", out="macro-F1 0.447, accuracy 50.9 %, AUROC 0.761, ECE 0.051",
             src="runs_clean_2026_12_13/results/s_v2_nolayer"),
        dict(n=6, name="Choose the referral threshold", what="On validation, for 80 % coverage.",
             out="0.4155", src="runs_clean_2026_12_13/results/s_v2_nolayer/reports/selective_text.json"),
        dict(n=7, name="Pack for the engine", what="Ternary weights packed into the integration package.",
             out="3.53 MB demo package (text trained; audio and X-ray reference encoders untrained)",
             src="Ahmed_Ibrahim/implementation/tools/build_demo_package.py"),
    ],
    "results": [  # name, accuracy %, macro-F1, AUROC
        ("Bio_ClinicalBERT teacher (FP32)", 51.1, 0.458, 0.771),
        ("Ternary student (1.58-bit)", 50.9, 0.447, 0.761),
        ("Teacher INT8 (PTQ)", 49.4, 0.439, 0.757),
        ("Gradient-boosted trees", 52.5, 0.448, 0.751),
    ],
    "params": {"total": 3_165_184, "ternary_pct": 99.4},
    "notes": [
        "Pneumonia recall drop against the teacher is 7.0 points (target at most 3): not met.",
        "Gradient-boosted trees on the same inputs score as well as the student: the limit is the information in "
        "a triage record, not the model.",
        "'normal' means 'no respiratory diagnosis', not 'healthy': it includes 528 heart-failure visits.",
    ],
}

# ---------------------------------------------------------------------------------------------------------- engine
ENGINE_STEPS = [
    dict(n=1, name="Accept any inputs", what="Any combination of recording, X-ray and triage record (7 "
         "combinations); missing inputs are left out, not filled with zeros.", src=ENGINE + "export/runtime.py"),
    dict(n=2, name="Per-input quality check", what="Fixed rules on the raw input: audio (too short, silent, "
         "clipped), image (too small, blank, over-exposed, colour photo), text (outside the training population).",
         src=ENGINE + "export/input_quality.py"),
    dict(n=3, name="Branch embeddings", what="Each available branch produces its 256-number embedding and its own "
         "probabilities.", src=ENGINE + "models/system.py: integrate"),
    dict(n=4, name="Shared space and reliability", what="Each embedding is projected into one shared space; a "
         "reliability head scores each input from its embedding, quality measures, entropy and top probability "
         "(untrained: equal weights for now).", src=ENGINE + "models/fusion/reliability.py"),
    dict(n=5, name="Fusion", what="Reliability-weighted average of the embeddings, combined with the calibrated "
         "branch predictions.", src=ENGINE + "models/fusion/set_fusion.py"),
    dict(n=6, name="Conflict check", what="Warns when two confident branches predict different classes.",
         src=ENGINE + "models/fusion/set_fusion.py: detect_conflict"),
    dict(n=7, name="Decision and report", what="Prediction, probabilities, each branch's view, fusion weights, "
         "input quality, and answer / refer with reasons.", src=ENGINE + "export/runtime.py: DiagnosisResult"),
]

PIPELINES = [AUDIO, IMAGE, TEXT]
