/* Content of every component in the pipeline diagram: plain description, internals and evidence. */
(function (g) {
  "use strict";
  const T = (window.RESULTS && window.RESULTS.project.tests.by_file) || {};
  const tests = (...files) => files.map((f) => `<code>tests/${f}.py</code> · ${T[f] || 0} tests`).join("<br>");
  const code = (...p) => p.map((x) => `<code>${x}</code>`).join("<br>");

  const STATUS = {
    trained: { label: "Trained on real data", cls: "st-trained" },
    training: { label: "Implemented · trained model not loaded here", cls: "st-training" },
    tested: { label: "Implemented · tested", cls: "st-tested" },
    measured: { label: "Measured on CPU", cls: "st-measured" },
  };

  const LANES = [
    { id: "audio", name: "Lung sound", owner: "Furqan Ahmad Basra", color: "var(--audio)", hex: "#B4492D", bg: "#F6E4DD" },
    { id: "image", name: "Chest X-ray", owner: "Malik Muhammad Hassaan", color: "var(--xray)", hex: "#2F5D8A", bg: "#E1E9F2" },
    { id: "text", name: "Triage record", owner: "Ahmed Ibrahim", color: "var(--text)", hex: "#2E7D5B", bg: "#DFEFE7" },
  ];
  const COLS = ["Input", "Preprocessing", "Ternary encoder", "Shared space", "Diagnosis head", "Reliability"];

  const N = {};
  // ----------------------------------------------------------------- audio lane
  N.a_in = { lane: "audio", col: 0, title: "Stethoscope recording", plain: "WAV from a digital stethoscope", eng: "WAV · any rate → mono", status: "tested",
    what: `<p>The health worker records the chest with a digital stethoscope. Any sample rate and length is accepted; a patient may have several recordings.</p>
      <p>Training data in Furqan's pipeline: ICBHI 2017 (96 patients), KAUH (48) and BRACETS (46) after cleaning: <b>190 patients</b> (68 healthy, 105 COPD, 17 pneumonia), 1,601 recordings, 7,434 five-second chunks. The Turkish TR set was removed (no pneumonia, chest-vest device).</p>`,
    inside: `<dl class="kv"><dt>Format</dt><dd>WAV, mono or stereo (channels averaged)</dd><dt>Clean-up</dt><dd>NaN and infinite samples set to 0</dd></dl>`,
    evidence: `<p>${code("Furqan_Basra/…/actual_usage_plug_and_play/audio_inference.py: preprocess_raw_wav_to_chunks", "Furqan_Basra/…/preprocessing_combined/build_combined_dataset.py")}</p><p>Folds: StratifiedGroupKFold, 5 folds, split seed 0 (training seed 42), grouped by patient.</p>` };
  N.a_pre = { lane: "audio", col: 1, title: "4 kHz, band, chunks", plain: "Cleaned and cut into 5-second chunks", eng: "4 kHz · 100–1950 Hz · 5 s × N, no overlap", status: "tested",
    what: `<p>The recording is resampled to 4,000 samples per second, band-pass filtered to 100–1,950 Hz (heartbeat and hum removed) and cut into non-overlapping 5-second chunks of 20,000 samples. The last short piece is zero-padded; <b>every chunk is read</b> and the scores are averaged.</p>
      <p>Why 4 kHz: 99.95–99.99 % of lung-sound energy is below 2 kHz, and KAUH is recorded at 4 kHz, so a higher common rate would leave an empty band that reveals the hospital.</p>`,
    inside: `<div class="eq">resample_poly → 4,000 Hz
Butterworth band-pass 100–1,950 Hz, zero phase (order 5 in training, 4 in the plug-and-play script)
chunk = 20,000 samples · valid_samples kept for masking
loudness: RMS of the real samples, clip ±10 (training) · whole-recording z-score, clip ±10 (script)</div>
      <p>The two loudness rules differ between training and the plug-and-play script: an open item to align.</p>`,
    evidence: `<p>${code("Furqan_Basra/…/actual_usage_plug_and_play/audio_inference.py", "Furqan_Basra/…/preprocessing*/audio_processor.py, config.py")}</p><p>The six quality measures shown on the Run page are the integration engine's, used for its reliability score.</p>`,
    demo: "run" };
  N.a_enc = { lane: "audio", col: 2, title: "Log-mel → ternary Mamba", plain: "Learns lung-sound patterns", eng: "64×157 log-mel · stem 192 · 4 Mamba · d192", status: "training",
    teacher: "Audio DASS-Small (AudioSet, 29.5 M, 112.71 MB) · trained", short: "Audio DASS-Small",
    what: `<p>Each chunk becomes a 64 × 157 log-mel picture. A small convolutional stem finds short events such as crackles, four ternary Mamba (selective state-space) blocks read the 79 frames in both directions, and pooling (0.7 × mean + 0.3 × top-8) gives 256 numbers.</p>
      <p><b>Trained in Furqan's pipeline: 77.37 % accuracy (147 of 190 patients), macro-F1 0.678, AUROC 0.863 at 0.438 MB</b>, level with its 112.7 MB FP32 teacher (77.37 %, 0.672). It runs in Furqan's plug-and-play module and is not yet loaded into this site, so the audio output here is simulated.</p>`,
    inside: `<dl class="kv"><dt>Front end</dt><dd>STFT n_fft 256, hop 128 · 64 Slaney mel bands 50–2,000 Hz · dB · per-chunk standardisation (no weights)</dd>
      <dt>Stem</dt><dd>Conv1d 64→192 k3 + GroupNorm + GELU · BitConv1d 192→192 k3 stride 2 → [79, 192]</dd>
      <dt>Sequence</dt><dd>4 ternary Mamba blocks: d_model 192, inner 384, state 16, step rank 12, conv 4; blocks 2 and 4 reversed</dd>
      <dt>Precision</dt><dd>in_proj, x_proj, out_proj, stem and embedding BitLinear (ternary weights, 8-bit activations); A, D, norms 16-bit; classifier 256→3 full precision</dd>
      <dt>Parameters</dt><dd>1,206,915 · 1,130,496 ternary (93.7 %) · 0.438 MB packed · 47.7 ms per chunk on CPU</dd></dl>
      <div class="eq">h_t = exp(Δ_t A) h_(t−1) + Δ_t B_t u_t
y_t = C_t h_t + D u_t,   out = out_proj(y_t ⊙ SiLU(z_t))</div>
      <p>The engine package still holds an older, untrained reference encoder (16 kHz SincNet + CNN + Mamba-2 SSD, 2,274,849 parameters); since 16 Dec Furqan's trained model runs in the engine instead (--members, TC-S06), and the reference encoder is kept only for comparison.</p>`,
    evidence: `<p>${code("Furqan_Basra/…/actual_usage_plug_and_play/ternary_mamba_model.py", "Furqan_Basra/…/stage5b_part2_ternary_1_58bit_5fold_results_2026_12_09_09_59/")}</p><p>Results: <a href="#" data-go="res">Results → Lung sounds</a>.</p>` };
  N.a_proj = { lane: "audio", col: 3, title: "Projector", plain: "Into the shared space", eng: "adapter 256 → 384 → 256", status: "tested",
    what: `<p>Integration engine. Maps the branch embedding into one 256-dimensional space shared by all three inputs, so that "pneumonia" from a sound and "pneumonia" from an X-ray land near the same point.</p>`,
    inside: `<p>Trained with class prototypes (cosine similarity, temperature 0.1) and VICReg variance and covariance terms that stop the space from collapsing. Contrastive (CLIP-style) alignment is not possible: no patient has all three inputs.</p>
      <div class="eq">L_proto = −log softmax_k( cos(e, p_k) / 0.1 )[y]
L = L_proto + 0.04·L_var + 0.04·L_cov</div>`,
    evidence: `<p>${code("models/fusion/projector.py", "losses/alignment.py")}</p><p>${tests("test_fusion_and_system", "test_losses_and_metrics")}</p><p>Trained in Semester 8 (milestone M4).</p>` };
  N.a_head = { lane: "audio", col: 4, title: "Head + referral gate", plain: "Audio's own diagnosis", eng: "Linear 256 → 3 · refer if p < 0.60", status: "tested",
    what: `<p>Gives the lung sound's own opinion over healthy, COPD and pneumonia, averaged over the chunks of a recording and the recordings of a patient. If the top probability is below 0.60 the answer is <b>refer to a doctor</b>; a pneumonia probability of 0.35 or more raises a pneumonia alert.</p>
      <p>The raw softmax is already well calibrated (ECE 0.047), so no temperature is applied. At 0.60, 152 of 190 patients are answered with 82.9 % accuracy (cut-off read on the test patients, so optimistic).</p>`,
    inside: `<div class="eq">p = softmax(mean over chunks and recordings of logits)      # T = 1.0 recommended by the calibration audit
refer  if max p < 0.60          pneumonia alert  if p_pneumonia ≥ 0.35</div><p>In the engine the 3 audio classes map to normal, COPD and pneumonia; audio never votes for "other respiratory".</p>`,
    evidence: `<p>${code("Furqan_Basra/…/actual_usage_plug_and_play/audio_inference.py: predict_patient", "Furqan_Basra/…/stage5b_part2_calibration_and_ece_audit/")}</p>` };
  N.a_rel = { lane: "audio", col: 5, title: "Reliability score", plain: "How far to trust it", eng: "MLP[z, q, H, p_max] → r", status: "tested",
    what: `<p>Integration engine. Scores how much this recording can be trusted for this patient, from its embedding, its quality measures and how certain its prediction is. A noisy or clipped recording gets a low score.</p>`,
    inside: `<div class="eq">r_audio = MLP( [z, quality(6), entropy, top probability] )</div>`,
    evidence: `<p>${code("models/fusion/reliability.py")}</p><p>${tests("test_fusion_and_system")}</p>` };

  // ----------------------------------------------------------------- image lane
  N.i_in = { lane: "image", col: 0, title: "Radiograph", plain: "PNG or JPEG of the chest", eng: "8-bit grey · DICOM rejected", status: "tested",
    what: `<p>A frontal chest X-ray, when the clinic has one, read as 8-bit grey. Training data in Hassaan's pipeline: NIH ChestX-ray14 (112,120 images, 30,805 patients), Kermany paediatric (5,856 images) and TBX11K (needs supervisor approval).</p>`,
    inside: `<p>Labels: No Finding → Healthy, Emphysema → COPD, Pneumonia → Pneumonia, the rest → Others; Kermany NORMAL/PNEUMONIA; TBX11K healthy / TB. Patient-level StratifiedGroupKFold (5 folds, seed 42): fold 0 test (25,043 images), fold 1 validation (24,859).</p>`,
    evidence: `<p>${code("Malik_Hassaan/image_pipeline/step1_input/input.py", "Malik_Hassaan/image_pipeline/data_prep/build_manifest.py, manifest.py")}</p><p>The manifest builder stops if a patient appears in two splits.</p>` };
  N.i_pre = { lane: "image", col: 1, title: "Quality, CLAHE, 224", plain: "Check and enhance", eng: "flags · CLAHE 2.0 / 8×8 · square 224", status: "tested",
    what: `<p>The image is flagged if its shorter side is under 256 pixels or it is blank (pixel SD under 5); a flagged image goes straight to <b>Others (poor quality)</b>. Otherwise contrast is enhanced locally (CLAHE) and the image is resized to 224 × 224 and scaled to [−1, 1].</p>`,
    inside: `<dl class="kv"><dt>Quality</dt><dd>too_small: min side &lt; 256 · blank: SD &lt; 5</dd><dt>CLAHE</dt><dd>clip limit 2.0, 8 × 8 tiles</dd>
      <dt>Resize</dt><dd>square 224 × 224, INTER_AREA (aspect ratio not kept)</dd></dl><p>The six quality measures on the Run page are the integration engine's, used for its reliability score.</p>`,
    evidence: `<p>${code("Malik_Hassaan/image_pipeline/step2_quality/quality.py", "Malik_Hassaan/image_pipeline/step3_preprocess/preprocess.py")}</p>`, demo: "run" };
  N.i_enc = { lane: "image", col: 2, title: "Ternary ViT", plain: "Reads the X-ray in patches", eng: "196 patches · d192 · 8 blocks · 3 heads", status: "training",
    teacher: "Same ViT in FP32, pre-trained on ChestX-ray14 (16 Dec)", short: "FP32 ViT (16 Dec)",
    what: `<p>A small vision transformer cuts the image into 196 squares of 16 × 16 pixels and reads them like words; eight ternary blocks relate every square to every other one. The class token becomes the 256-number image embedding.</p>
      <p><b>Trained in three stages in Hassaan's pipeline (16 Dec, one seed):</b> an FP32 encoder pre-trained on the 14 ChestX-ray14 findings, an FP32 teacher on Healthy, COPD, Pneumonia and Others, and this ternary student distilled from it. Student macro-F1 0.482 against the teacher's 0.464 on 26,650 test images. It finds pneumonia on children's X-rays (97.7 %) but rarely on adults' (6 of 285), so it partly learned the dataset style (defect D-11). It is not loaded into this site, so the X-ray output here is simulated.</p>`,
    inside: `<dl class="kv"><dt>Shape</dt><dd>Conv2d patch 16 → 196 tokens + class token; dim 192, depth 8, 3 heads, MLP 768</dd>
      <dt>Precision</dt><dd>qkv, attention output and both MLP layers BitLinear (ternary, 8-bit activations); patch embedding, norms, projection 192→256 and classifier full precision</dd>
      <dt>Parameters</dt><dd>3,697,092 · 3,538,944 ternary (95.7 %)</dd></dl>
      <p>The engine's untrained reference encoder has the same shape but keeps biases and is meant to start from ImageNet DeiT-Tiny weights (verified cosine 1.00000), the planned fix for D-11.</p>`,
    evidence: `<p>${code("Malik_Hassaan/image_pipeline/step4_encoder/model.py", "Malik_Hassaan/image_pipeline/train/train.py")}</p>` };
  N.i_proj = { ...N.a_proj, lane: "image", title: "Projector", eng: "adapter 256 → 384 → 256" };
  N.i_head = { lane: "image", col: 4, title: "Head (4 classes)", plain: "X-ray's own diagnosis", eng: "Linear 256 → 4 · most probable class",
    status: "tested",
    what: `<p>Gives the X-ray's own opinion over all four classes: Healthy, COPD, Pneumonia and <b>Others</b> (any other finding, learned since 16 Dec). The decision is the most probable class; only an image that failed the quality check is referred by the branch itself.</p>`,
    inside: `<div class="eq">k = argmax p
decision = k   (Healthy, COPD, Pneumonia or Others)</div><p>The first model (12 Dec) had three classes and per-class thresholds; it is superseded. The out-of-distribution score is a placeholder (0.0) and no temperature is fitted yet.</p>`,
    evidence: `<p>${code("Malik_Hassaan/image_pipeline/step5_decision/decision.py", "Malik_Hassaan/image_pipeline/results_s0/comparison.json")}</p>` };
  N.i_rel = { ...N.a_rel, lane: "image", what: `<p>Scores how far this X-ray can be trusted, from its embedding, its quality measures and its certainty. An under-exposed or blurred image gets a low score.</p>` };

  // ----------------------------------------------------------------- text lane
  N.t_in = { lane: "text", col: 0, title: "Triage form", plain: "Age, vitals, complaints", eng: "7 fields + complaint text", status: "trained",
    what: `<p>What a Basic Health Unit records: age, sex, respiratory rate, SpO2, temperature, heart rate, systolic blood pressure and the complaint. Any field may be missing.</p>
      <p>Training data: NHAMCS emergency-department visits 2016–2022 (US CDC, open): 18,274 adult visits, 14,127 after our cleaning policy.</p>`,
    inside: `<p>Implausible values (for example SpO2 above 100) become missing. Temperatures above 45 are read as Fahrenheit and converted.</p>`,
    evidence: `<p>${code("data/nhamcs.py", "data/text_datasets.py")}</p><p>${tests("test_nhamcs", "test_data")}</p><p>Defect D-06 fixed: the earlier cohort let a missing respiratory complaint reveal the label.</p>` };
  N.t_pre = { lane: "text", col: 1, title: "Clinical tokenizer", plain: "Record → 50-word vocabulary", eng: "v2 · 50 tokens · ≤16 per record", status: "tested",
    what: `<p>Each value becomes one token for its band, for example <code>spo2_90_92</code> or <code>age_65_75</code>; complaints become keywords such as <code>cough</code>. A missing value simply gives no token. Diagnosis words in the complaint ("PNA", "COPD exacerbation") are removed first, so the model cannot read the answer.</p>`,
    inside: `<p>Vocabulary v2 has 50 tokens: 6 bands for each vital sign (all v1 cut-offs kept), sex, 9 complaint keywords and "other complaint". Trees lost about 3 macro-F1 points with the coarser 32-token v1.</p>
      <p>No positional embeddings: each token names its field, so a record is a set, not a sentence.</p>`,
    evidence: `<p>${code("models/text/tokenizer.py")}</p><p>${tests("test_tokenizer")}</p><p>This exact tokenizer runs in the <a href="#" data-go="run">Run a patient</a> page.</p>`, demo: "run" };
  N.t_enc = { lane: "text", col: 2, title: "Ternary transformer", plain: "3.17 M-parameter student", eng: "6 blocks · d256 · 4 heads · FFN 512", status: "trained",
    teacher: "Bio_ClinicalBERT, 110 M · trained (distillation)", short: "Bio_ClinicalBERT, 110 M",
    what: `<p>A small transformer whose weights are only −1, 0 or +1. It learned from Bio_ClinicalBERT, a 110 M-parameter clinical language model, by copying its softened answers (knowledge distillation).</p>
      <p><b>Clean cohort: macro-F1 0.447 against 0.458 for the teacher</b>, a drop of 1.1 points (target at most 5) with about 35 times fewer parameters.</p>`,
    inside: `<dl class="kv"><dt>Blocks</dt><dd>6 pre-norm blocks, dim 256, 4 heads, FFN 512, GELU; mean pooling over tokens</dd>
      <dt>BitLinear</dt><dd>per-token absmax INT8 activations, absmean ternary weights</dd>
      <dt>Parameters</dt><dd>3,165,184 · 99.4 % ternary · 0.81 MB deployed</dd></dl>
      <div class="eq">L = CE(y, p_s) + T²·KL(p_t^T ‖ p_s^T) [+ 0.5·Σ_l ‖W_l h_s(l) − h_t(2l)‖²],   T = 2</div>
      <p>The teacher reads the same record as a sentence with raw values; the student reads the banded tokens.</p>`,
    evidence: `<p>${code("models/text/encoder.py", "models/text/teacher.py", "models/transformer.py", "losses/distillation.py")}</p><p>${tests("test_encoders", "test_quantization", "test_losses_and_metrics")}</p><p>The trained weights run live in this browser: <a href="#" data-go="run">Run a patient</a> · <a href="#" data-go="bits">Inside 1.58-bit</a>.</p>` };
  N.t_proj = { ...N.a_proj, lane: "text" };
  N.t_head = { lane: "text", col: 4, title: "Head + temperature", plain: "Text's own diagnosis", eng: "LN → 128 → 4 · ÷T_text", status: "trained",
    what: `<p>The trained head gives the triage record's own opinion. ECE (calibration error) of the trained student: 0.047.</p>`,
    inside: N.a_head.inside, evidence: N.a_head.evidence };
  N.t_rel = { ...N.a_rel, lane: "text", what: `<p>Scores how far this record can be trusted: a record with SpO2, respiratory rate and complaints gets more trust than one with only an age.</p>` };

  // ----------------------------------------------------------------- shared
  N.fuse = { lane: "shared", title: "Availability-aware fusion", plain: "Uses whatever is present", eng: "α = softmax(r | available)", status: "tested",
    what: `<p>Combines only the inputs that are present. Missing inputs get weight zero; nothing is filled in with fake values. More reliable inputs get more weight. This answers our second research question.</p>`,
    inside: `<div class="eq">α_m = softmax over available m of r_m        (missing → α_m = 0)
e   = Σ α_m e_m
logits = β·C(e) + (1 − β)·Σ α_m l_m          β = 0.5, re-chosen on validation</div>
      <p>Trained on class-consistent pseudo-sets (one sample per input, same label, different people) with modality dropout 0.4; 15 % of sets contain one disagreeing member. Baselines: zero-filled concatenation, averaging (the MVS rule) and a product of experts, which the learned fusion must beat.</p>`,
    evidence: `<p>${code("models/fusion/set_fusion.py", "data/pseudo_sets.py", "baselines/fusion.py")}</p><p>${tests("test_fusion_and_system")}</p><p>Try it: <a href="#" data-go="run">Run a patient</a>.</p>` };
  N.conflict = { lane: "shared", title: "Conflict check", plain: "Warns if inputs disagree", eng: "≥2 confident (p ≥ 0.7), different class", status: "tested",
    what: `<p>If two inputs are each confident but point to different diseases, the report shows a warning instead of hiding the disagreement.</p>`,
    inside: `<div class="eq">conflict = |{ argmax p_m : m available, max p_m ≥ 0.7 }| ≥ 2</div>`,
    evidence: `<p>${code("models/fusion/set_fusion.py: detect_conflict")}</p><p>${tests("test_fusion_and_system")}</p>` };
  N.report = { lane: "shared", title: "Local report", plain: "On the laptop, offline", eng: "Gradio on 127.0.0.1 · 0 network calls", status: "measured",
    what: `<p>The result appears in a local interface on the same laptop: the suggested class, each input's own opinion and weight, quality notes and any conflict warning. It is decision support; the health worker decides.</p>`,
    inside: `<dl class="kv"><dt>Size</dt><dd>3.44 MB integration package with the reference encoders (39.82 MB in FP32, 11.6× smaller); about 3.1 MB with the trained 0.438 MB audio model</dd><dt>Latency</dt><dd>462 ms median, 2 audio windows, 6 CPU threads</dd>
      <dt>Memory</dt><dd>425 MB peak</dd><dt>Network</dt><dd>0 calls: a test blocks every socket during a diagnosis</dd><dt>Package</dt><dd>own format, ternary weights packed 4 per byte, reload check</dd></dl>`,
    evidence: `<p>${code("export/package.py", "export/runtime.py", "app/gradio_app.py", "tools/build_mvs_package.py")}</p><p>${tests("test_system_requirements", "test_export_and_size", "test_reporting")}</p>` };

  g.PIPE = { N, LANES, COLS, STATUS };
})(window);
