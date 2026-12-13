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
  N.a_in = { lane: "audio", col: 0, title: "Stethoscope recording", plain: "WAV from a digital stethoscope", eng: "WAV · any rate → 16 kHz mono", status: "tested",
    what: `<p>The health worker records the chest with a digital stethoscope. Any length works; ICBHI recordings are about 20 seconds.</p>
      <p>Training data: ICBHI 2017 (920 recordings, 126 patients), KAUH (about 112 subjects), BRACETS and TR, prepared by Furqan's audio pipeline.</p>`,
    inside: `<dl class="kv"><dt>Format</dt><dd>WAV (PCM 16/24/32-bit or float), mono or stereo (averaged)</dd><dt>Resampling</dt><dd>to 16,000 Hz</dd>
      <dt>Normalisation</dt><dd>peak scaled to 0.95</dd></dl>`,
    evidence: `<p>${code("ternary_diagnostic/preprocessing/audio.py", "ternary_diagnostic/data/audio_datasets.py")}</p><p>${tests("test_audio_branch", "test_data")}</p>` };
  N.a_pre = { lane: "audio", col: 1, title: "Windows and band", plain: "5-second pieces, 2 used", eng: "100–2000 Hz · 5 s, 50 % overlap · cap 2", status: "tested",
    what: `<p>The recording is filtered to the lung-sound band and cut into 5-second windows that overlap by half. To keep a diagnosis under half a second, at most two windows, evenly spaced, go to the model.</p>
      <p>Six quality measures (noise, clipping, length, level, silence, flatness) are computed for the reliability head.</p>`,
    inside: `<div class="eq">hop = round(5 s × 16 kHz × (1 − 0.5)) = 40,000 samples
last window aligned to the end of the recording
chosen = linspace(0, W−1, 2).round()     # export/runtime.py select_windows</div>
      <p>The common 100–2000 Hz band removes bandwidth differences between datasets, which a raw-waveform model could otherwise use to recognise the dataset instead of the disease (a confound found in our literature review).</p>
      <p>Latency with 4 windows was 1,176 ms (defect D-01); the 2-window cap gives 462 ms.</p>`,
    evidence: `<p>${code("preprocessing/audio.py: window_starts, split_windows, audio_quality_features", "export/runtime.py: select_windows")}</p><p>${tests("test_audio_branch")}</p><p>Defect D-01 (mitigated) · change of 4 Dec 2026.</p>`,
    demo: "run" };
  N.a_enc = { lane: "audio", col: 2, title: "SincNet → CNN → SSM", plain: "Learns lung-sound patterns", eng: "80 sinc · CNN 96/128/192 · 4 bi-SSD", status: "tested",
    teacher: "Audio DASS-Small teacher (Furqan's pipeline) · trained", short: "Audio DASS-Small",
    what: `<p>Learnable band-pass filters read the raw sound. A small ternary convolutional network finds short events such as crackles, and four bidirectional state-space blocks read the whole window in linear time.</p>
      <p>Furqan's full-precision model of this design is trained: <b>macro-F1 0.570, AUROC 0.834 over 193 patients</b> (5-fold, patient-level). Since then the audio pipeline has trained a 1.58-bit ternary Mamba student (log-Mel front end, 0.438 MB) that reaches <b>macro-F1 0.678 over 190 patients</b>, level with its 112.7 MB FP32 teacher (0.672). It is not yet loaded into this engine, so this SincNet encoder still runs with untrained weights here.</p>`,
    inside: `<dl class="kv"><dt>Front end</dt><dd>SincConv1d, 80 filters, kernel 251, stride 10</dd><dt>CNN</dt><dd>ternary 1-D residual CNN, 96 / 128 / 192 channels</dd>
      <dt>Sequence</dt><dd>4 bidirectional selective state-space blocks: Mamba-2 SSD with Mamba-3's exponential-trapezoidal rule and rotary state update (no MIMO), d_model 256, d_state 16</dd>
      <dt>Precision</dt><dd>projections ternary (W1.58A8); step size, B and C projections INT8, because low-bit recurrence is fragile (Bi-Mamba, Quamba)</dd>
      <dt>Parameters</dt><dd>2,274,849 · 90.6 % ternary · 0.74 MB deployed (9.11 MB in FP32)</dd></dl>
      <div class="eq">h_t = exp(Δ·A) h_{t−1} + Δ·B_t x_t        (discretised, trapezoidal in the Mamba-3 variant)
y_t = C_t h_t</div><p>Written in plain PyTorch so it runs on Windows CPUs without custom kernels.</p>`,
    evidence: `<p>${code("models/audio/sincnet.py", "models/audio/cnn.py", "models/audio/ssm.py", "models/audio/encoder.py")}</p><p>${tests("test_ssm", "test_audio_branch", "test_encoders")}</p><p>FP32 results: <a href="#" data-go="res">Results → Lung sounds</a>.</p>` };
  N.a_proj = { lane: "audio", col: 3, title: "Projector", plain: "Into the shared space", eng: "adapter 256 → 384 → 256", status: "tested",
    what: `<p>Maps the audio embedding into one 256-dimensional space shared by all three inputs, so that "pneumonia" from a sound and "pneumonia" from an X-ray land near the same point.</p>`,
    inside: `<p>Trained with class prototypes (cosine similarity, temperature 0.1) and VICReg variance and covariance terms that stop the space from collapsing. Contrastive (CLIP-style) alignment is not possible: no patient has all three inputs.</p>
      <div class="eq">L_proto = −log softmax_k( cos(e, p_k) / 0.1 )[y]
L = L_proto + 0.04·L_var + 0.04·L_cov</div>`,
    evidence: `<p>${code("models/fusion/projector.py", "losses/alignment.py")}</p><p>${tests("test_fusion_and_system", "test_losses_and_metrics")}</p><p>Trained in Semester 8 (milestone M4).</p>` };
  N.a_head = { lane: "audio", col: 4, title: "Head + temperature", plain: "Audio's own diagnosis", eng: "LN → 128 → 4 · ÷T_audio", status: "tested",
    what: `<p>Gives the lung sound's own opinion over the four classes, then calibrates it so that "80 % sure" really means right about 80 % of the time.</p>`,
    inside: `<div class="eq">p_audio = softmax( head(z) / T_audio )     # T fitted on validation data</div><p>An auxiliary head predicts crackles and wheezes per cycle during training.</p>`,
    evidence: `<p>${code("models/common.py: ClassifierHead", "models/fusion/calibration.py")}</p><p>${tests("test_fusion_and_system")}</p>` };
  N.a_rel = { lane: "audio", col: 5, title: "Reliability score", plain: "How far to trust it", eng: "MLP[z, q, H, p_max] → r", status: "tested",
    what: `<p>Scores how much this recording can be trusted for this patient, from its embedding, its quality measures and how certain its prediction is. A noisy or clipped recording gets a low score.</p>`,
    inside: `<div class="eq">r_audio = MLP( [z, quality(6), entropy, top probability] )</div>`,
    evidence: `<p>${code("models/fusion/reliability.py")}</p><p>${tests("test_fusion_and_system")}</p>` };

  // ----------------------------------------------------------------- image lane
  N.i_in = { lane: "image", col: 0, title: "Radiograph", plain: "PNG or JPEG of the chest", eng: "8-bit grey · any size", status: "tested",
    what: `<p>A frontal chest X-ray, when the clinic has one. Training data: NIH ChestX-ray14 (112,120 images, 30,805 patients) for pre-training and Kermany paediatric (5,856 images).</p>`,
    inside: `<p>Labels are mapped to the four classes with a fixed priority rule; images whose findings are all outside the ontology are excluded. Splits are by patient.</p>`,
    evidence: `<p>${code("data/image_datasets.py", "data/ontology.py", "Malik_Hassaan/image_pipeline/")}</p><p>${tests("test_image_branch", "test_ontology_and_splits")}</p><p>Defect D-03 fixed: duplicate Kermany folders were counted twice.</p>` };
  N.i_pre = { lane: "image", col: 1, title: "Quality, CLAHE, 224", plain: "Check and enhance", eng: "CLAHE 2.0 / 8×8 · letterbox 224", status: "tested",
    what: `<p>The image is checked for quality (too dark, too bright, blurred), its contrast is enhanced locally (CLAHE), and it is resized to 224 × 224 without stretching.</p>`,
    inside: `<dl class="kv"><dt>CLAHE</dt><dd>clip limit 2.0, 8 × 8 tiles</dd><dt>Letterbox</dt><dd>longer side to 224, black padding</dd>
      <dt>Quality</dt><dd>mean, contrast, dark share, bright share, sharpness (Laplacian variance), histogram entropy</dd></dl>`,
    evidence: `<p>${code("preprocessing/image.py")}</p><p>${tests("test_image_branch")}</p>`, demo: "run" };
  N.i_enc = { lane: "image", col: 2, title: "Ternary ViT", plain: "Reads the X-ray in patches", eng: "DeiT-Tiny · 196 patches · d192 · 8 blocks", status: "training",
    teacher: "FP32 ViT: ImageNet DeiT-Tiny + ChestX-ray14 (planned, not yet trained)", short: "FP32 DeiT-Tiny ViT (planned)",
    what: `<p>A small vision transformer cuts the image into 16 × 16 pieces and reads them like words. It starts from a model pre-trained on ImageNet and then on ChestX-ray14's 14 findings, because small vision transformers learn poorly from scratch.</p>`,
    inside: `<dl class="kv"><dt>Shape</dt><dd>224 × 224, patch 16 → 196 tokens + class token; dim 192, depth 8, 3 heads, MLP ratio 4</dd>
      <dt>Precision</dt><dd>Q, K, V, output and MLP projections ternary (as in ViT-1.58b and BitMedViT); biases kept (about 30 KB) because DeiT's pretrained biases are needed</dd>
      <dt>Parameters</dt><dd>3,696,064 · 95.7 % ternary · 1.06 MB deployed (14.78 MB in FP32)</dd></dl>
      <p>Weight loading verified against the reference implementation: cosine similarity 1.00000 on all 8 blocks (defect D-04 fixed).</p>`,
    evidence: `<p>${code("models/image/encoder.py", "models/image/pretrained.py")}</p><p>${tests("test_image_branch", "test_encoders")}</p>` };
  N.i_proj = { ...N.a_proj, lane: "image", title: "Projector", eng: "adapter 256 → 384 → 256" };
  N.i_head = { ...N.a_head, lane: "image", plain: "X-ray's own diagnosis", eng: "LN → 128 → 4 · ÷T_image",
    what: `<p>Gives the X-ray's own opinion over the four classes, calibrated by temperature scaling.</p>` };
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
