# Audio branch and whole-pipeline research (four rounds), decisions and open issues

Date: 2026-12-01. Scope: the audio branch (next model after text and image) and every pipeline stage it touches.
**Evidence status.** Rounds 1 to 4 were read as search snippets, not as full papers. A fifth pass (below, "Verification pass")
opened the papers that carry the most weight and replaced snippets by verbatim facts where it could. Many sources are 2025 to
2026 arXiv preprints that I could not check for peer review; numbers quoted from them are *claims by those papers*. Anything
still marked **[verify]** must be opened and read before it is quoted in the proposal or a defence.

## Round 1. What the audio benchmark really measures, and what is confounded

Findings
* The official ICBHI protocol is a 60/40 patient-disjoint split and the Score is (sensitivity + specificity) / 2 over four
  cycle classes. Reported scores on it rose from 58.3 (2022) to about 66.6 (2024) and a late-2025 preprint claims 68.1
  (self-reported). Results from random or cycle-level splits are not comparable. [verify]
* A leakage study reports that cycle-level splitting inflates ICBHI accuracy to 95 to 99 %, caused by patient leakage, and
  evaluates with repeated stratified patient-level 5-fold cross-validation with corrected tests. [verify]
* **Device confounding is documented (verified, see Verification pass).** In ICBHI, 122 of 126 patients were recorded with a single
  device, so patient identity and device are confounded and models can learn device-specific spectral signatures. Papers treat each stethoscope as a
  domain (supervised contrastive alignment, +2.2 points), study causal interventions (interventions reduce but do not remove
  device information; removing it aggressively harms pathology features), or condition on metadata instead.
* Public lung-sound datasets with *patient-level diagnosis*: only ICBHI and KAUH are confirmed. HF_Lung_V1 has event labels
  (wheeze, stridor, rhonchi), no diagnosis. SPRSound is paediatric with event labels. KAUH has 9 COPD and 5 pneumonia subjects
  in one reported table. BRACETS could not be checked by search.
* Foundation models: general audio models (BEATs, M2D, BYOL-A, AST) reach or approach the ICBHI baseline, and a general
  model beat the respiratory-specific OPERA-CT in one comparison (OPERA-CT 48.97 vs M2D 59.38 under the official split).

Consequences for this project
1. Dataset identity is a first-class risk, not a footnote. We evaluate per dataset, add a dataset probe, a leave-one-dataset-out
   test, use one common band, and offer an adversarial head (implemented, below).
2. **Audio pneumonia cannot be proven with the current data.** ICBHI has 6 pneumonia and 2 LRTI patients (verified), KAUH 5 and BRACETS
   about 6 (Furqan's logs [verify]), roughly 19 in total and fewer in any test fold. The report therefore gives exact intervals and patient counts.
   A patient recall of 4/5 has a 95 % interval of 28 % to 99 %. Table 3's "pneumonia sensitivity drop of at most 3 points" is
   not testable for audio; restate it as exploratory for audio.
3. The pending data requests (PERCH, Bangladesh, Malawi) are the only way to change point 2.

## Round 2. Can a state-space audio model be ternary?

Findings
* Recurrent state and gate/output-projection outliers are the documented weak point of low-bit Mamba: 6-bit state already
  degrades a 1.3 B model badly unless special scaling is used; Quamba found transformer quantization methods transfer poorly
  because of outliers in the SSM output; MambaQuant reaches 8-bit with under 1 % loss. A later paper argues rounding errors
  feed back into every state update. No source found for ternary Mamba (Bi-Mamba results were not retrievable). [verify]
* BitNet b1.58 2B4T training recipe: SubLN normalisation, squared-ReLU, 8-bit per-token activations, a two-stage learning-rate
  schedule (high peak, then an abrupt cooldown) and weight decay peaking at 0.1. Exact learning-rate values were not retrieved.
* Nothing found for ternary raw-waveform audio classification with distillation on small data. Our audio branch is novel
  ground; there is no published number to lean on.
* Mamba-3 (ICLR 2026, arXiv 2603.15569): exponential-trapezoidal rule, complex-valued state, MIMO. A third-party summary says
  it drops the short convolution. The code's block is **"Mamba-2 SSD with the trapezoidal rule and a learned rotary phase"**: it
  has no MIMO, keeps the short convolution and does not use data-dependent rotation. Do not call it Mamba-3 in the proposal
  without that qualifier. Furqan's FP32 model uses the official library with MIMO, so it is a different network.

Decisions (implemented)
* Recurrence parameters (A, D, dt bias, rotation) stay FP16 (already so). New option `audio.dt_bc_precision: int8` keeps the
  projections that set step size, B and C at INT8 and the gate and value path ternary. Cost +37 KB. Ablate it.
* Keep RMS normalisation in front of every ternary projection (already so). Not yet done: SubLN-style extra norm before the output
  projection, and the BitNet two-stage schedule. Candidate for round 5.

## Round 3. Teachers, small data, evaluation

Findings
* Cross-domain distillation (spectrogram teacher to raw-waveform student) has almost no direct evidence: one acoustic-scene
  study improved a waveform student from 69.4 to 73.0 with teacher-student learning; CMKD shows even a weak teacher can help
  but is spectrogram-to-spectrogram. [verify]
* The audio model is trained from scratch on about 100 patients. The two ways the literature handles this are a pre-trained
  audio foundation model or self-supervised pre-training on unlabelled respiratory audio.
* Evaluation on very small test sets should use grouped, repeated cross-validation, patient-level aggregation and exact or
  bootstrap intervals.

Decisions (implemented)
* `tools/audio_cv.py`: repeated stratified patient-grouped K-fold and leave-one-dataset-out, pooled patient-level report with
  bootstrap macro-F1 interval, per-class recall with Clopper-Pearson intervals, per-dataset results and dataset probe.
* Patient-balanced sampler (each patient equal weight inside a class). The previous sampler let one patient with 112 windows
  outweigh twenty patients with five.
* Common 100 to 2000 Hz band for every source (`audio.bandpass_*`).
* Not implemented, proposed (round 5): foundation-model teacher distillation; self-supervised pre-training on all unlabelled
  lung sound recordings (HF_Lung, SPRSound audio can be used *without labels*); see "Next experiments".

## Round 4. Fusion without paired patients, and the rest of the pipeline

Findings
* Late fusion under conditional independence needs no paired data and integrates missing modalities out (naive Bayes with
  missingness); product-of-experts is the same rule. Trusted multi-view classification (Dempster-Shafer over Dirichlet evidence)
  gives per-view uncertainty but is known to be fragile when views conflict. Unpaired methods named in the literature (ECCV 2024
  missing-modality prediction, PANDA) mostly assume a paired subset or class-level anchors. [verify]
* No Pakistani lung-sound dataset was found. The only Pakistani item is a Peshawar trial of wheeze/crackle detection, not COPD or pneumonia.

Consequences
* Our pseudo-sets sample one example per modality from the *same class*, i.e. exactly the conditional-independence assumption of
  naive Bayes. A learned fusion trained and tested on them can look good for that reason alone.
* **Implemented**: a parameter-free product-of-experts baseline in the system evaluation, next to mean-probability fusion. The
  learned fusion has to beat it on each of the seven input combinations to claim anything; otherwise report that it does not.
* Proposed: evidential (Dempster-Shafer) fusion as a second principled baseline; conformal prediction sets for missing modalities.

## Verification pass (papers opened in full or in large part)

Read through a page-fetch tool. Where the tool returned only the first part of a long page, the rest was a model summary and is
marked [S]; everything else is verbatim.

* **ICBHI patient counts** (Duzyel et al., Diagnostics 2026, doi:10.3390/diagnostics16223834, verbatim): 126 subjects, 920 recordings,
  6,898 cycles. Patients per diagnosis: COPD 64, healthy 26, URTI 14, bronchiectasis 7, **pneumonia 6**, bronchiolitis 6, LRTI 2, asthma 1.
  Our ontology maps LRTI to pneumonia, giving **8 pneumonia patients in ICBHI**. This matches the earlier audit (D3).
  I could not open the original ICBHI paper: a PubMed Central link I guessed was a different article and the challenge site's
  certificate has expired. The counts above are therefore second-hand but explicit.
* **Device confound** (Kontogiannis et al., arXiv 2611.03769, verbatim): "Since 122 of 126 patients used only one device, patient
  identity and device are largely confounded." Four devices (Meditron, LittC2SE, Litt3200, AKGC417L) over seven sites; AKGC417L
  gives 63 % of all cycles and over 80 % of crackle labels; LittC2SE (594 cycles) appears only in training. "A model can learn
  device-specific spectral signatures as a proxy for pathology." Their fix is FiLM conditioning on device, site, age, BMI and cycle
  duration on an AST-Base backbone: 4-class Score 64.11 +- 1.15 on the official split, five runs, against 66.55 and 67.55 for earlier
  multi-view methods listed in the same table. The paper does not use the word "shortcut" and has no limitations section.
* **Leakage-free protocol** (same Diagnostics paper, verbatim): cycle-level random folds versus patient-level folds. Patient-level
  protocol: per class, patients shuffled and dealt to five folds in turn, repeated three times with different seeds (15 test folds);
  patient prediction = mean of its cycles' probabilities; patient-level stratified bootstrap (1,000 resamples) for intervals;
  Nadeau-Bengio corrected t-tests with Holm adjustment [S]. Result for TabPFN-3: accuracy 0.9943 to 0.8722, **macro-F1 0.9807 to 0.5010**
  once leakage is removed. Authors' own limitation: "three classes have only six or seven patients, the per-class result of a fold
  can still depend strongly on a single patient." They dropped asthma (1 patient) and LRTI (2) as too few for patient-level CV.
  **Our `audio_cv` design is the same protocol** (round-robin by class, patient mean, patient bootstrap); the difference is that it
  also gives exact per-class intervals. They used 3 repeats; we default to 1 for time, so run `--repeats 3` for the final numbers.
* **BitNet b1.58 2B4T recipe** (arXiv 2504.12285v1, verbatim): weights by absmean to ternary, activations 8-bit per-token absmax,
  SubLN normalisation, **"all bias terms are removed from the linear layers and normalization layers"**, trained entirely from
  scratch; weight decay cosine to a peak of 0.1 in stage 1 and zero in stage 2; learning-rate stage 1 "relatively high peak" then an
  abrupt drop to a "significantly lower peak" about midway; no numeric learning rates are given; the phrase "quantization-aware training"
  does not appear. Consequences here: (1) our radiograph encoder with `image.bias: true` departs from the BitNet recipe on purpose,
  because DeiT's pretrained biases are needed (measured: features differ by a cosine of about 0.2 without them); (2) BitNet
  evidence concerns from-scratch pre-training at 4 T tokens, not ternary QAT of a small model on a small dataset, so it supports the
  weight/activation quantizers but not the training outcome.
* **Not read**: Quamba (the PDF exceeded the fetch limit); the Mamba-3 paper itself; PERCH and Malawi performance numbers;
  OPERA's per-task tables. The low-bit Mamba statements in Round 2 therefore remain snippet-level **[verify]**.

## Pipeline issues found (whole system)

| # | Issue | Severity | Status |
|---|---|---|---|
| 1 | Dataset/device shortcut in audio (healthy from KAUH/TR, ICBHI healthy 0 of 4 correct in run 9) | high | probe, LOSO, common band, adversarial head implemented; must be run |
| 2 | Pneumonia audio has about 19 patients (ICBHI 8 verified); recall cannot be shown to within a useful interval | high | exact intervals implemented; claim must be reworded; needs new data |
| 3 | Two audio code bases: FP32 library-Mamba MIMO (Furqan) vs ternary pure-PyTorch SSD (Ahmed) | high | adapter lets the ternary pipeline train on Furqan's chunks; a head-to-head FP32 comparison must be run |
| 4 | Class index orders differ (pneumonia and COPD swapped) | high | conversion implemented and tested |
| 5 | Test set of 24 patients, test set reused across many runs | high | cross-validation implemented |
| 6 | Not the official ICBHI split, so literature comparison impossible | medium | the raw-ICBHI path still produces the official-split cycle score; run it for comparability |
| 7 | Populations differ: children (Kermany, PERCH-type) vs adults (ICBHI, KAUH, NHAMCS, ChestX-ray14); "normal" means different things per modality | high | cannot be fixed by code; state it, report per dataset, never present fusion as patient-level evidence |
| 8 | Fusion trained/tested on class-consistent pseudo-sets | high | product-of-experts baseline added; keep the caveat on every fused number |
| 9 | Inference averages every window, latency grows with recording length | medium | `audio.max_windows` implemented; benchmark must be repeated with real recordings |
| 10 | Text headline numbers are on a leaky cohort; clean numbers not in the folder | medium | open (earlier audit) |
| 11 | "Mamba-3" wording overstates the implemented block | medium | wording fix needed in proposal |
| 12 | Energy estimate omits the SSM scan and accumulation | medium | state as upper bound |
| 13 | Code untracked in git, no backup | high | commit pending your decision |
| 14 | Documents (deck, script, G2) out of sync with proposal v2 | medium | open |

## Next experiments (ranked, "hard rounds" to run after the cross-validation baseline)

1. **Baseline first.** Run `audio_cv.py` k-fold, then LOSO. Everything below is judged against it using the intervals.
2. **Foundation-model teacher (highest upside, moderate evidence).** Fine-tune a BEATs or M2D model on the same folds, distil its
   soft labels into the ternary raw-waveform student. Compare student accuracy with and without the teacher. Expect modest gains;
   the literature does not show it for waveform students. Needs a spectrogram path only at training time.
3. **Self-supervised pre-training** of the SincNet + CNN + SSM encoder on all unlabelled lung-sound audio available (HF_Lung, SPRSound),
   then fine-tune. Addresses the "trained from scratch on 100 patients" problem without needing new labels.
4. **Dataset-adversarial vs metadata-conditioning ablation** (the latter conditions on device metadata at train time). Only if the
   probe shows a shortcut.
5. **Evidential fusion baseline** and conformal sets for missing modalities.

## Sources (read as search snippets only)
* ICBHI and benchmarks: https://arxiv.org/pdf/2512.22564 · https://github.com/pedramebd/lung-sound-classification · https://arxiv.org/html/2504.18004v1 · https://arxiv.org/html/2406.16148v3 · https://arxiv.org/html/2505.15307v1
* Device and dataset shortcuts: https://arxiv.org/html/2611.03769 · https://arxiv.org/abs/2312.09603 · https://arxiv.org/html/2605.29862 · https://www.arxiv.org/pdf/2506.10698
* Leakage and evaluation: https://pmc.ncbi.nlm.nih.gov/articles/PMC13802271/ · https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10604310/ · https://eden.dei.uc.pt/~ruipedro/publications/Conferences/BIOSIGNALS_2026_Pessoa.pdf
* Datasets: https://arxiv.org/pdf/2102.03049 (HF_Lung) · https://pmc.ncbi.nlm.nih.gov/articles/PMC7692889 (PERCH) · https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12447016/ (Malawi) · https://clinicaltrials.gov/study/NCT05268263 (Peshawar)
* Low-bit state-space models: https://aclanthology.org/2025.findings-acl.551.pdf · https://arxiv.org/pdf/2410.13229 · https://arxiv.org/pdf/2501.13484 · https://arxiv.org/html/2610.15709 · https://arxiv.org/pdf/2407.12397
* BitNet recipe and Mamba-3: https://arxiv.org/pdf/2504.12285 · https://arxiv.org/pdf/2603.15569 · https://tridao.me/blog/2026/mamba3-part2/
* Distillation: https://arxiv.org/pdf/2203.06760 · https://arxiv.org/pdf/1904.10135
* Fusion: https://arxiv.org/pdf/2407.12616 · https://www.medrxiv.org/content/10.1101/2022.10.22.22281402v1.full.pdf · https://arxiv.org/pdf/2204.11423 · https://arxiv.org/html/2409.00755v3
