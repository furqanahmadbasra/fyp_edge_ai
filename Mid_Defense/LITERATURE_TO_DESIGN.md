# Literature-to-Design Study (v1.0, 16 December 2026)

For every step of each pipeline: the paper behind it, what the paper showed, what we took, what we did not take and why. Then the alternatives we actually measured. Word/PDF version: [1_Documents/Ternary_Diagnostic_Literature_to_Design_v1.0.pdf](1_Documents/Ternary_Diagnostic_Literature_to_Design_v1.0.pdf).

Verdicts: ✅ Adopted · 🔧 Adapted · 📊 Baseline only · 🗓 Planned · ❌ Not adopted

## Lung-sound pipeline

**Owner:** Furqan Ahmad Basra  
**Steps in order:** WAV → 4 kHz, 100–1,950 Hz band, 5 s chunks → log-Mel (64 bands) → Conv1d stem → 4 ternary Mamba blocks → pooling → 256-number embedding → normal / COPD / pneumonia → refer if unsure

**Summary:** 8 adopted, 3 adapted, 1 baseline only, 1 planned, 1 not adopted

| Step | Paper | What the paper showed | What we took | What we did not take, and why | Verdict |
| --- | --- | --- | --- | --- | --- |
| 1. Data | [1], [2], [3] | ICBHI has 920 recordings from 126 patients and an official split that keeps patients apart. KAUH and BRACETS add more stethoscope recordings with a diagnosis per patient. | All three datasets, one label per patient (normal, COPD or pneumonia): 190 patients. | Breathing-cycle crackle and wheeze labels as the output: a clinic needs one answer per patient. They are used only as a small helper task (weight 0.20) during training. | ✅ Adopted |
| 2. How we test | [4] | If one patient's breathing cycles sit in both training and test, a model looks almost perfect: the same model fell from 0.98 to 0.50 macro-F1 when the split was by patient. | Patient-grouped 5-fold cross-validation over 190 patients. We only compare with patient-level results. | Splitting by breathing cycle, and the high published scores that rely on it. | ✅ Adopted |
| 3. Same sound for every device | [5] | 122 of ICBHI's 126 patients were recorded with one device, so a model can learn the device instead of the disease. | One 4 kHz sample rate and one 100–1,950 Hz band for every dataset; results reported per dataset; leave-one-dataset-out is the next check. | Giving the model the device name as an input, as that paper does: a clinic has one stethoscope, and we want the model to ignore the device, not rely on it. | 🔧 Adapted |
| 4. Input picture: log-Mel | [6], [7] | The strongest ICBHI results turn sound into a log-Mel spectrogram and use a large pretrained transformer; Patch-Mix reached an ICBHI score of 62.37 %. | The log-Mel input: 64 Slaney bands from 50 to 2,000 Hz, where crackles and wheezes lie. | The transformer itself: about 87 M parameters, far beyond the size an offline laptop model should have. | 🔧 Adapted |
| 4b. Alternative input: SincNet | [8] | SincNet learns its own band-pass filters, two numbers each, directly from the raw waveform. | It was the proposal's design and is still the engine's tested reference encoder (fallback). | Not in the trained branch: trained from scratch on the same 37 patients, SincNet and log-Mel were close (SincNet ahead with the Mamba, log-Mel ahead with a transformer), but SincNet ran 4.8 times slower on the CPU and does not match the log-Mel teacher needed for distillation. | ❌ Not adopted |
| 5. Big audio models | [9], [10] | General and respiratory foundation models (OPERA, pretrained on about 136,000 samples) reach the ICBHI baseline when used as fixed feature extractors. | OPERA-CE as a comparison baseline on our patients. | As the deployed model: large, and OPERA-CE reached only 0.470 macro-F1 on our 190 patients. | 📊 Baseline only |
| 6. Backbone: Mamba | [11] | Selective state-space models (Mamba) read long sequences in linear time, unlike attention. | Four ternary Mamba blocks of width 192 that alternate forward and backward reading (bidirectional). | The official GPU kernels: our target is a Windows laptop CPU, so the scan is written in plain PyTorch. | ✅ Adopted |
| 6b. Mamba-3 changes | [12] | Mamba-3 adds an exponential-trapezoidal update and complex-valued state tracking. | Two Mamba-3 changes in the engine's reference audio encoder. | Not in Furqan's trained student, which uses the original Mamba scan; the full Mamba-3 (MIMO, no short convolution) is not implemented. | 🔧 Adapted |
| 7. Teacher and distillation | [13], [14] | DASS: state-space audio models distilled from transformers are strong audio learners. Hinton et al.: a small student learns well from a big teacher's softened outputs. | Audio DASS-Small teacher (29.5 M parameters, 112.7 MB) taught the 1.21 M-parameter student: KL divergence at temperature 3 plus feature alignment. | Shipping the teacher: it is 257 times bigger than the 1.58-bit student, which matches it (0.678 against 0.672 macro-F1). | ✅ Adopted |
| 8. Rare classes | [15] | Logit adjustment changes the loss so that rare classes are not ignored. | Logit-adjusted cross-entropy in the student's loss (few pneumonia patients). | Nothing left out. | ✅ Adopted |
| 9. 1.58-bit weights | [16], [17] | BitNet b1.58: weights of −1, 0 or +1 with one scale per matrix and 8-bit activations match full precision at scale. The straight-through estimator makes rounding trainable. | 93.7 % of the student's weights ternary (BitLinear and BitConv layers), 8-bit activations, quantization-aware training with a four-epoch ramp; 2-bit packed file 0.438 MB. | Making every part ternary: see the next row. | ✅ Adopted |
| 10. Keep the memory precise | [18], [19] | Bi-Mamba keeps the recurrence at higher precision; Quamba finds that the state-space scan has outliers that break low-bit methods built for transformers. | The recurrence (A, D) and the norms stay at 16 bits; an engine option keeps step-size, B and C at 8 bits. | Ternarising the recurrence itself. | ✅ Adopted |
| 11. Trustworthy numbers | [20], [21] | Modern networks are over-confident unless calibrated. Clopper-Pearson gives exact intervals for small counts. | A calibration audit (ECE 0.047 for the 1.58-bit student) and exact intervals for pneumonia recall (9 of 17 patients). | Temperature scaling by default: the audit found the raw outputs already well calibrated, so it stays optional. | ✅ Adopted |
| 12. Do not learn the dataset | [22] | Gradient reversal trains features that cannot tell which source (domain) a sample came from. | An adversarial source head in the engine, implemented and tested. | Not used in the final student yet: leave-one-dataset-out testing comes first. | 🗓 Planned |

**Comparative study: lung-sound pipeline**

| Approach | Source | Size | Macro-F1 | Tested on | Decision |
| --- | --- | --- | --- | --- | --- |
| AST / Patch-Mix [6], [7] | Literature | ~87 M parameters, FP32 | ICBHI score 62.37 % | ICBHI official split (other metric) | Too large |
| OPERA-CE [9] | Our run | 15.32 MB, FP32 | 0.470 | 190 patients | Baseline only |
| Transformer from scratch: log-Mel / SincNet | Our run | Small | 0.750 / 0.660 | Fold 1, 37 patients | Compared |
| Mamba from scratch: log-Mel / SincNet [8] | Our run | Small | 0.553 / 0.652 | Fold 1, 37 patients | SincNet 4.8x slower |
| Dual-window STFT + distillation | Our run | Small | 0.814 | Fold 1, 37 patients | Close second |
| Log-Mel + distillation | Our run | Small | 0.832 | Fold 1, 37 patients | Chosen |
| Audio DASS-Small teacher [13] | Our run | 29.5 M, 112.71 MB | 0.672 | 190 patients, 5-fold | Teacher only |
| Mamba from scratch (no teacher) | Our run | 1.21 M | 0.569 | 190 patients, 5-fold | Below distilled |
| Transformer student (same teacher) | Our run | 1.21 M, 4.61 MB | 0.636 | 190 patients, 5-fold | Not adopted |
| FP32 student | Our run | 1.21 M, 4.66 MB | 0.657 | 190 patients, 5-fold | Reference |
| INT8 student (post-training) | Our run | 1.75 MB | 0.621 | 190 patients, 5-fold | Rejected |
| 1.58-bit student (final) | Our run | 0.438 MB | 0.678 | 190 patients, 5-fold | Deployed |

## Chest X-ray pipeline

**Owner:** Malik Muhammad Hassaan  
**Steps in order:** PNG or JPEG → grey image → quality check (size, blank) → CLAHE → 224 × 224 → ternary ViT (patch 16, 192 dims, 8 blocks) → healthy / COPD / pneumonia / others → most probable class

**Summary:** 3 adopted, 3 adapted, 1 baseline only

| Step | Paper | What the paper showed | What we took | What we did not take, and why | Verdict |
| --- | --- | --- | --- | --- | --- |
| 1. Data | [23], [24], [25] | ChestX-ray14: 112,120 adult radiographs with 14 findings. Kermany: 5,856 child radiographs, normal or pneumonia. TBX11K: about 11,200 radiographs including healthy and tuberculosis cases. | All three, with patient-level splits in the manifests; four classes: healthy, COPD (emphysema), pneumonia and others (the other ChestX-ray14 findings and TBX11K sick or TB). | Nothing left out, but a lesson learned: pneumonia came mostly from children (Kermany), so the model learned the source (defect D-11). | ✅ Adopted |
| 2. Contrast | [26] | CLAHE (contrast-limited adaptive histogram equalisation) brings out local detail without boosting noise. | CLAHE with clip limit 2.0 on 8 × 8 tiles, then a 224 × 224 resize. | Nothing left out. | ✅ Adopted |
| 3. CNN models | [27], [28] | CheXNet (DenseNet-121) detects pneumonia at radiologist level on ChestX-ray14; ResNet is the standard image backbone. | DenseNet-121 and ResNet-18 as image baselines (implemented in the engine). | As the deployed model: full-precision CNNs with millions of parameters, built for one input on a server. | 📊 Baseline only |
| 4. Vision transformer | [29] | A ViT reads an image as 16 × 16 patches; it works well only with very large training data. | The patch-16 transformer design. | Training from scratch on small data: our first model shows the weakness (dataset shortcut, D-11). | 🔧 Adapted |
| 5. Small ViT recipe: DeiT | [30] | Distillation and strong augmentation make small ViTs work; DeiT-Tiny has 192 dimensions and 3 heads. | The DeiT-Tiny shape: 192 dimensions, 3 heads, 8 blocks. | ChestX-ray14 pre-training with an FP32 teacher and a distilled student: done on 16 Dec (one seed); ImageNet initialisation not used. The dataset shortcut (D-11) remains. | 🔧 Adapted |
| 6. 1.58-bit ViT | [31], [32] | ViT-1.58b stays close to full precision on ImageNet; BitMedViT reached 86 % average accuracy on MedMNIST with a 43 times smaller model. | Ternary (absmean) weights and 8-bit activations in every transformer block: 95.7 % ternary, about 1.20 MB packed. | Their large training budgets: we train on our own three datasets. | ✅ Adopted |
| 7. Answer or refer | [33], [20] | WHO: AI for health needs human oversight. Guo et al.: a confidence must be calibrated before it is trusted. | An unusable image (too small or blank) is referred by the branch; with four learned classes the branch takes the most probable class, and the engine's referral rule refers weak or conflicting cases. | Forcing a diagnosis for every case. The per-class thresholds of the first model (12 Dec) are superseded. | 🔧 Adapted |

**Comparative study: chest x-ray pipeline**

| Approach | Source | Size | Result | Tested on | Decision |
| --- | --- | --- | --- | --- | --- |
| CheXNet, DenseNet-121 [27] | Literature | Full-precision CNN | Radiologist-level pneumonia | ChestX-ray14 | Baseline only |
| ViT-1.58b [31] | Literature | Ternary ViT | Close to full precision | ImageNet | Design adopted |
| BitMedViT [32] | Literature | 43× smaller | 86 % average accuracy | MedMNIST | Design adopted |
| First ternary ViT (ours, from scratch) | Our run | 3.70 M, 1.20 MB | Validation macro-F1 0.516; pneumonia 94.8 % on children, 1 of 261 on adults | Three datasets | Working baseline; shortcut found (D-11) |
| Ternary student distilled from a ChestX-ray14-pre-trained teacher (ours, 16 Dec) | Our run | 3.70 M, 1.25 MB | Macro-F1 0.482 vs teacher 0.464 (one seed); pneumonia 97.7 % on children, 6 of 285 on adults | Three datasets | Adopted; shortcut remains (D-11) |
| ImageNet (DeiT-Tiny) initialisation [30] | Plan | Same size | - | - | Semester 8 (TBD-6) |

## Triage-record pipeline

**Owner:** Ahmed Ibrahim  
**Steps in order:** Triage form → at most 16 tokens from a 50-word vocabulary → 6-layer ternary transformer (no position embeddings) → 256-number embedding → normal / pneumonia / COPD / other respiratory, with temperature

**Summary:** 5 adopted, 1 adapted, 1 baseline only, 2 not adopted

| Step | Paper | What the paper showed | What we took | What we did not take, and why | Verdict |
| --- | --- | --- | --- | --- | --- |
| 1a. Data: MIMIC-IV-ED | [34] | MIMIC-IV-ED holds rich emergency-department records. | Nothing: it was the plan in the proposal. | It needs credentialed PhysioNet access, which we could not get in time. | ❌ Not adopted |
| 1b. Data: NHAMCS | [35] | NHAMCS is an open CDC survey of emergency visits with triage vital signs and ICD-10 diagnoses. | NHAMCS 2016-2022; clean cohort of 14,127 visits after removing a label leak (D-06). | Nothing left out. | ✅ Adopted |
| 2. What a rural record is | [36], [37] | The WHO IMCI chart booklet and the TIMCI study: rural triage is a short checklist of age, breathing rate, SpO2 and danger signs. | Each record becomes at most 16 tokens from a fixed 50-word vocabulary. | Free-text notes: basic health units do not write them, and free text can leak the diagnosis. | ✅ Adopted |
| 3. Teacher | [38] | Bio_ClinicalBERT: BERT trained further on clinical notes (110 M parameters). | Fine-tuned as the teacher on a readable text version of each record. | Deploying it: about 110 M parameters, 35 times more than the student. | ✅ Adopted |
| 4. Medical language models | [39] | Medical small language models (7-8 B parameters) learn reasoning from textbooks. | Nothing. | Billions of parameters cannot answer in under 500 ms on a laptop CPU, and they expect free text. | ❌ Not adopted |
| 5. Ternary student | [40], [16], [17] | TernaryBERT: with distillation, a ternary BERT stays close to full precision. BitNet b1.58 gives the weight and activation rules. | Six-layer ternary transformer: 3.2 M parameters, 98.3 % ternary, 0.81 MB, 8-bit activations, straight-through estimator. | Nothing left out. | ✅ Adopted |
| 6. How to distil | [14], [41] | Hinton et al.: match the teacher's softened outputs. TinyBERT: also match the teacher's hidden layers. | Output (logit) distillation at temperature 2. We also trained with TinyBERT-style layer matching (weight 0.5). | Layer matching in the final model: lower validation macro-F1 (0.458 against 0.467). The choice was made on validation, not on test. | 🔧 Adapted |
| 7. Classical baseline | [42] | XGBoost: strong gradient-boosted trees for tabular data. | Trees on the same fields as a baseline (0.448 macro-F1). | As the deployed model: fusion needs a 256-number embedding from every branch, and trees give none. | 📊 Baseline only |
| 8. Calibrated confidence | [20] | Temperature scaling is the standard fix for over-confident networks. | A temperature on the text head; ECE 0.051 on the test split. | Nothing left out. | ✅ Adopted |

**Comparative study: triage-record pipeline**

| Approach | Source | Size | Macro-F1 (test) | Tested on | Decision |
| --- | --- | --- | --- | --- | --- |
| Bio_ClinicalBERT teacher [38] | Our run | ~110 M, FP32 | 0.458 | 1,416 NHAMCS visits | Teacher only |
| Ternary student, output distillation (final) | Our run | 3.2 M, 0.81 MB | 0.447 (validation 0.467) | 1,416 visits | Deployed |
| Ternary student + layer matching [41] | Our run | 3.2 M | 0.451 (validation 0.458) | 1,416 visits | Not chosen (validation) |
| INT8 post-training quantization of the teacher | Our run | ~4× smaller than FP32 | 0.439 | 1,416 visits | Rejected |
| Gradient-boosted trees [42] | Our run | Small | 0.448 | 1,416 visits | Baseline only |
| Medical LLM (Meerkat) [39] | Literature | 7-8 B parameters | - | - | Too large |

## Fusion, report and edge deployment

**Owner:** Ahmed Ibrahim (integration), all members  
**Steps in order:** Three embeddings → projector into one shared space → reliability score per input → set fusion over the inputs present → conflict check → report with an answer-or-refer decision, offline on a laptop CPU

**Summary:** 6 adopted, 2 adapted, 1 planned, 1 not adopted

| Step | Paper | What the paper showed | What we took | What we did not take, and why | Verdict |
| --- | --- | --- | --- | --- | --- |
| 1. Why combine inputs | [43] | Multimodal medical AI combines complementary evidence from different kinds of data. | Three inputs: lung sound, chest X-ray, triage record. | Nothing left out. | ✅ Adopted |
| 2. Missing inputs | [44] | Most multimodal methods assume every input is present and get worse when one is missing. | Availability-aware fusion: a missing input is skipped, never filled with zeros. | Zero-filled concatenation as the method: kept only as a baseline. | ✅ Adopted |
| 3. Any number of inputs | [45] | Deep Sets: a function over a set works for any number of members. | Set fusion over whichever branches are present (1, 2 or 3). | Nothing left out. | ✅ Adopted |
| 4. Train with inputs removed | [46] | ModDrop: randomly removing inputs during training makes a model robust to missing ones. | Modality dropout at rate 0.4 in fusion training. | Nothing left out. | ✅ Adopted |
| 5. One shared space | [47] | Prototypical networks: each class has a prototype, and samples are compared with it. | Class prototypes align the three encoders in one 256-number space (temperature 0.1). | Nothing left out. | ✅ Adopted |
| 6. No paired patients | [48], [49] | Gupta et al.: unpaired data from one input can improve another, and missing inputs are left as future work. Kim and Kim predict the embedding of a missing input. | Fusion trained on pseudo-sets of same-class samples from different patients; RQ2 tests every input subset. | Inventing a missing input's embedding: we skip it, so a report never rests on invented evidence. | 🔧 Adapted |
| 7. Uncertainty per input | [50] | Trusted multi-view classification fuses evidence per view with Dempster-Shafer theory. | The idea of a trust score per input: our reliability heads. | Dempster-Shafer fusion itself: kept as an alternative; a learned reliability head uses data quality too. | ❌ Not adopted |
| 8. Closest systems | [51], [52] | RespLLM joins respiratory audio and text inside a large language model; MultiSense-Pneumo joins cough, speech, symptoms and X-ray with hand-set weights. | The idea that respiratory sound plus clinical data beats either alone. | An LLM (too large) and hand-set fusion weights (we learn a reliability per input). | 🔧 Adapted |
| 9. Human oversight | [33] | WHO guidance: AI for health must keep a human in control and protect privacy. | An answer-or-refer decision with reasons, a disclaimer, no diagnosis words in the input, no network. | Nothing left out. | ✅ Adopted |
| 10. Speed on a CPU | [53], [54] | bitnet.cpp runs 1.58-bit models 2.37 to 6.17 times faster on x86 CPUs with dedicated ternary kernels. PyTorch has no such kernel. | Today: 389 ms per patient in PyTorch on a team laptop, under the 500 ms target. | A ternary kernel: planned for Semester 8 (integer kernels, lookup-table kernel, fused audio scan). | 🗓 Planned |

**Comparative study: fusion, report and edge deployment**

| Approach | Source | Handles a missing input | Weights | Status | Decision |
| --- | --- | --- | --- | --- | --- |
| Concatenation with zeros | Common practice [44] | Badly: zeros look like evidence | Learned | Implemented, tested | Baseline (RQ2) |
| Product of experts | Naive-Bayes rule | Yes | None (multiply probabilities) | Implemented, tested | Baseline (RQ2) |
| Dempster-Shafer evidential fusion [50] | Literature | Yes | Evidence per view | Not implemented | Alternative |
| Averaging of branch answers | MVS rule | Yes | Equal | Running in the MVS | Fallback |
| Availability-aware set fusion (ours) | This project | Yes, skips it | Learned reliability per input | Implemented, tested; trained in Semester 8 | Target |

## References

1. B. M. Rocha et al., "An open access database for the evaluation of respiratory sound classification algorithms," Physiological Measurement, vol. 40, no. 3, Art. no. 035001, 2019.
2. M. Fraiwan, L. Fraiwan, B. Khassawneh, and A. Ibnian, "A dataset of lung sounds recorded from the chest wall using an electronic stethoscope," Data in Brief, vol. 35, Art. no. 106913, 2021.
3. D. Pessoa et al., "BRACETS: Bimodal repository of auscultation coupled with electrical impedance thoracic signals," Computer Methods and Programs in Biomedicine, vol. 240, Art. no. 107720, 2023, doi: 10.1016/j.cmpb.2023.107720.
4. O. Duzyel et al., "Exposing patient-level data leakage in respiratory sound classification: A leakage-free benchmark leveraging transformer-based TabPFN-3 and knowledge distillation," Diagnostics, vol. 16, no. 22, Art. no. 3834, 2026, doi: 10.3390/diagnostics16223834.
5. G. Kontogiannis, P. Tzamalis, and S. Nikoletseas, "Metadata-conditioned audio transformers for adaptive respiratory sound classification," arXiv preprint arXiv:2611.03769, 2026.
6. Y. Gong, Y.-A. Chung, and J. Glass, "AST: Audio spectrogram transformer," in Proc. Interspeech, 2021, pp. 571-575.
7. S. Bae et al., "Patch-Mix contrastive learning with audio spectrogram transformer on respiratory sound classification," in Proc. Interspeech, 2023, pp. 5436-5440.
8. M. Ravanelli and Y. Bengio, "Speaker recognition from raw waveform with SincNet," in Proc. IEEE Spoken Language Technology Workshop (SLT), 2018, pp. 1021-1028.
9. Y. Zhang et al., "Towards open respiratory acoustic foundation models: Pretraining and benchmarking," in Advances in Neural Information Processing Systems (NeurIPS) Datasets and Benchmarks Track, 2024.
10. D. Niizumi et al., "Assessing the utility of audio foundation models for heart and respiratory sound analysis," arXiv preprint arXiv:2504.18004, 2025.
11. A. Gu and T. Dao, "Mamba: Linear-time sequence modeling with selective state spaces," in Proc. Conf. Language Modeling (COLM), 2024; arXiv:2312.00752.
12. A. Lahoti et al., "Mamba-3: Improved sequence modeling using state space principles," in Proc. Int. Conf. Learning Representations (ICLR), 2026; arXiv:2603.15569.
13. S. Bhati, Y. Gong, L. Karlinsky, H. Kuehne, R. Feris, and J. Glass, "DASS: Distilled audio state space models are stronger and more duration-scalable learners," arXiv preprint arXiv:2407.04082, 2024.
14. G. Hinton, O. Vinyals, and J. Dean, "Distilling the knowledge in a neural network," arXiv preprint arXiv:1503.02531, 2015.
15. A. K. Menon, S. Jayasumana, A. S. Rawat, H. Jain, A. Veit, and S. Kumar, "Long-tail learning via logit adjustment," in Proc. Int. Conf. Learning Representations (ICLR), 2021.
16. S. Ma et al., "The era of 1-bit LLMs: All large language models are in 1.58 bits," arXiv preprint arXiv:2402.17764, 2024.
17. Y. Bengio, N. Leonard, and A. Courville, "Estimating or propagating gradients through stochastic neurons for conditional computation," arXiv preprint arXiv:1308.3432, 2013.
18. S. Tang, L. Ma, H. Li, M. Sun, and Z. Shen, "Bi-Mamba: Towards accurate 1-bit state space models," Transactions on Machine Learning Research, 2025.
19. H.-Y. Chiang et al., "Quamba: A post-training quantization recipe for selective state space models," arXiv preprint arXiv:2410.13229, 2024.
20. C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger, "On calibration of modern neural networks," in Proc. Int. Conf. Machine Learning (ICML), 2017, pp. 1321-1330.
21. C. J. Clopper and E. S. Pearson, "The use of confidence or fiducial limits illustrated in the case of the binomial," Biometrika, vol. 26, no. 4, pp. 404-413, 1934.
22. Y. Ganin and V. Lempitsky, "Unsupervised domain adaptation by backpropagation," in Proc. Int. Conf. Machine Learning (ICML), 2015, pp. 1180-1189.
23. X. Wang, Y. Peng, L. Lu, Z. Lu, M. Bagheri, and R. M. Summers, "ChestX-ray8: Hospital-scale chest X-ray database and benchmarks on weakly-supervised classification and localization of common thorax diseases," in Proc. IEEE Conf. Computer Vision and Pattern Recognition (CVPR), 2017, pp. 2097-2106.
24. D. S. Kermany et al., "Identifying medical diagnoses and treatable diseases by image-based deep learning," Cell, vol. 172, no. 5, pp. 1122-1131, 2018.
25. Y. Liu, Y.-H. Wu, Y. Ban, H. Wang, and M.-M. Cheng, "Rethinking computer-aided tuberculosis diagnosis," in Proc. IEEE/CVF Conf. Computer Vision and Pattern Recognition (CVPR), 2020, pp. 2646-2655.
26. K. Zuiderveld, "Contrast limited adaptive histogram equalization," in Graphics Gems IV, P. S. Heckbert, Ed. San Diego, CA, USA: Academic Press, 1994, pp. 474-485.
27. P. Rajpurkar et al., "CheXNet: Radiologist-level pneumonia detection on chest X-rays with deep learning," arXiv preprint arXiv:1711.05225, 2017.
28. K. He, X. Zhang, S. Ren, and J. Sun, "Deep residual learning for image recognition," in Proc. IEEE Conf. Computer Vision and Pattern Recognition (CVPR), 2016, pp. 770-778.
29. A. Dosovitskiy et al., "An image is worth 16x16 words: Transformers for image recognition at scale," in Proc. Int. Conf. Learning Representations (ICLR), 2021.
30. H. Touvron, M. Cord, M. Douze, F. Massa, A. Sablayrolles, and H. Jegou, "Training data-efficient image transformers and distillation through attention," in Proc. Int. Conf. Machine Learning (ICML), 2021, pp. 10347-10357.
31. Z. Yuan, R. Zhou, H. Wang, L. He, Y. Ye, and L. Sun, "ViT-1.58b: Mobile vision transformers in the 1-bit era," arXiv preprint arXiv:2406.18051, 2024.
32. M. Walczak, U. Kallakuri, E. Humes, X. Lin, and T. Mohsenin, "BitMedViT: Ternary-quantized vision transformer for medical AI assistants on the edge," in Proc. IEEE/ACM Int. Conf. Computer-Aided Design (ICCAD), 2025; arXiv:2510.13760.
33. World Health Organization, Ethics and Governance of Artificial Intelligence for Health: WHO Guidance. Geneva, Switzerland: WHO, 2021.
34. A. Johnson, L. Bulgarelli, T. Pollard, L. A. Celi, R. Mark, and S. Horng, "MIMIC-IV-ED (version 2.2)," PhysioNet, 2023, doi: 10.13026/5ntk-km72.
35. National Center for Health Statistics, "National Hospital Ambulatory Medical Care Survey: Emergency department public-use data files and documentation, 2016-2022," Centers for Disease Control and Prevention, Hyattsville, MD, USA. [Online]. Available: https://www.cdc.gov/nchs/ahcd/
36. World Health Organization, Integrated Management of Childhood Illness: Chart Booklet. Geneva, Switzerland: WHO, 2014.
37. F. Beynon et al., "The Tools for Integrated Management of Childhood Illness (TIMCI) study protocol: A multi-country mixed-method evaluation of pulse oximetry and clinical decision support algorithms," Global Health Action, vol. 17, no. 1, Art. no. 2326253, 2024.
38. E. Alsentzer et al., "Publicly available clinical BERT embeddings," in Proc. 2nd Clinical Natural Language Processing Workshop, 2019, pp. 72-78.
39. H. Kim et al., "Small language models learn enhanced reasoning skills from medical textbooks," npj Digital Medicine, vol. 8, Art. no. 240, 2025, doi: 10.1038/s41746-025-01653-8.
40. W. Zhang et al., "TernaryBERT: Distillation-aware ultra-low bit BERT," in Proc. Conf. Empirical Methods in Natural Language Processing (EMNLP), 2020, pp. 509-521.
41. X. Jiao et al., "TinyBERT: Distilling BERT for natural language understanding," in Findings of the Association for Computational Linguistics: EMNLP 2020, 2020, pp. 4163-4174.
42. T. Chen and C. Guestrin, "XGBoost: A scalable tree boosting system," in Proc. 22nd ACM SIGKDD Int. Conf. Knowledge Discovery and Data Mining, 2016, pp. 785-794.
43. J. N. Acosta, G. J. Falcone, P. Rajpurkar, and E. J. Topol, "Multimodal biomedical AI," Nature Medicine, vol. 28, no. 9, pp. 1773-1784, 2022.
44. R. Wu, H. Wang, H.-T. Chen, and G. Carneiro, "Deep multimodal learning with missing modality: A survey," Transactions on Machine Learning Research, 2026; arXiv:2409.07825.
45. M. Zaheer, S. Kottur, S. Ravanbakhsh, B. Poczos, R. Salakhutdinov, and A. Smola, "Deep sets," in Advances in Neural Information Processing Systems (NeurIPS), 2017, pp. 3391-3401.
46. N. Neverova, C. Wolf, G. Taylor, and F. Nebout, "ModDrop: Adaptive multi-modal gesture recognition," IEEE Trans. Pattern Analysis and Machine Intelligence, vol. 38, no. 8, pp. 1692-1706, 2016.
47. J. Snell, K. Swersky, and R. Zemel, "Prototypical networks for few-shot learning," in Advances in Neural Information Processing Systems (NeurIPS), 2017, pp. 4077-4087.
48. S. Gupta, S. Sundaram, C. Wang, S. Jegelka, and P. Isola, "Better together: Leveraging unpaired multimodal data for stronger unimodal models," in Proc. Int. Conf. Learning Representations (ICLR), 2026.
49. D. Kim and T. Kim, "Missing modality prediction for unpaired multimodal learning via joint embedding of unimodal models," in Proc. European Conf. Computer Vision (ECCV), 2024, pp. 171-187.
50. Z. Han, C. Zhang, H. Fu, and J. T. Zhou, "Trusted multi-view classification with dynamic evidential fusion," IEEE Trans. Pattern Analysis and Machine Intelligence, vol. 45, no. 2, pp. 2551-2566, 2023.
51. Y. Zhang, T. Xia, A. Saeed, and C. Mascolo, "RespLLM: Unifying audio and text with multimodal LLMs for generalized respiratory health prediction," in Proc. 4th Machine Learning for Health Symposium, PMLR, vol. 259, 2025, pp. 1053-1066.
52. D. Jayakody, P. Thenahandi, and C. Dommanige, "MultiSense-Pneumo: A multimodal learning framework for pneumonia screening in resource-constrained settings," arXiv preprint arXiv:2605.02207, 2026.
53. J. Wang et al., "1-bit AI infra: Part 1.1, fast and lossless BitNet b1.58 inference on CPUs," arXiv preprint arXiv:2410.16144, 2024.
54. A. Paszke et al., "PyTorch: An imperative style, high-performance deep learning library," in Advances in Neural Information Processing Systems (NeurIPS), 2019, pp. 8024-8035.
