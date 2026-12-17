"""Literature-to-Design Study: for every pipeline step, the paper behind it, what it showed, what we took, what we did
not take and why, plus a comparative table of the alternatives we measured.

    python build_lit_design.py     # Mid_Defense/1_Documents/Ternary_Diagnostic_Literature_to_Design_v1.0.docx
                                   # and Mid_Defense/LITERATURE_TO_DESIGN.md (same content, for GitHub)

Every claim comes from the SRS literature review (Section 7), the SDS design decisions (Section 8) and the run
reports; reference numbers are spec.REFS and are renumbered in order of first use.
"""

from __future__ import annotations

import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from build_deep_dives import fix_grid  # noqa: E402
from docgen import FIGURES, Doc  # noqa: E402
from paths import MID  # noqa: E402
from spec import (AUDIO_COMPRESSION, EDGE, EDGE_SYSTEM_MS, REF_BRACETS, REF_DASS, REF_LOGIT_ADJ, REF_TBX11K,  # noqa: E402
                  REFS, TEXT_BASELINES)

VERSION, DATE = "1.0", "16 December 2026"
VERDICTS = {"Adopted": "C6EFCE", "Adapted": "DDEBF7", "Baseline only": "FFF2CC", "Planned": "EDE7F6",
            "Not adopted": "F8CBAD"}
LANE = {"audio": "#B4492D", "image": "#2F5D8A", "text": "#2E7D5B", "engine": "#8A6A2F"}


def r(*n: int) -> str:
    """Citation placeholder for spec.REFS numbers; renumbered in order of first use."""
    return ", ".join(f"[§{k}]" for k in n)


_e = EDGE["branches"]

# Each row: (pipeline step, papers, what the paper showed, what we took, what we did not take and why, verdict)
PIPELINES = [
    ("audio", "Lung-sound pipeline", "Furqan Ahmad Basra",
     "WAV → 4 kHz, 100–1,950 Hz band, 5 s chunks → log-Mel (64 bands) → Conv1d stem → 4 ternary Mamba blocks → "
     "pooling → 256-number embedding → normal / COPD / pneumonia → refer if unsure",
     [
         ("1. Data", r(5, 6, REF_BRACETS),
          "ICBHI has 920 recordings from 126 patients and an official split that keeps patients apart. KAUH and "
          "BRACETS add more stethoscope recordings with a diagnosis per patient.",
          "All three datasets, one label per patient (normal, COPD or pneumonia): 190 patients.",
          "Breathing-cycle crackle and wheeze labels as the output: a clinic needs one answer per patient. They are "
          "used only as a small helper task (weight 0.20) during training.", "Adopted"),
         ("2. How we test", r(51),
          "If one patient's breathing cycles sit in both training and test, a model looks almost perfect: the same "
          "model fell from 0.98 to 0.50 macro-F1 when the split was by patient.",
          "Patient-grouped 5-fold cross-validation over 190 patients. We only compare with patient-level results.",
          "Splitting by breathing cycle, and the high published scores that rely on it.", "Adopted"),
         ("3. Same sound for every device", r(52),
          "122 of ICBHI's 126 patients were recorded with one device, so a model can learn the device instead of the "
          "disease.",
          "One 4 kHz sample rate and one 100–1,950 Hz band for every dataset; results reported per dataset; "
          "leave-one-dataset-out is the next check.",
          "Giving the model the device name as an input, as that paper does: a clinic has one stethoscope, and we "
          "want the model to ignore the device, not rely on it.", "Adapted"),
         ("4. Input picture: log-Mel", r(7, 8),
          "The strongest ICBHI results turn sound into a log-Mel spectrogram and use a large pretrained transformer; "
          "Patch-Mix reached an ICBHI score of 62.37 %.",
          "The log-Mel input: 64 Slaney bands from 50 to 2,000 Hz, where crackles and wheezes lie.",
          "The transformer itself: about 87 M parameters, far beyond the size an offline laptop model should have.",
          "Adapted"),
         ("4b. Alternative input: SincNet", r(9),
          "SincNet learns its own band-pass filters, two numbers each, directly from the raw waveform.",
          "It was the proposal's design and is still the engine's tested reference encoder (fallback).",
          "Not in the trained branch: trained from scratch on the same 37 patients, SincNet and log-Mel were close "
          "(SincNet ahead with the Mamba, log-Mel ahead with a transformer), but SincNet ran 4.8 times slower on the "
          "CPU and does not match the log-Mel teacher needed for distillation.", "Not adopted"),
         ("5. Big audio models", r(50, 53),
          "General and respiratory foundation models (OPERA, pretrained on about 136,000 samples) reach the ICBHI "
          "baseline when used as fixed feature extractors.",
          "OPERA-CE as a comparison baseline on our patients.",
          "As the deployed model: large, and OPERA-CE reached only 0.470 macro-F1 on our 190 patients.",
          "Baseline only"),
         ("6. Backbone: Mamba", r(10),
          "Selective state-space models (Mamba) read long sequences in linear time, unlike attention.",
          "Four ternary Mamba blocks of width 192 that alternate forward and backward reading (bidirectional).",
          "The official GPU kernels: our target is a Windows laptop CPU, so the scan is written in plain PyTorch.",
          "Adopted"),
         ("6b. Mamba-3 changes", r(11),
          "Mamba-3 adds an exponential-trapezoidal update and complex-valued state tracking.",
          "Two Mamba-3 changes in the engine's reference audio encoder.",
          "Not in Furqan's trained student, which uses the original Mamba scan; the full Mamba-3 (MIMO, no short "
          "convolution) is not implemented.", "Adapted"),
         ("7. Teacher and distillation", r(REF_DASS, 32),
          "DASS: state-space audio models distilled from transformers are strong audio learners. Hinton et al.: a small "
          "student learns well from a big teacher's softened outputs.",
          "Audio DASS-Small teacher (29.5 M parameters, 112.7 MB) taught the 1.21 M-parameter student: KL divergence "
          "at temperature 3 plus feature alignment.",
          "Shipping the teacher: it is 257 times bigger than the 1.58-bit student, which matches it (0.678 against "
          "0.672 macro-F1).", "Adopted"),
         ("8. Rare classes", r(REF_LOGIT_ADJ),
          "Logit adjustment changes the loss so that rare classes are not ignored.",
          "Logit-adjusted cross-entropy in the student's loss (few pneumonia patients).", "Nothing left out.",
          "Adopted"),
         ("9. 1.58-bit weights", r(25, 28),
          "BitNet b1.58: weights of −1, 0 or +1 with one scale per matrix and 8-bit activations match full precision "
          "at scale. The straight-through estimator makes rounding trainable.",
          "93.7 % of the student's weights ternary (BitLinear and BitConv layers), 8-bit activations, "
          "quantization-aware training with a four-epoch ramp; 2-bit packed file 0.438 MB.",
          "Making every part ternary: see the next row.", "Adopted"),
         ("10. Keep the memory precise", r(30, 31),
          "Bi-Mamba keeps the recurrence at higher precision; Quamba finds that the state-space scan has outliers that "
          "break low-bit methods built for transformers.",
          "The recurrence (A, D) and the norms stay at 16 bits; an engine option keeps step-size, B and C at 8 bits.",
          "Ternarising the recurrence itself.", "Adopted"),
         ("11. Trustworthy numbers", r(40, 55),
          "Modern networks are over-confident unless calibrated. Clopper-Pearson gives exact intervals for small "
          "counts.",
          "A calibration audit (ECE 0.047 for the 1.58-bit student) and exact intervals for pneumonia recall (9 of 17 "
          "patients).",
          "Temperature scaling by default: the audit found the raw outputs already well calibrated, so it stays "
          "optional.", "Adopted"),
         ("12. Do not learn the dataset", r(54),
          "Gradient reversal trains features that cannot tell which source (domain) a sample came from.",
          "An adversarial source head in the engine, implemented and tested.",
          "Not used in the final student yet: leave-one-dataset-out testing comes first.", "Planned"),
     ]),
    ("image", "Chest X-ray pipeline", "Malik Muhammad Hassaan",
     "PNG or JPEG → grey image → quality check (size, blank) → CLAHE → 224 × 224 → ternary ViT (patch 16, 192 dims, "
     "8 blocks) → healthy / COPD / pneumonia / others → most probable class",
     [
         ("1. Data", r(12, 13, REF_TBX11K),
          "ChestX-ray14: 112,120 adult radiographs with 14 findings. Kermany: 5,856 child radiographs, normal or "
          "pneumonia. TBX11K: about 11,200 radiographs including healthy and tuberculosis cases.",
          "All three, with patient-level splits in the manifests; four classes: healthy, COPD (emphysema), "
          "pneumonia and others (the other ChestX-ray14 findings and TBX11K sick or TB).",
          "Nothing left out, but a lesson learned: pneumonia came mostly from children (Kermany), so the model "
          "learned the source (defect D-11).", "Adopted"),
         ("2. Contrast", r(47),
          "CLAHE (contrast-limited adaptive histogram equalisation) brings out local detail without boosting noise.",
          "CLAHE with clip limit 2.0 on 8 × 8 tiles, then a 224 × 224 resize.", "Nothing left out.", "Adopted"),
         ("3. CNN models", r(14, 45),
          "CheXNet (DenseNet-121) detects pneumonia at radiologist level on ChestX-ray14; ResNet is the standard image "
          "backbone.",
          "DenseNet-121 and ResNet-18 as image baselines (implemented in the engine).",
          "As the deployed model: full-precision CNNs with millions of parameters, built for one input on a server.",
          "Baseline only"),
         ("4. Vision transformer", r(15),
          "A ViT reads an image as 16 × 16 patches; it works well only with very large training data.",
          "The patch-16 transformer design.",
          "Training from scratch on small data: our first model shows the weakness (dataset shortcut, D-11).",
          "Adapted"),
         ("5. Small ViT recipe: DeiT", r(16),
          "Distillation and strong augmentation make small ViTs work; DeiT-Tiny has 192 dimensions and 3 heads.",
          "The DeiT-Tiny shape: 192 dimensions, 3 heads, 8 blocks.",
          "ChestX-ray14 pre-training with an FP32 teacher and a distilled student: done on 16 Dec (one seed); ImageNet "
          "initialisation not used. The dataset shortcut (D-11) remains.", "Adapted"),
         ("6. 1.58-bit ViT", r(17, 18),
          "ViT-1.58b stays close to full precision on ImageNet; BitMedViT reached 86 % average accuracy on MedMNIST "
          "with a 43 times smaller model.",
          "Ternary (absmean) weights and 8-bit activations in every transformer block: 95.7 % ternary, about "
          f"{_e['image']['packed_2bit_mb']:.2f} MB packed.",
          "Their large training budgets: we train on our own three datasets.", "Adopted"),
         ("7. Answer or refer", r(49, 40),
          "WHO: AI for health needs human oversight. Guo et al.: a confidence must be calibrated before it is trusted.",
          "An unusable image (too small or blank) is referred by the branch; with four learned classes the branch "
          "takes the most probable class, and the engine's referral rule refers weak or conflicting cases.",
          "Forcing a diagnosis for every case. The per-class thresholds of the first model (12 Dec) are superseded.",
          "Adapted"),
     ]),
    ("text", "Triage-record pipeline", "Ahmed Ibrahim",
     "Triage form → at most 16 tokens from a 50-word vocabulary → 6-layer ternary transformer (no position "
     "embeddings) → 256-number embedding → normal / pneumonia / COPD / other respiratory, with temperature",
     [
         ("1a. Data: MIMIC-IV-ED", r(24),
          "MIMIC-IV-ED holds rich emergency-department records.",
          "Nothing: it was the plan in the proposal.",
          "It needs credentialed PhysioNet access, which we could not get in time.", "Not adopted"),
         ("1b. Data: NHAMCS", r(23),
          "NHAMCS is an open CDC survey of emergency visits with triage vital signs and ICD-10 diagnoses.",
          "NHAMCS 2016-2022; clean cohort of 14,127 visits after removing a label leak (D-06).",
          "Nothing left out.", "Adopted"),
         ("2. What a rural record is", r(21, 22),
          "The WHO IMCI chart booklet and the TIMCI study: rural triage is a short checklist of age, breathing rate, "
          "SpO2 and danger signs.",
          "Each record becomes at most 16 tokens from a fixed 50-word vocabulary.",
          "Free-text notes: basic health units do not write them, and free text can leak the diagnosis.", "Adopted"),
         ("3. Teacher", r(19),
          "Bio_ClinicalBERT: BERT trained further on clinical notes (110 M parameters).",
          "Fine-tuned as the teacher on a readable text version of each record.",
          "Deploying it: about 110 M parameters, 35 times more than the student.", "Adopted"),
         ("4. Medical language models", r(20),
          "Medical small language models (7-8 B parameters) learn reasoning from textbooks.",
          "Nothing.",
          "Billions of parameters cannot answer in under 500 ms on a laptop CPU, and they expect free text.",
          "Not adopted"),
         ("5. Ternary student", r(29, 25, 28),
          "TernaryBERT: with distillation, a ternary BERT stays close to full precision. BitNet b1.58 gives the "
          "weight and activation rules.",
          f"Six-layer ternary transformer: {_e['text']['parameters'] / 1e6:.1f} M parameters, 98.3 % ternary, 0.81 MB, "
          "8-bit activations, straight-through estimator.",
          "Nothing left out.", "Adopted"),
         ("6. How to distil", r(32, 33),
          "Hinton et al.: match the teacher's softened outputs. TinyBERT: also match the teacher's hidden layers.",
          "Output (logit) distillation at temperature 2. We also trained with TinyBERT-style layer matching (weight "
          "0.5).",
          "Layer matching in the final model: lower validation macro-F1 (0.458 against 0.467). The choice was made on "
          "validation, not on test.", "Adapted"),
         ("7. Classical baseline", r(46),
          "XGBoost: strong gradient-boosted trees for tabular data.",
          "Trees on the same fields as a baseline (0.448 macro-F1).",
          "As the deployed model: fusion needs a 256-number embedding from every branch, and trees give none.",
          "Baseline only"),
         ("8. Calibrated confidence", r(40),
          "Temperature scaling is the standard fix for over-confident networks.",
          "A temperature on the text head; ECE 0.051 on the test split.", "Nothing left out.", "Adopted"),
     ]),
    ("engine", "Fusion, report and edge deployment", "Ahmed Ibrahim (integration), all members",
     "Three embeddings → projector into one shared space → reliability score per input → set fusion over the inputs "
     "present → conflict check → report with an answer-or-refer decision, offline on a laptop CPU",
     [
         ("1. Why combine inputs", r(44),
          "Multimodal medical AI combines complementary evidence from different kinds of data.",
          "Three inputs: lung sound, chest X-ray, triage record.", "Nothing left out.", "Adopted"),
         ("2. Missing inputs", r(34),
          "Most multimodal methods assume every input is present and get worse when one is missing.",
          "Availability-aware fusion: a missing input is skipped, never filled with zeros.",
          "Zero-filled concatenation as the method: kept only as a baseline.", "Adopted"),
         ("3. Any number of inputs", r(38),
          "Deep Sets: a function over a set works for any number of members.",
          "Set fusion over whichever branches are present (1, 2 or 3).", "Nothing left out.", "Adopted"),
         ("4. Train with inputs removed", r(37),
          "ModDrop: randomly removing inputs during training makes a model robust to missing ones.",
          "Modality dropout at rate 0.4 in fusion training.", "Nothing left out.", "Adopted"),
         ("5. One shared space", r(39),
          "Prototypical networks: each class has a prototype, and samples are compared with it.",
          "Class prototypes align the three encoders in one 256-number space (temperature 0.1).",
          "Nothing left out.", "Adopted"),
         ("6. No paired patients", r(35, 36),
          "Gupta et al.: unpaired data from one input can improve another, and missing inputs are left as future "
          "work. Kim and Kim predict the embedding of a missing input.",
          "Fusion trained on pseudo-sets of same-class samples from different patients; RQ2 tests every input subset.",
          "Inventing a missing input's embedding: we skip it, so a report never rests on invented evidence.",
          "Adapted"),
         ("7. Uncertainty per input", r(41),
          "Trusted multi-view classification fuses evidence per view with Dempster-Shafer theory.",
          "The idea of a trust score per input: our reliability heads.",
          "Dempster-Shafer fusion itself: kept as an alternative; a learned reliability head uses data quality too.",
          "Not adopted"),
         ("8. Closest systems", r(42, 43),
          "RespLLM joins respiratory audio and text inside a large language model; MultiSense-Pneumo joins cough, "
          "speech, symptoms and X-ray with hand-set weights.",
          "The idea that respiratory sound plus clinical data beats either alone.",
          "An LLM (too large) and hand-set fusion weights (we learn a reliability per input).", "Adapted"),
         ("9. Human oversight", r(49),
          "WHO guidance: AI for health must keep a human in control and protect privacy.",
          "An answer-or-refer decision with reasons, a disclaimer, no diagnosis words in the input, no network.",
          "Nothing left out.", "Adopted"),
         ("10. Speed on a CPU", r(27, 48),
          "bitnet.cpp runs 1.58-bit models 2.37 to 6.17 times faster on x86 CPUs with dedicated ternary kernels. "
          "PyTorch has no such kernel.",
          f"Today: {EDGE_SYSTEM_MS:.0f} ms per patient in PyTorch on a team laptop, under the 500 ms target.",
          "A ternary kernel: planned for Semester 8 (integer kernels, lookup-table kernel, fused audio scan).",
          "Planned"),
     ]),
]

_ac = {row[0]: row for row in AUDIO_COMPRESSION}
COMPARE = {
    "audio": (["Approach", "Source", "Size", "Macro-F1", "Tested on", "Decision"], [
        ["AST / Patch-Mix " + r(7, 8), "Literature", "~87 M parameters, FP32", "ICBHI score 62.37 %",
         "ICBHI official split (other metric)", "Too large"],
        ["OPERA-CE " + r(50), "Our run", "15.32 MB, FP32", "0.470", "190 patients", "Baseline only"],
        ["Transformer from scratch: log-Mel / SincNet", "Our run", "Small", "0.750 / 0.660", "Fold 1, 37 patients",
         "Compared"],
        ["Mamba from scratch: log-Mel / SincNet " + r(9), "Our run", "Small", "0.553 / 0.652", "Fold 1, 37 patients",
         "SincNet 4.8x slower"],
        ["Dual-window STFT + distillation", "Our run", "Small", "0.814", "Fold 1, 37 patients", "Close second"],
        ["Log-Mel + distillation", "Our run", "Small", "0.832", "Fold 1, 37 patients", "Chosen"],
        ["Audio DASS-Small teacher " + r(REF_DASS), "Our run", "29.5 M, 112.71 MB", "0.672", "190 patients, 5-fold",
         "Teacher only"],
        ["Mamba from scratch (no teacher)", "Our run", "1.21 M", "0.569", "190 patients, 5-fold", "Below distilled"],
        ["Transformer student (same teacher)", "Our run", "1.21 M, 4.61 MB", "0.636", "190 patients, 5-fold",
         "Not adopted"],
        ["FP32 student", "Our run", "1.21 M, 4.66 MB", "0.657", "190 patients, 5-fold", "Reference"],
        ["INT8 student (post-training)", "Our run", "1.75 MB", "0.621", "190 patients, 5-fold", "Rejected"],
        ["1.58-bit student (final)", "Our run", "0.438 MB", "0.678", "190 patients, 5-fold", "Deployed"],
    ]),
    "image": (["Approach", "Source", "Size", "Result", "Tested on", "Decision"], [
        ["CheXNet, DenseNet-121 " + r(14), "Literature", "Full-precision CNN", "Radiologist-level pneumonia",
         "ChestX-ray14", "Baseline only"],
        ["ViT-1.58b " + r(17), "Literature", "Ternary ViT", "Close to full precision", "ImageNet", "Design adopted"],
        ["BitMedViT " + r(18), "Literature", "43× smaller", "86 % average accuracy", "MedMNIST", "Design adopted"],
        ["First ternary ViT (ours, from scratch)", "Our run", f"3.70 M, {_e['image']['packed_2bit_mb']:.2f} MB",
         "Validation macro-F1 0.516; pneumonia 94.8 % on children, 1 of 261 on adults", "Three datasets",
         "Working baseline; shortcut found (D-11)"],
        ["Ternary student distilled from a ChestX-ray14-pre-trained teacher (ours, 16 Dec)", "Our run", "3.70 M, 1.25 MB",
         "Macro-F1 0.482 vs teacher 0.464 (one seed); pneumonia 97.7 % on children, 6 of 285 on adults", "Three datasets",
         "Adopted; shortcut remains (D-11)"],
        ["ImageNet (DeiT-Tiny) initialisation " + r(16), "Plan", "Same size", "-", "-", "Semester 8 (TBD-6)"],
    ]),
    "text": (["Approach", "Source", "Size", "Macro-F1 (test)", "Tested on", "Decision"], [
        ["Bio_ClinicalBERT teacher " + r(19), "Our run", "~110 M, FP32", "0.458", "1,416 NHAMCS visits", "Teacher only"],
        ["Ternary student, output distillation (final)", "Our run", "3.2 M, 0.81 MB", "0.447 (validation 0.467)",
         "1,416 visits", "Deployed"],
        ["Ternary student + layer matching " + r(33), "Our run", "3.2 M", "0.451 (validation 0.458)", "1,416 visits",
         "Not chosen (validation)"],
        ["INT8 post-training quantization of the teacher", "Our run", "~4× smaller than FP32",
         TEXT_BASELINES[0][1], "1,416 visits", "Rejected"],
        ["Gradient-boosted trees " + r(46), "Our run", "Small", TEXT_BASELINES[1][1], "1,416 visits", "Baseline only"],
        ["Medical LLM (Meerkat) " + r(20), "Literature", "7-8 B parameters", "-", "-", "Too large"],
    ]),
    "engine": (["Approach", "Source", "Handles a missing input", "Weights", "Status", "Decision"], [
        ["Concatenation with zeros", "Common practice " + r(34), "Badly: zeros look like evidence", "Learned",
         "Implemented, tested", "Baseline (RQ2)"],
        ["Product of experts", "Naive-Bayes rule", "Yes", "None (multiply probabilities)", "Implemented, tested",
         "Baseline (RQ2)"],
        ["Dempster-Shafer evidential fusion " + r(41), "Literature", "Yes", "Evidence per view", "Not implemented",
         "Alternative"],
        ["Averaging of branch answers", "MVS rule", "Yes", "Equal", "Running in the MVS", "Fallback"],
        ["Availability-aware set fusion (ours)", "This project", "Yes, skips it", "Learned reliability per input",
         "Implemented, tested; trained in Semester 8", "Target"],
    ]),
}

# ---------------------------------------------------------------- renumber citations in order of first use
_order: list[int] = []


def _collect(text: str) -> None:
    for n in re.findall(r"\[§(\d+)\]", text):
        if int(n) not in _order:
            _order.append(int(n))


for key, _t, _o, flow, rows in PIPELINES:
    for row in rows:
        for cell in row:
            _collect(cell)
    for row in COMPARE[key][1]:
        for cell in row:
            _collect(str(cell))
NUM = {n: i for i, n in enumerate(_order, 1)}


def cite(text: str) -> str:
    return re.sub(r"\[§(\d+)\]", lambda m: f"[{NUM[int(m.group(1))]}]", str(text))


def counts(rows):
    out = {v: 0 for v in VERDICTS}
    for row in rows:
        out[row[5]] += 1
    return out


# ---------------------------------------------------------------- figure: verdicts per pipeline
def verdict_figure() -> str:
    name = "lit_verdicts.png"
    fig, ax = plt.subplots(figsize=(8.6, 2.9), dpi=200)
    colors = {"Adopted": "#5BA86B", "Adapted": "#5B8FC7", "Baseline only": "#E0B23C", "Planned": "#9A86C4",
              "Not adopted": "#D9735B"}
    labels = [title for _k, title, *_ in PIPELINES][::-1]
    data = [counts(p[4]) for p in PIPELINES][::-1]
    left = [0] * len(labels)
    for v, col in colors.items():
        vals = [d[v] for d in data]
        bars = ax.barh(labels, vals, left=left, color=col, edgecolor="white", linewidth=2, label=v, height=0.62)
        for b, val in zip(bars, vals):
            if val:
                ax.text(b.get_x() + b.get_width() / 2, b.get_y() + b.get_height() / 2, str(val), ha="center",
                        va="center", fontsize=9, color="white", fontweight="bold")
        left = [a + b for a, b in zip(left, vals)]
    ax.set_xlabel("Pipeline steps backed by a paper")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.45, 1.22), frameon=False, fontsize=8.5)
    ax.tick_params(axis="y", labelsize=9.5)
    fig.tight_layout()
    fig.savefig(FIGURES / name, bbox_inches="tight")
    plt.close(fig)
    return name


# ---------------------------------------------------------------- Word document
def shade_verdicts(t, col: int) -> None:
    from docgen import _shade
    for row in t.rows[1:]:
        cell = row.cells[col]
        colour = VERDICTS.get(cell.text.strip())
        if colour:
            _shade(cell, colour)
            for p in cell.paragraphs:
                for run in p.runs:
                    run.bold = True


doc = Doc("LIT", "Literature-to-Design Study", version=VERSION)
doc.contents()
doc.revision_history([
    ["Team Ternary-Diagnostic", "2026-12-16", "First version: every pipeline step linked to the papers behind it, what "
     "we took, what we did not take and why, and a comparison of the alternatives we measured. Same day, after "
     "Furqan's audit: the log-Mel/SincNet comparison shows the from-scratch results of both backbones. 17 Dec: X-ray rows updated with the teacher-student run of 16 Dec. The trained X-ray student runs in the engine (17 Dec); X-ray rows describe its four learned classes and argmax decision.", "1.0"],
])
doc.review_table()
doc.start_body()

doc.h1("1. Purpose and How to Read This Study")
doc.p("This study shows, step by step for each pipeline, which research paper shaped the design, what that paper "
      "showed, what we took from it, and what we did not take and why. It turns the literature review of the SRS "
      "(Section 7) and the design decisions of the SDS (Section 8) into one table per pipeline, followed by a "
      "comparison of the alternatives we actually measured. Reference numbers follow this document's own list.")
doc.table(["Verdict", "Meaning"], [
    ["Adopted", "We use the paper's idea as it is."],
    ["Adapted", "We use part of it, changed to fit an offline laptop and our data."],
    ["Baseline only", "We run it to compare against, but do not deploy it."],
    ["Planned", "Implemented or designed, but not yet part of the trained system (Semester 8)."],
    ["Not adopted", "We considered it and chose not to use it, for the stated reason."],
], widths=[3.2, 12.8], caption="Verdicts used in the tables", size=9.5)
shade_verdicts(doc.d.tables[-1], 0)
fig = verdict_figure()
doc.figure(fig, "How each pipeline step relates to the literature", width_cm=15.5)

FIGNO = {"audio": 2, "image": 3, "text": 4, "engine": 5}
for sec, (key, title, owner, flow, rows) in enumerate(PIPELINES, start=2):
    doc.h1(f"{sec}. {title}")
    doc.p(f"Owner: {owner}. Steps in order: {flow}.")
    doc.h2(f"{sec}.1 Paper behind each step")
    widths = [2.1, 1.5, 4.0, 3.6, 3.6, 1.7]
    t = doc.table(["Step", "Paper", "What the paper showed", "What we took", "What we did not take, and why",
                   "Verdict"], [[cite(c) for c in row] for row in rows], widths=widths,
                  caption=f"{title}: literature behind each step", size=7.5)
    fix_grid(t, widths)
    shade_verdicts(t, 5)
    doc.h2(f"{sec}.2 Comparative study of the alternatives")
    headers, crow = COMPARE[key]
    cw = [4.0, 1.7, 2.6, 3.0, 2.6, 2.6]
    t = doc.table(headers, [[cite(c) for c in row] for row in crow], widths=cw,
                  caption=f"{title}: alternatives compared", size=7.5)
    fix_grid(t, cw)

doc.h1(f"{len(PIPELINES) + 2}. What the Literature Decided")
doc.bullets([
    "**Size.** Every large model in the literature (AST, OPERA, CheXNet, Bio_ClinicalBERT, medical LLMs) is used only "
    "as a teacher or a baseline; what ships is a ternary student of about 0.4 to 1.2 MB per input.",
    "**Honest evaluation.** The leakage and device papers set our protocol: patient-level splits, one band for every "
    "audio dataset, results per dataset. The X-ray shortcut (D-11) was found because of this protocol.",
    "**Precision map.** BitNet b1.58 sets the ternary rule; the state-space papers keep the recurrence at higher "
    "precision.",
    "**Missing inputs.** The missing-modality and unpaired-learning papers leave test-time missing inputs open; our "
    "set fusion and RQ2 address exactly that.",
    "**Still to do.** Removing the X-ray dataset shortcut (D-11) (the trained audio and X-ray models run in the engine "
    "since 16 and 17 December), "
    "learned fusion, and a ternary CPU kernel for speed.",
])
used = [REFS[n - 1] for n in _order]
doc.h1("References")
doc.references(used)
doc.ai_disclosure("Appendix A:")
out = doc.save(f"Ternary_Diagnostic_Literature_to_Design_v{VERSION}.docx")
print(out, len(used), "references")

# ---------------------------------------------------------------- Markdown copy for GitHub
ICON = {"Adopted": "✅ Adopted", "Adapted": "🔧 Adapted", "Baseline only": "📊 Baseline only", "Planned": "🗓 Planned",
        "Not adopted": "❌ Not adopted"}


def md_row(cells):
    return "| " + " | ".join(str(c).replace("|", "/").replace("\n", " ") for c in cells) + " |"


md = [f"# Literature-to-Design Study (v{VERSION}, {DATE})", "",
      "For every step of each pipeline: the paper behind it, what the paper showed, what we took, what we did not "
      "take and why. Then the alternatives we actually measured. Word/PDF version: "
      f"[1_Documents/Ternary_Diagnostic_Literature_to_Design_v{VERSION}.pdf](1_Documents/Ternary_Diagnostic_Literature_to_Design_v{VERSION}.pdf).",
      "", "Verdicts: " + " · ".join(ICON.values()), ""]
for key, title, owner, flow, rows in PIPELINES:
    c = counts(rows)
    md += [f"## {title}", "", f"**Owner:** {owner}  ", f"**Steps in order:** {flow}", "",
           "**Summary:** " + ", ".join(f"{n} {v.lower()}" for v, n in c.items() if n), "",
           md_row(["Step", "Paper", "What the paper showed", "What we took", "What we did not take, and why", "Verdict"]),
           md_row(["---"] * 6)]
    md += [md_row([cite(x) for x in row[:5]] + [ICON[row[5]]]) for row in rows]
    headers, crow = COMPARE[key]
    md += ["", f"**Comparative study: {title.lower()}**", "", md_row(headers), md_row(["---"] * len(headers))]
    md += [md_row([cite(x) for x in row]) for row in crow]
    md += [""]
md += ["## References", ""] + [f"{i}. {ref}" for i, ref in enumerate(used, 1)] + [""]
(MID / "LITERATURE_TO_DESIGN.md").write_text("\n".join(md), encoding="utf-8")
print(MID / "LITERATURE_TO_DESIGN.md")
