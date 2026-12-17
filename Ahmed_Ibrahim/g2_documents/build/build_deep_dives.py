"""Builds the three pipeline deep-dive reports in the repository root, component by component in execution order.

Every step, number and source comes from pipelines.py (checked against the code on 15 Dec 2026); the diagrams come
from pipeline_figures.py. Run:  python pipeline_figures.py && python build_deep_dives.py
"""

from __future__ import annotations

from pathlib import Path

from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Cm, Pt, RGBColor

import docgen
import pipelines as P
from spec import EDGE, EDGE_BASELINE_MB, EDGE_DEVICE, EDGE_SYSTEM_MS
from docgen import Doc, _no_split, _shade

REPO = Path(__file__).resolve().parents[3]
VERSION = "2.0"
DATE = "15 December 2026"


def nice(text: str) -> str:
    """Typographic arrows and multiplication signs for the documents (figures keep plain ASCII)."""
    return (text.replace(" -> ", " → ").replace("->", "→").replace(" x ", " × ")
            .replace(">=", "≥").replace("<=", "≤"))


def fix_grid(t, widths_cm: list[float]) -> None:
    """Fixed layout with explicit grid widths, so Word does not squeeze the columns."""
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    t.autofit = False
    tbl_pr = t._tbl.tblPr
    layout = OxmlElement("w:tblLayout")
    layout.set(qn("w:type"), "fixed")
    tbl_pr.append(layout)
    grid = t._tbl.tblGrid
    for col, w in zip(grid.findall(qn("w:gridCol")), widths_cm):
        col.set(qn("w:w"), str(int(w * 567)))
    for row in t.rows:
        for cell, w in zip(row.cells, widths_cm):
            cell.width = Cm(w)


class DeepDive(Doc):
    def __init__(self, kind: str, pipe: dict | None) -> None:
        super().__init__(docgen.SYSTEM, kind, version=VERSION)
        self.pipe = pipe

    def p(self, text: str, bold_lead: str | None = None, italic: bool = False, align_left: bool = False):
        """bold_lead="" makes the first sentence (up to the first full stop) the bold lead."""
        if bold_lead == "" and ". " in text[:60]:
            lead, rest = text.split(". ", 1)
            return super().p(rest, bold_lead=lead + ".", italic=italic, align_left=align_left)
        return super().p(text, bold_lead=bold_lead or None, italic=italic, align_left=align_left)

    def table(self, headers, rows, widths=None, caption=None, size=9.5, bold_first_col=False):
        t = super().table(headers, rows, widths=widths, caption=caption, size=size, bold_first_col=bold_first_col)
        if widths:
            fix_grid(t, widths)
        return t

    def save_root(self, name: str) -> Path:
        from paths import DEEP_DIVES
        path = DEEP_DIVES / name
        self.d.save(path)
        return path

    # ---- building blocks
    def keypoints(self, rows: list[tuple[str, str]], caption: str) -> None:
        self.table(["Item", "Value"], [[a, nice(b)] for a, b in rows], widths=[4.5, 11.5], caption=caption,
                   bold_first_col=True)

    def note(self, text: str, lead: str = "Note.") -> None:
        t = self.d.add_table(rows=1, cols=1)
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        t.style = "Table Grid"
        cell = t.rows[0].cells[0]
        fix_grid(t, [16.0])
        _shade(cell, "FFF6E0")
        para = cell.paragraphs[0]
        para.add_run(lead + " ").bold = True
        para.add_run(nice(text))
        for r in para.runs:
            r.font.size = Pt(10)
        self.d.add_paragraph().paragraph_format.space_after = Pt(2)

    def step_card(self, s: dict, prev: dict | None, nxt: dict | None, colour: str, tint: str,
                  first_input: str, last_next: str) -> None:
        """One component of the pipeline: what comes in, what it does, what goes out, why, and what comes next."""
        t = self.d.add_table(rows=1, cols=2)
        t.style = "Table Grid"
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        head = t.rows[0].cells[0].merge(t.rows[0].cells[1])
        _shade(head, colour.lstrip("#"))
        hp = head.paragraphs[0]
        hp.paragraph_format.keep_with_next = True
        r = hp.add_run(f"Step {s['n']}  ·  {nice(s['name'])}")
        r.bold, r.font.size, r.font.color.rgb = True, Pt(11), RGBColor(255, 255, 255)
        r = hp.add_run(f"     {s.get('group', '')}".upper())
        r.font.size, r.font.color.rgb = Pt(8), RGBColor(255, 255, 255)
        _no_split(t.rows[0])
        rows = [("Input", (prev["out"] if prev else first_input), "mono"),
                ("What happens", s["what"], ""),
                ("Details", s.get("detail", []), "list"),
                ("Output", s["out"], "mono"),
                ("Why this design", s.get("why", ""), ""),
                ("Code", s["src"], "code"),
                ("Next", (f"Step {nxt['n']}: {nxt['name']}" if nxt else last_next), "next")]
        for label, value, kind in rows:
            if not value:
                continue
            cells = t.add_row().cells
            _no_split(t.rows[-1])
            _shade(cells[0], tint.lstrip("#"))
            lp = cells[0].paragraphs[0]
            lp.paragraph_format.keep_with_next = True
            lr = lp.add_run(label)
            lr.bold, lr.font.size = True, Pt(9)
            cell = cells[1]
            if kind == "list":
                cell.paragraphs[0].text = ""
                first = True
                for item in value:
                    para = cell.paragraphs[0] if first else cell.add_paragraph()
                    first = False
                    para.paragraph_format.space_after = Pt(1)
                    para.paragraph_format.keep_with_next = True
                    para.add_run("– " + nice(item)).font.size = Pt(9.5)
                continue
            para = cell.paragraphs[0]
            para.paragraph_format.space_after = Pt(0)
            para.paragraph_format.keep_with_next = True
            run = para.add_run(nice(value) if kind != "code" else value)
            run.font.size = Pt(9.5)
            if kind == "mono":
                run.font.name = "Consolas"
                run.font.size = Pt(9)
            if kind == "code":
                run.font.name, run.font.size, run.italic = "Consolas", Pt(8), True
            if kind == "next":
                run.bold = True
                run.font.color.rgb = RGBColor.from_string(colour.lstrip("#"))
                para.runs[0].text = "↓  " + run.text
        fix_grid(t, [3.0, 13.0])
        self.d.add_paragraph().paragraph_format.space_after = Pt(4)

    def sequence(self, steps: list[dict], first_input: str, last_next: str) -> None:
        pipe = self.pipe
        for i, s in enumerate(steps):
            self.h3(f"Step {s['n']}: {nice(s['name'])}")
            self.step_card(s, steps[i - 1] if i else None, steps[i + 1] if i + 1 < len(steps) else None,
                           pipe["colour"], pipe["tint"], first_input, last_next)

    def stage_table(self, steps: list[dict], caption: str) -> None:
        self.table(["#", "Stage", "What was done", "Result", "Evidence (file or folder)"],
                   [[s["n"], nice(s["name"]), nice(s["what"]), nice(s["out"]), s["src"]] for s in steps],
                   widths=[0.7, 2.8, 5.2, 3.6, 3.7], caption=caption, size=8.5)

    def front(self, scope: str, changes: list[str]) -> None:
        self.revision_history([("Team", "13 Dec 2026", "First deep dive (text only, no diagrams).", "1.0"),
                               ("Team", DATE, "Rewritten component by component in execution order, every number "
                                              "re-checked against the code and result files; diagrams added.",
                                VERSION)])
        self.contents()
        self.start_body()
        self.h1("1 About this document")
        self.p(scope)
        self.p("How to read it. Section 2 gives the whole branch on one page. Section 4 then walks through the "
               "pipeline in the order the computer runs it: every component has a card that says what comes in, "
               "what the component does, what goes out, why it was designed that way, where the code is, and "
               "which component comes next. The later sections explain how the model was trained, what it scored, "
               "how confident it is, and how it connects to the rest of the system.", bold_lead="")
        self.p("What changed in this version:")
        self.bullets([nice(c) for c in changes])
        self.p("Rules followed: numbers are copied from the owners' result files and code, not estimated; a number "
               "that could not be checked is marked as such; known weaknesses are written down, not hidden.")

    def issues(self, notes: list[str], extra: list[tuple[str, str, str]]) -> None:
        rows = [[f"I-{i}", nice(text), "Open"] for i, text in enumerate(notes, start=1)]
        rows += [[f"I-{len(notes) + i}", nice(a), b] for i, (a, b, _) in enumerate(extra, start=1)]
        self.table(["ID", "Issue and what to do", "Status"], rows, widths=[1.2, 12.6, 2.2],
                   caption="Known issues and open items", size=9)

    def glossary(self, rows: list[tuple[str, str]]) -> None:
        self.table(["Term", "Meaning"], [[a, nice(b)] for a, b in rows], widths=[3.6, 12.4], caption="Glossary",
                   bold_first_col=True, size=9.5)


COMMON_GLOSSARY = [
    ("1.58-bit / ternary", "Each weight is -1, 0 or +1 (log2 3 = 1.58 bits of information) times one scale per layer."),
    ("BitLinear", "A linear layer with ternary weights and 8-bit activations, trained with a straight-through estimator."),
    ("W1.58A8", "Ternary weights, 8-bit activations."),
    ("QAT", "Quantisation-aware training: the model is trained while its weights are already rounded to ternary."),
    ("PTQ", "Post-training quantisation: a trained model is rounded afterwards, without retraining."),
    ("Knowledge distillation (KD)", "A small student learns from the softened probabilities of a large teacher as "
                                    "well as from the labels."),
    ("Macro-F1", "The average of the per-class F1 scores, so a small class counts as much as a large one."),
    ("AUROC", "Area under the ROC curve: how well the scores rank sick above not-sick, independent of a threshold."),
    ("ECE", "Expected calibration error: the gap between stated confidence and actual accuracy (0 is perfect)."),
    ("Selective prediction / referral", "The model answers only when its confidence clears a cut-off and refers the "
                                        "rest to a clinician."),
    ("Embedding", "The 256 numbers a branch hands to the integration engine; the same size in all three branches."),
    ("Out-of-fold", "Each patient is scored by the model of the fold in which that patient was a test patient, so "
                    "all patients get an unbiased score."),
]


# ============================================================================================ audio (Furqan)
def edge_section(doc, key: str, number: str) -> None:
    """Edge footprint of this branch on the team laptop (Test Plan TC-P05), from the shared measurement file."""
    b = EDGE["branches"][key]
    m, e = b["latency_model_one_chunk_ms"], b["latency_end_to_end_ms"]
    packed = b["measured_packed_file_mb"]
    unit = " per 5-second chunk" if key == "audio" else ""
    doc.h2(f"{number} Edge footprint on the team laptop")
    doc.p(f"Our laptops are the edge devices this system targets: CPU only, offline, ordinary hardware. This branch "
          f"was measured on one of them ({EDGE_DEVICE}) with tools/edge_benchmark.py, using the member's own "
          f"preprocessing and model in the form in which it is deployed: {EDGE['method']['sessions']} separate "
          f"sessions of {EDGE['method']['runs_per_session']} runs each, after a warm-up. The weights do not change "
          "the time or memory, only the architecture and the input size do.")
    rows = [
        ("Input timed", b["input"]),
        ("Parameters", f"{b['parameters']:,}, of which {b['ternary_share_pct']} % ternary"),
        ("Size", (f"{packed:.3f} MB packed (measured file)" if packed else
                  f"{b['packed_2bit_mb']:.2f} MB packed (computed: no packed file exported yet)")
                 + f" against {b['fp32_mb']:.2f} MB in FP32 (parameters x 4 bytes)"),
        ("Model alone", f"{m['median_ms']:.0f} ms median{unit}, {m['p95_ms']:.0f} ms 95th percentile (sessions: "
                        + ", ".join(f"{v:.0f}" for v in m["session_medians_ms"]) + " ms)"),
        ("End to end", f"{e['median_ms']:.0f} ms median, {e['p95_ms']:.0f} ms 95th percentile, preprocessing included"),
        ("Peak memory", f"{b['process_peak_mb']:.0f} MB for a process running only this branch, of which "
                        f"{EDGE_BASELINE_MB:.0f} MB is Python and PyTorch before any model is loaded"),
        ("One patient", f"{EDGE_SYSTEM_MS:.0f} ms for all three branches in sequence (target 500 ms)"),
        ("Form timed", b["form"]),
    ]
    if key == "image":
        rows[1] = ("Parameters", f"{b['parameters']:,} as timed on 13 Dec (three-class head); the four-class student "
                                 "has 3,697,092, of which 95.7 % ternary")
        rows[2] = ("Size", f"1.25 MB packed (measured file deploy_s0/model_ternary.npz) against {b['fp32_mb']:.2f} MB in "
                           "FP32 (parameters x 4 bytes)")
    doc.keypoints(rows, "Edge footprint of this branch (Test Plan TC-P05)")
    doc.figure("pipe_edge_budget.png", "Edge budget of the three branch pipelines on the team laptop", 16)
    notes = {
        "audio": lambda: "Furqan's report gives 47.7 ms per chunk, measured on a Colab CPU; on our laptop the model takes "
                 f"{m['median_ms']:.0f} ms per chunk. The README's '< 50 ms on a laptop CPU' is therefore not confirmed "
                 "on our laptop. Both are far inside the 500 ms budget, and a whole 20-second recording (four chunks, "
                 "resampling and filtering included) fits in it with every chunk analysed.",
        "image": lambda: "Hassaan's BitLinear re-quantizes its weights on every call, as in training. Quantizing them once "
                 "gives identical outputs (largest logit difference "
                 f"{b['deployment_vs_as_written_max_logit_diff']:.0f}) and lowers this branch from "
                 f"{b['as_written_latency']['end_to_end_ms']['median_ms']:.0f} to {e['median_ms']:.0f} ms; a deployment "
                 "loader should do this once at start-up.",
        "text": lambda: "Timed with the trained student through the engine's integer path (load_ternary). The 1.58-bit "
                "weights save size and memory today; PyTorch has no ternary kernel, so they are still multiplied as "
                "floating-point numbers. A speed-up needs a ternary or integer kernel (Semester 8).",
    }
    doc.note(notes[key](), "What this shows.")


def build_audio() -> Path:
    A = P.AUDIO
    doc = DeepDive("Pipeline Deep Dive: Lung-Sound (Audio) Branch", A)
    doc.front(
        "This document explains, component by component, the lung-sound branch built by Furqan Ahmad Basra: the "
        "final 4 kHz, 1.58-bit Mamba pipeline in Furqan_Basra/project_fyp/audio_pipeline (merged into the team "
        "repository on 15 Dec 2026, commit ce68cfa). It is written for the evaluation panel and for the team.",
        ["The earlier version mixed Furqan's first, 16 kHz SincNet model (Era 1) and the integration engine's "
         "untrained reference audio encoder with his final pipeline. This version describes only the final "
         "pipeline that Furqan trained and packaged; the other two are listed separately in Section 9.",
         "Every inference step is taken from the plug-and-play package (audio_inference.py, ternary_mamba_model.py) "
         "and the training preprocessing; where the two differ, both are given.",
         "The calibration audit, the referral gate and the 4-class comparison of 9-15 Dec are included.",
         "Corrected on 16 Dec after Furqan's review: the folds use split seed 0; dt_proj is ternary; the non-ternary "
         "weights are stored in 16-bit; the log-mel/SincNet comparison gives the from-scratch results of both "
         "backbones; the temperature-scaled calibration values, the 4-class teacher result and the comparison "
         "models' sizes and pneumonia counts are filled in from his result files; the trained checkpoint now "
         "runs in the engine, and a noise probe found defect D-18."])

    doc.h1("2 The branch at a glance")
    doc.p(A["one_line"])
    doc.figure("pipe_system_overview.png", "Where the lung-sound branch sits in the whole system", 16)
    pr = A["params"]
    doc.keypoints([
        ("Input", "One or more WAV recordings of a patient, any sample rate"),
        ("Output", "Healthy / COPD / Pneumonia probabilities, a diagnosis or UNCERTAIN_REFER_TO_DOCTOR, a "
                   "pneumonia alert flag, and a 256-number embedding"),
        ("Model", "Ternary Mamba student: log-mel front end, convolutional stem, 4 ternary Mamba blocks"),
        ("Parameters", f"{pr['total']:,} in total: {pr['ternary']:,} ternary ({pr['ternary_pct']} %) and "
                       f"{pr['other']:,} in 16-bit"),
        ("Size on disk", f"{pr['packed_mb']} MB (2-bit packed) against 4.66 MB for the same model in FP32 (10.6x) "
                         "and 112.71 MB for the teacher (257x)"),
        ("Speed", f"{EDGE['branches']['audio']['latency_model_one_chunk_ms']['median_ms']:.0f} ms per 5-second chunk "
                  f"on the team laptop (Section 7.1); {pr['cpu_ms']} ms on a Colab CPU (Furqan's measurement)"),
        ("Accuracy", "77.37 % (147 of 190 patients), macro-F1 0.6784, AUROC 0.8625, out-of-fold over 5 folds"),
        ("Referral", "Answers when confidence >= 0.60: 152 of 190 patients answered, 82.89 % correct"),
        ("Status", "Trained and packaged as a CPU module; the 0.438 MB file is in the repository and runs in the "
                   "integration engine (TC-S06, 16 Dec)"),
    ], "Lung-sound branch in numbers")
    doc.figure("pipe_audio_shapes.png", "Tensor shapes from the recording to the logits", 16)

    doc.h1("3 Data")
    doc.p("Three public lung-sound datasets are combined after cleaning. The fourth candidate, the Turkish "
          "RespiratoryDatabase@TR, was removed: it has no pneumonia patients and was recorded with a 12-sensor "
          "chest vest, a different device from a stethoscope.")
    doc.table(["Dataset", "Label rules", "Patients kept", "Notes"], [
        ["ICBHI 2017", "Healthy 0, COPD 1, Pneumonia 2; a chunk is kept if at least 30 % of it overlaps "
                       "annotated breathing cycles", "96", "Main benchmark; mostly one device"],
        ["KAUH (Jordan)", "Extended filter (EP*.wav)", "48", "KAUH_005 and KAUH_007 (heart failure + COPD) and "
                                                               "KAUH_076 (byte-identical copy of KAUH_077) removed"],
        ["BRACETS", "healthy 0, COPD 1, infection 2 (taken as pneumonia)", "46", "Adds 6 pneumonia patients; "
                                                                                 "'infection' is a broad proxy"],
        ["Combined", "0 shared patients, 0 duplicate files (CRC32)", "190 (68 healthy, 105 COPD, 17 pneumonia)",
         "1,601 recordings, 7,434 five-second chunks"],
    ], widths=[2.6, 5.4, 3.2, 4.8], caption="Lung-sound datasets after cleaning", size=9)
    doc.p("Splitting. Patients, not chunks, are split: StratifiedGroupKFold with 5 folds and split seed 0 (seed 42 "
          "is the separate seed for training), grouped by patient and stratified by hospital and class. In round k, fold k is the test set, fold k+1 the "
          "validation set and the other three folds the training set. Every one of the 190 patients is therefore "
          "a test patient exactly once, and every reported number is out-of-fold.", bold_lead="")
    doc.note("Only 17 patients have pneumonia, 3 or 4 per test fold. One patient more or less changes pooled "
             "pneumonia recall by 5.9 points, so pneumonia numbers carry wide uncertainty.", "Small class.")

    doc.h1("4 The inference pipeline, component by component")
    doc.p("The figure below shows the 14 components in the order they run. Steps 1-5 prepare the sound, steps 6-11 are "
          "the neural network, and steps 12-14 turn its scores into a decision. The cards that follow explain "
          "each one.")
    doc.figure("pipe_audio_inference.png", "Lung-sound inference sequence with the output of every step", 15.5)
    doc.sequence(A["inference"], "WAV file from the stethoscope",
                 "Result returned to the caller; the 256-number embedding is what the integration engine will fuse")

    doc.h1("5 Inside the model")
    doc.h2("5.1 The ternary Mamba block")
    doc.p("Each of the four blocks is a selective state-space model (Mamba). Instead of comparing every frame with "
          "every other frame, as attention does, it keeps a small state of 16 numbers per channel and updates it "
          "frame by frame. The update depends on the input (that is what 'selective' means), so the block can "
          "decide which sounds to remember, for example a crackle, and which to forget.")
    doc.figure("pipe_audio_mamba_block.png", "Inside one ternary Mamba block", 16)
    doc.equation("h_t = exp(Δ_t A) · h_(t-1) + Δ_t B_t u_t", "1")
    doc.equation("y_t = C_t · h_t + D · u_t ,  output = out_proj( y_t ⊙ SiLU(z_t) )", "2")
    doc.p("Here u_t is the frame after the depthwise convolution, Δ_t (step size), B_t and C_t are computed "
          "from u_t by x_proj (Δ_t through dt_proj and softplus), A and D are learned per channel and kept in 16-bit, and z_t is the gate branch. "
          "Blocks 2 and 4 flip the sequence before the scan and flip it back after, so the stack reads the "
          "recording in both directions.")
    doc.h2("5.2 Where the bits go")
    doc.figure("pipe_param_split.png", "Share of ternary weights in each trained branch", 14)
    doc.table(["Part", "Precision", "Why"], [
        ["Stem BitConv1d, in_proj, x_proj, dt_proj, out_proj, emb_proj", "Ternary weights, 8-bit activations",
         "These hold almost all parameters"],
        ["First stem Conv1d (64 → 192)", "16-bit (not ternary)", "Input boundary: the mel picture is not yet a "
                                                               "learned feature"],
        ["A_log, D, dt_proj bias, depthwise conv, LayerNorm and GroupNorm", "16-bit", "Tiny but numerically sensitive"],
        ["Classifier (256 → 3)", "16-bit (not ternary)", "771 parameters; rounding the final layer costs accuracy "
                                                        "for no saving"],
    ], widths=[6.2, 4.2, 5.6], caption="Precision of each part of the audio model", size=9)
    doc.h2("5.3 Why these numbers")
    doc.bullets([nice(x) for x in [
        "**4 kHz:** 99.95-99.99 % of lung-sound energy is below 2 kHz (Furqan's FFT audit), and KAUH is recorded at "
        "4 kHz, so a higher rate would leave an empty band that tells the model which hospital a file came from.",
        "**Log-mel instead of SincNet:** trained from scratch on the same 37 fold-1 patients, the two front ends "
        "were close and neither won every measure. With a Transformer, log-mel scored macro-F1 0.750 (81.1 %) "
        "against 0.660 (73.0 %) for SincNet. With the Mamba, SincNet scored higher on accuracy and macro-F1 "
        "(78.4 % and 0.652 against 67.6 % and 0.553) and the AUROCs were level (0.888 against 0.891). Log-mel was "
        "kept because it ran 4.8 times faster on the CPU (23 ms against 110 ms), has no learned filters, uses only "
        "standard operators for ONNX export (SincNet needs a sinc operator ONNX lacks) and matches the teacher's input, which distillation needs. "
        "Distillation, not the front end, gave the main gain: log-mel with distillation reached 0.832 on the "
        "same fold (dual-window STFT 0.814).",
        "**Mamba instead of a Transformer:** with the same teacher and the same 190 patients, the distilled "
        "Mamba student reached macro-F1 0.6570 and the distilled Transformer student 0.6358 (73.16 %), at a "
        "similar size (1.21 M parameters each).",
        "**d_model 192:** 128 (458 k parameters) scored 73.50 % / 0.5649; 256 was too heavy; 192 divides evenly "
        "into 8 GroupNorm groups and runs in about 34-36 ms in FP32.",
        "**Mean + top-8 pooling:** the mean describes the whole chunk; the top-8 term keeps short events such as "
        "crackles that an average would wash out.",
        "**5-second chunks:** one to two full breaths, and a fixed input size for the network.",
    ]])

    doc.h1("6 How the model was built")
    doc.figure("pipe_audio_training.png", "From raw datasets to the packaged 1.58-bit model", 16)
    doc.stage_table(A["training"], "Training stages of the lung-sound branch")
    doc.h2("6.1 How Furqan got here")
    doc.table(["Period", "What changed and why", "Effect"], [
        ["Phase 1-4", "ICBHI only (126 patients); 14 early design flaws fixed (cycle overlap, patient splits)",
         "87.8 % of training chunks were COPD"],
        ["Runs 1-3", "Model kept predicting COPD; several code bugs fixed", "Macro-F1 0.18 → 0.16"],
        ["Run 4", "Weighted sampler (1/√ chunks per patient) instead of class-weighted loss",
         "4-class macro-F1 0.16 → 0.56"],
        ["Runs 8-9", "KAUH added, Turkish TR dropped, BRACETS added (193 patients)", "77.92 %, macro-F1 0.6394"],
        ["Runs 15-16", "16 kHz SincNet + Mamba from scratch; Run 16 changed six things at once and regressed",
         "Best 0.6526; Run 16 0.5928 and 1,151 ms on CPU"],
        ["Audit v2 (Era 2)", "Moved to clean 4 kHz zero-padded audio, log-mel, a pre-trained teacher and "
                             "distillation; 3 bad KAUH patients removed (190)", "CPU time 1,151 ms → 34 ms"],
        ["Stages 3-5B (6-9 Dec)", "Teacher, FP32 student, INT8, then 1.58-bit QAT + distillation",
         "77.37 %, 0.438 MB"],
        ["13-15 Dec", "Calibration audit, referral gate, plug-and-play package, 4-class comparison",
         "ECE 0.0466; gate 0.60"],
    ], widths=[3.0, 8.6, 4.4], caption="Development history of the audio branch", size=9)

    doc.h1("7 Results")
    doc.figure("pipe_audio_results.png", "All audio models on the same 190 patients (deployed model highlighted)", 16)
    rows = []
    sens = {"Audio DASS-Small teacher (FP32)": "8/17", "OPERA-CE baseline (FP32)": "7/17",
            "Mamba from scratch (FP32, no teacher)": "3/17", "Transformer student (FP32, distilled)": "8/17",
            "Mamba student (FP32, distilled)": "9/17", "Mamba student INT8 (PTQ)": "11/17",
            "Mamba student 1.58-bit (QAT + KD)": "9/17"}
    for name, acc, f1, auc, mb, src in A["results"]:
        rows.append([name, f"{acc:.2f} %", f"{f1:.4f}", f"{auc:.4f}", f"{mb:g} MB" if mb else "not in run log",
                     sens.get(name, "not in run log")])
    doc.table(["Model", "Accuracy", "Macro-F1", "AUROC", "Size", "Pneumonia found"], rows,
              widths=[5.4, 2.0, 1.8, 1.8, 2.4, 2.6], caption="Audio results, 190 patients, 5-fold out-of-fold",
              size=9)
    doc.figure("pipe_audio_size.png", "Model size on disk, log scale", 13)
    doc.p("Reading the results. The 1.58-bit student matches the teacher's accuracy (147 of 190 each) at 1/257 of "
          "its size. The paired test does not show a difference (each model is right on 15 patients the other "
          "gets wrong; McNemar p = 1.00), so the correct statement is 'level with the teacher', not 'better'. "
          "Against the FP32 student the ternary model is right on 8 patients the FP32 student misses and wrong on "
          "4 it gets right (p = 0.39). Its macro-F1 95 % confidence interval is 0.601-0.749.", bold_lead="")
    doc.p("Pneumonia. 9 of 17 pneumonia patients are found (52.9 %), and 9 of 29 pneumonia alarms are right "
          "(31 % precision). This is the weakest part of the branch and the reason for the pneumonia alert in "
          "Step 14.", bold_lead="")
    doc.p("Four classes instead of three. With 'Others' as a fourth class, the Audio DASS teacher reached 62.65 % "
          "accuracy (156 of 249), macro-F1 0.5584 and mean AUROC 0.8251 on folds 1-4 (249 patients; the fifth fold "
          "stopped at epoch 7). COPD recall fell to 61.3 %, with 20 of 80 COPD patients called 'Others'. A Mamba "
          "trained from scratch with four classes (3 folds, 185 patients) reached 51.35 % and macro-F1 0.4552 "
          "(ECE 0.1628). These runs use other patients than the 190 of the three-class results, so they show the "
          "direction (the 'Others' class is hard to separate from COPD), not an exact drop. The deployed branch "
          "therefore stays at three classes.", bold_lead="")

    edge_section(doc, "audio", "7.1")
    doc.h1("8 Confidence and referral")
    doc.table(["Measure", "Raw softmax (T = 1.0)", "Temperature-scaled"], [
        ["ECE, 10 bins", "0.0466", "0.0565"], ["ECE, 15 bins", "0.0731", "0.0671"],
        ["Maximum calibration error", "0.2826", "0.1202"], ["Brier score", "0.3461", "0.3522"],
        ["Negative log-likelihood", "0.6597", "0.6570"], ["Fold temperatures", "1.0", "about 1.20 (mean 1.197)"],
    ], widths=[5.5, 5.0, 5.5], caption="Calibration audit of the 1.58-bit student (190 patients)", size=9.5)
    doc.p("Temperature scaling lowered the worst-bin error (MCE) and the log-likelihood slightly but raised the "
          "10-bin ECE and the Brier score. The audit recommends the raw probabilities, the simpler choice with the "
          "lowest ECE, so the plug-and-play script uses T = 1.0.")
    doc.table(["Confidence cut-off", "Patients answered", "Accuracy on answered", "Macro-F1 on answered"], [
        ["none", "190 / 190 (100 %)", "77.37 %", "0.6784"],
        ["0.60 (used in the script)", "152 / 190 (80 %)", "82.89 %", "0.6905"],
        ["0.65 (README headline)", "135 / 190 (71 %)", "86.67 %", "0.7452"],
    ], widths=[4.2, 3.8, 4.0, 4.0], caption="Referral gate of the audio branch", size=9.5)
    doc.figure("pipe_selective.png", "Accuracy against the share answered, audio and text", 14)
    doc.note("Both audio cut-offs were read from the same 190 out-of-fold test patients, so the accuracies on the "
             "answered patients are optimistic. The cut-off should be chosen on the validation folds and then "
             "reported once on the test folds. The text branch already does this (Section 8 of the text "
             "deep dive).", "Caution.")
    doc.p("Example output (Furqan's demo run on six 5-second ICBHI chunks of one COPD patient): four chunks gave "
          "COPD with 80.8-90.8 % confidence; two gave a top probability of 58.1 % and 55.6 %, below 0.60, and were "
          "returned as UNCERTAIN_REFER_TO_DOCTOR. Times were 49-182 ms per chunk, the first call being the "
          "slowest.", bold_lead="")

    doc.h1("9 How the branch connects to the integration engine")
    doc.p("The integration engine (Ahmed Ibrahim's part) expects every branch to hand over a 256-number embedding "
          "and its own class probabilities. Furqan's model produces both. Since 16 December his trained 0.438 MB "
          "checkpoint is in the repository and runs inside the engine through MemberPipelineEngine (TC-S06), "
          "unchanged. The engine package also contains an older, untrained reference audio encoder written before "
          "Furqan's final design; it is not used in the demonstration, and the two must not be confused:")
    doc.table(["Aspect", "Engine reference encoder (untrained)", "Furqan's final model (trained)"], [
        ["Sample rate", "16 kHz", "4 kHz"], ["Band-pass", "100-2,000 Hz", "100-1,950 Hz"],
        ["Windows", "5 s, 50 % overlap, at most 2 windows", "5 s, no overlap, every chunk"],
        ["Front end", "Learned SincNet, 80 filters", "Fixed log-mel, 64 bands"],
        ["Backbone", "Ternary CNN 80→96→128→192, then 4 bidirectional Mamba-2 SSD layers (width 256)",
         "Conv stem, then 4 ternary Mamba blocks (width 192), alternating direction"],
        ["Pooling", "Attentive statistics pooling", "0.7 × mean + 0.3 × top-8"],
        ["Classes", "4 (engine order: normal, pneumonia, COPD, other)", "3 (Healthy, COPD, Pneumonia)"],
        ["Parameters", "2,274,849", "1,206,915"], ["Result", "None (never trained)", "77.37 %, macro-F1 0.6784"],
    ], widths=[3.0, 6.5, 6.5], caption="Engine reference audio encoder against Furqan's final model", size=9)
    doc.p("How it is connected: the engine calls Furqan's TernaryAudioPredictor and maps the classes (Healthy → "
          "normal, COPD → COPD, Pneumonia → pneumonia; the audio branch never votes for 'other'). His 0.60 "
          "gate still refers uncertain recordings. Still to do: fit the engine's reliability head and learned "
          "fusion on patients that have more than one input, and add a check that a recording is a lung sound "
          "(D-18).")

    doc.h1("10 Known issues and next steps")
    doc.issues(A["notes"], [
        ("Stale comments: some KAUH and BRACETS docstrings still say 80,000 samples (the 16 kHz length).", "Open", ""),
        ("The trained 0.438 MB checkpoint is in the repository (16 Dec) and runs in the engine (TC-S06); "
         "leave-one-dataset-out testing has not been run.", "Open", ""),
    ])

    doc.h1("11 Source files")
    doc.table(["What", "Where"], [
        ["Plug-and-play inference", P.FURQAN_PLUG + "audio_inference.py"],
        ["Model definition", P.FURQAN_PLUG + "ternary_mamba_model.py"],
        ["Training preprocessing", P.FURQAN_ROOT + "code_and_outputs/preprocessing*/"],
        ["Stage results", P.FURQAN_OUT + "outputs_our_fyp_pipline/"],
        ["Calibration audit", P.FURQAN_OUT + "stage5b_part2_calibration_and_ece_audit/"],
        ["Demo output", P.FURQAN_PLUG + "results/inference_summary.txt"],
    ], widths=[4.0, 12.0], caption="Where to find each part", size=8.5)
    doc.h1("12 Glossary")
    doc.glossary(COMMON_GLOSSARY + [("Log-mel", "A picture of the sound: energy in 64 frequency bands spaced as the "
                                                "ear hears them, over time, in decibels."),
                                    ("Mamba / SSM", "Selective state-space model: reads a sequence in linear time "
                                                    "with a small, input-dependent state.")])
    return doc.save_root("FURQAN_PIPELINE_DEEP_DIVE.docx")


# ============================================================================================ image (Hassaan)
def build_image() -> Path:
    I = P.IMAGE
    doc = DeepDive("Pipeline Deep Dive: Chest X-ray (Image) Branch", I)
    doc.front(
        "This document explains, component by component, the chest X-ray branch built by Malik Muhammad Hassaan in "
        "Malik_Hassaan/image_pipeline (commit 919af88 of 12 Dec 2026), and summarises his three-stage teacher-student run "
        "of 16 Dec (commit 3c9da40, branch image-pipeline) in Section 7. Since 17 Dec that four-class code and the trained "
        "student are in Malik_Hassaan/image_pipeline and the student runs in the engine; Sections 2 to 9 describe that "
        "four-class model, and the first, three-class model of 12 Dec is kept only as history. It is written for the evaluation panel and for the team.",
        ["The earlier version described a DeiT-shaped encoder with ImageNet initialisation and letterboxing; those "
         "belong to the engine's reference image encoder, not to Hassaan's pipeline. This version describes "
         "Hassaan's own model: a ternary ViT trained from scratch with a square resize.",
         "The first trained model (12 Dec), the tuned thresholds and the per-dataset test findings are included.",
         "17 Dec: the teacher-student run of 16 Dec added, checked against its results file (comparison.json).",
         "17 Dec (later): Hassaan pushed the trained checkpoints; the student (trained/student_s0_best.pt) runs in the "
         "engine (TC-S06).",
         "17 Dec (class count): Sections 2 to 9 now describe the four-class model that runs in the engine (four "
         "probabilities, decision = most probable class); the 12 Dec three-class model with thresholds is history."])

    doc.h1("2 The branch at a glance")
    doc.p(I["one_line"])
    doc.figure("pipe_system_overview.png", "Where the X-ray branch sits in the whole system", 16)
    pr = I["params"]
    doc.keypoints([
        ("Input", "One chest X-ray, PNG or JPEG (DICOM is rejected)"),
        ("Output", "Healthy / COPD / Pneumonia / Others probabilities, a decision (0-3, the most probable class), the "
                   "reason, quality flags and a 256-number embedding"),
        ("Model", "TernaryViTEncoder: 16 × 16 patches, 8 transformer blocks, width 192, 3 heads"),
        ("Parameters", f"{pr['total']:,} in total, {pr['ternary']:,} ternary ({pr['ternary_pct']} %)"),
        ("Classes", "Four, all learned: Healthy, COPD, Pneumonia, Others (since 16 Dec; the 12 Dec model had three)"),
        ("Training", "16 Dec: ChestX-ray14 pre-training, FP32 four-class teacher, distilled ternary student"),
        ("Status", "Teacher and ternary student trained 16 Dec (one seed, macro-F1 0.464 and 0.482); dataset shortcut "
                   "remains (D-11); trained student in the repository and running in the engine (17 Dec)"),
    ], "X-ray branch in numbers")
    doc.figure("pipe_image_shapes.png", "Tensor shapes from the image to the probabilities", 16)

    doc.h1("3 Data")
    doc.table(["Dataset", "Label mapping", "Grouping and policy"], [
        ["NIH ChestX-ray14 (112,120 images, 30,805 patients)", "No Finding → Healthy; Emphysema → COPD; "
         "Pneumonia → Pneumonia; other findings → Others", "Grouped by patient ID; images with both "
                                                                       "emphysema and pneumonia are dropped"],
        ["Kermany (5,856 paediatric images)", "NORMAL → Healthy; PNEUMONIA → Pneumonia",
         "Patient ID from the file name (person###); only the chest folders are read"],
        ["TBX11K", "healthy → Healthy; sick / TB → Others", "One ID per image; needs supervisor "
                                                                       "approval (not yet given)"],
    ], widths=[4.6, 6.2, 5.2], caption="X-ray datasets and label mapping", size=9)
    doc.p("Splitting. StratifiedGroupKFold (5 folds, seed 42) over composite group IDs (dataset + patient): fold 0 "
          "is the test set (26,650 images in the 16 Dec run), fold 1 the validation set (24,169 images), folds 2-4 the "
          "training set. "
          "The manifest builder stops with an error if any patient appears in two splits.", bold_lead="")
    doc.note("Pneumonia comes almost entirely from Kermany (children) and COPD only from ChestX-ray14 emphysema "
             "labels (adults). A model can therefore separate the classes by image style instead of disease, which "
             "is what the test results show (Section 7).", "Bias risk.")

    doc.h1("4 The inference pipeline, component by component")
    doc.p("The figure below shows the ten components in order: the image is read and checked (1-2), prepared (3-4), "
          "encoded (5-8) and turned into a decision (9-10).")
    doc.figure("pipe_image_inference.png", "X-ray inference sequence with the output of every step", 15.5)
    doc.sequence(I["inference"], "PNG or JPEG file", "ImageResult returned; the 256-number z_img goes to the "
                                                     "integration engine")
    doc.note("A flagged image (too small or blank) skips Steps 3-8: the result is decision 3 (Others) with "
             "reason 'poor_quality' and an all-zero embedding, so a bad image can never be called healthy.",
             "Short-cut.")

    doc.h1("5 Inside the model")
    doc.p("The TernaryViTEncoder follows the Vision Transformer: the image becomes a sequence of 196 patch tokens "
          "plus one class token, and eight identical blocks let every token attend to every other one.")
    doc.table(["Layer", "Shape", "Precision"], [
        ["Patch embedding Conv2d(1, 192, kernel 16, stride 16)", "[1, 224, 224] → [196, 192]", "Full"],
        ["Class token + position embedding (197 × 192)", "[197, 192]", "Full"],
        ["8 × block: LayerNorm → qkv BitLinear 192→576 → 3-head attention → BitLinear "
         "192→192 (+ residual)", "[197, 192]", "Ternary weights, 8-bit activations"],
        ["          LayerNorm → BitLinear 192→768 → GELU → BitLinear 768→192 (+ residual)",
         "[197, 192]", "Ternary weights, 8-bit activations"],
        ["Final LayerNorm on the class token, Linear 192→256", "[256] = z_img", "Full"],
        ["Classifier Linear 256→4, softmax", "[4]", "Full"],
    ], widths=[9.0, 3.6, 3.4], caption="TernaryViTEncoder layer by layer", size=9)
    doc.equation("Attention(Q, K, V) = softmax( Q Kᵀ / √64 ) V", "1")
    doc.equation("W_q = clamp( round( W / γ ), -1, 1 ),  γ = max( mean|W|, 1e-5 )", "2")
    doc.figure("pipe_param_split.png", "Share of ternary weights in each trained branch", 14)

    doc.h1("6 How the model was built")
    doc.figure("pipe_image_training.png", "From the image datasets to the packed ternary student", 16)
    doc.stage_table(I["training"], "Training stages of the X-ray branch")
    doc.p("Tests. 21 test files with 80 cases (all pass on 17 Dec) cover every step on synthetic images, among them "
          "input and DICOM rejection (6), quality flags (4), CLAHE (3), the encoder (3), the argmax decision (2) and "
          "the older threshold decision (7), output checks (4), label policy (7), manifest and split isolation (5), "
          "metrics (5), ChestX-ray14 pre-training (2), checkpoints and distillation (6), packing (4), a training "
          "smoke test (1) and the end-to-end pipeline (2).", bold_lead="")

    doc.h1("7 Results")
    doc.table(["Measure", "Value", "Set"], [
        ["16 Dec teacher / student: macro-F1, 4 classes", "0.464 / 0.482", "Test, 26,650 images, one seed"],
        ["16 Dec teacher / student: pneumonia, Kermany children", "98.5 % / 97.7 %", "Test"],
        ["16 Dec teacher / student: pneumonia, ChestX-ray14 adults", "8 / 6 of 285", "Test"],
        ["12 Dec model: macro-F1 (disease classes, referrals count as misses)", "0.516", "Validation, tuned thresholds"],
        ["12 Dec model: referral rate", "21.1 %", "Validation, tuned thresholds"],
        ["12 Dec model: healthy sensitivity", "80.4 %", "Validation, tuned thresholds"],
        ["12 Dec model: pneumonia, Kermany children", "801 of 845 (94.8 %)", "Test"],
        ["12 Dec model: pneumonia, ChestX-ray14 adults", "1 of 261", "Test"],
        ["12 Dec model: COPD (emphysema), ChestX-ray14", "18 of 449", "Test"],
    ], widths=[7.4, 4.0, 4.6], caption="X-ray branch results (12 and 16 Dec 2026)", size=9.5)
    doc.note("The 12 Dec summary_val.json and summary_test.json were produced with the placeholder thresholds 0.90 / "
             "0.70 / 0.70, so no overall number is quoted from them (D-10). The 16 Dec run replaces them: the student "
             "is 1.8 points above its teacher on one seed, which is not shown to be real, and it still finds pneumonia "
             "in children but rarely in adults (D-11).", "Read with care.")

    edge_section(doc, "image", "7.1")
    doc.h1("8 Decision and referral")
    doc.figure("pipe_image_thresholds.png", "Per-class test sensitivity of the four-class teacher and student", 14)
    doc.p("The branch predicts all four classes and its decision is the most probable class; 'Others' is learned "
          "from the other ChestX-ray14 findings and TBX11K, not produced by a confidence rule. Only an image that "
          "fails the quality check is referred by the branch itself (reason 'poor_quality'). Uncertainty is handled "
          "by the integration engine: its fusion and referral rule send a weak or conflicting case to a clinician. "
          "An out-of-distribution score is part of the result object but is fixed at 0.0, and temperature scaling "
          "is not applied.")
    doc.note("The first model (12 Dec) had three classes and accepted the top class only above a per-class "
             "threshold (healthy 0.35, COPD 0.65, pneumonia 0.85), referring the rest as 'Others'. It is superseded "
             "by the four-class model and no longer runs anywhere.", "History.")

    doc.h1("9 How the branch connects to the integration engine")
    doc.p("ImageResult already carries what the engine needs: z_img (256 numbers) and four probabilities. The "
          "engine package contains its own untrained reference image encoder, which differs from Hassaan's model:")
    doc.table(["Aspect", "Engine reference encoder (untrained)", "Hassaan's model (trained)"], [
        ["Resize", "Aspect-preserving letterbox to 224", "Square resize to 224 (aspect ratio not kept)"],
        ["Initialisation", "Planned: ImageNet DeiT-Tiny, then ChestX-ray14 pre-training", "From scratch (12 Dec); ChestX-ray14 "
         "pre-training (16 Dec)"],
        ["Biases", "Kept (needed to match DeiT-Tiny exactly)", "BitLinear without bias"],
        ["Parameters", "3,696,064", "3,697,092"], ["Classes", "4 (engine order)", "4 learned (Healthy, COPD, Pneumonia, Others)"],
        ["Result", "None (never trained)", "Test macro-F1 0.482 (16 Dec student, one seed)"],
    ], widths=[3.0, 6.5, 6.5], caption="Engine reference image encoder against Hassaan's model", size=9)
    doc.p("ChestX-ray14 pre-training with a teacher (16 Dec) did not remove the dataset bias of Section 7. The next "
          "step is a run trained on ChestX-ray14 only, with Kermany as an external test set, then more seeds.")

    doc.h1("10 Known issues and next steps")
    doc.issues(I["notes"], [("TBX11K needs supervisor approval before it is used in reported results.", "Open", ""),
                            ("The out-of-distribution check is a placeholder (0.0).", "Open", "")])
    doc.h1("11 Source files")
    doc.table(["Step", "Where"], [[f"Step {s['n']}: {s['name']}", s["src"]] for s in I["inference"]]
              + [["Training and evaluation", P.HASSAAN + "train/"], ["Data preparation", P.HASSAAN + "data_prep/"]],
              widths=[5.0, 11.0], caption="Where to find each part", size=8.5)
    doc.h1("12 Glossary")
    doc.glossary(COMMON_GLOSSARY + [("CLAHE", "Contrast-limited adaptive histogram equalisation: evens out "
                                              "contrast tile by tile without amplifying noise."),
                                    ("ViT", "Vision Transformer: reads an image as a sequence of patches.")])
    return doc.save_root("HASSAAN_PIPELINE_DEEP_DIVE.docx")


# ============================================================================================ text + engine (Ahmed)
def build_text() -> Path:
    T = P.TEXT
    doc = DeepDive("Pipeline Deep Dive: Triage-Record (Text) Branch and Integration Engine", T)
    doc.front(
        "This document explains, component by component, the two parts built by Ahmed Ibrahim: the triage-record "
        "(text) branch, trained on the open CDC NHAMCS emergency-department survey, and the integration engine "
        "that checks every input, fuses the branches and decides whether to answer or refer "
        "(Ahmed_Ibrahim/implementation/ternary_diagnostic). It is written for the evaluation panel and the team.",
        ["Rewritten in execution order with one card per component.",
         "Adds the input-quality checks and the referral decision added to the engine on 15 Dec 2026.",
         "Separates the engine's untrained reference audio and image encoders from Furqan's and Hassaan's trained "
         "pipelines, which are described in their own deep dives."])

    doc.h1("2 The branch at a glance")
    doc.p(T["one_line"])
    doc.figure("pipe_system_overview.png", "The three branches and the integration engine", 16)
    doc.keypoints([
        ("Input", "Age, sex, respiratory rate, SpO2, temperature, heart rate, systolic blood pressure, complaint "
                  "checklist, optional free text; any field may be missing"),
        ("Output", "normal / pneumonia / COPD / other respiratory probabilities, a 256-number embedding, and "
                   "answer or refer"),
        ("Model", "Ternary transformer student: 6 blocks, width 256, 4 heads, no position embedding"),
        ("Parameters", "3,165,184, of which 99.4 % ternary; about 0.81 MB packed"),
        ("Teacher", "Bio_ClinicalBERT, 110 M parameters"),
        ("Test result", "Macro-F1 0.447 (teacher 0.458), accuracy 50.9 %, AUROC 0.761, ECE 0.051, 1,416 visits"),
        ("Referral", "Top probability below 0.4155 → refer; 81.9 % answered at 55.3 % accuracy"),
        ("Status", "Trained and running in the engine and the browser demonstration"),
    ], "Text branch in numbers")
    doc.figure("pipe_text_shapes.png", "From the record to the probabilities", 16)

    doc.h1("3 Data")
    doc.p("MIMIC-IV-ED needs credentialed PhysioNet access, which the team does not have, so the text branch uses "
          "the public NHAMCS emergency-department survey of the US CDC. Adults (18+) with a respiratory reason "
          "for visit or a respiratory ICD-10 code are kept; labels come from the J codes (J12-J18 and J22 "
          "pneumonia, J43-J44 COPD, other J codes other respiratory; probable or rule-out diagnoses skipped).")
    doc.table(["Cohort stage", "Visits", "ED groups", "normal", "pneumonia", "COPD", "other"], [
        ["2018-2022 core", "13,189", "933", "5,139", "1,464", "1,206", "5,380"],
        ["+ 2016-2017 (training only)", "+5,085", "+408", "+1,658", "+460", "+535", "+2,432"],
        ["Before cleaning", "18,274", "1,341", "6,797", "1,924", "1,741", "7,812"],
        ["− visits without a respiratory complaint", "−4,147", "−16", "0", "−629", "−679",
         "−2,839"],
        ["COVID-coded 'normal' moved to other", "", "", "−516", "", "", "+516"],
        ["Clean cohort (used)", "14,127", "1,325", "6,281", "1,295", "1,062", "5,489"],
    ], widths=[5.0, 1.8, 1.8, 1.8, 1.9, 1.8, 1.9], caption="NHAMCS text cohort", size=9)
    doc.p("Splitting. NHAMCS has no patient identifier across visits, so whole emergency departments per year are "
          "kept together: 2018-2022 groups split 70/15/15 with seed 42, and 2016-2017 added to training only. "
          "Result: 11,188 training, 1,523 validation and 1,416 test visits.", bold_lead="")
    doc.note("'normal' means 'no respiratory diagnosis', not 'healthy'; it includes, for example, 528 heart-"
             "failure visits.", "Label meaning.")

    doc.h1("4 The text pipeline, component by component")
    doc.figure("pipe_text_inference.png", "Text inference sequence with the output of every step", 15.5)
    doc.sequence(T["inference"], "Triage record typed by the health worker",
                 "Probabilities, embedding and decision go to the integration engine (Section 9)")
    doc.table(["Field", "Band edges (one token per band)"], [
        ["Age", "30 / 40 / 50 / 65 / 75"], ["Respiratory rate", "12 / 16 / 21 / 25 / 30"],
        ["SpO2", "88 / 90 / 92 / 94 / 96"], ["Temperature", "36.0 to 39.0 °C"],
        ["Heart rate", "60 to 115"], ["Systolic blood pressure", "90 to 160"],
        ["Complaints", "9 complaint tokens + other_complaint"],
    ], widths=[5.0, 11.0], caption="Token scheme v2 (50 tokens)", size=9.5)

    doc.h1("5 Inside the model")
    doc.table(["Layer", "Shape", "Parameters and precision"], [
        ["Embedding(50, 256), padding id 0, no position embedding", "[L, 256]", "12,800, 8-bit"],
        ["6 × block: LayerNorm → 4-head attention (q, k, v, o BitLinear 256→256)", "[L, 256]",
         "1,572,864 ternary in total"],
        ["          LayerNorm → BitLinear 256→512 → GELU → BitLinear 512→256",
         "[L, 256]", "1,572,864 ternary in total"],
        ["Final LayerNorm, masked mean over real tokens", "[256]", "16-bit"],
        ["Head: LayerNorm → Linear 256→128 → GELU → Linear 128→4", "[4]", "33,924"],
    ], widths=[8.6, 2.4, 5.0], caption="Text student layer by layer (3,165,184 parameters)", size=9)
    doc.h2("5.1 The 1.58-bit quantisation used by every branch")
    doc.equation("γ = max( mean|W|, 1e-5 ),   W_q = clamp( round( W / γ ), -1, 1 )", "1")
    doc.equation("x_q = clamp( round( x / s ), -128, 127 ),   s = max|x| / 127   (per token)", "2")
    doc.equation("W_train = W + ( γ W_q − W ).detach()   (straight-through estimator)", "3")
    doc.p("Three modes: full precision (teachers and warm-up), fake-quantised training (QAT) and frozen integer "
          "inference after export. For storage the values {-1, 0, +1} become {0, 1, 2} and four weights are "
          "packed into one byte, plus one 16-bit scale per layer. Norms, biases and state-space scalars stay "
          "16-bit; embeddings and output heads 8-bit. The trained text checkpoint uses the three values almost "
          "equally: -1 35.45 %, 0 29.13 %, +1 35.42 %.")

    doc.h1("6 How the model was built")
    doc.figure("pipe_text_training.png", "From the NHAMCS files to the packaged model", 16)
    doc.stage_table(T["training"], "Training stages of the text branch")
    doc.equation("L = CE( y, p_s ; label smoothing 0.05 ) + 1.0 · T² · KL( p_t^T ‖ p_s^T ),   "
                 "T = 2", "4")
    doc.p("Layer matching (TinyBERT-style) was tried: the plain sum of layer losses stayed at 39-499 against a "
          "cross-entropy of about 1.1 and drowned the training signal, so a relative version was added; the "
          "selected run (s_v2_nolayer) uses none.")
    doc.table(["Date", "Change and reason", "Evidence"], [
        ["6 Oct", "PyTorch blocked locally by Smart App Control → Colab; MIMIC-IV-ED unavailable → "
                  "NHAMCS 2018-2022", "13,189 visits; teacher 0.5042, student 0.4865 (before cleaning)"],
        ["9 Oct", "NHAMCS 2016-2017 added to training only; threshold tuning and chronic flags rejected",
         "+5,085 visits (18,274)"],
        ["14 Oct", "Token scheme v1 (32) → v2 (50); two label leaks found → clean cohort",
         "v2 +3.3 validation macro-F1 points; 14,127 visits"],
        ["13 Dec", "Clean run reproduced on Colab; selective prediction; pneumonia-weighted students",
         "Teacher 0.458, student 0.447"],
        ["15 Dec", "Input-quality checks and referral decision in the engine", "258 tests pass"],
    ], widths=[1.8, 8.6, 5.6], caption="Development history of the text branch", size=9)

    doc.h1("7 Results")
    doc.figure("pipe_text_results.png", "Text models on the same 1,416 test visits (student highlighted)", 15)
    doc.table(["Model", "Macro-F1", "Accuracy", "AUROC", "ECE", "Pneumonia recall"], [
        ["Bio_ClinicalBERT teacher (FP32)", "0.458", "51.1 %", "0.771", "0.076", "67/128 = 52.3 %"],
        ["Ternary student (1.58-bit)", "0.447", "50.9 %", "0.761", "0.051", "58/128 = 45.3 %"],
        ["Teacher INT8 (PTQ)", "0.439", "49.4 %", "0.757", "0.064", "not reported"],
        ["Gradient-boosted trees", "0.448", "52.5 %", "0.751", "0.071", "41.4 %"],
    ], widths=[5.2, 1.8, 1.9, 1.7, 1.6, 3.8], caption="Text results, test split (1,416 visits)", size=9)
    doc.p("Against the targets: the macro-F1 drop from the teacher is 1.1 points (target at most 5: met); the "
          "pneumonia recall drop is 7.0 points (target at most 3: not met). The 7.0-point gap (58 against 67 of "
          "128) is not statistically significant (paired McNemar p = 0.078); with other seeds the same set-up "
          "finds 58, 68 and 65 of 128, and pneumonia-weighted students find 71 and 76 within the macro-F1 limit.")
    doc.p("Information ceiling. Trees, logistic regression and the BERT teacher all reach 0.44-0.46 macro-F1, and "
          "more training data adds little (0.418, 0.439, 0.454, 0.459 with 25-100 % of the data). The limit is "
          "what a triage record contains, not the size of the model.", bold_lead="")

    edge_section(doc, "text", "7.1")
    doc.h1("8 Confidence and referral")
    doc.figure("pipe_selective.png", "Accuracy against the share answered", 14)
    doc.table(["Answered", "Accuracy", "Macro-F1", "Pneumonia recall"], [
        ["100 % (1,416)", "50.9 %", "0.447", "45.3 %"], ["82 % (1,160) ← threshold 0.4155", "55.3 %", "0.476",
                                                                                    "51.5 %"],
        ["62 % (876)", "60.4 %", "0.503", "50.0 %"], ["52 % (732)", "63.9 %", "0.535", "55.8 %"],
        ["40 % (568)", "67.8 %", "0.546", "62.2 %"],
    ], widths=[5.0, 3.6, 3.6, 3.8], caption="Selective prediction on the text test split", size=9.5)
    doc.p("The threshold 0.4155 was chosen on the validation split for 80 % coverage and then applied once to the "
          "test split, which answered 81.9 %. The demonstration package carries this threshold, so the engine "
          "refers a text-only case below it.")

    doc.h1("9 The integration engine, component by component")
    doc.figure("pipe_engine_runtime.png", "Integration engine at run time", 16)
    eng = [dict(s, group="Engine", out={1: "set of available inputs", 2: "quality report per input",
                                          3: "z_m [256] + p_m per branch", 4: "u_m (shared) + reliability r_m",
                                          5: "fused logits", 6: "conflict flag", 7: "DiagnosisResult"}[s["n"]],
                why={1: "Real clinics rarely have all three inputs; zeros would look like evidence.",
                     2: "A silent recording or a blank image must not produce a confident answer.",
                     3: "Each branch stays usable on its own.",
                     4: "Lets the engine trust a clean input more than a noisy one.",
                     5: "Combines evidence while staying defined for any subset of inputs.",
                     6: "Two confident, different answers mean the case needs a clinician.",
                     7: "The clinician sees why the system answered or referred."}[s["n"]], detail=[])
           for s in P.ENGINE_STEPS]
    eng[1]["detail"] = ["Audio: poor if shorter than the minimum, silent (RMS < 1e-4), more than 1 % of samples "
                        "clipped, or more than half the 25 ms frames 50 dB below the loudest.",
                        "Image: poor if the smaller side is under 256 pixels, the pixel standard deviation is "
                        "under 5 (blank), more than 80 % of pixels are at the extremes, or the colour spread is "
                        "over 10 (a photograph, not a radiograph).",
                        "Text: poor if the patient is under 18, has no respiratory complaint or has fewer than 4 "
                        "of 7 fields; missing SpO2, respiratory rate or temperature is noted.",
                        "Inputs are never dropped; a poor input leads to a referral with the reason."]
    eng[3]["detail"] = ["Projector per modality: Linear → GELU → LayerNorm → Linear, then L2 "
                        "normalisation; one shared adapter (hidden 384) for all modalities.",
                        "Reliability head: [embedding, 6 quality features, entropy, top probability] → 64 "
                        "→ 1."]
    eng[4]["detail"] = ["Weights α_m = softmax of r_m over the available inputs only (missing inputs get 0).",
                        "logits = β · C(Σ α_m e_m) + (1 − β) · Σ α_m "
                        "l_m with β = 0.5; l_m are the temperature-scaled branch logits.",
                        "Class prototypes with cosine similarity / 0.1 give C(e)."]
    eng[5]["detail"] = ["Conflict when at least two available branches have top probability ≥ 0.7 and "
                        "different classes."]
    eng[6]["detail"] = ["Decision REFER if any input is poor, if confidence < refer_below (0.4155 in the demo "
                        "package), or if there is a conflict; otherwise ANSWER.",
                        "Each rule can be switched off in RuntimeConfig; old packages load with the defaults."]
    doc.pipe = dict(T, colour="#8A6A2F", tint="#F6EFE2")
    doc.sequence(eng, "Recording, X-ray and/or triage record", "Result shown in the demonstration app")
    doc.pipe = T
    doc.note("Steps 4 and 5 are implemented and tested but not yet trained on patients with several inputs; until "
             "then the reliability weights are equal. The engine's audio and image encoders are untrained "
             "reference designs; the trained models are Furqan's and Hassaan's (see their deep dives).",
             "Status.")
    doc.table(["Component", "Parameters", "Size deployed", "State"], [
        ["Reference audio encoder (SincNet + Mamba-2 SSD)", "2,274,849", "0.74 MB", "Untrained"],
        ["Reference image encoder (DeiT-shaped)", "3,696,064", "1.06 MB", "Untrained"],
        ["Text encoder", "3,165,184", "0.81 MB", "Trained"],
        ["Whole package (deployment configuration)", "9,951,864 (87.9 % ternary)", "3.44 MB (39.82 MB in FP32, "
                                                                                   "11.6x)", ""],
    ], widths=[6.4, 3.6, 3.6, 2.4], caption="Integration package contents", size=9)
    doc.p("Tests. The engine has 272 automated tests (17 Dec 2026, all passing), including 25 for input quality and "
          "referral; system test TC-S01 passes 8 of 8 checks with the new summary.", bold_lead="")

    doc.h1("10 Known issues and next steps")
    doc.issues(T["notes"], [
        ("Load Hassaan's trained X-ray checkpoint into the engine (done 17 Dec; the trained audio model runs there "
         "since 16 Dec).", "Done", ""),
        ("Fit the reliability heads on the trained branches.", "Open", ""),
        ("Documents written before Oct 2026 still name MIMIC-IV-ED; the data is NHAMCS.", "Open", ""),
    ])
    doc.h1("11 Source files")
    doc.table(["What", "Where"], [[f"Step {s['n']}: {s['name']}", s["src"]] for s in T["inference"]]
              + [["Engine runtime", P.ENGINE + "export/runtime.py"],
                 ["Input-quality checks", P.ENGINE + "export/input_quality.py"],
                 ["Fusion", P.ENGINE + "models/fusion/"], ["Results", "Ahmed_Ibrahim/runs_clean_2026_12_13/"]],
              widths=[5.0, 11.0], caption="Where to find each part", size=8.5)
    doc.h1("12 Glossary")
    doc.glossary(COMMON_GLOSSARY + [("NHAMCS", "National Hospital Ambulatory Medical Care Survey (US CDC), "
                                               "emergency-department part."),
                                    ("Token", "One unit the model reads, here a field-and-band pair such as "
                                              "spo2_90_92.")])
    return doc.save_root("AHMED_PIPELINE_DEEP_DIVE.docx")


if __name__ == "__main__":
    for f in (build_audio(), build_image(), build_text()):
        print(f)
