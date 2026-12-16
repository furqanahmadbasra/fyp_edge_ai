"""Diagrams for the Mid Defense documents (matplotlib only, so they rebuild anywhere).

Run: python figures.py   -> writes PNG files into ../figures/
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "figures"
OUT.mkdir(parents=True, exist_ok=True)

INK = "#1f2a36"
FILLS = {"input": "#e8eef5", "process": "#f3f3f3", "model": "#e6f0e8", "integration": "#f6efe2",
         "output": "#efe9f4", "external": "#ffffff", "store": "#fafafa"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})


def canvas(w: float, h: float):
    fig, ax = plt.subplots(figsize=(w, h), dpi=200)
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, text, kind="process", bold=False, size=8.5, rounded=True, dashed=False):
    patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08" if rounded else "square,pad=0.0",
                           linewidth=1.0, edgecolor=INK, facecolor=FILLS[kind], linestyle="--" if dashed else "-")
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=INK,
            fontweight="bold" if bold else "normal", wrap=True, linespacing=1.25)
    return (x, y, w, h)


def arrow(ax, start, end, label=None, both=False, dashed=False, offset=(0, 0.08), size=7.5):
    style = "<|-|>" if both else "-|>"
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle=style, mutation_scale=9, linewidth=0.9, color=INK,
                                 linestyle="--" if dashed else "-", shrinkA=1, shrinkB=1))
    if label:
        mx, my = (start[0] + end[0]) / 2 + offset[0], (start[1] + end[1]) / 2 + offset[1]
        ax.text(mx, my, label, ha="center", va="bottom", fontsize=size, color=INK,
                bbox=dict(facecolor="white", edgecolor="none", pad=0.6))


def mid(b, side):
    x, y, w, h = b
    return {"l": (x, y + h / 2), "r": (x + w, y + h / 2), "t": (x + w / 2, y + h), "b": (x + w / 2, y)}[side]


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def context_diagram():
    fig, ax = canvas(10, 6)
    core = box(ax, 3.6, 2.3, 2.8, 1.4, "Ternary-Diagnostic\n(offline triage software\non a CPU-only laptop)", "integration", True, 9.5)
    hw = box(ax, 0.2, 4.4, 2.4, 0.9, "Frontline health worker\n(medical officer, LHW)", "external")
    st = box(ax, 0.2, 2.55, 2.4, 0.9, "Electronic stethoscope\n(WAV recording)", "external")
    xr = box(ax, 0.2, 0.7, 2.4, 0.9, "Digital radiograph\n(PNG / JPEG)", "external")
    vit = box(ax, 7.4, 4.4, 2.4, 0.9, "Pulse oximeter,\nthermometer, BP cuff\n(values typed in)", "external")
    ref = box(ax, 7.4, 2.55, 2.4, 0.9, "Referral pathway\n(district hospital)", "external")
    dev = box(ax, 7.4, 0.7, 2.4, 0.9, "Development team\n(training on Colab GPU)", "external")
    arrow(ax, mid(hw, "r"), (4.2, 3.7), "record in; probabilities,\nevidence, warnings out", both=True, offset=(0.55, 0.1))
    arrow(ax, mid(st, "r"), mid(core, "l"), "lung sound")
    arrow(ax, mid(xr, "r"), (3.9, 2.3), "radiograph", offset=(0.1, -0.05))
    arrow(ax, mid(vit, "l"), (6.1, 3.7), "vital signs", offset=(0, 0.05))
    arrow(ax, mid(core, "r"), mid(ref, "l"), "refer?", offset=(0, 0.06))
    arrow(ax, mid(dev, "l"), (6.1, 2.3), "model package (.pt)", offset=(-0.1, -0.05), dashed=True)
    ax.text(5, 0.15, "No network connection is used at inference. Training happens once, off site.", ha="center",
            fontsize=8, style="italic", color=INK)
    save(fig, "fig_context.png")


def use_case_diagram():
    fig, ax = canvas(10, 6.4)
    ax.add_patch(FancyBboxPatch((2.3, 0.2), 5.4, 6.0, boxstyle="round,pad=0.02,rounding_size=0.1", linewidth=1.1,
                                edgecolor=INK, facecolor="#fcfcfc"))
    ax.text(5, 5.95, "Ternary-Diagnostic", ha="center", fontweight="bold", fontsize=10, color=INK)
    cases_left = ["UC-1 Record or load a\nlung-sound recording", "UC-2 Load a chest\nradiograph",
                  "UC-3 Enter a triage record", "UC-4 Request a diagnosis", "UC-5 Review evidence,\nconfidence and warnings"]
    cases_right = ["UC-6 Train branch models", "UC-7 Evaluate and report", "UC-8 Export a model package",
                   "UC-9 Run baselines"]
    pos_left, pos_right = [], []
    for i, text in enumerate(cases_left):
        y = 5.1 - i * 1.05
        ax.add_patch(matplotlib.patches.Ellipse((4.0, y), 2.6, 0.78, edgecolor=INK, facecolor=FILLS["input"], lw=0.9))
        ax.text(4.0, y, text, ha="center", va="center", fontsize=7.8)
        pos_left.append((2.7, y))
    for i, text in enumerate(cases_right):
        y = 4.8 - i * 1.15
        ax.add_patch(matplotlib.patches.Ellipse((6.25, y), 2.4, 0.78, edgecolor=INK, facecolor=FILLS["model"], lw=0.9))
        ax.text(6.25, y, text, ha="center", va="center", fontsize=7.8)
        pos_right.append((7.45, y))

    def actor(x, y, name):
        ax.add_patch(matplotlib.patches.Circle((x, y + 0.55), 0.13, fill=False, lw=1, edgecolor=INK))
        ax.plot([x, x], [y + 0.42, y + 0.05], color=INK, lw=1)
        ax.plot([x - 0.22, x + 0.22], [y + 0.3, y + 0.3], color=INK, lw=1)
        ax.plot([x, x - 0.18], [y + 0.05, y - 0.25], color=INK, lw=1)
        ax.plot([x, x + 0.18], [y + 0.05, y - 0.25], color=INK, lw=1)
        ax.text(x, y - 0.45, name, ha="center", fontsize=8)
    actor(1.0, 3.2, "Health worker")
    actor(9.0, 3.2, "Developer /\nresearcher")
    for p in pos_left:
        ax.plot([1.25, p[0]], [3.45, p[1]], color=INK, lw=0.7)
    for p in pos_right:
        ax.plot([8.75, p[0]], [3.45, p[1]], color=INK, lw=0.7)
    save(fig, "fig_use_cases.png")


def architecture_diagram():
    fig, ax = canvas(11, 7.2)
    ax.text(5.5, 6.95, "Inference path (offline, CPU)", ha="center", fontweight="bold", fontsize=10, color=INK)
    a_in = box(ax, 0.3, 5.6, 2.4, 0.8, "Lung sound (WAV)", "input", True)
    i_in = box(ax, 4.3, 5.6, 2.4, 0.8, "Chest radiograph", "input", True)
    t_in = box(ax, 8.3, 5.6, 2.4, 0.8, "Triage record", "input", True)
    a_pre = box(ax, 0.3, 4.25, 2.4, 1.0, "Resample 4 kHz, band\n100-1,950 Hz, 5 s chunks\n(all read), loudness", "process")
    i_pre = box(ax, 4.3, 4.25, 2.4, 1.0, "Grey scale, quality flags,\nCLAHE, 224 x 224", "process")
    t_pre = box(ax, 8.3, 4.25, 2.4, 1.0, "Clean values, strip\ndiagnosis words,\n<= 16 tokens (50-token vocab)", "process")
    a_enc = box(ax, 0.3, 2.85, 2.4, 1.05, "Audio encoder\nlog-mel 64 x 157 +\n4 ternary Mamba blocks", "model")
    i_enc = box(ax, 4.3, 2.85, 2.4, 1.05, "Radiograph encoder\nternary ViT\n(8 blocks, 192-D)", "model")
    t_enc = box(ax, 8.3, 2.85, 2.4, 1.05, "Text encoder\nternary transformer\n(6 layers, 256-D)", "model")
    integ = box(ax, 1.2, 1.25, 8.6, 1.2, "Integration layer: input-quality checks, projectors + shared adapter (256-D space),\n"
                "temperature scaling, reliability heads, availability mask, reliability-weighted\n"
                "set fusion, conflict detection, referral rule", "integration")
    out = box(ax, 2.7, 0.05, 5.6, 0.8, "Result: decision (answer or refer) with reasons, 4-class probabilities,\n"
              "branch evidence, input quality, fusion weights, conflict warning", "output")
    ax.text(10.7, 0.45, "Engine package today: untrained\nreference audio (16 kHz SincNet)\nand radiograph (DeiT-shaped)\n"
            "encoders until the trained\nbranch models are connected", ha="right", va="center", fontsize=6.6,
            style="italic", color=INK)
    for top, pre, enc in ((a_in, a_pre, a_enc), (i_in, i_pre, i_enc), (t_in, t_pre, t_enc)):
        arrow(ax, mid(top, "b"), mid(pre, "t"))
        arrow(ax, mid(pre, "b"), mid(enc, "t"))
        arrow(ax, mid(enc, "b"), (mid(enc, "b")[0], 2.45), "z (256-D), logits", size=7)
    arrow(ax, mid(integ, "b"), mid(out, "t"))
    ax.text(0.3, 0.45, "Encoders: ternary weights {-1, 0, +1},\n8-bit activations", ha="left", va="center",
            fontsize=7.5, style="italic", color=INK)
    save(fig, "fig_architecture.png")


def training_workflow():
    fig, ax = canvas(11, 4.4)
    names = [("pretrain", "ChestX-ray14\n14 findings\n(image only)"), ("teachers", "FP32 teachers\n(ClinicalBERT\nfor text)"),
             ("students", "Ternary QAT\n+ distillation"), ("alignment", "Shared space,\nprototypes"),
             ("calibration", "Temperatures,\nreliability heads"), ("fusion", "Set fusion on\npseudo-sets"),
             ("finetune", "Short end-to-end\nQAT"), ("evaluate", "Metrics, CIs,\n7 input subsets"), ("export", "2-bit package,\nreload check")]
    boxes = []
    for i, (title, desc) in enumerate(names):
        x = 0.15 + i * 1.2
        boxes.append(box(ax, x, 2.2, 1.1, 1.5, f"{title}\n\n{desc}", "model" if i < 3 else "integration", size=6.6))
    for b1, b2 in zip(boxes, boxes[1:]):
        arrow(ax, mid(b1, "r"), mid(b2, "l"))
    base = box(ax, 2.0, 0.3, 3.7, 0.95, "baselines: INT8 PTQ, log-Mel ResNet-18, ResNet-18,\nDenseNet-121, XGBoost, concatenation,\nmean / product-of-experts fusion", "process", size=7.2)
    cv = box(ax, 6.2, 0.3, 3.2, 0.95, "audio cross-validation: k-fold and\nleave-one-dataset-out, pooled\npatient-level report", "process", size=7.2)
    arrow(ax, mid(boxes[1], "b"), (3.6, 1.25), dashed=True)
    arrow(ax, mid(boxes[2], "b"), (7.2, 1.25), dashed=True)
    ax.text(5.5, 4.15, "python -m ternary_diagnostic train --phase <name> ; every phase writes checkpoints and a JSON report",
            ha="center", fontsize=8, style="italic", color=INK)
    save(fig, "fig_training_workflow.png")


def sequence_diagram():
    fig, ax = canvas(11, 6.2)
    actors = ["Health worker", "Gradio UI", "DiagnosisEngine", "Preprocessing", "Branch encoders", "TernaryDiagnostic\n.integrate"]
    xs = [0.8 + i * 1.9 for i in range(len(actors))]
    for x, name in zip(xs, actors):
        box(ax, x - 0.75, 5.5, 1.5, 0.55, name, "input", size=7.5)
        ax.plot([x, x], [5.5, 0.2], color=INK, lw=0.7, linestyle=(0, (3, 3)))
    msgs = [(0, 1, "inputs (any subset)"), (1, 2, "diagnose(audio, image, record)"), (2, 3, "prepare_*(): windows, CLAHE, tokens"),
            (3, 2, "tensors + quality features", True), (2, 4, "embed() per available input"),
            (4, 2, "z_m (256-D) per branch", True), (2, 5, "integrate(z, available, quality)"),
            (5, 2, "probs, weights, conflict", True), (2, 1, "DiagnosisResult (+ latency)", True),
            (1, 0, "probabilities, evidence table, warning", True)]
    y = 5.15
    for msg in msgs:
        a, b, text = msg[0], msg[1], msg[2]
        back = len(msg) > 3
        arrow(ax, (xs[a], y), (xs[b], y), text, dashed=back, size=7)
        y -= 0.5
    ax.text(xs[2] + 0.1, 0.05, "missing inputs: zero embedding, availability = 0, weight 0", fontsize=7, style="italic",
            bbox=dict(facecolor="white", edgecolor="none", pad=0.5))
    save(fig, "fig_sequence_diagnosis.png")


def class_diagram():
    fig, ax = canvas(11, 7)

    def cls(x, y, w, name, attrs, kind="model"):
        h = 0.42 + 0.2 * len(attrs)
        box(ax, x, y, w, h, "", kind, rounded=False)
        ax.text(x + w / 2, y + h - 0.17, name, ha="center", va="center", fontweight="bold", fontsize=8)
        ax.plot([x, x + w], [y + h - 0.33, y + h - 0.33], color=INK, lw=0.8)
        for i, a in enumerate(attrs):
            ax.text(x + 0.08, y + h - 0.5 - 0.2 * i, a, ha="left", va="center", fontsize=6.8, family="DejaVu Sans Mono")
        return (x, y, w, h)
    sysb = cls(3.8, 5.0, 3.4, "TernaryDiagnostic", ["branches: {audio,image,text}", "projectors, adapter, prototypes",
                                                    "reliability: ReliabilityHead x3", "calibration: TemperatureScaler",
                                                    "fusion: AvailabilityAwareFusion", "integrate(z, available, quality)"], "integration")
    uni = cls(0.2, 5.2, 3.1, "UnimodalModel", ["encoder", "head: ClassifierHead", "cycle_head (audio)", "source_head (training)", "embed(), forward()"])
    eng = cls(7.7, 5.2, 3.1, "DiagnosisEngine", ["model: TernaryDiagnostic", "tokenizer: ClinicalTokenizer", "prepare_audio/image/text()", "diagnose() -> DiagnosisResult"], "output")
    a = cls(0.2, 2.7, 2.5, "AudioEncoder", ["sinc: SincConv1d", "cnn: TernaryCNN1d", "layers: SSMLayer x4", "pool: AttentiveStatsPool"])
    i = cls(2.9, 2.7, 2.5, "ImageEncoder", ["patch_embed (INT8)", "blocks: Ternary-", "  TransformerBlock x8", "cls_token, pos_embed"])
    t = cls(5.6, 2.7, 2.5, "TextEncoder", ["embedding (INT8)", "blocks: Ternary-", "  TransformerBlock x6", "masked mean pooling"])
    tok = cls(8.4, 2.9, 2.4, "ClinicalTokenizer", ["vocab (v1: 32, v2: 50)", "encode(record)", "quality_features()"], "process")
    bl = cls(0.6, 0.3, 3.0, "BitLinear / BitConv1d", ["absmean ternary weights", "absmax INT8 activations", "freeze() -> integer path"], "process")
    fu = cls(4.6, 0.3, 3.4, "AvailabilityAwareFusion", ["availability_weights(scores, mask)", "combine(shared, unimodal, w)", "beta (chosen on validation)"], "integration")
    arrow(ax, mid(uni, "r"), mid(sysb, "l"), "3 x")
    arrow(ax, mid(eng, "l"), mid(sysb, "r"), "uses")
    for e in (a, i, t):
        arrow(ax, mid(e, "t"), (1.75, 5.2), dashed=True)
    arrow(ax, mid(tok, "t"), (9.25, 5.2))
    arrow(ax, mid(bl, "t"), mid(a, "b"), dashed=True)
    arrow(ax, (3.0, mid(bl, "t")[1]), mid(i, "b"), dashed=True)
    arrow(ax, (5.5, mid(fu, "t")[1]), (5.5, 5.0))
    ax.text(5.5, 6.85, "Solid arrow: composition / use. Dashed arrow: built from (layers) or is a kind of encoder.",
            ha="center", fontsize=7.5, style="italic")
    save(fig, "fig_class_diagram.png")


def data_model():
    fig, ax = canvas(11, 5.4)

    def ent(x, y, name, fields, kind="store"):
        h = 0.32 + 0.19 * len(fields)
        box(ax, x, y, 2.5, h, "", kind, rounded=False)
        ax.text(x + 1.25, y + h - 0.17, name, ha="center", va="center", fontweight="bold", fontsize=8)
        ax.plot([x, x + 2.5], [y + h - 0.33, y + h - 0.33], color=INK, lw=0.8)
        for k, f in enumerate(fields):
            ax.text(x + 0.07, y + h - 0.5 - 0.19 * k, f, ha="left", va="center", fontsize=6.6, family="DejaVu Sans Mono")
        return (x, y, 2.5, h)
    p = ent(4.25, 3.8, "Patient / group", ["patient_id (PK)", "source dataset", "split: train|val|test"])
    a = ent(0.2, 2.2, "AudioRecord", ["path, patient_id (FK)", "label (0-3)", "source, duration", "cycles[(t0,t1,cr,wh)]"])
    im = ent(2.9, 1.0, "ImageRecord", ["path, patient_id (FK)", "label (0-3 or -100)", "source, official_split", "findings (14)"])
    tr = ent(5.6, 1.0, "TriageRecord (cohort row)", ["stay_id, patient_id (FK)", "age, sex, vitals (6)", "complaints, label", "icd_codes, year"])
    ck = ent(8.3, 2.2, "ChunkRecord", ["chunk path, patient_id", "label (ontology)", "source, valid_samples", "file split folder"])
    res = ent(8.3, 4.0, "DiagnosisResult", ["prediction, confidence", "probabilities (4)", "branch probabilities", "fusion weights, conflict"], "output")
    for e in (a, im, tr, ck):
        arrow(ax, mid(e, "t"), mid(p, "b"), dashed=True)
    ax.text(5.5, 0.35, "Class ontology (all datasets): 0 normal, 1 pneumonia, 2 COPD, 3 other respiratory. Split files: "
            "runs/<name>/splits/<modality>.json", ha="center", fontsize=7.5, style="italic")
    save(fig, "fig_data_model.png")


def deployment_diagram():
    fig, ax = canvas(11, 4.2)
    box(ax, 0.2, 0.4, 4.6, 3.3, "", "external")
    ax.text(2.5, 3.45, "Training node: Google Colab (T4 GPU)", ha="center", fontweight="bold", fontsize=8.5)
    box(ax, 0.45, 2.2, 4.1, 0.9, "ternary_diagnostic package\n(pipelines, configs, tools)", "model")
    box(ax, 0.45, 0.65, 1.9, 1.15, "Datasets\n(Kaggle, NIH, CDC,\nMendeley)", "store")
    box(ax, 2.6, 0.65, 1.95, 1.15, "Google Drive:\ncheckpoints,\nreports, splits", "store")
    box(ax, 6.2, 0.4, 4.6, 3.3, "", "external")
    ax.text(8.5, 3.45, "Clinic laptop (CPU only, 8 GB RAM, offline)", ha="center", fontweight="bold", fontsize=8.5)
    box(ax, 6.45, 2.2, 4.1, 0.9, "DiagnosisEngine + Gradio UI\n(http://127.0.0.1:7860, not shared)", "output")
    box(ax, 6.45, 0.65, 1.95, 1.15, "Model package\n(~3.4 MB, 2-bit\nternary weights)", "store")
    box(ax, 8.6, 0.65, 1.95, 1.15, "Stethoscope (USB)\nradiograph files,\nkeyboard entry", "input")
    arrow(ax, (4.8, 1.25), (6.2, 1.25), "copy once\n(USB or download)", offset=(0, 0.1))
    save(fig, "fig_deployment.png")


def test_levels():
    fig, ax = canvas(8, 4.2)
    levels = [("Acceptance / evaluation (Colab, real data)", "#efe9f4", 1.0), ("System: end-to-end pipeline and app", "#f6efe2", 2.2),
              ("Integration: phases, fusion, export", "#e6f0e8", 3.4), ("Unit: quantizers, encoders, data, metrics", "#e8eef5", 4.6)]
    for k, (text, color, width) in enumerate(levels):
        y = 3.2 - k * 0.8
        ax.add_patch(matplotlib.patches.Rectangle((4 - width, y), 2 * width, 0.7, facecolor=color, edgecolor=INK, lw=0.9))
        ax.text(4, y + 0.35, text, ha="center", va="center", fontsize=8)
    save(fig, "fig_test_levels.png")


# ---------------------------------------------------------------- UML / DFD helpers
def start_node(ax, x, y, r=0.13):
    ax.add_patch(matplotlib.patches.Circle((x, y), r, facecolor=INK, edgecolor=INK))
    return (x - r, y - r, 2 * r, 2 * r)


def end_node(ax, x, y, r=0.15):
    ax.add_patch(matplotlib.patches.Circle((x, y), r, facecolor="white", edgecolor=INK, lw=1.0))
    ax.add_patch(matplotlib.patches.Circle((x, y), r * 0.6, facecolor=INK, edgecolor=INK))
    return (x - r, y - r, 2 * r, 2 * r)


def diamond(ax, x, y, w, h, text, size=7.2):
    ax.add_patch(matplotlib.patches.Polygon([(x, y + h / 2), (x + w / 2, y), (x, y - h / 2), (x - w / 2, y)],
                                            closed=True, facecolor="#fff8e6", edgecolor=INK, lw=1.0))
    ax.text(x, y, text, ha="center", va="center", fontsize=size, color=INK)
    return (x - w / 2, y - h / 2, w, h)


def bar(ax, x0, x1, y):
    ax.add_patch(matplotlib.patches.Rectangle((x0, y - 0.04), x1 - x0, 0.08, facecolor=INK, edgecolor=INK))


def label(ax, x, y, text, size=7, ha="center"):
    ax.text(x, y, text, ha=ha, va="center", fontsize=size, color=INK, style="italic",
            bbox=dict(facecolor="white", edgecolor="none", pad=0.4))


def activity_diagnosis():
    fig, ax = canvas(11, 9.6)
    s = start_node(ax, 5.5, 9.35)
    a1 = box(ax, 3.9, 8.45, 3.2, 0.6, "Health worker enters the available inputs\n(recording, radiograph, triage form)", "input", size=7.4)
    a2 = box(ax, 3.9, 7.6, 3.2, 0.5, "Press 'Diagnose'", "input", size=7.6)
    d1 = diamond(ax, 5.5, 6.85, 2.6, 0.8, "At least one input,\nnon-empty record?")
    msg = box(ax, 7.9, 6.6, 2.4, 0.5, "Show 'at least one input\nis required'", "output", size=7)
    e0 = end_node(ax, 10.75, 6.85)
    arrow(ax, (5.5, 9.22), mid(a1, "t")); arrow(ax, mid(a1, "b"), mid(a2, "t")); arrow(ax, mid(a2, "b"), (5.5, 7.25))
    arrow(ax, (6.8, 6.85), mid(msg, "l")); label(ax, 7.3, 7.0, "[no]")
    arrow(ax, mid(msg, "r"), (10.6, 6.85))
    bar(ax, 0.9, 10.3, 6.05); arrow(ax, (5.5, 6.45), (5.5, 6.09)); label(ax, 5.75, 6.27, "[yes]", ha="left")
    cols = [(2.3, "audio given?", ["Resample, band-pass,\n5 s windows (max 2)", "Audio encoder:\nembedding per window,\nmean of windows"]),
            (5.5, "radiograph given?", ["Grey scale, CLAHE,\n224 x 224, quality flags", "Radiograph encoder:\n256-D embedding"]),
            (8.7, "record has tokens?", ["Tokenise (<= 16 tokens),\nremove diagnosis words", "Text encoder:\n256-D embedding"])]
    for x, q, steps in cols:
        d = diamond(ax, x, 5.45, 2.2, 0.62, q, 6.8)
        arrow(ax, (x, 6.0), (x, 5.76))
        b1 = box(ax, x - 1.3, 4.15, 2.6, 0.7, steps[0], "process", size=6.8)
        b2 = box(ax, x - 1.3, 3.15, 2.6, 0.7, steps[1], "model", size=6.8)
        arrow(ax, (x, 5.14), mid(b1, "t")); label(ax, x + 0.25, 4.98, "[yes]", 6.5, "left")
        arrow(ax, mid(b1, "b"), mid(b2, "t"))
        arrow(ax, mid(b2, "b"), (x, 2.74))
        ax.plot([x + 1.1, x + 1.5, x + 1.5], [5.45, 5.45, 2.95], color=INK, lw=0.9, linestyle="--")
        arrow(ax, (x + 1.5, 2.95), (x + 1.5, 2.74), dashed=True)
        label(ax, x + 1.5, 5.6, "[no]: zero embedding, mask = 0", 5.8)
    bar(ax, 0.9, 10.3, 2.7)
    f1 = box(ax, 3.5, 1.8, 4.0, 0.6, "Integrate: calibrated branch logits, reliability\nweights over available inputs, set fusion", "integration", size=7.2)
    arrow(ax, (5.5, 2.66), mid(f1, "t"))
    d2 = diamond(ax, 5.5, 1.05, 3.0, 0.7, "Two confident branches\n(p >= 0.7) disagree?", 6.8)
    arrow(ax, mid(f1, "b"), (5.5, 1.4))
    w = box(ax, 8.2, 0.8, 2.6, 0.5, "Add conflict warning:\nrefer for clinical review", "output", size=6.8)
    arrow(ax, (7.0, 1.05), mid(w, "l")); label(ax, 7.4, 1.2, "[yes]", 6.5)
    r = box(ax, 0.2, 0.8, 3.3, 0.5, "Show probabilities, evidence table,\nsummary with time and disclaimer", "output", size=6.8)
    arrow(ax, (4.0, 1.05), mid(r, "r")); label(ax, 3.75, 1.2, "[no]", 6.5)
    ax.plot([9.5, 9.5, 1.85], [0.8, 0.45, 0.45], color=INK, lw=0.9)
    arrow(ax, (1.85, 0.45), mid(r, "b"))
    end_node(ax, 0.45, 0.35)
    arrow(ax, (0.6, 0.8), (0.48, 0.5))
    save(fig, "fig_activity_diagnosis.png")


def activity_branch_training():
    fig, ax = canvas(11, 5.2)
    start_node(ax, 0.35, 4.6)
    steps = [("Build cohort and\npatient-level splits\n(written once)", "process"), ("Train FP32 teacher\n(pre-trained where\ndata allows)", "model"),
             ("FP32 student\nwarm-up with\ndistillation", "model"), ("Quantization-aware\ntraining: ternary\nweights, INT8 act.", "model")]
    bxs = []
    for k, (t, kind) in enumerate(steps):
        bxs.append(box(ax, 0.7 + k * 2.35, 4.1, 2.0, 1.0, t, kind, size=7))
    arrow(ax, (0.48, 4.6), mid(bxs[0], "l"))
    for b1, b2 in zip(bxs, bxs[1:]):
        arrow(ax, mid(b1, "r"), mid(b2, "l"))
    d = diamond(ax, 9.9, 3.2, 2.0, 0.95, "Macro-F1 within\n5 points of\nteacher (NFR-03)?", 6.2)
    arrow(ax, mid(bxs[3], "b"), (9.9, 3.65))
    fb = box(ax, 6.0, 1.95, 3.0, 0.8, "Fallback: INT8 side projections,\nlonger ramp or INT8 PTQ;\nrecord as a defect", "process", size=6.8)
    arrow(ax, (9.9, 2.75), (9.0, 2.35)); label(ax, 9.75, 2.5, "[no]", 6.5)
    arrow(ax, mid(fb, "t"), (7.7, 4.1), dashed=True); label(ax, 7.35, 3.6, "retry", 6.5)
    ev = box(ax, 3.0, 1.95, 2.6, 0.8, "Evaluate on test patients:\nmacro-F1, recall, ECE,\nbootstrap intervals", "integration", size=6.8)
    ax.plot([10.85, 10.85, 4.3], [3.2, 1.55, 1.55], color=INK, lw=0.9)
    label(ax, 10.6, 2.0, "[yes]", 6.5)
    arrow(ax, (4.3, 1.55), mid(ev, "b"))
    ex = box(ax, 0.2, 1.95, 2.3, 0.8, "Export 2-bit package;\nreload check (FR-15)", "output", size=6.8)
    arrow(ax, mid(ev, "l"), mid(ex, "r"))
    end_node(ax, 1.35, 1.2)
    arrow(ax, mid(ex, "b"), (1.35, 1.36))
    ax.text(5.5, 0.4, "Each step is one command and writes a checkpoint and a JSON report, so a Colab session that ends can "
            "be resumed at the last completed step.", ha="center", fontsize=7.5, style="italic", color=INK)
    save(fig, "fig_activity_training.png")


def state_diagram():
    fig, ax = canvas(11.4, 6.2)

    def st(x, y, w, h, name, inside=""):
        box(ax, x, y, w, h, "", "integration")
        ax.text(x + w / 2, y + h - 0.2, name, ha="center", va="center", fontsize=8, fontweight="bold", color=INK)
        if inside:
            ax.plot([x, x + w], [y + h - 0.38, y + h - 0.38], color=INK, lw=0.6)
            ax.text(x + w / 2, y + (h - 0.38) / 2, inside, ha="center", va="center", fontsize=6.6, color=INK)
        return (x, y, w, h)
    start_node(ax, 0.4, 5.6)
    load = st(0.9, 5.05, 2.3, 0.95, "Loading package", "do: unpack 2-bit weights,\nrebuild integer layers")
    err = st(0.9, 3.4, 2.3, 0.9, "Load failed", "entry: show the error;\nno diagnosis possible")
    ready = st(4.15, 5.05, 2.8, 0.95, "Ready (idle)", "entry: empty form;\nserver on 127.0.0.1")
    coll = st(8.1, 5.05, 2.6, 0.95, "Collecting inputs", "any subset of recording,\nradiograph and record")
    val = st(8.1, 3.3, 2.6, 0.95, "Validating", "do: prepare inputs,\nbuild availability mask")
    rej = st(8.1, 1.4, 2.6, 0.9, "Rejected", "entry: 'at least one input\nis required'")
    run = st(4.15, 3.3, 2.8, 0.95, "Analysing", "do: encode present inputs,\nintegrate, check conflict")
    res = st(4.15, 1.4, 2.8, 0.95, "Result shown", "probabilities, evidence,\ndisclaimer")
    conf = st(0.9, 1.4, 2.3, 0.95, "Result with warning", "entry: 'refer for\nclinical review'")
    arrow(ax, (0.53, 5.6), mid(load, "l"))
    arrow(ax, mid(load, "r"), mid(ready, "l"), "reload\ncheck passed", size=6.2)
    arrow(ax, mid(load, "b"), mid(err, "t"), "file missing or\nformat mismatch", size=6.4, offset=(0.75, -0.1))
    arrow(ax, mid(ready, "r"), mid(coll, "l"), "health worker\nopens a case", size=6.6)
    arrow(ax, mid(coll, "b"), mid(val, "t"), "Diagnose pressed", size=6.6, offset=(0.75, -0.08))
    arrow(ax, mid(val, "b"), mid(rej, "t"), "no input / empty record", size=6.6, offset=(0.95, -0.08))
    ax.plot([10.7, 10.95, 10.95], [1.85, 1.85, 5.3], color=INK, lw=0.9)
    arrow(ax, (10.95, 5.3), (10.7, 5.3))
    label(ax, 10.95, 3.0, "edit\ninputs", 6.2)
    arrow(ax, mid(val, "l"), mid(run, "r"), ">= 1 input", size=6.6)
    arrow(ax, mid(run, "b"), mid(res, "t"), "no conflict", size=6.6, offset=(0.55, -0.08))
    arrow(ax, (4.15, 3.55), (3.2, 2.2), "conflict", size=6.6, offset=(-0.15, 0.0))
    ax.plot([6.6, 6.6, 11.2, 11.2], [1.4, 1.1, 1.1, 5.75], color=INK, lw=0.9, linestyle="--")
    arrow(ax, (11.2, 5.75), (10.7, 5.75), dashed=True)
    label(ax, 8.9, 1.1, "next patient", 6.4)
    arrow(ax, mid(conf, "r"), mid(res, "l"), "same output +\nwarning", size=6.2, offset=(0, 0.02))
    end_node(ax, 5.55, 0.55)
    arrow(ax, mid(res, "b"), (5.55, 0.72), "close app", size=6.4, offset=(0.5, -0.1))
    save(fig, "fig_state_session.png")


def state_model_lifecycle():
    fig, ax = canvas(11, 2.6)
    names = ["Initialised\n(random or\npre-trained)", "FP32 teacher\ntrained", "FP32 student\n(warm-up)", "Ternary QAT\n(ramp: FP32 to\n{-1, 0, +1})",
             "Frozen integer\npath", "Packaged\n(2-bit, FP16\nscales)", "Deployed\n(read only)"]
    bxs = []
    start_node(ax, 0.2, 1.55)
    for k, n in enumerate(names):
        bxs.append(box(ax, 0.45 + k * 1.5, 1.05, 1.25, 1.0, n, "model" if k < 4 else "output", size=6.6))
    arrow(ax, (0.33, 1.55), mid(bxs[0], "l"))
    labels = ["fit", "distil", "quantize", "freeze()", "export", "copy +\nreload check"]
    for b1, b2, l in zip(bxs, bxs[1:], labels):
        arrow(ax, mid(b1, "r"), mid(b2, "l"))
        ax.text((mid(b1, "r")[0] + mid(b2, "l")[0]) / 2, 2.2, l, ha="center", fontsize=6.2, style="italic", color=INK)
    ax.annotate("", xy=(mid(bxs[2], "b")[0], 1.05), xytext=(mid(bxs[3], "b")[0], 1.05),
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.9, linestyle="--", connectionstyle="arc3,rad=-0.45"))
    ax.text(mid(bxs[2], "b")[0] + 0.75, 0.25, "below target (NFR-03): INT8 side projections, repeat", ha="center",
            fontsize=6.4, style="italic", color=INK)
    save(fig, "fig_state_model.png")


def dfd_process(ax, x, y, w, h, num, text):
    box(ax, x, y, w, h, "", "model")
    ax.text(x + w / 2, y + h - 0.16, num, ha="center", va="center", fontsize=7, fontweight="bold", color=INK)
    ax.plot([x, x + w], [y + h - 0.3, y + h - 0.3], color=INK, lw=0.6)
    ax.text(x + w / 2, y + (h - 0.3) / 2, text, ha="center", va="center", fontsize=6.9, color=INK)
    return (x, y, w, h)


def dfd_store(ax, x, y, w, ident, text):
    h = 0.42
    ax.add_patch(matplotlib.patches.Rectangle((x, y), w, h, facecolor=FILLS["store"], edgecolor=INK, lw=0.9))
    ax.add_patch(matplotlib.patches.Rectangle((x, y), 0.42, h, facecolor="#ececec", edgecolor=INK, lw=0.9))
    ax.text(x + 0.21, y + h / 2, ident, ha="center", va="center", fontsize=6.8, fontweight="bold", color=INK)
    ax.text(x + 0.42 + (w - 0.42) / 2, y + h / 2, text, ha="center", va="center", fontsize=6.8, color=INK)
    return (x, y, w, h)


def dfd_inference():
    fig, ax = canvas(11, 5.6)
    hw = box(ax, 0.1, 3.9, 1.8, 0.8, "Health worker", "external", True, 7.6, rounded=False)
    stt = box(ax, 0.1, 2.5, 1.8, 0.8, "Stethoscope\n(WAV file)", "external", size=7.2, rounded=False)
    xr = box(ax, 0.1, 1.1, 1.8, 0.8, "Radiograph\n(PNG / JPEG)", "external", size=7.2, rounded=False)
    p1 = dfd_process(ax, 2.8, 2.2, 1.9, 1.5, "1.0", "Prepare inputs\nand quality\nfeatures")
    p2 = dfd_process(ax, 5.4, 2.2, 1.9, 1.5, "2.0", "Encode each\npresent input\n(ternary)")
    p3 = dfd_process(ax, 8.0, 2.2, 1.9, 1.5, "3.0", "Calibrate,\nweight and\nfuse; conflict")
    p4 = dfd_process(ax, 5.4, 4.4, 1.9, 1.0, "4.0", "Present result")
    dfd_store(ax, 5.0, 0.5, 2.7, "D1", "Model package (.pt)")
    arrow(ax, mid(hw, "r"), (2.8, 3.4), "triage record", size=6.4, offset=(-0.1, 0.0))
    arrow(ax, mid(stt, "r"), mid(p1, "l"), "waveform", size=6.4)
    arrow(ax, mid(xr, "r"), (2.8, 2.5), "pixels", size=6.4, offset=(0, -0.02))
    arrow(ax, mid(p1, "r"), mid(p2, "l"), "tensors", size=6.4)
    arrow(ax, mid(p2, "r"), mid(p3, "l"), "embeddings\nz_m (256-D)", size=6.4)
    ax.plot([3.75, 3.75, 8.45], [3.7, 4.05, 4.05], color=INK, lw=0.9)
    arrow(ax, (8.45, 4.05), (8.45, 3.7))
    label(ax, 4.6, 4.05, "availability mask, quality features", 6.2, "left")
    ax.plot([9.4, 9.4], [3.7, 4.9], color=INK, lw=0.9)
    arrow(ax, (9.4, 4.9), mid(p4, "r"))
    label(ax, 9.45, 5.15, "probabilities, weights,\nconflict warning", 6.2, "left")
    arrow(ax, mid(p4, "l"), (1.9, 4.45), "result, evidence table,\ndisclaimer", size=6.4, offset=(0, 0.05))
    arrow(ax, (6.0, 0.92), (6.0, 2.2), "encoder\nweights", size=6.2, offset=(-0.45, -0.25))
    arrow(ax, (7.4, 0.92), (8.6, 2.2), "fusion weights,\ntemperatures", size=6.2, offset=(0.55, -0.3))
    ax.text(5.5, 0.12, "Level-1 DFD of the inference system (Level 0 is the context diagram, SRS Figure 1). Nothing is written "
            "to disk during inference (NFR-08).", ha="center", fontsize=7.2, style="italic", color=INK)
    save(fig, "fig_dfd_inference.png")


def dfd_training():
    fig, ax = canvas(11, 5.0)
    src = box(ax, 0.1, 3.6, 1.9, 0.9, "Public datasets\n(ICBHI, KAUH, BRACETS,\nNIH, Kermany, TBX11K,\nNHAMCS)", "external", size=6.3, rounded=False)
    dev = box(ax, 0.1, 0.5, 1.9, 0.8, "Developer\n(config YAML)", "external", size=7, rounded=False)
    p5 = dfd_process(ax, 2.7, 3.3, 1.8, 1.3, "5.0", "Build cohorts,\nmap labels,\nsplit patients")
    p6 = dfd_process(ax, 5.0, 3.3, 1.8, 1.3, "6.0", "Train teachers\nand ternary\nstudents")
    p7 = dfd_process(ax, 7.3, 3.3, 1.8, 1.3, "7.0", "Evaluate and\nrun baselines")
    p8 = dfd_process(ax, 7.6, 0.9, 1.6, 1.3, "8.0", "Export and\nreload check")
    dfd_store(ax, 2.6, 2.2, 2.0, "D2", "Split files")
    dfd_store(ax, 5.75, 1.35, 1.6, "D3", "Checkpoints")
    dfd_store(ax, 9.45, 2.5, 1.5, "D4", "Reports")
    dfd_store(ax, 9.45, 0.4, 1.5, "D1", "Package")
    arrow(ax, mid(src, "r"), mid(p5, "l"), "records,\nlabels", size=6.3)
    arrow(ax, (3.6, 3.3), (3.6, 2.62), "patient ids", size=6.1, offset=(0.45, -0.12))
    arrow(ax, mid(p5, "r"), mid(p6, "l"), "tensors", size=6.3)
    arrow(ax, (4.6, 2.5), (5.1, 3.3), dashed=True)
    arrow(ax, (6.3, 3.3), (6.3, 1.77), "weights", size=6.1, offset=(0.35, 0))
    arrow(ax, mid(p6, "r"), mid(p7, "l"), "models", size=6.3)
    arrow(ax, (9.1, 3.95), (10.2, 2.92), "metrics,\nintervals", size=6.1, offset=(0.2, 0.1))
    arrow(ax, (7.35, 1.56), (7.6, 1.56), "final\nstudents", size=6.1, offset=(-0.05, -0.62))
    arrow(ax, (9.2, 1.0), (9.45, 0.61))
    label(ax, 9.75, 1.2, "2-bit file", 6.1)
    ax.plot([2.0, 5.45, 5.45], [0.9, 0.9, 3.3], color=INK, lw=0.9)
    arrow(ax, (5.45, 3.0), (5.45, 3.3))
    label(ax, 3.7, 0.9, "configuration, phase", 6.2)
    ax.text(5.5, 0.08, "Level-1 DFD of the training and evaluation system (Google Colab; stores D2 to D4 on Google Drive).",
            ha="center", fontsize=7.2, style="italic", color=INK)
    save(fig, "fig_dfd_training.png")


def process_model():
    fig, ax = canvas(11, 4.2)
    phases = [("M1", "Proposal, data\naccess, ontology"), ("M2", "Teachers,\nbaselines, ternary\nencoders"), ("M3", "MVS, SRS, SDS,\ntest plan"),
              ("M4", "Alignment,\nreliability, fusion"), ("M5", "Evaluation,\nbenchmark, app"), ("M6", "Industrial\nevaluation"), ("M7", "Final report,\nreproducibility")]
    for k, (m, t) in enumerate(phases):
        x = 0.2 + k * 1.55
        box(ax, x, 3.0, 1.4, 0.9, f"{m}\n{t}", "integration" if k < 3 else "process", size=6.5)
        if k:
            arrow(ax, (x - 0.15, 3.45), (x, 3.45))
    ax.text(2.55, 2.75, "Semester 7 (FYDP-I)", ha="center", fontsize=7, style="italic")
    ax.text(7.9, 2.75, "Semester 8 (FYDP-II)", ha="center", fontsize=7, style="italic")
    cy = 1.35
    cyc = ["Plan the\nincrement", "Implement\n+ unit tests", "Train on\nColab", "Evaluate\n(JSON report)", "Review,\nre-plan"]
    for k, t in enumerate(cyc):
        x = 1.0 + k * 1.9
        box(ax, x, cy - 0.4, 1.5, 0.8, t, "model", size=6.8)
        if k:
            arrow(ax, (x - 0.4, cy), (x, cy))
    ax.annotate("", xy=(1.75, cy - 0.42), xytext=(8.35, cy - 0.42),
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.9, connectionstyle="arc3,rad=-0.2"))
    ax.text(5.3, -0.3, "Every milestone is reached through repeated increments. Each member runs this cycle on their own branch; "
            "the increments meet at the branch interface contract.", ha="center", fontsize=7, style="italic")
    ax.text(5.3, 2.25, "Increment cycle, run per branch (audio, X-ray, text):", ha="center", fontsize=7.2,
            fontweight="bold", color=INK)
    save(fig, "fig_process_model.png")


if __name__ == "__main__":
    for fn in (context_diagram, use_case_diagram, architecture_diagram, training_workflow, sequence_diagram,
               class_diagram, data_model, deployment_diagram, test_levels, activity_diagnosis, activity_branch_training,
               state_diagram, state_model_lifecycle, dfd_inference, dfd_training, process_model):
        fn()
    print("figures written to", OUT)
