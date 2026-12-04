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
    a_pre = box(ax, 0.3, 4.25, 2.4, 1.0, "Resample 16 kHz, band\n100-2000 Hz, 5 s windows\n(max 4), quality features", "process")
    i_pre = box(ax, 4.3, 4.25, 2.4, 1.0, "Grey scale, CLAHE,\nletterbox 224 x 224,\nquality features", "process")
    t_pre = box(ax, 8.3, 4.25, 2.4, 1.0, "Clean values, strip\ndiagnosis words,\n<= 16 tokens (50-token vocab)", "process")
    a_enc = box(ax, 0.3, 2.85, 2.4, 1.05, "Audio encoder\nSincNet + ternary 1D CNN\n+ 4 state-space blocks", "model")
    i_enc = box(ax, 4.3, 2.85, 2.4, 1.05, "Radiograph encoder\nternary ViT\n(8 blocks, 192-D)", "model")
    t_enc = box(ax, 8.3, 2.85, 2.4, 1.05, "Text encoder\nternary transformer\n(6 layers, 256-D)", "model")
    integ = box(ax, 1.2, 1.25, 8.6, 1.2, "Integration layer: projectors + shared adapter (256-D space), temperature scaling,\n"
                "reliability heads (embedding, entropy, quality), availability mask,\n"
                "reliability-weighted set fusion, conflict detection", "integration")
    out = box(ax, 3.2, 0.05, 4.6, 0.8, "Result: 4-class probabilities, confidence, branch evidence,\nfusion weights, conflict warning", "output")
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


if __name__ == "__main__":
    for fn in (context_diagram, use_case_diagram, architecture_diagram, training_workflow, sequence_diagram,
               class_diagram, data_model, deployment_diagram, test_levels):
        fn()
    print("figures written to", OUT)
