import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch

OUT = os.path.dirname(os.path.abspath(__file__))

plt.rcParams.update({
    "font.family": "Times New Roman",
    "mathtext.fontset": "stix",
    "font.size": 9,
})


def box(ax, x, y, w, h, title, lines=(), fs=8.6, title_fs=9.2, ls="-", lw=0.9, gap=3.0):
    ax.add_patch(Rectangle((x, y), w, h, fill=False, ec="black", lw=lw, ls=ls))
    cx = x + w / 2
    n = 1 + len(lines)
    total = (n - 1) * gap
    top = y + h / 2 + total / 2
    ax.text(cx, top, title, ha="center", va="center", fontsize=title_fs, fontweight="bold")
    for i, line in enumerate(lines, start=1):
        ax.text(cx, top - i * gap, line, ha="center", va="center", fontsize=fs)


def arrow(ax, x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=9,
                                 lw=0.9, color="black", shrinkA=0, shrinkB=0))


def figure_architecture():
    fig = plt.figure(figsize=(6.8, 7.6))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(-8, 100)
    ax.set_ylim(0, 121)
    ax.axis("off")

    cols = [(3, "Stethoscope audio", "raw waveform, 16 kHz"),
            (35, "Chest radiograph", "224 × 224, grayscale"),
            (67, "Clinical checklist", "vital signs and symptoms")]
    for x, t, s in cols:
        box(ax, x, 109, 30, 10, t, [s], gap=3.2)

    ax.add_patch(Rectangle((1, 64), 98, 37.5, fill=False, ec="black", lw=0.8, ls=(0, (4, 3))))
    ax.text(-5.2, 82.75, "MODALITY ENCODERS", rotation=90, ha="center", va="center",
            fontsize=8.6, fontweight="bold")
    ax.text(-2.2, 82.75, "ternary weights, 8-bit activations", rotation=90, ha="center",
            va="center", fontsize=8)

    enc = [
        (3, "Audio encoder", ["SincNet front end (80 filters)", "Ternary residual 1D CNN",
                              "Linear token projection", "Bidirectional state-space",
                              "model (4 blocks)", "Attentive statistical pooling"]),
        (35, "Image encoder", ["16 × 16 patch embedding", "Ternary vision transformer",
                               "(8 blocks, 192-D, 3 heads)", "CLS-token pooling",
                               "Linear projection to 256-D"]),
        (67, "Text encoder", ["Clinical tokenizer", "(32-token vocabulary)", "INT8 embedding table",
                              "Ternary transformer", "(6 layers, 256-D, 4 heads)",
                              "Masked mean pooling"]),
    ]
    for x, t, lines in enc:
        box(ax, x, 67, 30, 31, t, lines, gap=3.55)

    for cx in (18, 50, 82):
        arrow(ax, cx, 109, cx, 98)

    labels = [r"$z_a \in \mathbb{R}^{256}$", r"$z_i \in \mathbb{R}^{256}$", r"$z_t \in \mathbb{R}^{256}$"]
    for cx, lab in zip((18, 50, 82), labels):
        arrow(ax, cx, 67, cx, 54)
        ax.text(cx + 1.6, 61.2, lab, ha="left", va="center", fontsize=8.6)

    ax.add_patch(Rectangle((1, 15.5), 98, 41.5, fill=False, ec="black", lw=0.8, ls=(0, (4, 3))))
    ax.text(-5.2, 36.25, "MULTIMODAL INTEGRATION LAYER", rotation=90, ha="center", va="center",
            fontsize=8.6, fontweight="bold")
    ax.text(-2.2, 36.25, "INT8 / FP16 precision", rotation=90, ha="center", va="center",
            fontsize=8)

    box(ax, 8, 44, 84, 10, "Modality-specific projectors and shared semantic adapter",
        ["common 256-dimensional space; class prototypes used as a training objective"], gap=3.3)
    arrow(ax, 50, 44, 50, 40.5)
    box(ax, 8, 30.5, 84, 10, "Availability mask and reliability estimation",
        [r"$m \in \{0,1\}^3$; only modalities that are present receive a reliability score"], gap=3.3)
    arrow(ax, 50, 30.5, 50, 27)
    box(ax, 8, 17, 84, 10, "Reliability-weighted set fusion",
        ["fused embedding combined with calibrated unimodal predictions"], gap=3.3)

    arrow(ax, 50, 17, 50, 13)
    box(ax, 8, 1, 84, 12, "Prediction head",
        ["probabilities for normal, pneumonia, COPD and other respiratory abnormality",
         "confidence score, per-modality evidence and conflict warning"], gap=3.2)

    fig.savefig(os.path.join(OUT, "fig1_architecture.png"), dpi=300)
    plt.close(fig)


def figure_training():
    fig = plt.figure(figsize=(6.0, 5.9))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    steps = [
        ("Phase 1: Full-precision teachers and baselines",
         ["each encoder is trained in FP32 on its own dataset;",
          "baseline models are trained on the same patient-level splits"]),
        ("Phase 2: Ternary students by quantization-aware training",
         ["ternary weights with a straight-through estimator;",
          "soft targets and intermediate features distilled from the teacher"]),
        ("Phase 3: Shared semantic alignment",
         ["projectors, shared adapter, class prototypes and shared classifier",
          "trained with alternating single-modality batches"]),
        ("Phase 4: Calibration and reliability estimation",
         ["temperature scaling for each modality; reliability heads trained",
          "to predict whether each unimodal prediction is correct"]),
        ("Phase 5: Fusion training and final fine-tuning",
         ["modality dropout on class-consistent pseudo-sets, followed by",
          "a short quantization-aware fine-tuning of the complete model"]),
        ("Deployment package",
         ["ternary weights packed at 2 bits per weight, INT8/FP16 integration",
          "layer and offline application for a CPU-only laptop"]),
    ]
    h, gap = 12.6, 3.9
    y = 99 - h
    for i, (title, lines) in enumerate(steps):
        lw = 1.6 if i == len(steps) - 1 else 0.9
        box(ax, 8, y, 84, h, title, lines, gap=3.4, lw=lw)
        if i < len(steps) - 1:
            arrow(ax, 50, y, 50, y - gap)
        y -= h + gap

    fig.savefig(os.path.join(OUT, "fig2_training.png"), dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    figure_architecture()
    figure_training()
    print("figures written to", OUT)
