"""Pipeline diagrams and result charts, drawn from pipelines.py so every number matches the reports.

Run: python pipeline_figures.py   -> writes pipe_*.png into ../figures/
"""

from __future__ import annotations

import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Circle  # noqa: E402

from figures import OUT  # noqa: E402
import pipelines as P  # noqa: E402

INK = "#1f2a36"
MUTED = "#5b6573"
GRID = "#e3e6ea"
NEUTRAL = "#b9c0c8"
STAGE_FILL = {"Input": "#eef2f7", "Preprocessing": "#f5f5f2", "Model": "#eef5ef", "Decision": "#f4eff7"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": NEUTRAL,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})


def _save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", facecolor="white", dpi=200)
    plt.close(fig)


def _rbox(ax, x, y, w, h, face, edge=INK, lw=1.0, r=0.06, dashed=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.0,rounding_size={r}", facecolor=face,
                                edgecolor=edge, linewidth=lw, linestyle="--" if dashed else "-"))


def _arrow(ax, a, b, colour=INK, lw=1.0, style="-|>"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=10, linewidth=lw, color=colour,
                                 shrinkA=0, shrinkB=0))


def _wrap(text, width):
    return "\n".join(textwrap.wrap(text, width))


# ------------------------------------------------------------------------------------------- inference sequence
def inference_sequence(pipe: dict) -> str:
    """Vertical, numbered sequence of every inference step, grouped into stage bands, with the tensor out of each."""
    steps = pipe["inference"]
    colour, tint = pipe["colour"], pipe["tint"]
    row = 0.72
    W, H = 10.0, 1.15 + row * len(steps)
    fig, ax = plt.subplots(figsize=(W, H))
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    top = H - 0.75
    ax.text(0.05, H - 0.28, f"{pipe['title']} - inference, step by step", fontsize=12.5, fontweight="bold",
            color=INK, va="center")
    ax.text(W - 0.05, H - 0.28, f"owner: {pipe['owner']}", fontsize=8.5, color=MUTED, va="center", ha="right")

    # stage bands
    groups: list[tuple[str, int, int]] = []
    for i, s in enumerate(steps):
        if groups and groups[-1][0] == s["group"]:
            groups[-1] = (s["group"], groups[-1][1], i)
        else:
            groups.append((s["group"], i, i))
    for name, a, b in groups:
        y0 = top - (b + 1) * row + 0.04
        hgt = (b - a + 1) * row - 0.08
        _rbox(ax, 0.05, y0, W - 0.1, hgt, STAGE_FILL[name], edge="none", r=0.08)
        ax.text(0.32, y0 + hgt / 2, name.upper(), rotation=90, ha="center", va="center", fontsize=7.5,
                fontweight="bold", color=MUTED)

    bx, bw = 1.15, 5.15
    for i, s in enumerate(steps):
        yc = top - i * row - row / 2
        ax.add_patch(Circle((0.82, yc), 0.19, facecolor=colour, edgecolor="none"))
        ax.text(0.82, yc, str(s["n"]), ha="center", va="center", fontsize=8.5, color="white", fontweight="bold")
        _rbox(ax, bx, yc - 0.25, bw, 0.5, "white", edge=colour, lw=1.1)
        ax.text(bx + 0.14, yc + 0.08, s["name"], fontsize=9, fontweight="bold", color=INK, va="center")
        sub = s["detail"][0] if s["detail"] else s["why"]
        sub = sub if len(sub) <= 78 else sub[:75].rsplit(" ", 1)[0] + " ..."
        ax.text(bx + 0.14, yc - 0.12, sub, fontsize=6.8, color=MUTED, va="center")
        # output tensor
        _rbox(ax, 6.65, yc - 0.19, 3.2, 0.38, tint, edge="none", r=0.05)
        ax.text(6.75, yc, s["out"], fontsize=7.3,
                family="DejaVu Sans Mono", color=INK, va="center")
        _arrow(ax, (bx + bw, yc), (6.62, yc), colour=NEUTRAL, lw=0.8)
        if i < len(steps) - 1:
            _arrow(ax, (bx + bw / 2, yc - 0.25), (bx + bw / 2, yc - row + 0.25), colour=colour, lw=1.1)
    ax.text(6.75, top + 0.12, "output of the step", fontsize=7.5, color=MUTED, fontweight="bold")
    name = f"pipe_{pipe['key']}_inference.png"
    _save(fig, name)
    return name


# ------------------------------------------------------------------------------------------- training flow
def training_flow(pipe: dict) -> str:
    steps = pipe["training"]
    per_row = 4
    rows = (len(steps) + per_row - 1) // per_row
    bw, bh, gx, gy = 2.7, 1.45, 0.42, 0.55
    W = per_row * bw + (per_row - 1) * gx + 0.2
    H = rows * bh + (rows - 1) * gy + 0.7
    fig, ax = plt.subplots(figsize=(W, H))
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    ax.text(0.1, H - 0.22, f"{pipe['title']} - how the model was built", fontsize=12, fontweight="bold", color=INK)
    pos = []
    for i, s in enumerate(steps):
        r, c = divmod(i, per_row)
        if r % 2:
            c = per_row - 1 - c  # snake so arrows stay short
        x = 0.1 + c * (bw + gx)
        y = H - 0.55 - (r + 1) * bh - r * gy
        pos.append((x, y))
        _rbox(ax, x, y, bw, bh, pipe["tint"], edge=pipe["colour"], lw=1.1)
        ax.add_patch(Circle((x + 0.2, y + bh - 0.2), 0.13, facecolor=pipe["colour"], edgecolor="none"))
        ax.text(x + 0.2, y + bh - 0.2, str(s["n"]), ha="center", va="center", color="white", fontsize=7.5,
                fontweight="bold")
        ax.text(x + 0.4, y + bh - 0.2, _wrap(s["name"], 24), fontsize=7.6, fontweight="bold", color=INK, va="center")
        what = s["what"] if len(s["what"]) <= 110 else s["what"][:107].rsplit(" ", 1)[0] + " ..."
        ax.text(x + 0.12, y + bh - 0.42, _wrap(what, 41), fontsize=6.0, color=MUTED, va="top", linespacing=1.25)
        ax.add_patch(FancyBboxPatch((x + 0.08, y + 0.07), bw - 0.16, 0.42, boxstyle="round,pad=0,rounding_size=0.04",
                                    facecolor="white", edgecolor="none"))
        ax.text(x + 0.14, y + 0.28, _wrap(s["out"], 34), fontsize=6.6, color=INK, va="center", linespacing=1.2,
                fontweight="bold")
    for i in range(len(pos) - 1):
        (x0, y0), (x1, y1) = pos[i], pos[i + 1]
        if abs(y0 - y1) < 1e-6:
            a = (x0 + bw, y0 + bh / 2) if x1 > x0 else (x0, y0 + bh / 2)
            b = (x1, y1 + bh / 2) if x1 > x0 else (x1 + bw, y1 + bh / 2)
        else:
            a, b = (x0 + bw / 2, y0), (x1 + bw / 2, y1 + bh)
        _arrow(ax, a, b, colour=pipe["colour"], lw=1.2)
    name = f"pipe_{pipe['key']}_training.png"
    _save(fig, name)
    return name


# ------------------------------------------------------------------------------------------- charts
def _hbars(ax, labels, values, highlight, colour, fmt, title, xmax=None):
    y = list(range(len(labels)))[::-1]
    cols = [colour if i == highlight else NEUTRAL for i in range(len(labels))]
    ax.barh(y, values, color=cols, height=0.62, edgecolor="white", linewidth=2)
    for yi, v in zip(y, values):
        ax.text(v, yi, " " + fmt(v), va="center", fontsize=7.8, color=INK)
    ax.set_yticks(y, labels, fontsize=7.8, color=INK)
    ax.set_title(title, fontsize=9.5, color=INK, loc="left", fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    ax.xaxis.grid(True, color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)
    if xmax:
        ax.set_xlim(0, xmax)


def audio_results() -> str:
    rows = P.AUDIO["results"]
    labels = [r[0] for r in rows]
    hi = len(rows) - 1
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), sharey=True, gridspec_kw={"width_ratios": [1, 1, 1]})
    _hbars(axes[0], labels, [r[1] for r in rows], hi, P.AUDIO["colour"], lambda v: f"{v:.2f} %",
           "Accuracy (190 patients, 5-fold)", 100)
    _hbars(axes[1], labels, [r[2] for r in rows], hi, P.AUDIO["colour"], lambda v: f"{v:.3f}", "Macro-F1", 0.85)
    _hbars(axes[2], labels, [r[3] for r in rows], hi, P.AUDIO["colour"], lambda v: f"{v:.3f}", "AUROC", 1.0)
    fig.suptitle("Audio branch: every model on the same 190 patients (out-of-fold, patient level)", x=0.01,
                 ha="left", fontsize=11, fontweight="bold", color=INK, y=1.03)
    fig.tight_layout()
    _save(fig, "pipe_audio_results.png")
    return "pipe_audio_results.png"


def audio_size() -> str:
    rows = [r for r in P.AUDIO["results"] if r[4]]
    fig, ax = plt.subplots(figsize=(8, 2.6))
    _hbars(ax, [r[0] for r in rows], [r[4] for r in rows], len(rows) - 1, P.AUDIO["colour"],
           lambda v: f"{v:g} MB", "Model size on disk (log scale)")
    ax.set_xscale("log")
    ax.set_xlim(0.2, 400)
    ax.set_xlabel("MB", fontsize=8)
    fig.tight_layout()
    _save(fig, "pipe_audio_size.png")
    return "pipe_audio_size.png"


def text_results() -> str:
    rows = P.TEXT["results"]
    labels = [r[0] for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(10, 2.5), sharey=True)
    _hbars(axes[0], labels, [r[2] for r in rows], 1, P.TEXT["colour"], lambda v: f"{v:.3f}",
           "Macro-F1 (test, 1,416 visits)", 0.6)
    _hbars(axes[1], labels, [r[3] for r in rows], 1, P.TEXT["colour"], lambda v: f"{v:.3f}", "AUROC", 1.0)
    fig.tight_layout()
    _save(fig, "pipe_text_results.png")
    return "pipe_text_results.png"


def selective_chart() -> str:
    """Accuracy against the share of patients answered; the rest are referred."""
    audio = [(100, 77.37, "all"), (80, 82.89, "cut-off 0.60"), (71, 86.67, "cut-off 0.65")]
    text = [(100, 50.9, "all"), (82, 55.3, "cut-off 0.4155"), (62, 60.4, ""), (52, 63.9, ""), (40, 67.8, "")]
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    for data, colour, name in ((audio, P.AUDIO["colour"], "Audio (190 patients; cut-offs read on test)"),
                               (text, P.TEXT["colour"], "Text (1,416 visits; cut-off chosen on validation)")):
        xs, ys = [d[0] for d in data], [d[1] for d in data]
        ax.plot(xs, ys, color=colour, linewidth=2, marker="o", markersize=7, markeredgecolor="white",
                markeredgewidth=1.5, label=name)
        for x, yv, lab in data:
            if lab:
                ax.annotate(f"{lab}\n{yv:.1f} %", (x, yv), textcoords="offset points", xytext=(6, 6), fontsize=7,
                            color=INK)
    ax.set_xlim(105, 35)
    ax.set_ylim(40, 95)
    ax.set_xlabel("Patients answered by the model (%), the rest referred", fontsize=8.5)
    ax.set_ylabel("Accuracy on the answered (%)", fontsize=8.5)
    ax.grid(True, color=GRID, linewidth=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=7.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=2)
    ax.set_title("Selective prediction: refer the least confident, answer the rest", fontsize=10, loc="left",
                 fontweight="bold", color=INK)
    fig.tight_layout()
    _save(fig, "pipe_selective.png")
    return "pipe_selective.png"


def image_thresholds() -> str:
    """Per-class test sensitivity of Hassaan's 16 Dec four-class teacher and student (results_s0/comparison.json)."""
    import json
    cmp_ = json.loads((Path(__file__).resolve().parents[3] / "Malik_Hassaan" / "image_pipeline" / "results_s0" /
                       "comparison.json").read_text(encoding="utf-8"))
    classes = ["Healthy", "COPD", "Pneumonia", "Others"]
    t = [cmp_["teacher"]["overall"]["per_class"][str(k)]["sensitivity"] * 100 for k in range(4)]
    st = [cmp_["student"]["overall"]["per_class"][str(k)]["sensitivity"] * 100 for k in range(4)]
    n = [cmp_["student"]["overall"]["per_class"][str(k)]["support"] for k in range(4)]
    fig, ax = plt.subplots(figsize=(6.5, 3.0))
    ys = [3, 2, 1, 0]
    ax.barh([y + 0.19 for y in ys], t, height=0.36, color=NEUTRAL, edgecolor="white", linewidth=2, label="FP32 teacher")
    ax.barh([y - 0.19 for y in ys], st, height=0.36, color=P.IMAGE["colour"], edgecolor="white", linewidth=2,
            label="Ternary student (in the engine)")
    for y, a, b in zip(ys, t, st):
        ax.text(a + 1, y + 0.19, f"{a:.1f} %", va="center", fontsize=7.5, color=INK)
        ax.text(b + 1, y - 0.19, f"{b:.1f} %", va="center", fontsize=7.5, color=INK)
    ax.set_yticks(ys, [f"{c}  (n = {k:,})" for c, k in zip(classes, n)], fontsize=8.5, color=INK)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Sensitivity on the test split (26,650 images, one seed)", fontsize=8.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=7.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=2)
    ax.set_title("X-ray: four learned classes, decision = most probable class", fontsize=10, loc="left",
                 fontweight="bold", color=INK)
    fig.tight_layout()
    _save(fig, "pipe_image_thresholds.png")
    return "pipe_image_thresholds.png"


def parameter_split() -> str:
    """Share of parameters stored as ternary weights in each trained branch."""
    data = [("Audio (Mamba)", P.AUDIO["params"]["ternary_pct"], P.AUDIO["colour"]),
            ("X-ray (ViT)", P.IMAGE["params"]["ternary_pct"], P.IMAGE["colour"]),
            ("Text (Transformer)", P.TEXT["params"]["ternary_pct"], P.TEXT["colour"])]
    fig, ax = plt.subplots(figsize=(7, 1.9))
    for i, (name, pct, c) in enumerate(data[::-1]):
        ax.barh(i, pct, color=c, height=0.55, edgecolor="white", linewidth=2)
        ax.barh(i, 100 - pct, left=pct, color=NEUTRAL, height=0.55, edgecolor="white", linewidth=2)
        ax.text(pct / 2, i, f"{pct:.1f} % ternary", ha="center", va="center", color="white", fontsize=8,
                fontweight="bold")
    ax.set_yticks(range(3), [d[0] for d in data[::-1]], fontsize=8.5, color=INK)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of parameters (grey: not ternary, 16-bit or higher - stems, norms, embeddings, classifiers)", fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    _save(fig, "pipe_param_split.png")
    return "pipe_param_split.png"


# ------------------------------------------------------------------------------------------- system overview
def system_overview() -> str:
    W, H = 12, 5.6
    fig, ax = plt.subplots(figsize=(W, H))
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    lanes = [(P.AUDIO, "Stethoscope WAV", ["4 kHz, band-pass", "5 s chunks -> log-mel 64x157",
                                           "Ternary Mamba x4", "3 classes + gate 0.60"], "trained: 0.438 MB"),
             (P.IMAGE, "Chest X-ray PNG/JPEG", ["quality flags, CLAHE", "224x224, 196 patches",
                                               "Ternary ViT x8", "4 classes, most probable"], "trained: 1.25 MB, in engine"),
             (P.TEXT, "Triage record", ["clean values, complaints", "<=16 tokens of 50",
                                        "Ternary Transformer x6", "4 classes + referral 0.4155"], "trained: in engine")]
    for i, (pipe, src, steps, status) in enumerate(lanes):
        y = H - 1.0 - i * 1.6
        _rbox(ax, 0.1, y - 0.55, 7.55, 1.3, pipe["tint"], edge="none", r=0.1)
        ax.text(0.25, y + 0.55, f"{pipe['title']}  ({pipe['owner']})", fontsize=8.5, fontweight="bold",
                color=pipe["colour"])
        _rbox(ax, 0.25, y - 0.38, 1.3, 0.72, "white", edge=pipe["colour"])
        ax.text(0.9, y - 0.02, _wrap(src, 13), ha="center", va="center", fontsize=7.5, color=INK)
        x = 1.75
        for j, st in enumerate(steps):
            _rbox(ax, x, y - 0.38, 1.33, 0.72, "white", edge=pipe["colour"])
            ax.text(x + 0.665, y - 0.02, _wrap(st, 16), ha="center", va="center", fontsize=6.9, color=INK)
            _arrow(ax, (x - 0.2, y - 0.02), (x, y - 0.02), colour=pipe["colour"])
            x += 1.48
        ax.text(7.6, y - 0.5, status, ha="right", fontsize=6.6, color=MUTED, style="italic")
        _arrow(ax, (7.65, y - 0.02), (8.35, 2.75), colour=pipe["colour"], lw=1.2)
        ax.text(7.75, y + 0.14, "z (256)", fontsize=6.8, color=pipe["colour"])
    _rbox(ax, 8.35, 1.25, 1.75, 3.0, "#f6efe2", edge=INK)
    ax.text(9.225, 3.95, "Integration engine", ha="center", fontsize=8.5, fontweight="bold", color=INK)
    ax.text(9.225, 2.65, "quality checks\nshared space\nreliability weights\nfusion\nconflict check",
            ha="center", va="center", fontsize=7.3, color=INK, linespacing=1.6)
    ax.text(9.225, 1.4, "(Ahmed Ibrahim)", ha="center", fontsize=6.8, color=MUTED)
    _arrow(ax, (10.1, 2.75), (10.45, 2.75))
    _rbox(ax, 10.45, 1.6, 1.45, 2.3, "#efe9f4", edge=INK)
    ax.text(11.175, 2.75, "Diagnosis\nprobabilities\nper-input view\ninput quality\nANSWER or\nREFER + reasons",
            ha="center", va="center", fontsize=7.1, color=INK, linespacing=1.45)
    ax.text(0.1, 0.15, "Any subset of the three inputs is accepted; a missing input is left out, never filled with "
            "zeros. Branch numbers are the owners' own runs (see each section).", fontsize=7.3, color=MUTED)
    _save(fig, "pipe_system_overview.png")
    return "pipe_system_overview.png"


def engine_runtime() -> str:
    """Seven run-time steps of the integration engine, on two rows (4 + 3) so the text stays readable."""
    steps = P.ENGINE_STEPS
    W, H = 12, 6.5
    fig, ax = plt.subplots(figsize=(W, H))
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    gap, bh = 0.35, 2.45
    bw = (W - 0.2 - gap * 3) / 4
    rows_y = [H - 0.55 - bh, H - 0.55 - 2 * bh - 0.55]
    pos = []
    for i, s in enumerate(steps):
        r, c = divmod(i, 4)
        x, y = 0.1 + c * (bw + gap), rows_y[r]
        pos.append((x, y))
        _rbox(ax, x, y, bw, bh, "#f6efe2", edge="#8A6A2F")
        ax.add_patch(Circle((x + 0.28, y + bh - 0.3), 0.18, facecolor="#8A6A2F", edgecolor="none"))
        ax.text(x + 0.28, y + bh - 0.3, str(s["n"]), ha="center", va="center", color="white", fontsize=10,
                fontweight="bold")
        ax.text(x + 0.56, y + bh - 0.3, _wrap(s["name"], 22), fontsize=9.5, fontweight="bold", va="center", color=INK)
        ax.text(x + 0.14, y + bh - 0.65, _wrap(s["what"], 33), fontsize=7.6, va="top", color=INK, linespacing=1.35)
        ax.text(x + 0.14, y + 0.12, s["src"].replace(P.ENGINE, "").replace(": ", ":\n  "), fontsize=6.4, va="bottom", color="#5b5b5b",
                family="monospace")
    for i in range(len(steps) - 1):
        (x0, y0), (x1, y1) = pos[i], pos[i + 1]
        if y0 == y1:
            _arrow(ax, (x0 + bw, y0 + bh / 2), (x1, y1 + bh / 2))
    # row break: from the bottom of step 4 back to the top of step 5
    x4, y4 = pos[3]
    x5, y5 = pos[4]
    mid = y5 + bh + 0.27
    ax.plot([x4 + bw / 2, x4 + bw / 2, x5 + bw / 2], [y4, mid, mid], color=INK, lw=1.2)
    _arrow(ax, (x5 + bw / 2, mid), (x5 + bw / 2, y5 + bh))
    xn, yn = 0.1 + 3 * (bw + gap), rows_y[1]
    _rbox(ax, xn, yn, bw, bh, "white", edge="#8A6A2F")
    ax.text(xn + 0.14, yn + bh - 0.25, "Referral rule (step 7)", fontsize=9.5, fontweight="bold", va="top",
            color=INK)
    ax.text(xn + 0.14, yn + bh - 0.62, _wrap("Refer for clinical review when any input is poor, when the top fused "
            "probability is below the threshold (0.4155, chosen for 80 % coverage on the text validation split), or "
            "when two confident branches disagree. Every reason is listed.", 33), fontsize=7.6, va="top", color=INK,
            linespacing=1.35)
    ax.text(0.1, H - 0.22, "Integration engine at run time", fontsize=12, fontweight="bold", color=INK)
    ax.text(W - 0.1, H - 0.22, "code: Ahmed_Ibrahim/implementation/ternary_diagnostic/", fontsize=7.5, ha="right",
            color="#5b5b5b", family="monospace")
    _save(fig, "pipe_engine_runtime.png")
    return "pipe_engine_runtime.png"


def audio_mamba_block() -> str:
    """Inside one ternary Mamba block (Furqan's ternary_mamba_model.py)."""
    W, H = 14.0, 4.1
    fig, ax = plt.subplots(figsize=(W, H))
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    c, t = P.AUDIO["colour"], P.AUDIO["tint"]
    bw = 1.25
    items = [(0.1, 1.5, "x [79, 192]", "white"), (1.5, 1.5, "LayerNorm", "white"),
             (2.9, 1.5, "in_proj\nBitLinear\n192 -> 2x384", t), (4.6, 2.35, "x branch:\ndepthwise\nconv k4 + SiLU", "white"),
             (6.2, 2.35, "x_proj\nBitLinear\n-> dt, B, C", t),
             (7.8, 2.35, "dt_proj\nBitLinear 12->384\n+ softplus\n-> delta", t),
             (9.4, 2.35, "selective\nscan\nstate 16", "white"),
             (4.6, 0.55, "z branch:\nSiLU(z) gate", "white"), (11.05, 1.5, "y * SiLU(z)\nout_proj\nBitLinear\n384 -> 192", t),
             (12.65, 1.5, "+ residual\n[79, 192]", "white")]
    boxes = []
    for x, y, txt, face in items:
        _rbox(ax, x, y, bw, 0.85, face, edge=c)
        ax.text(x + bw / 2, y + 0.425, txt, ha="center", va="center", fontsize=6.8, color=INK)
        boxes.append((x, y))
    seq = [(0, 1), (1, 2), (3, 4), (4, 5), (5, 6), (8, 9)]
    for a, b in seq:
        (x0, y0), (x1, y1) = boxes[a], boxes[b]
        _arrow(ax, (x0 + bw, y0 + 0.425), (x1, y1 + 0.425), colour=c)
    ax.plot([6.82, 6.82, 10.02], [3.2, 3.33, 3.33], color=c, linewidth=1.0)   # B and C go straight to the scan
    _arrow(ax, (10.02, 3.33), (10.02, 3.2), colour=c)
    ax.text(8.42, 3.37, "B, C", ha="center", fontsize=6.5, color=MUTED)
    _arrow(ax, (4.15, 2.2), (4.6, 2.75), colour=c)
    _arrow(ax, (4.15, 1.65), (4.6, 1.0), colour=c)
    _arrow(ax, (10.65, 2.75), (11.05, 2.2), colour=c)
    _arrow(ax, (5.85, 0.97), (11.05, 1.7), colour=c)
    ax.plot([0.72, 0.72, 13.27], [1.5, 0.3, 0.3], color=NEUTRAL, linewidth=1.0)
    _arrow(ax, (13.27, 0.3), (13.27, 1.5), colour=NEUTRAL)
    ax.text(3.0, 0.36, "residual (skip) connection", fontsize=6.8, color=MUTED)
    ax.text(7.0, 3.85, "Ternary Mamba block (x4; blocks 2 and 4 read the sequence reversed)", ha="center",
            fontsize=10, fontweight="bold", color=INK)
    ax.text(7.0, 3.6, "h_t = exp(delta_t A) h_(t-1) + delta_t B_t u_t      y_t = C_t h_t + D u_t      "
            "(shaded: ternary weights, 8-bit activations)", ha="center", fontsize=7.5, color=MUTED,
            family="DejaVu Sans Mono")
    _save(fig, "pipe_audio_mamba_block.png")
    return "pipe_audio_mamba_block.png"


def tensor_strip(pipe: dict, stages: list[tuple[str, str]], name: str) -> str:
    """Horizontal strip of tensor shapes from input to embedding."""
    W, H = 12, 1.5
    fig, ax = plt.subplots(figsize=(W, H))
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    bw = (W - 0.2 - 0.3 * (len(stages) - 1)) / len(stages)
    for i, (shape, lab) in enumerate(stages):
        x = 0.1 + i * (bw + 0.3)
        _rbox(ax, x, 0.35, bw, 0.8, pipe["tint"], edge=pipe["colour"])
        ax.text(x + bw / 2, 0.88, shape, ha="center", va="center", fontsize=7.6, family="DejaVu Sans Mono",
                color=INK, fontweight="bold")
        ax.text(x + bw / 2, 0.56, lab, ha="center", va="center", fontsize=6.8, color=MUTED)
        if i < len(stages) - 1:
            _arrow(ax, (x + bw, 0.75), (x + bw + 0.3, 0.75), colour=pipe["colour"])
    ax.text(0.1, 1.35, f"{pipe['title']}: tensor shapes through the pipeline", fontsize=9.5, fontweight="bold",
            color=INK)
    _save(fig, name)
    return name


def edge_budget() -> str:
    """Edge footprint of the members' branch pipelines on one team laptop (TC-P05), from the measurement file."""
    from spec import EDGE, EDGE_DEVICE

    b = EDGE["branches"]
    keys = ["audio", "image", "text"]
    names = {"audio": "Lung sound", "image": "Chest X-ray", "text": "Triage record"}
    col = {"audio": P.AUDIO["colour"], "image": P.IMAGE["colour"], "text": P.TEXT["colour"]}
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.4), gridspec_kw={"width_ratios": [1.25, 1.2, 1.0], "wspace": 0.38})
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(NEUTRAL)
        ax.tick_params(colors=MUTED, labelsize=8.5)
        ax.yaxis.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)

    # (a) size: FP32 against 1.58-bit, per branch
    ax = axes[0]
    w = 0.36
    for i, k in enumerate(keys):
        fp32 = b[k]["fp32_mb"]
        packed = b[k]["measured_packed_file_mb"] or b[k]["packed_2bit_mb"]
        ax.bar(i - w / 2 - 0.02, fp32, w, color=NEUTRAL, edgecolor="white", lw=0)
        ax.bar(i + w / 2 + 0.02, packed, w, color=col[k], edgecolor="white", lw=0)
        ax.text(i - w / 2 - 0.02, fp32 + 0.3, f"{fp32:.1f}", ha="center", fontsize=8.5, color=INK)
        star = "" if b[k]["measured_packed_file_mb"] else "*"
        ax.text(i + w / 2 + 0.02, packed + 0.3, f"{packed:.2f}{star}", ha="center", fontsize=8.5, color=INK,
                fontweight="bold")
        ax.text(i, -2.2, f"{fp32 / packed:.0f}x smaller", ha="center", fontsize=8, color=MUTED)
    ax.set_xticks(range(3), [names[k] for k in keys], fontsize=8.5, color=INK)
    ax.set_ylabel("MB on disk", color=MUTED, fontsize=9)
    ax.set_ylim(0, 17)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=NEUTRAL), plt.Rectangle((0, 0), 1, 1, color=INK)],
              labels=["FP32", "1.58-bit (in the branch colour)"], frameon=False, fontsize=8, ncol=2,
              loc="lower left", bbox_to_anchor=(0.0, 1.0), borderaxespad=0.2, handlelength=1.2)
    ax.set_title("Model size", loc="left", fontsize=11, fontweight="bold", color=INK, pad=22)

    # (b) latency: each branch end to end, then one patient (all three, stacked) against the 500 ms target
    ax = axes[1]
    e2e = {k: b[k]["latency_end_to_end_ms"]["median_ms"] for k in keys}
    for i, k in enumerate(keys):
        ax.bar(i, e2e[k], 0.6, color=col[k])
        ax.text(i, e2e[k] + 12, f"{e2e[k]:.0f}", ha="center", fontsize=8.5, color=INK, fontweight="bold")
    bottom = 0
    for k in keys:
        ax.bar(3.3, e2e[k], 0.7, bottom=bottom, color=col[k], edgecolor="white", lw=1.5)
        bottom += e2e[k]
    total = EDGE["system"]["sequential_end_to_end_median_ms"]
    lo, hi = min(EDGE["system"]["session_values_ms"]), max(EDGE["system"]["session_values_ms"])
    ax.text(3.3, bottom + 12, f"{total:.0f}\n({lo:.0f}-{hi:.0f})", ha="center", fontsize=8.5, color=INK,
            fontweight="bold")
    ax.axhline(500, color="#c0392b", lw=1.2, ls="--")
    ax.text(-0.35, 507, "NFR-02 target 500 ms", ha="left", va="bottom", fontsize=8, color="#c0392b")
    ax.set_xticks([0, 1, 2, 3.3], ["Lung\nsound", "Chest\nX-ray", "Triage\nrecord", "One patient\n(all three)"],
                  fontsize=8, color=INK)
    ax.set_xlim(-0.5, 3.8)
    ax.set_ylim(0, 560)
    ax.set_ylabel("milliseconds, median end to end", color=MUTED, fontsize=9)
    ax.set_title("Latency on the laptop CPU", loc="left", fontsize=11, fontweight="bold", color=INK, pad=22)

    # (c) memory: peak of a process running one branch = runtime (grey) + that branch (colour)
    ax = axes[2]
    base = EDGE["runtime_baseline_mb"]
    for i, k in enumerate(keys):
        inc = b[k]["process_peak_mb"] - base
        ax.bar(i, base, 0.6, color=NEUTRAL)
        ax.bar(i, inc, 0.6, bottom=base, color=col[k], edgecolor="white", lw=1.5)
        ax.text(i, base + inc + 8, f"{b[k]['process_peak_mb']:.0f}", ha="center", fontsize=8.5, color=INK,
                fontweight="bold")
        ax.text(i, base / 2, f"{base:.0f}", ha="center", va="center", fontsize=8, color=INK)
    ax.set_xticks(range(3), ["Lung\nsound", "Chest\nX-ray", "Triage\nrecord"], fontsize=8, color=INK)
    ax.set_ylim(0, 400)
    ax.set_ylabel("MB, peak working set of the process", color=MUTED, fontsize=9)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=NEUTRAL), plt.Rectangle((0, 0), 1, 1, color=INK)],
              labels=["Python + PyTorch", "model + data"], frameon=False, fontsize=8, ncol=2, loc="lower left",
              bbox_to_anchor=(0.0, 1.0), borderaxespad=0.2, handlelength=1.2)
    ax.set_title("Peak memory (target < 2 GB)", loc="left", fontsize=11, fontweight="bold", color=INK, pad=22)

    m = EDGE["method"]
    fig.text(0.01, -0.07, f"Measured {EDGE['date'][:10]} on a team laptop: {EDGE_DEVICE}. Each member's own "
             f"preprocessing and model in deployment form; lung sound = a 20 s recording (4 chunks), X-ray = a "
             f"1024 x 1024 PNG. Median of {m['sessions']} sessions x {m['runs_per_session']} runs; brackets: range "
             "over sessions. FP32 size = parameters x 4 bytes. * X-ray: no packed file exported yet; size computed by the packing rule (2-bit ternary, "
             "FP16 rest).", fontsize=7.5, color=MUTED, wrap=True)
    _save(fig, "pipe_edge_budget.png")
    return "pipe_edge_budget.png"


def build_all() -> list[str]:
    made = [edge_budget()]
    for pipe in P.PIPELINES:
        made.append(inference_sequence(pipe))
        made.append(training_flow(pipe))
    made += [audio_results(), audio_size(), text_results(), selective_chart(), image_thresholds(), parameter_split(),
             system_overview(), engine_runtime(), audio_mamba_block()]
    made.append(tensor_strip(P.AUDIO, [("[S] any rate", "WAV"), ("[20000] x N", "4 kHz, 5 s chunks"),
                                       ("[64, 157]", "log-mel"), ("[79, 192]", "after stem"),
                                       ("[79, 192]", "4 Mamba blocks"), ("[192]", "masked pool"),
                                       ("[256]", "embedding"), ("[3]", "logits")], "pipe_audio_shapes.png"))
    made.append(tensor_strip(P.IMAGE, [("[H, W] uint8", "PNG / JPEG"), ("[H, W]", "CLAHE"),
                                       ("[1, 224, 224]", "resize, [-1, 1]"), ("[197, 192]", "196 patches + CLS"),
                                       ("[197, 192]", "8 ViT blocks"), ("[256]", "CLS -> z_img"),
                                       ("[4]", "probabilities")], "pipe_image_shapes.png"))
    made.append(tensor_strip(P.TEXT, [("record", "7 fields + text"), ("<=16 ids", "vocabulary 50"),
                                      ("[L, 256]", "embedding"), ("[L, 256]", "6 blocks"),
                                      ("[256]", "masked mean"), ("[4]", "probabilities")], "pipe_text_shapes.png"))
    return made


if __name__ == "__main__":
    for n in build_all():
        print(n)
