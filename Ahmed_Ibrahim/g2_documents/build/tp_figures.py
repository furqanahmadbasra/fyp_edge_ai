"""Test Plan visuals: V-model, traceability heat map, automated results by file and test-case status."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

from figures import OUT  # noqa: E402

INK, MUTED, GRID, NEUTRAL = "#1f2a36", "#5b6573", "#e3e6ea", "#b9c0c8"
LEFT, RIGHT = "#2F5D8A", "#2E7D5B"
STATE = {"Pass": "#2E7D5B", "Partly": "#C8962E", "Open": "#B4492D", "Planned": "#b9c0c8"}


def _save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", facecolor="white", dpi=200)
    plt.close(fig)
    return name


def v_model() -> str:
    fig, ax = plt.subplots(figsize=(11, 4.6))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 4.6)
    ax.axis("off")
    left = [("Proposal and stakeholder needs", "Project proposal, Proposal Defense feedback"),
            ("Requirements (SRS)", "FR-01 to FR-24, NFR-01 to NFR-13"),
            ("Architecture (SDS 3-4)", "branches, engine, package"),
            ("Detailed design (SDS 5-6)", "layers, interfaces, data")]
    right = [("Evaluation / acceptance", "TC-E01 to TC-E07 on real data"),
             ("System and performance tests", "TC-S01 to TC-S05, TC-P01 to TC-P04"),
             ("Integration tests", "training phases, fusion, export"),
             ("Unit tests", "quantizers, encoders, tokenizer, metrics")]
    w, h = 3.3, 0.66
    for i, ((t, sub), (rt, rsub)) in enumerate(zip(left, right)):
        y = 3.75 - i * 0.82
        xl, xr = 0.2 + i * 0.55, 11 - 0.2 - w - i * 0.55
        for x, title, s, c in ((xl, t, sub, LEFT), (xr, rt, rsub, RIGHT)):
            ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.07", facecolor="white",
                                        edgecolor=c, linewidth=1.4))
            ax.text(x + 0.12, y + h * 0.64, title, fontsize=8.6, fontweight="bold", color=INK, va="center")
            ax.text(x + 0.12, y + h * 0.27, s, fontsize=7, color=MUTED, va="center")
        ax.add_patch(FancyArrowPatch((xr, y + h / 2), (xl + w, y + h / 2), arrowstyle="-|>", mutation_scale=9,
                                     color=NEUTRAL, linestyle="--", linewidth=1))
        ax.text((xl + w + xr) / 2, y + h / 2 + 0.06, "verifies", fontsize=6.8, color=MUTED, ha="center", va="bottom")
    ax.add_patch(FancyBboxPatch((3.9, 0.12), 3.2, 0.5, boxstyle="round,pad=0,rounding_size=0.07", facecolor="#f6efe2",
                                edgecolor=INK, linewidth=1.2))
    ax.text(5.5, 0.37, "Code: engine + three branch pipelines", fontsize=7.6, ha="center", va="center", color=INK,
            fontweight="bold")
    ax.add_patch(FancyArrowPatch((2.6, 1.2), (3.9, 0.45), arrowstyle="-|>", mutation_scale=10, color=LEFT, linewidth=1.3))
    ax.add_patch(FancyArrowPatch((7.1, 0.45), (8.4, 1.2), arrowstyle="-|>", mutation_scale=10, color=RIGHT, linewidth=1.3))
    ax.text(0.2, 4.5, "Specify and design", fontsize=9.5, fontweight="bold", color=LEFT)
    ax.text(10.8, 4.5, "Test and verify", fontsize=9.5, fontweight="bold", color=RIGHT, ha="right")
    return _save(fig, "tp_v_model.png")


def traceability(matrix: list[tuple[str, list[str], str]]) -> str:
    """matrix: (requirement, levels covered, state)."""
    levels = ["Unit", "Integration", "System", "Performance", "Evaluation"]
    reqs = [m[0] for m in matrix]
    fig, ax = plt.subplots(figsize=(11, 3.3))
    for j, (rid, lv, state) in enumerate(matrix):
        for i, L in enumerate(levels):
            on = L in lv
            ax.add_patch(plt.Rectangle((j + 0.06, len(levels) - 1 - i + 0.06), 0.88, 0.88,
                                       facecolor=STATE.get(state, NEUTRAL) if on else "#f4f5f7", edgecolor="white"))
    ax.set_xlim(0, len(reqs))
    ax.set_ylim(0, len(levels))
    ax.set_xticks([j + 0.5 for j in range(len(reqs))], reqs, rotation=90, fontsize=6.6, color=INK)
    ax.set_yticks([len(levels) - 1 - i + 0.5 for i in range(len(levels))], levels, fontsize=8, color=INK)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in STATE.values()]
    ax.legend(handles, [f"{k}" for k in STATE], ncol=4, fontsize=7.5, frameon=False, loc="upper center",
              bbox_to_anchor=(0.5, -0.38))
    ax.set_title("Which test level covers each requirement (colour = current state)", fontsize=10, loc="left",
                 fontweight="bold", color=INK, pad=8)
    return _save(fig, "tp_traceability.png")


def results_by_file(rows: list[tuple[str, int, int]]) -> str:
    rows = sorted(rows, key=lambda r: r[1])
    fig, ax = plt.subplots(figsize=(8, 0.26 * len(rows) + 0.9))
    y = range(len(rows))
    ax.barh(list(y), [r[2] for r in rows], color=RIGHT, height=0.66, edgecolor="white", linewidth=1.5)
    fails = [r[1] - r[2] for r in rows]
    ax.barh(list(y), fails, left=[r[2] for r in rows], color="#B4492D", height=0.66)
    for yi, r in zip(y, rows):
        ax.text(r[1] + 0.3, yi, str(r[1]), va="center", fontsize=7, color=INK)
    ax.set_yticks(list(y), [r[0] for r in rows], fontsize=7, color=INK)
    ax.spines[["top", "right"]].set_visible(False)
    ax.xaxis.grid(True, color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)
    ax.set_xlabel("Automated tests (green: passed)", fontsize=8)
    total, passed = sum(r[1] for r in rows), sum(r[2] for r in rows)
    ax.set_title(f"Automated suite: {passed} of {total} tests passed", fontsize=10, loc="left", fontweight="bold",
                 color=INK)
    return _save(fig, "tp_results_by_file.png")


def case_status(groups: dict[str, dict[str, int]]) -> str:
    """groups: {"Functional (TC-F)": {"Pass": n, ...}, ...}"""
    names = list(groups)
    fig, ax = plt.subplots(figsize=(8, 2.2))
    for i, g in enumerate(names[::-1]):
        left = 0
        for state, colour in STATE.items():
            n = groups[g].get(state, 0)
            if n:
                ax.barh(i, n, left=left, color=colour, height=0.6, edgecolor="white", linewidth=2)
                ax.text(left + n / 2, i, str(n), ha="center", va="center", color="white" if state != "Planned" else INK,
                        fontsize=8, fontweight="bold")
                left += n
    ax.set_yticks(range(len(names)), names[::-1], fontsize=8, color=INK)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlabel("Test cases", fontsize=8)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in STATE.values()]
    ax.legend(handles, list(STATE), ncol=4, fontsize=7.5, frameon=False, loc="lower right", bbox_to_anchor=(1, 1.0))
    return _save(fig, "tp_case_status.png")
