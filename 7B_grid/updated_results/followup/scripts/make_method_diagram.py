"""Method diagram for the report: how one prompt is built, answered and scored.
Writes figures/fig0_method.png (and a copy in ../report/figures/).  Run: python scripts/make_method_diagram.py"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

HERE = Path(__file__).resolve().parents[1]
INK, INK2, GRID = "#1a1a1a", "#555555", "#d9d9d9"
BLUE, ORANGE = "#2a78d6", "#ea6a35"
BLUE_T, ORANGE_T, GRAY_T = "#e6eefb", "#fcebe3", "#f2f2f2"

fig, ax = plt.subplots(figsize=(7.6, 4.3))
ax.set_xlim(0, 100); ax.set_ylim(-4, 56); ax.axis("off")


def box(x, y, w, h, title, lines, fill, edge, size=7.4):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.2",
                                fc=fill, ec=edge, lw=1.3))
    ax.text(x + 1.2, y + h - 1.6, title, fontsize=size + 0.8, fontweight="bold", color=INK, va="top")
    ax.text(x + 1.2, y + h - 5.0, "\n".join(lines), fontsize=size, color=INK, va="top", linespacing=1.45)


def arrow(x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.3, shrinkA=0, shrinkB=0))


# row 1: what goes in
box(1, 33, 29, 20, "1  Test set", ["199 requests, one per tool", "(seed 42; the same in every", "condition, so tests are paired)"], BLUE_T, BLUE)
box(35.5, 33, 29, 20, "2  Tool list per request", ["size N = 5 / 10 / 20 / 50", "distractors: random  or", "similar (nearest tools)", "2 seeds, random order"], BLUE_T, BLUE)
box(70, 33, 29, 20, "3  Condition", ["full N-tool list", "padded 5 (length control)", "oracle top-5 (correct tool", "+ 4 hardest competitors)", "retriever top-5 (may miss)"], ORANGE_T, ORANGE, size=7.0)
arrow(30.4, 43, 35.0, 43); arrow(64.9, 43, 69.5, 43)

# row 2: prompt, model, score
box(1, 8, 29, 20, "4  Prompt", ["instruction + tool list", "+ request + \"Tool name:\"", "format: name only |", "name + description | JSON"], GRAY_T, INK2)
box(35.5, 8, 29, 20, "5  Model", ["Qwen2.5-3B (float16)", "Qwen2.5-7B (4-bit)", "greedy decoding,", "at most 16 new tokens"], GRAY_T, INK2)
box(70, 8, 29, 20, "6  Score", ["first line = a listed tool?", "exact match = correct", "paired bootstrap over the", "199 requests (10,000 draws)"], GRAY_T, INK2)
arrow(30.4, 18, 35.0, 18); arrow(64.9, 18, 69.5, 18)
# row 1 -> row 2: the condition feeds the prompt
ax.plot([84.5, 84.5, 15.5], [32.4, 30.5, 30.5], color=INK2, lw=1.3)
ax.annotate("", xy=(15.5, 28.6), xytext=(15.5, 30.5), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.3, shrinkA=0, shrinkB=0))

# bottom: what the scores are used for
ax.text(1, 3.2, "Decision rule:  count effect = Acc(5, random) \u2212 Acc(50, random);   similarity effect = Acc(5, random) \u2212 Acc(5, similar).",
        fontsize=6.9, color=INK, va="center")
ax.text(1, 0.4, "Drop 5\u219250 = prompt length (5 \u2192 padded 5) + harder competitors (padded 5 \u2192 oracle top-5)",
        fontsize=6.9, color=INK, va="center")
ax.text(1, -2.4, "                  + finding the tool (oracle top-5 \u2192 the full list).", fontsize=6.9, color=INK, va="center")

for out in (HERE / "figures" / "fig0_method.png", HERE.parent / "report" / "figures" / "fig0_method.png"):
    fig.savefig(out, dpi=220, bbox_inches="tight", facecolor="white")
print("ok")
