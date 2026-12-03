"""Draw the research problem: red learns against a blue FSM, then plays the expert behind it.

Writes problem_overview.{pdf,svg,png} next to this file:
    python src/fsm_distillation/figures/plot_problem.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parent
INK, MUTED = "#222222", "#555555"
BLUE, RED = ("#DCE6F2", "#2563A8"), ("#F7DEDA", "#B5382A")  # fill, line
W, H = 2.9, 2.5  # size of a policy box
plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "pdf.fonttype": 42, "svg.fonttype": "none"})


def network_icon(ax, x, y, colour):
    """A small feed-forward network with a recurrent loop above its middle layer."""
    layers = [[(x - 0.6, y + d) for d in (-0.3, 0, 0.3)], [(x, y + d) for d in (-0.3, 0, 0.3)],
              [(x + 0.6, y + d) for d in (-0.18, 0.18)]]
    for left, right in zip(layers, layers[1:]):
        for a in left:
            for b in right:
                ax.plot([a[0], b[0]], [a[1], b[1]], color=colour, lw=0.7, zorder=3)
    for node in sum(layers, []):
        ax.add_patch(Circle(node, 0.085, fc="white", ec=colour, lw=1.4, zorder=4))
    ax.add_patch(FancyArrowPatch((x - 0.09, y + 0.39), (x + 0.09, y + 0.39), connectionstyle="arc3,rad=-1.6",
                                 arrowstyle="-|>", mutation_scale=7, color=colour, lw=1.1, zorder=3))


def fsm_icon(ax, x, y, colour):
    """Three states with transitions."""
    nodes = [(x - 0.6, y - 0.2), (x, y + 0.32), (x + 0.6, y - 0.2)]
    for a, b in ((0, 1), (1, 2), (2, 0)):
        ax.add_patch(FancyArrowPatch(nodes[a], nodes[b], connectionstyle="arc3,rad=-0.15", arrowstyle="-|>",
                                     mutation_scale=9, shrinkA=9, shrinkB=9, color=colour, lw=1.2, zorder=3))
    for node in nodes:
        ax.add_patch(Circle(node, 0.17, fc="white", ec=colour, lw=1.4, zorder=4))


def policy(ax, x, y, team, icon, name, note, hidden=False):
    """A policy box: icon, name and a note. hidden: drawn dashed, for a policy red never meets."""
    fill, line = team
    ax.add_patch(FancyBboxPatch((x - W / 2, y - H / 2), W, H, boxstyle="round,pad=0,rounding_size=0.12",
                                fc="white" if hidden else fill, ec=line, lw=1.6, ls="--" if hidden else "-", zorder=2))
    icon(ax, x, y + 0.5, line)
    ax.text(x, y - 0.38, name, ha="center", va="center", fontsize=15, weight="bold", color=INK, zorder=4)
    ax.text(x, y - 0.83, note, ha="center", va="center", fontsize=12, color=MUTED, zorder=4)


def versus(ax, x0, x1, y):
    ax.annotate("", (x1, y), (x0, y), arrowprops={"arrowstyle": "<|-|>", "color": INK, "lw": 1.6,
                                                  "shrinkA": 0, "shrinkB": 0, "mutation_scale": 16})
    ax.text((x0 + x1) / 2, y + 0.15, "vs", ha="center", va="bottom", fontsize=17, style="italic", color=INK)


def frame(ax, x0, x1, title):
    ax.add_patch(FancyBboxPatch((x0, 0), x1 - x0, 7.4, boxstyle="round,pad=0,rounding_size=0.15", fc="#FAFAFA",
                                ec="#BBBBBB", lw=1.2, zorder=0))
    ax.text((x0 + x1) / 2, 7.65, title, ha="center", va="bottom", fontsize=17, weight="bold", color=INK)


if __name__ == "__main__":
    fig, ax = plt.subplots(figsize=(15, 7.6))

    # Part 1: red learns against the FSM; the expert is present only through the FSM.
    frame(ax, 0, 8.6, "1. Train: red vs blue FSM")
    policy(ax, 1.9, 1.75, RED, network_icon, "Red policy", "learning")
    policy(ax, 6.7, 1.75, BLUE, fsm_icon, "Blue FSM", "fixed")
    policy(ax, 6.7, 5.75, BLUE, network_icon, "Blue expert", "latent strategy", hidden=True)
    versus(ax, 1.9 + W / 2 + 0.1, 6.7 - W / 2 - 0.1, 1.75)
    ax.annotate("", (6.7, 1.75 + H / 2 + 0.05), (6.7, 5.75 - H / 2 - 0.05),
                arrowprops={"arrowstyle": "-|>", "color": BLUE[1], "lw": 1.6, "ls": "--", "shrinkA": 0, "shrinkB": 0,
                            "mutation_scale": 16})
    ax.text(6.5, 3.75, "distilled into", ha="right", va="center", fontsize=13, style="italic", color=INK)
    ax.text(2.6, 5.75, "Red never plays the expert.\nIt sees the expert's strategy\nonly through the FSM.",
            ha="center", va="center", fontsize=13, color=INK, linespacing=1.4)

    # Part 2: the trained red policy meets the expert.
    ax.annotate("", (11.3, 3.7), (8.9, 3.7), arrowprops={"arrowstyle": "simple,head_width=1.4,head_length=1.0,tail_width=0.5",
                                                        "fc": "#BBBBBB", "ec": "none", "shrinkA": 0, "shrinkB": 0})
    ax.text(10.1, 4.25, "freeze red", ha="center", va="bottom", fontsize=13, style="italic", color=INK)
    frame(ax, 11.6, 20.2, "2. Test: red policy vs blue policy")
    policy(ax, 13.5, 3.7, RED, network_icon, "Red policy", "trained, fixed")
    policy(ax, 18.3, 3.7, BLUE, network_icon, "Blue expert", "fixed")
    versus(ax, 13.5 + W / 2 + 0.1, 18.3 - W / 2 - 0.1, 3.7)

    ax.text(10.1, -0.75, "Does a policy that learns to beat the FSM also beat the expert behind the FSM?",
            ha="center", va="center", fontsize=17, style="italic", color=INK)

    ax.set_xlim(-0.2, 20.4)
    ax.set_ylim(-1.2, 8.3)
    ax.set_aspect("equal")
    ax.axis("off")
    for ext in ("pdf", "svg", "png"):
        fig.savefig(OUT / f"problem_overview.{ext}", bbox_inches="tight", dpi=300, facecolor="white")
