"""Draw the hidden-state and observation QBNs (qbn_fsm.QBN) and the teacher's RNN with both
inserted (mmn.MMN).

Writes qbn_hidden, qbn_observation, qbn_rnn and the QBN_OBS_INPUT=raw variants qbn_observation_raw and
qbn_rnn_raw_observation, and rnn_without_qbns, the teacher before the QBNs are inserted (.pdf, .svg
and .png) next to this file:
    python src/fsm_distillation/figures/plot_qbn_diagrams.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

OUT = Path(__file__).resolve().parent
INK, MUTED = "#222222", "#555555"
INPUT, LAYER, CODE, HEAD = "#DCE6F2", "#EFEFEF", "#F6D9A8", "#E3EFDC"
plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 12,
                     "pdf.fonttype": 42, "svg.fonttype": "none"})


def bar(ax, x, height, label, dim, colour=LAYER, width=0.62):
    """A layer as a vertical bar centred on y = 0, with its symbol inside and its size below."""
    ax.add_patch(FancyBboxPatch((x - width / 2, -height / 2), width, height, fc=colour, ec=INK, lw=1.2,
                                boxstyle="round,pad=0,rounding_size=0.06"))
    ax.text(x, 0, label, ha="center", va="center", fontsize=15, color=INK)
    ax.text(x, -height / 2 - 0.14, dim, ha="center", va="top", fontsize=11, color=MUTED)


def arrow(ax, start, end, label="", style="-"):
    ax.annotate("", end, start, arrowprops={"arrowstyle": "-|>", "color": INK, "lw": 1.2, "ls": style,
                                            "shrinkA": 0, "shrinkB": 0})
    if label:
        ax.text((start[0] + end[0]) / 2, start[1] + 0.1, label, ha="center", va="bottom", fontsize=11, color=INK)


def draw(name, title, sym, dim, k, code, out_label, action_head):
    fig, ax = plt.subplots(figsize=(11, 4.9 if action_head else 3.8))
    xs = [0, 2.0, 4.0, 6.3, 8.6, 10.6]
    half = 0.31
    bar(ax, xs[0], 2.6, f"${sym}_t$", dim, INPUT)
    bar(ax, xs[1], 2.2, "", "$W$")
    bar(ax, xs[2], 1.25, "$x$", f"${k}$")
    bar(ax, xs[4], 2.2, "", "$W$")
    bar(ax, xs[5], 2.6, rf"$\tilde{{{sym}}}_t$", dim, INPUT)

    # The code: one cell per ternary unit, with example values.
    cell = 0.36
    top = len(code) * cell / 2
    for i, v in enumerate(code):
        ax.add_patch(Rectangle((xs[3] - half, top - (i + 1) * cell), 2 * half, cell, fc=CODE, ec=INK, lw=1.2))
        ax.text(xs[3], top - (i + 0.5) * cell, v, ha="center", va="center", fontsize=11, color=INK)
    ax.text(xs[3], top + 0.12, rf"$\hat{{{sym}}}_t \in \{{-1,0,1\}}^{{{k}}}$", ha="center", va="bottom",
            fontsize=13, color=INK)

    labels = ["Linear\ntanh", "Linear", "round($\\phi(x)$)", "Linear\ntanh", out_label]
    for a, b, label in zip(xs[:-1], xs[1:], labels):
        arrow(ax, (a + half, 0), (b - half, 0), label)

    for a, b, label in ((xs[1], xs[2], "Encoder $E$"), (xs[4], xs[4], "Decoder $D$")):
        ax.text((a + b) / 2, 1.5, label, ha="center", va="bottom", fontsize=13, weight="bold", color=INK)
    ax.text((xs[0] + xs[-1]) / 2, 2.15, title, ha="center", va="bottom", fontsize=15, weight="bold", color=INK)

    loss = rf"$\mathcal{{L}} = \mathrm{{MSE}}({sym}_t, \tilde{{{sym}}}_t)$"
    low = -2.15
    if action_head:
        # Action head (qbn_fsm.ActionHead): used only while the QBN is trained.
        y = -2.1
        for x, w, text in ((xs[3], 3.0, "Action head\nLinear(64), tanh, Linear"),
                           (xs[4] + 1.15, 2.4, "Teacher's action\n(legal actions only)")):
            ax.add_patch(FancyBboxPatch((x - w / 2, y - 0.33), w, 0.66, fc=HEAD, ec=INK, lw=1.2, ls="--",
                                        boxstyle="round,pad=0,rounding_size=0.06"))
            ax.text(x, y, text, ha="center", va="center", fontsize=10, color=INK)
        arrow(ax, (xs[3], -top), (xs[3], y + 0.33), style="--")
        arrow(ax, (xs[3] + 1.5, y), (xs[4] - 0.05, y), style="--")
        ax.text(xs[3] - 1.7, y, "training only", ha="right", va="center", fontsize=11, style="italic", color=MUTED)
        loss = loss[:-1] + r" + \lambda\,\mathcal{L}_{\mathrm{action}}$"
        low = -3.1
    ax.text((xs[0] + xs[-1]) / 2, low, loss, ha="center", va="center", fontsize=14, color=INK)

    ax.set_xlim(-0.8, xs[-1] + 0.8)
    ax.set_ylim(low - 0.3, 2.6)
    ax.set_aspect("equal")
    ax.axis("off")
    for ext in ("pdf", "svg", "png"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight", dpi=300, facecolor="white")
    plt.close(fig)


def draw_rnn(name, on_features):
    """One step of the Moore machine network.

    on_features=True: QBN_OBS_INPUT=features, quantising f_t (Koul et al., 2019, Figure 1).
    on_features=False: QBN_OBS_INPUT=raw, quantising the raw observation o_t.
    Returns the saved area of the figure (inches).
    """
    sym = "f" if on_features else "o"
    fig, ax = plt.subplots(figsize=(16, 5.6))

    def box(x, text, colour, w=1.15, h=1.0):
        ax.add_patch(FancyBboxPatch((x - w / 2, -h / 2), w, h, fc=colour, ec=INK, lw=1.2,
                                    boxstyle="round,pad=0,rounding_size=0.06"))
        ax.text(x, 0, text, ha="center", va="center", fontsize=10.5, color=INK)

    def code(x, values, label):
        cell = 0.3
        top = len(values) * cell / 2
        for i, v in enumerate(values):
            ax.add_patch(Rectangle((x - 0.25, top - (i + 1) * cell), 0.5, cell, fc=CODE, ec=INK, lw=1.2))
            ax.text(x, top - (i + 0.5) * cell, v, ha="center", va="center", fontsize=10, color=INK)
        ax.text(x, top + 0.1, label, ha="center", va="bottom", fontsize=15, color=INK)

    def group(x0, x1, text):
        ax.add_patch(Rectangle((x0, -1.0), x1 - x0, 2.3, fc="#FBF6EC", ec=INK, lw=1.2, ls="--", zorder=0))
        ax.text((x0 + x1) / 2, -1.1, text, ha="center", va="top", fontsize=13, weight="bold", color=INK)

    qbn = 2.1 if on_features else 0.0  # horizontal offset of the observation QBN
    group(0.8 + qbn, 4.6 + qbn, "Observation QBN")
    group(9.35, 13.25, "Hidden-state QBN")
    ax.text(0, 0, "$o_t$", ha="center", va="center", fontsize=17, color=INK)
    box(1.5 + qbn, f"Encoder\n$E_{sym}$", LAYER)
    code(2.7 + qbn, ["0", "−1", "+1", "+1", "0"], rf"$\hat{{{sym}}}_t$")
    box(3.9 + qbn, f"Decoder\n$D_{sym}$", LAYER)
    if on_features:
        box(1.4, "Neural\nnetwork", INPUT)
        first = ((0.25, 0.825, ""), (1.975, 3.025, "$f_t$"), (4.175, 4.55, ""), (5.05, 5.425, ""),
                 (6.575, 7.425, r"$\tilde{f}_t$"))
    else:
        box(6.0, "Linear\nReLU", INPUT)
        first = ((0.25, 0.925, ""), (2.075, 2.45, ""), (2.95, 3.325, ""), (4.475, 5.425, r"$\tilde{o}_t$"),
                 (6.575, 7.425, ""))
    box(8.0, "GRU", INPUT)
    box(10.1, "Encoder\n$E_h$", LAYER)
    code(11.3, ["+1", "0", "−1", "0", "+1"], r"$\hat{h}_t$")
    box(12.5, "Decoder\n$D_h$", LAYER)
    box(14.8, "Linear\n(Q-values)", INPUT, w=1.3)
    box(16.9, "Best legal\naction", HEAD, w=1.3)
    ax.text(18.4, 0, "$a_t$", ha="center", va="center", fontsize=17, color=INK)

    for a, b, label in (*first, (8.575, 9.525, "$h_t$"),
                        (10.675, 11.05, ""), (11.55, 11.925, ""), (13.075, 14.15, ""),
                        (15.45, 16.25, "$Q_t$"), (17.55, 18.12, "")):
        arrow(ax, (a, 0), (b, 0))
        # Labels sit outside the QBN groups.
        x = {1.975: 2.44, 4.475: 5.02, 6.575: 7.06, 8.575: 8.95}.get(a, (a + b) / 2)
        ax.text(x, 0.1, label, ha="center", va="bottom", fontsize=14, color=INK)
    ax.text(13.7, -0.1, r"$\tilde{h}_t$", ha="center", va="top", fontsize=14, color=INK)

    # Recurrence: the GRU receives the decoded code of the previous step, not its own output.
    ax.plot([13.7, 13.7, 8.0], [0, 1.95, 1.95], color=INK, lw=1.2, solid_joinstyle="miter")
    arrow(ax, (8.0, 1.95), (8.0, 0.5))
    ax.plot([13.7], [0], "o", color=INK, ms=5)
    ax.text(10.85, 2.02, "next time step", ha="center", va="bottom", fontsize=12, style="italic", color=MUTED)
    ax.text(7.9, 1.2, r"$\tilde{h}_{t-1}$", ha="right", va="center", fontsize=14, color=INK)

    # What each part becomes in the extracted FSM.
    for x0, x1, text in ((2.7 + qbn, 11.2, rf"FSM transition: $\hat{{h}}_t = \delta(\hat{{h}}_{{t-1}}, \hat{{{sym}}}_t)$"),
                         (11.4, 18.4, r"FSM output: action ranking of state $\hat{h}_t$")):
        ax.annotate("", (x1, -1.85), (x0, -1.85), arrowprops={"arrowstyle": "|-|,widthA=0.35,widthB=0.35",
                                                             "color": MUTED, "lw": 1.2, "shrinkA": 0, "shrinkB": 0})
        ax.text((x0 + x1) / 2, -2.0, text, ha="center", va="top", fontsize=14, color=INK)
    ax.text(9.2, 2.75, "Learning Moore Machine Networks from RNNs", ha="center", va="bottom",
            fontsize=16, weight="bold", color=INK)

    ax.set_xlim(-0.4, 18.8)
    ax.set_ylim(-2.6, 3.2)
    ax.set_aspect("equal")
    ax.axis("off")
    for ext in ("pdf", "svg", "png"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight", dpi=300, facecolor="white")
    crop = fig.get_tightbbox().padded(plt.rcParams["savefig.pad_inches"])
    plt.close(fig)
    return crop


def draw_teacher(name, crop):
    """The teacher's RNN before the QBNs are inserted, in the layout of draw_rnn(on_features=True).

    crop: the area saved for that figure, so that both images have the same size and alignment.
    """
    fig, ax = plt.subplots(figsize=(16, 5.6))
    for x, text, colour, w in ((1.4, "Neural\nnetwork", INPUT, 1.15), (8.0, "GRU", INPUT, 1.15),
                               (14.8, "Linear\n(Q-values)", INPUT, 1.3), (16.9, "Best legal\naction", HEAD, 1.3)):
        ax.add_patch(FancyBboxPatch((x - w / 2, -0.5), w, 1.0, fc=colour, ec=INK, lw=1.2,
                                    boxstyle="round,pad=0,rounding_size=0.06"))
        ax.text(x, 0, text, ha="center", va="center", fontsize=10.5, color=INK)
    for x, text in ((0, "$o_t$"), (18.4, "$a_t$")):
        ax.text(x, 0, text, ha="center", va="center", fontsize=17, color=INK)
    for a, b, label in ((0.25, 0.825, ""), (1.975, 7.425, "$f_t$"), (8.575, 14.15, "$h_t$"),
                        (15.45, 16.25, "$Q_t$"), (17.55, 18.12, "")):
        arrow(ax, (a, 0), (b, 0))
        ax.text((a + b) / 2, 0.1, label, ha="center", va="bottom", fontsize=14, color=INK)

    # Recurrence: the GRU receives its own output from the previous step.
    ax.plot([13.7, 13.7, 8.0], [0, 1.95, 1.95], color=INK, lw=1.2, solid_joinstyle="miter")
    arrow(ax, (8.0, 1.95), (8.0, 0.5))
    ax.plot([13.7], [0], "o", color=INK, ms=5)
    ax.text(10.85, 2.02, "next time step", ha="center", va="bottom", fontsize=12, style="italic", color=MUTED)
    ax.text(7.9, 1.2, "$h_{t-1}$", ha="right", va="center", fontsize=14, color=INK)
    ax.text(9.2, 2.75, "Learning Moore Machine Networks from RNNs", ha="center", va="bottom",
            fontsize=16, weight="bold", color=INK)

    ax.set_xlim(-0.4, 18.8)
    ax.set_ylim(-2.6, 3.2)
    ax.set_aspect("equal")
    ax.axis("off")
    for ext in ("pdf", "svg", "png"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches=crop, dpi=300, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    draw("qbn_hidden", "Hidden-state QBN", "h", "512", "k_h", ["+1", "0", "−1", "0", "+1"],
         "Linear\ntanh", action_head=True)
    # QBN_OBS_INPUT=features and raw.
    for name, sym, dim in (("qbn_observation", "f", "512"), ("qbn_observation_raw", "o", "$d_o$")):
        draw(name, "Observation QBN", sym, dim, "k_o", ["0", "−1", "+1", "+1", "0"], "Linear", action_head=False)
    crop = draw_rnn("qbn_rnn", on_features=True)
    draw_teacher("rnn_without_qbns", crop)
    draw_rnn("qbn_rnn_raw_observation", on_features=False)
