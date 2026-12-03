"""Plot the QBN quantisers (qbn_fsm.ternary): the activation and its value rounded to -1, 0 or +1.

Writes quantiser_koul (QBN_QUANTISER=koul, Koul et al., 2019) and quantiser_comparison (tanh beside
koul) and quantiser_comparison_stacked (tanh above koul), as .pdf, .svg and .png, next to this file:
    python src/fsm_distillation/figures/plot_quantiser.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent
INK, MUTED, GRID = "#222222", "#555555", "#E3E3E3"
ACTIVATION, ROUNDED = "#2a78d6", "#eb6834"
KOUL = r"$\phi(x) = 1.5\,\tanh(x) + 0.5\,\tanh(-3x)$"
plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 13,
                     "pdf.fonttype": 42, "svg.fonttype": "none"})


def koul(x):
    return 1.5 * np.tanh(x) + 0.5 * np.tanh(-3 * x)


def panel(ax, phi, label, limit=4):
    """Draw phi and round(phi), with dotted lines where the rounded value changes."""
    x = np.linspace(-4, 4, 80001)
    y = phi(x)
    edge = x[np.argmax(y > 0.5)]  # the output changes from 0 to +1 where phi(x) = 0.5
    ax.axhline(0, color=MUTED, lw=0.8, zorder=1)
    ax.axvline(0, color=MUTED, lw=0.8, zorder=1)
    for v in (-edge, edge):
        ax.axvline(v, color=MUTED, lw=1, ls=":", zorder=1)
    for i, (a, b, level) in enumerate(((-4, -edge, -1), (-edge, edge, 0), (edge, 4, 1))):
        ax.plot([a, b], [level, level], color=ROUNDED, lw=3, solid_capstyle="butt", zorder=2,
                label=r"$\mathrm{quantize}(x) = \mathrm{round}(\phi(x))$" if i == 0 else None)
    ax.plot(x, y, color=ACTIVATION, lw=2, zorder=3, label=label)
    ax.set_xlim(-limit, limit)
    ax.set_ylim(-1.25, 1.25)
    outer = range(2, limit + 1)
    ax.set_xticks([*(-v for v in outer), -edge, 0, edge, *outer],
                  [*(f"−{v}" for v in outer), f"−{edge:.2f}", "0", f"{edge:.2f}", *map(str, outer)])
    ax.set_yticks([-1, -0.5, 0, 0.5, 1], ["−1", "−0.5", "0", "0.5", "1"])
    ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=INK)
    ax.set_xlabel("$x$ (encoder output)", color=INK)
    slope = (phi(1e-5) - phi(-1e-5)) / 2e-5
    print(f"{label}: switches level at |x| = {edge:.4f}, slope at 0 = {slope:.4f}")


def save(fig, name):
    for ext in ("pdf", "svg", "png"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight", dpi=300, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    fig, ax = plt.subplots(figsize=(8, 5))
    panel(ax, koul, KOUL)
    ax.set_ylabel("Output", color=INK)
    ax.set_title("Ternary quantiser", fontsize=16, weight="bold", color=INK, pad=12)
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="none", framealpha=1, fontsize=12)
    save(fig, "quantiser_koul")

    # tanh beside koul, and tanh above koul.
    for name, shape, size, gap, legend_y in (
        ("quantiser_comparison", (1, 2), (14, 5), {"wspace": 0.08}, -0.02),
        ("quantiser_comparison_stacked", (2, 1), (7.5, 10), {"hspace": 0.36}, 0.045),
    ):
        fig, axes = plt.subplots(*shape, figsize=size, sharey=True, gridspec_kw=gap)
        for ax, phi, title, formula in ((axes[0], np.tanh, "Plain tanh", r"$\phi(x) = \tanh(x)$"),
                                        (axes[1], koul, "Koul et al. (2019)", KOUL)):
            panel(ax, phi, r"activation $\phi(x)$", limit=3)
            ax.set_title(f"{title}\n{formula}", fontsize=15, color=INK, pad=12)
            if ax is axes[0] or shape == (2, 1):
                ax.set_ylabel("Output", color=INK)
        if shape == (2, 1):
            axes[0].set_xlabel("")
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles[::-1], labels[::-1], loc="upper center", bbox_to_anchor=(0.5, legend_y), ncol=2,
                   frameon=False, fontsize=14)
        save(fig, name)
