"""Matplotlib style used for the figures of the notebooks."""
import matplotlib as mpl

COLORS = ["#648FFF", "#785EF0", "#DC267F", "#FE6100", "#FFB000", "#009E73", "#7F7F7F", "#56B4E9"]
MARKERS = ("o", "s", ">", "^", "v", "h", "X")


def set_paper_style(latex=False):
    mpl.rcParams.update({
        "text.usetex": latex, "font.family": "serif",
        "mathtext.fontset": "cm" if latex else "stix",
        "font.size": 11, "axes.labelsize": 12, "axes.titlesize": 12,
        "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 10,
        "axes.grid": True, "grid.alpha": 0.3, "grid.linestyle": "--",
        "figure.autolayout": True, "savefig.dpi": 300,
        "axes.prop_cycle": mpl.cycler(color=COLORS),
    })


def errorbar_style(color=COLORS[0], marker="o", **overrides):
    style = dict(marker=marker, linestyle="None", color=color, mfc="none", markeredgecolor=color,
                 markeredgewidth=1.2, markersize=6, capsize=2, elinewidth=1, linewidth=0.7, zorder=3)
    style.update(overrides)
    return style


def spins_to_rgb(x):
    """O(3) field ``(3, L, L)`` -> RGB image, each component mapped to [0, 1]."""
    return ((x.detach().cpu().double() + 1) / 2).clamp(0, 1).permute(1, 2, 0).numpy()
