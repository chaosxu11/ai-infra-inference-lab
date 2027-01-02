"""Shared display and grading helpers. This module has no model implementation."""
from importlib import import_module, reload
from io import BytesIO

import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from IPython.display import Image, display

from .core import WEEKS

TEAL, BLUE, AMBER, INK = "#087868", "#385B94", "#C26020", "#173642"
PALETTE = LinearSegmentedColormap.from_list("lagoon", ["#EFF5F5", "#99D6C7", "#087868", "#12384A"])


def canvas(rows=1, cols=1, size=(9.2, 3.3)):
    """Agg-independent canvas so it also works inside the VS Code notebook editor."""
    fig = Figure(figsize=size, layout="constrained", facecolor="white")
    ax = fig.subplots(rows, cols, squeeze=False)
    for a in ax.flat:
        a.set_facecolor("#F8FAFB")
        a.spines[["top", "right"]].set_visible(False)
        a.spines[["left", "bottom"]].set_color("#ADC0CA")
        a.tick_params(colors=INK, labelsize=9)
        a.set_axisbelow(True)
    return fig, ax.flatten()


def heat(ax, values, title, *, x="key position", y="query position", fmt=".2f", lo=0, hi=1,
         row0=0, labels=True):
    """Small matrices only. Each cell has a label to avoid relying solely on color."""
    a = values.detach().cpu().float().numpy()
    plot = ax.imshow(a, cmap=PALETTE, vmin=lo, vmax=hi, aspect="auto", interpolation="nearest")
    ax.set_title(title, loc="left", color=INK, fontsize=11)
    ax.set_xticks(range(a.shape[1]))
    ax.set_yticks(range(a.shape[0]), range(row0, row0 + a.shape[0]))
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    if labels:
        for i, row in enumerate(a):
            for j, value in enumerate(row):
                rgb = plot.to_rgba(value)[:3]
                linear = [c / 12.92 if c <= .04045 else ((c + .055) / 1.055)**2.4 for c in rgb]
                luminance = sum(w * c for w, c in zip((.2126, .7152, .0722), linear))
                ax.text(j, i, format(float(value), fmt), ha="center", va="center", fontsize=9,
                        color="white" if luminance < .179 else "#06131B")


def show(fig):
    out = BytesIO()
    with mpl.rc_context({"font.family": "DejaVu Sans", "font.size": 10}):
        fig.savefig(out, format="png", dpi=118, bbox_inches="tight", pad_inches=0.09)
    display(Image(data=out.getvalue()))


def assess(week, *, chain=False, seed=2027):
    """Re-read edited exercise files before re-running the notebook's checks."""
    from .grade import run
    selected = WEEKS if chain else (week,)
    for name in selected:
        reload(import_module(f"month02.{name}.exercise"))
    return run(selected, seed=seed, chain=chain)
