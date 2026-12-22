# Generated with Claude Code (Anthropic): shared style, colours and helpers for the paper figures.
"""Style, colours and helpers for the paper figures (stage 06).

Only stage 06 imports this module, so changing it never marks an earlier stage out of date.

The colours come from one validated palette: two series hues, blue then orange, that stay
distinct under colour-vision deficiency; grey inks for text, axes and gridlines; and a single
blue ramp, white to dark, for magnitudes. Orange is below 3:1 contrast on white, so a series
drawn in it is always named in a legend or a label as well.
"""

from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure

BLUE = "#257de0"
ORANGE = "#f47230"
INK = "#191919"
INK_SECONDARY = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
NEUTRAL_FILL = "#efefef"
BLUE_RAMP = (
    "#ffffff",
    "#cce3fd",
    "#9dc8f7",
    "#6aabf1",
    "#338ced",
    "#2370cd",
    "#1757ac",
    "#0e3d7e",
)

# Width of a figure that spans the text, in inches.
FULL_WIDTH = 6.3

STYLE = {
    "font.family": "DejaVu Sans",  # ships with matplotlib, so every computer draws the same text
    "font.size": 8,
    "axes.titlesize": 8,
    "axes.titlelocation": "left",
    "axes.labelsize": 8,
    "axes.labelcolor": INK_SECONDARY,
    "axes.edgecolor": AXIS,
    "axes.linewidth": 0.75,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "xtick.color": AXIS,
    "ytick.color": AXIS,
    "xtick.labelcolor": INK_SECONDARY,
    "ytick.labelcolor": INK_SECONDARY,
    "xtick.major.width": 0.75,
    "ytick.major.width": 0.75,
    "grid.color": GRID,
    "grid.linewidth": 0.75,
    "grid.linestyle": "-",
    "legend.fontsize": 7,
    "legend.frameon": False,
    "lines.linewidth": 1.5,
    "lines.solid_capstyle": "round",
    "lines.solid_joinstyle": "round",
    "text.color": INK,
    "figure.constrained_layout.use": True,
    "figure.dpi": 100,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,  # embed TrueType fonts, as journals ask
}


def apply_style() -> None:
    """Use the figure style for every figure drawn from now on."""
    mpl.rcParams.update(STYLE)


def blue_ramp() -> LinearSegmentedColormap:
    """Colour map for a magnitude from 0 (white) to its maximum (dark blue)."""
    return LinearSegmentedColormap.from_list("blue_ramp", BLUE_RAMP)


def save_figure(fig: Figure, name: str, figures_dir: Path) -> list[Path]:
    """Save ``fig`` as ``<name>.pdf`` and ``<name>.png`` in ``figures_dir``.

    The PDF carries no creation date, so drawing the same figure twice gives the same bytes.
    """
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    pdf, png = figures_dir / f"{name}.pdf", figures_dir / f"{name}.png"
    fig.savefig(pdf, metadata={"CreationDate": None})
    fig.savefig(png)
    return [pdf, png]


def confusion_shares(y_true: np.ndarray, runs: np.ndarray, n_classes: int) -> np.ndarray:
    """Confusion matrix with each row divided by its total, the counts added over the runs.

    ``y_true`` holds the true class of each cut and ``runs`` one row of predicted classes per
    run (one per seed), as integers below ``n_classes``. Row ``i`` gives the share of the cuts
    of class ``i`` predicted as each class. Every run predicts the same cuts, so this is also
    the average of the runs' own shares. A class without cuts gets a row of NaN.
    """
    y_true = np.asarray(y_true)
    runs = np.atleast_2d(runs)
    counts = np.zeros((n_classes, n_classes))
    for run in runs:
        np.add.at(counts, (y_true, run), 1)
    totals = counts.sum(axis=1, keepdims=True)
    shares = np.full_like(counts, np.nan)
    np.divide(counts, totals, out=shares, where=totals > 0)
    return shares
