"""One visual style for every report figure.

Figures are drawn with matplotlib's object-oriented API (``Figure`` + the Agg canvas), never
through ``pyplot``: no GUI backend, no global "current figure", safe in tests and in a
headless lab PC. Every plotting function runs inside :func:`styled`, so the rcParams below
apply to it and to nothing else in the process.

Colours (light surface only; figures are PNG files for reports):

- ``SERIES``: categorical identities in a fixed order (blind_full, blind_half, ...). The
  first three slots stay distinguishable for colour-vision deficiencies;
- ``SEQUENTIAL``: one hue, light -> dark, for magnitudes (heat maps);
- ``REJECTED``: greys, light -> dark, for a heat map whose values must not be read as
  physics (a TM that failed its gate);
- ``GOOD`` / ``BAD``: pass / fail status, always paired with a marker shape or a word;
- ink and grid greys: text never wears a data colour.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import matplotlib as mpl
from cycler import cycler
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.typing import RcKeyType

SERIES = ("#257de0", "#f47230", "#00b894")  # blue, orange, aqua
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "expsys_blue",
    ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"],
)
REJECTED = LinearSegmentedColormap.from_list("expsys_grey", ["#ffffff", "#9a9a9a", "#3a3a3a"])
GOOD = "#0aac23"
BAD = "#dc3c3d"
INK = "#191919"  # titles, values
INK_2 = "#666666"  # axis titles, ticks, legends, reference lines
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
SURFACE = "#ffffff"

DPI = 150
WIDTH = 6.4  # inches: 960 px at DPI
HEIGHT = 3.6

RC: dict[RcKeyType, Any] = {
    "font.family": "DejaVu Sans",  # ships with matplotlib, has Cyrillic and Greek glyphs
    "font.size": 10,
    "axes.titlesize": 10,
    "axes.titlecolor": INK,
    "axes.labelsize": 10,
    "axes.labelcolor": INK_2,
    "axes.edgecolor": AXIS,
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "axes.prop_cycle": cycler(color=list(SERIES)),
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "grid.linestyle": "-",
    "xtick.color": INK_2,
    "ytick.color": INK_2,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "lines.linewidth": 1.5,
    "lines.markersize": 6,
    "lines.solid_capstyle": "round",
    "legend.frameon": False,
    "legend.fontsize": 9,
    "legend.labelcolor": INK_2,
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "savefig.dpi": DPI,
}


@contextmanager
def styled() -> Iterator[None]:
    """Apply the report style for the duration of the block (process rcParams untouched)."""
    with mpl.rc_context(RC):
        yield


def new_figure(width: float = WIDTH, height: float = HEIGHT) -> Figure:
    """A blank figure with constrained layout (labels never overlap or get clipped)."""
    fig = Figure(figsize=(width, height), layout="constrained")
    FigureCanvasAgg(fig)  # attach the Agg canvas: rendering needs no GUI
    return fig


def save(fig: Figure, path: Path, title: str) -> Path:
    """Put the conclusion title on top, write a PNG and return its path.

    The PNG metadata carries no matplotlib version or date, so the same data gives the
    same file.
    """
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, fontweight="bold", color=INK)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="png", metadata={"Software": None})
    return path


_LABEL_BOX = {"facecolor": SURFACE, "edgecolor": "none", "pad": 1.0, "alpha": 0.85}


def reference_line(
    ax: Axes, value: float, label: str, *, horizontal: bool = True, at_start: bool = False
) -> None:
    """A threshold / target: thin dashed grey line across the plot, named at one end.

    The name sits at the right (top) end, or at the left (bottom) end with ``at_start`` when
    the data crowd the other end.
    """
    dash = (0, (5, 3))
    if horizontal:
        ax.axhline(value, color=INK_2, linewidth=1.0, linestyle=dash, zorder=1.5)
        ax.annotate(
            label,
            xy=(0.0 if at_start else 1.0, value),
            xycoords=("axes fraction", "data"),
            xytext=(2 if at_start else -2, 3),
            textcoords="offset points",
            ha="left" if at_start else "right",
            va="bottom",
            fontsize=8,
            color=INK_2,
            bbox=_LABEL_BOX,
        )
    else:
        ax.axvline(value, color=INK_2, linewidth=1.0, linestyle=dash, zorder=1.5)
        ax.annotate(
            label,
            xy=(value, 0.0 if at_start else 1.0),
            xycoords=("data", "axes fraction"),
            xytext=(3, 2 if at_start else -2),
            textcoords="offset points",
            ha="left",
            va="bottom" if at_start else "top",
            fontsize=8,
            color=INK_2,
            bbox=_LABEL_BOX,
        )


def status_color(passed: bool) -> str:
    return GOOD if passed else BAD
