"""Figure drawing: one function per figure, data (figures.data) + title -> PNG file.

Axis labels are English with units (scientific norm); the title is the conclusion produced
by figures.captions. Nothing here computes a scientific number: every value plotted is
already in the data object.
"""

from pathlib import Path

import numpy as np
from matplotlib.axes import Axes
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from experimental_system.figures import style
from experimental_system.figures.data import BLIND_SETS, TmCorrelationData, TmData

_BLIND_LABEL = {"blind_full": "blind_full (codes 0-255)", "blind_half": "blind_half (codes 0-127)"}


def _index_ticks(ax: Axes, n: int, axis: str = "x") -> None:
    step = 1 if n <= 20 else max(1, n // 16)
    ticks = list(range(0, n, step))
    (ax.set_xticks if axis == "x" else ax.set_yticks)(ticks)


# --- transmission matrix ---------------------------------------------------------------------


def tm_power(d: TmData, title: str, path: Path) -> Path:
    """Heat map of the coupling power [detector, input]; own-input cells outlined."""
    m, n = d.power.shape
    with style.styled():
        fig = style.new_figure(width=6.0, height=5.4)
        ax = fig.add_subplot()
        ax.grid(False)
        vmax = max(float(d.power.max()), 1.0 / n)
        image = ax.imshow(d.power, cmap=style.SEQUENTIAL, vmin=0.0, vmax=vmax, aspect="equal")
        if d.local is not None:
            for j in range(m):
                ax.add_patch(_cell_outline(j, j, color=style.INK_2))
        ax.set_xlabel("SLM input (control zone)")
        ax.set_ylabel("Camera detector")
        _index_ticks(ax, n, "x")
        _index_ticks(ax, m, "y")
        for spine in ax.spines.values():
            spine.set_visible(False)
        bar = fig.colorbar(image, ax=ax, shrink=0.85)
        bar.set_label("Power fraction (row sums to 1)")
        bar.outline.set_visible(False)
        return style.save(fig, path, title)


def _cell_outline(row: int, col: int, color: str) -> Rectangle:
    return Rectangle((col - 0.5, row - 0.5), 1.0, 1.0, fill=False, edgecolor=color, linewidth=0.8)


def tm_blind_r(d: TmData, title: str, path: Path) -> Path:
    """r per detector on both blind sets, threshold line; hollow = large-residual flag."""
    m = d.n_detectors
    x = np.arange(m)
    with style.styled():
        fig = style.new_figure()
        ax = fig.add_subplot()
        handles = []
        for k, blind in enumerate(BLIND_SETS):
            color = style.SERIES[k]
            offset = (k - 0.5) * 0.24
            r, flagged = d.r[blind], d.flagged[blind]
            ax.scatter(
                x[~flagged] + offset,
                r[~flagged],
                s=40,
                color=color,
                edgecolor=style.SURFACE,
                linewidth=1.0,
                zorder=3,
            )
            ax.scatter(
                x[flagged] + offset,
                r[flagged],
                s=40,
                facecolor=style.SURFACE,
                edgecolor=color,
                linewidth=1.5,
                zorder=3,
            )
            handles.append(_dot(color, _BLIND_LABEL[blind]))
            if d.reference_r is not None:
                ax.scatter(
                    x + offset,
                    d.reference_r[blind],
                    s=30,
                    marker="x",
                    color=style.INK,
                    linewidth=1.0,
                    zorder=4,
                )
        if any(f.any() for f in d.flagged.values()):
            handles.append(_dot(style.INK_2, "large-residual flag", hollow=True))
        if d.reference_r is not None:
            handles.append(
                Line2D([], [], marker="x", linestyle="none", color=style.INK, label="lab fit.npz")
            )
        style.reference_line(ax, d.gate_r, f"threshold {d.gate_r:.2f}")
        low = min(float(min(v.min() for v in d.r.values())), d.gate_r)
        ax.set_ylim(max(-1.0, low - 0.05), 1.0 + 0.01)
        ax.set_xlim(-0.7, m - 0.3)
        _index_ticks(ax, m)
        ax.set_xlabel("Camera detector")
        ax.set_ylabel("Pearson r, measured vs predicted")
        fig.legend(handles=handles, loc="outside lower center", ncols=len(handles))
        return style.save(fig, path, title)


def _dot(color: str, label: str, hollow: bool = False) -> Line2D:
    return Line2D(
        [],
        [],
        marker="o",
        linestyle="none",
        markersize=6,
        label=label,
        markerfacecolor=style.SURFACE if hollow else color,
        markeredgecolor=color,
    )


def tm_scatter(d: TmData, title: str, path: Path) -> Path:
    """Predicted vs measured intensity on the blind sets: worst and best detector."""
    with style.styled():
        fig = style.new_figure(width=7.2, height=3.9)
        axes = fig.subplots(1, 2)
        for ax, (j, role) in zip(axes, ((d.worst, "worst"), (d.best, "best")), strict=True):
            lo, hi = np.inf, -np.inf
            for k, blind in enumerate(BLIND_SETS):
                obs, pred = d.observed[blind][:, j], d.predicted[blind][:, j]
                ax.scatter(
                    obs,
                    pred,
                    s=10,
                    color=style.SERIES[k],
                    alpha=0.6,
                    linewidth=0,
                    label=_BLIND_LABEL[blind],
                )
                lo = min(lo, float(obs.min()), float(pred.min()))
                hi = max(hi, float(obs.max()), float(pred.max()))
            pad = 0.04 * (hi - lo or 1.0)
            ax.plot(
                [lo - pad, hi + pad],
                [lo - pad, hi + pad],
                color=style.INK_2,
                linewidth=1.0,
                linestyle=(0, (5, 3)),
                zorder=1.5,
            )
            ax.set_xlim(lo - pad, hi + pad)
            ax.set_ylim(lo - pad, hi + pad)
            ax.set_aspect("equal")
            ax.set_title(f"Detector {j} ({role}), r = {d.min_r[j]:.3f}", loc="left")
            ax.set_xlabel(f"Measured intensity ({d.unit})")
            ax.set_ylabel(f"Predicted intensity ({d.unit})")
        axes[0].legend(loc="upper left", markerscale=2)
        return style.save(fig, path, title)


def tm_correlation(d: TmCorrelationData, title: str, path: Path) -> Path:
    """Row correlation of the retrieved TM with the simulated truth, one dot per output."""
    m = d.r.size
    with style.styled():
        fig = style.new_figure()
        ax = fig.add_subplot()
        ax.scatter(
            np.arange(m),
            d.r,
            s=30,
            color=style.SERIES[0],
            edgecolor=style.SURFACE,
            linewidth=1.0,
            zorder=3,
        )
        style.reference_line(ax, d.mean, f"mean {d.mean:.3f}")
        ax.set_ylim(max(0.0, float(d.r.min()) - 0.05), 1.0 + 0.01)
        ax.set_xlim(-0.8, m - 0.2)
        ax.set_xlabel("Camera output (mode)")
        ax.set_ylabel("Row correlation with true TM")
        _index_ticks(ax, m)
        return style.save(fig, path, title)
