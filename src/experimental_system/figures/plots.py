"""Figure drawing: one function per figure, data (figures.data) + title -> PNG file.

Axis labels are English with units (scientific norm); the title is the conclusion produced
by figures.captions. Nothing here computes a scientific number: every value plotted is
already in the data object.
"""

from pathlib import Path

import numpy as np
from matplotlib import patheffects
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator

from experimental_system.figures import style
from experimental_system.figures.data import (
    BLIND_SETS,
    CriteriaData,
    IsingData,
    LabIsingData,
    RegistrationData,
    SeriesData,
    SignalData,
    StabilityData,
    TmCorrelationData,
    TmData,
)
from experimental_system.scientific_core import slm_masks

_BLIND_LABEL = {"blind_full": "blind_full (codes 0-255)", "blind_half": "blind_half (codes 0-127)"}


def _index_ticks(ax: Axes, n: int, axis: str = "x") -> None:
    step = 1 if n <= 20 else max(1, n // 16)
    ticks = list(range(0, n, step))
    (ax.set_xticks if axis == "x" else ax.set_yticks)(ticks)


# --- transmission matrix ---------------------------------------------------------------------


def tm_power(d: TmData, title: str, path: Path) -> Path:
    """Heat map of the coupling power [detector, input]; own-input cells outlined.

    A TM that fails the correlation gate is drawn in greys under a "rejected" label: its
    couplings are a fit artefact, not a physical map, and must not look like one.
    """
    m, n = d.power.shape
    rejected = d.trusted is False
    with style.styled():
        fig = style.new_figure(width=6.0, height=5.4)
        ax = fig.add_subplot()
        ax.grid(False)
        vmax = max(float(d.power.max()), 1.0 / n)
        cmap = style.REJECTED if rejected else style.SEQUENTIAL
        image = ax.imshow(d.power, cmap=cmap, vmin=0.0, vmax=vmax, aspect="equal")
        if rejected:
            ax.text(
                0.5,
                0.5,
                "TM rejected —\ncouplings not physically interpretable",
                transform=ax.transAxes,
                ha="center",
                va="center",
                rotation=45,  # a stamp across the anti-diagonal, clear of the outlines
                fontsize=12,
                fontweight="bold",
                color=style.BAD,
                # no fill, only a white halo around the letters: cells keep their true shade
                path_effects=[patheffects.withStroke(linewidth=3, foreground=style.SURFACE)],
                bbox={"facecolor": "none", "edgecolor": style.BAD, "linewidth": 1.2},
                zorder=6,
            )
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


def _cell_outline(
    row: int, col: int, color: str, inset: float = 0.0, linewidth: float = 0.8
) -> Rectangle:
    """Outline of one image cell (``inset`` in cell units keeps it clear of cell gaps)."""
    size = 1.0 - 2 * inset
    return Rectangle(
        (col - 0.5 + inset, row - 0.5 + inset),
        size,
        size,
        fill=False,
        edgecolor=color,
        linewidth=linewidth,
        zorder=5,
    )


def tm_blind_r(d: TmData, title: str, path: Path) -> Path:
    """r per detector on both blind sets, threshold line; hollow = large-residual flag."""
    m = d.n_detectors
    x = np.arange(m)
    with style.styled():
        fig = style.new_figure(width=7.6, height=4.0)  # room for a title that names flags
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
        ncols = len(handles) if len(handles) <= 3 else 2
        fig.legend(handles=handles, loc="outside lower center", ncols=ncols)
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
            # one range and one set of ticks on both axes: y = x is the true diagonal
            limits = (lo - pad, hi + pad)
            locator = MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10])
            ticks = [t for t in locator.tick_values(*limits) if limits[0] <= t <= limits[1]]
            ax.set_xlim(limits)
            ax.set_ylim(limits)
            ax.set_xticks(ticks)
            ax.set_yticks(ticks)
            ax.set_aspect("equal", adjustable="box")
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


# --- voltage series --------------------------------------------------------------------------

_APPROACH = ((True, "up (from below)"), (False, "down (from above)"))


def series_locality(d: SeriesData, title: str, path: Path) -> Path:
    """Locality D vs voltage per approach; filled = trusted point, hollow = not trusted."""
    with style.styled():
        fig = style.new_figure()
        ax = fig.add_subplot()
        handles = []
        for k, (up, label) in enumerate(_APPROACH):
            pts = sorted(
                (p for p in d.points if p.up is up and p.locality_d is not None),
                key=lambda p: p.voltage,
            )
            if not pts:
                continue
            color = style.SERIES[k]
            v = np.array([p.voltage for p in pts])
            dd = np.array([p.locality_d for p in pts], dtype=np.float64)
            ok = np.array([p.trusted for p in pts])
            ax.plot(v, dd, color=color, linewidth=1.5, alpha=0.5, zorder=2)
            ax.scatter(
                v[ok],
                dd[ok],
                s=48,
                color=color,
                edgecolor=style.SURFACE,
                linewidth=1.5,
                zorder=3,
            )
            ax.scatter(
                v[~ok],
                dd[~ok],
                s=48,
                facecolor=style.SURFACE,
                edgecolor=color,
                linewidth=1.5,
                zorder=3,
            )
            handles.append(_dot(color, label))
            for p in pts:
                if p.outside:
                    ax.annotate(
                        "outside validated range",
                        xy=(p.voltage, p.locality_d),
                        xytext=(-10, 0),
                        textcoords="offset points",
                        ha="right",
                        va="center",
                        fontsize=8,
                        color=style.INK_2,
                    )
        if any(not p.trusted for p in d.points):
            handles.append(_dot(style.INK_2, "not trusted", hollow=True))
        voltages = sorted({p.voltage for p in d.points})
        if len(voltages) == 1:  # e.g. voltage_history: one voltage, two approaches
            ax.set_xticks(voltages)
            ax.set_xlim(voltages[0] - 1.0, voltages[0] + 1.0)
        ax.set_xlabel("Cell voltage (Vpp)")
        ax.set_ylabel("Locality D (diagonal power fraction)")
        ax.set_ylim(bottom=0.0)
        fig.legend(handles=handles, loc="outside lower center", ncols=len(handles))
        return style.save(fig, path, title)


def series_gates(d: SeriesData, title: str, path: Path) -> Path:
    """Points per approach: total, correlation gate, joint gate, trusted."""
    categories = ("points", "correlation gate", "joint gate", "trusted")
    groups = [(k, label, d.counts(up)) for k, (up, label) in enumerate(_APPROACH)]
    groups = [g for g in groups if g[2].total]
    x = np.arange(len(categories))
    width = 0.16  # about 24 px per bar at the default figure size
    with style.styled():
        fig = style.new_figure()
        ax = fig.add_subplot()
        for i, (k, label, c) in enumerate(groups):
            values = (c.total, c.correlation, c.joint, c.trusted)
            offset = (i - (len(groups) - 1) / 2) * width
            bars = ax.bar(
                x + offset,
                values,
                width=width * 0.9,
                color=style.SERIES[k],
                label=label,
                linewidth=0,
            )
            ax.bar_label(bars, padding=2, fontsize=9, color=style.INK)
        ax.set_xticks(x, categories)
        ax.set_ylabel("Number of points")
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(axis="x", visible=False)
        ax.margins(y=0.15)
        fig.legend(loc="outside lower center", ncols=len(groups))
        return style.save(fig, path, title)


# --- stability -------------------------------------------------------------------------------


def stability(d: StabilityData, title: str, path: Path) -> Path:
    """r of every frame vs the first one over time, threshold, and the part that decides.

    With a settle window (voltage_history) the decision is r vs the window's first frame:
    that curve is drawn bold inside the shaded window, the whole-record curve stays thin.
    """
    with style.styled():
        fig = style.new_figure()
        ax = fig.add_subplot()
        end = max(float(t.times[-1]) for t in d.traces)
        if d.settle_window is not None:
            ax.axvspan(
                end - d.settle_window, end, color=style.GRID, alpha=0.6, linewidth=0, zorder=0
            )
            ax.annotate(
                f"settle window ({d.settle_window:g} s)",
                xy=(end - d.settle_window, 0.0),
                xycoords=("data", "axes fraction"),
                xytext=(4, 4),
                textcoords="offset points",
                fontsize=8,
                color=style.INK_2,
            )
        lows = [d.r_settled]
        for k, t in enumerate(d.traces):
            color = style.SERIES[k]
            status = f"{'settled' if t.settled else 'not settled'}, r = {t.r_tail:.3f}"
            label = f"{t.label}: {status}"
            if t.r_window is None:
                ax.plot(t.times, t.r_first, color=color, label=label, zorder=2)
                end_t, end_r = float(t.times[-1]), float(t.r_first[-1])
            else:
                ax.plot(t.times, t.r_first, color=color, linewidth=1.0, alpha=0.45, zorder=2)
                ax.plot(
                    t.times[t.window_start :],
                    t.r_window,
                    color=color,
                    linewidth=2.0,
                    label=label,
                    zorder=2.5,
                )
                end_t, end_r = float(t.times[-1]), float(t.r_window[-1])
                lows.append(float(t.r_window.min()))
            lows.append(float(t.r_first.min()))
            ax.scatter(
                [end_t],
                [end_r],
                s=40,
                color=color,
                edgecolor=style.SURFACE,
                linewidth=1.5,
                zorder=3,
            )
        style.reference_line(ax, d.r_settled, f"threshold {d.r_settled:.2f}", at_start=True)
        ax.set_ylim(min(lows) - 0.05, 1.0 + 0.02)
        ax.set_xlim(0.0, end * 1.01)
        ax.set_xlabel("Time since start of record (s)")
        ylabel = "Pearson r to the first frame"
        if d.settle_window is not None:
            ylabel += "\n(bold: to the first frame of the window)"
        ax.set_ylabel(ylabel)
        fig.legend(loc="outside lower center", ncols=len(d.traces))
        return style.save(fig, path, title)


# --- Ising -----------------------------------------------------------------------------------


def ising_signal(d: IsingData, title: str, path: Path) -> Path:
    """Best-so-far measured target signal per optimisation step; the best replica stands out."""
    best_final = int(np.argmax(d.trajectories[:, -1]))
    steps = np.arange(d.trajectories.shape[1])
    with style.styled():
        fig = style.new_figure()
        ax = fig.add_subplot()
        others = [k for k in range(d.trajectories.shape[0]) if k != best_final]
        for i, k in enumerate(others):
            ax.plot(
                steps,
                d.trajectories[k],
                color=style.INK_2,
                linewidth=1.0,
                alpha=0.45,
                label="other replicas" if i == 0 else None,
                zorder=2,
            )
        ax.plot(
            steps,
            d.trajectories[best_final],
            color=style.SERIES[0],
            label=f"best replica ({best_final})",
            zorder=3,
        )
        ax.set_xlabel("Optimisation step")
        ax.set_ylabel(f"Target signal, best so far ({d.signal_unit or 'a.u.'})")
        ax.set_xlim(0, steps[-1] if steps[-1] > 0 else 1)
        if others:
            fig.legend(loc="outside lower center", ncols=2)
        return style.save(fig, path, title)


def ising_energy(d: IsingData, title: str, path: Path) -> Path:
    """Exact energy of every replica's final spins; dashed: exact ground-state energy."""
    r = d.energies.size
    x = np.arange(r)
    with style.styled():
        fig = style.new_figure()
        ax = fig.add_subplot()
        ax.scatter(
            x,
            d.energies,
            s=48,
            color=style.SERIES[0],
            edgecolor=style.SURFACE,
            linewidth=1.5,
            zorder=3,
        )
        ax.annotate(
            f"best {d.energies[d.best]:.3g}",
            xy=(d.best, d.energies[d.best]),
            xytext=(6, -12),
            textcoords="offset points",
            fontsize=8,
            color=style.INK,
        )
        lows = [float(d.energies.min())]
        if d.energy_min is not None:
            style.reference_line(ax, d.energy_min, f"exact minimum {d.energy_min:.3g}")
            lows.append(d.energy_min)
        low, high = min(lows), float(d.energies.max())
        pad = 0.15 * (high - low or abs(low) or 1.0)
        ax.set_ylim(low - pad, high + pad)
        ax.set_xlim(-0.6, r - 0.4)
        ax.set_xticks(x if r <= 20 else x[:: max(1, r // 10)])
        ax.set_xlabel("Replica")
        ax.set_ylabel(r"Ising energy $H = -s^{T} J s$ (model units)")
        return style.save(fig, path, title)


def ising_spins(d: IsingData, title: str, path: Path) -> Path:
    """Best spins on the SLM macro-pixel grid; next to them the exact ground state."""
    panels = [("Best replica", d.best_spins)]
    if d.ground_spins is not None:
        panels.append(("Exact ground state", d.ground_spins))
    side = d.grid_side
    shape = (side, side) if side is not None else (1, d.n_spins)
    cmap = ListedColormap([style.SERIES[1], style.SERIES[0]])  # -1 orange, +1 blue
    with style.styled():
        width = 3.4 * len(panels) if side is not None else 7.0
        fig = style.new_figure(width=max(width, 4.8), height=3.9 if side is not None else 2.2)
        axes = fig.subplots(1, len(panels), squeeze=False)[0]
        for ax, (name, spins) in zip(axes, panels, strict=True):
            grid = spins.reshape(shape)
            ax.imshow(grid, cmap=cmap, vmin=-1, vmax=1, aspect="equal")
            ax.grid(False)
            for (i, j), s in np.ndenumerate(grid):
                ax.text(
                    j,
                    i,
                    "+" if s > 0 else "\N{MINUS SIGN}",
                    ha="center",
                    va="center",
                    fontsize=10 if side is not None and side <= 8 else 7,
                    color=style.SURFACE,
                )
            if d.ground_spins is not None and name == "Exact ground state":
                differ = (d.best_spins != d.ground_spins).reshape(shape)
                for i, j in zip(*np.nonzero(differ), strict=True):
                    ax.add_patch(_cell_outline(int(i), int(j), style.INK, inset=0.1, linewidth=2.0))
            for k in range(1, shape[0]):  # surface gap between touching cells
                ax.axhline(k - 0.5, color=style.SURFACE, linewidth=2.0)
            for k in range(1, shape[1]):
                ax.axvline(k - 0.5, color=style.SURFACE, linewidth=2.0)
            ax.set_title(name, loc="left")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
        if side is not None:
            axes[0].set_xlabel("SLM macro-pixel column")
            axes[0].set_ylabel("SLM macro-pixel row")
        handles = [
            _square(style.SERIES[0], "+1 (phase 0)"),
            _square(style.SERIES[1], "-1 (phase \N{GREEK SMALL LETTER PI})"),
        ]
        if d.ground_spins is not None and (d.best_spins != d.ground_spins).any():
            handles.append(
                Line2D(
                    [],
                    [],
                    marker="s",
                    linestyle="none",
                    markersize=9,
                    markerfacecolor=style.SURFACE,
                    markeredgecolor=style.INK,
                    label="differs from best replica",
                )
            )
        fig.legend(handles=handles, loc="outside lower center", ncols=len(handles))
        return style.save(fig, path, title)


def lab_ising_mask(d: LabIsingData, title: str, path: Path) -> Path:
    """The best replica and the exact ground state as the lab's SLM mask: the 16 zones at
    their raster positions (zone 0 bottom left), coloured by spin, code 0 around them."""
    panels = [("Best replica", d.best_spins), ("Exact ground state (true T)", d.ground_spins)]
    differ = d.best_spins != d.ground_spins
    with style.styled():
        fig = style.new_figure(width=7.6, height=3.4)
        axes = fig.subplots(1, 2)
        for ax, (name, spins) in zip(axes, panels, strict=True):
            ax.add_patch(
                Rectangle(
                    (0, 0), slm_masks.WIDTH_PX, slm_masks.HEIGHT_PX, color=style.GRID, zorder=0
                )
            )
            for zone in range(slm_masks.N_ZONES):
                x0, x1, y0, y1 = slm_masks.zone_bounds(zone)
                up = spins[zone] > 0
                ax.add_patch(
                    Rectangle(
                        (x0, y0),
                        x1 - x0,
                        y1 - y0,
                        facecolor=style.SERIES[0] if up else style.SERIES[1],
                        edgecolor=style.SURFACE,
                        linewidth=1.5,
                    )
                )
                if name != "Best replica" and differ[zone]:
                    ax.add_patch(
                        Rectangle(
                            (x0 + 12, y0 + 8),
                            x1 - x0 - 24,
                            y1 - y0 - 16,
                            fill=False,
                            edgecolor=style.INK,
                            linewidth=2.0,
                        )
                    )
                sign = "+" if up else "\N{MINUS SIGN}"
                ax.text(
                    (x0 + x1) / 2,
                    (y0 + y1) / 2,
                    f"{zone} {sign}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color=style.SURFACE,
                )
            ax.set_xlim(0, slm_masks.WIDTH_PX)
            ax.set_ylim(slm_masks.HEIGHT_PX, 0)  # raster rows grow downwards
            ax.set_aspect("equal")
            ax.grid(False)
            ax.set_title(name, loc="left")
            ax.set_xlabel("SLM x (px)")
        axes[0].set_ylabel("SLM y (px)")
        handles = [
            _square(style.SERIES[0], "+1 (code 0, phase 0)"),
            _square(style.SERIES[1], "-1 (code 128, phase \N{GREEK SMALL LETTER PI})"),
            _square(style.GRID, "outside the zones: code 0"),
        ]
        if differ.any():
            handles.append(
                Line2D(
                    [],
                    [],
                    marker="s",
                    linestyle="none",
                    markersize=9,
                    markerfacecolor=style.SURFACE,
                    markeredgecolor=style.INK,
                    label="differs from best replica",
                )
            )
        fig.legend(handles=handles, loc="outside lower center", ncols=2)
        return style.save(fig, path, title)


_DIVERGING = LinearSegmentedColormap.from_list(
    "expsys_diverging", [style.SERIES[1], style.SURFACE, style.SERIES[0]]
)


def lab_ising_couplings(d: LabIsingData, title: str, path: Path) -> Path:
    """J by the calibrated T^, by the true T at calibration and at optimisation, each
    scaled by its own max |J| (T^ is in camera units; the minimum ignores the scale)."""
    if d.coupling_estimate is None or d.coupling_cal is None:
        raise ValueError("lab_ising_couplings needs a calibration (T^ and T at calibration)")
    panels = [
        ("J from T^ (calibrated)", d.coupling_estimate),
        ("J from true T, calibration", d.coupling_cal),
        ("J from true T, optimisation", d.coupling_opt),
    ]
    with style.styled():
        fig = style.new_figure(width=9.0, height=3.4)
        axes = fig.subplots(1, 3)
        image = None
        for ax, (name, j) in zip(axes, panels, strict=True):
            image = ax.imshow(j / np.abs(j).max(), cmap=_DIVERGING, vmin=-1, vmax=1, aspect="equal")
            ax.grid(False)
            ax.set_title(name, loc="left", fontsize=9)
            ticks = list(range(0, j.shape[0], 3))
            ax.set_xticks(ticks)
            ax.set_yticks(ticks)
            ax.set_xlabel("zone j")
        axes[0].set_ylabel("zone i")
        if image is not None:
            fig.colorbar(image, ax=list(axes), shrink=0.8, label="J / max |J|")
        return style.save(fig, path, title)


def _square(color: str, label: str) -> Line2D:
    return Line2D([], [], marker="s", linestyle="none", markersize=9, color=color, label=label)


# --- signal ----------------------------------------------------------------------------------


def signal(d: SignalData, title: str, path: Path) -> Path:
    """SNR, signal level and saturation per procedure, one panel each (one axis per measure).

    Level and saturation keep their natural scales (0..1 of the 8-bit range, at least 0..1 %)
    so a dim or barely clipped measurement looks small, not full-scale.
    """
    labels = [r.label for r in d.rows]
    y = np.arange(len(labels))
    saturation = [None if r.saturation is None else 100 * r.saturation for r in d.rows]
    panels: list[tuple[str, str, list[float | None], str, float | None]] = [
        ("snr", "SNR (mean / noise)", [r.snr for r in d.rows], "{:.1f}", None),
        (
            "signal_level",
            "Signal level (fraction of 255)",
            [r.signal_level for r in d.rows],
            "{:.2f}",
            1.0,
        ),
        (
            "saturation_fraction",
            "Saturated values (%)",
            saturation,
            "{:.2f}",
            max([1.0] + [v for v in saturation if v is not None]),
        ),
    ]
    with style.styled():
        fig = style.new_figure(width=7.6, height=1.3 + 0.4 * len(labels))
        axes = fig.subplots(1, 3, sharey=True)
        for ax, (metric, xlabel, values, fmt, upper) in zip(axes, panels, strict=True):
            present = [(i, v) for i, v in enumerate(values) if v is not None]
            bars = ax.barh(
                [y[i] for i, _ in present],
                [v for _, v in present],
                height=0.3,
                color=style.SERIES[0],
                linewidth=0,
            )
            ax.bar_label(
                bars,
                labels=[fmt.format(v) for _, v in present],
                padding=3,
                fontsize=8,
                color=style.INK,
            )
            top = upper if upper is not None else max(v for _, v in present)
            if metric in d.thresholds:
                c = d.thresholds[metric]
                target = 100 * c.target if metric == "saturation_fraction" else c.target
                style.reference_line(ax, target, f"{c.op} {target:g}", horizontal=False)
                top = max(top, target)
            ax.set_xlim(0.0, top * 1.25)  # room for the value labels
            if upper is not None and metric not in d.thresholds:
                ax.set_xticks(np.linspace(0.0, upper, 5))  # ticks stop at the natural bound
            ax.set_xlabel(xlabel)
            ax.grid(axis="y", visible=False)
        axes[0].set_yticks(y, labels)
        axes[0].set_ylim(len(labels) - 0.5, -0.5)  # execution order top to bottom
        return style.save(fig, path, title)


# --- criteria across iterations --------------------------------------------------------------


def criteria(d: CriteriaData, title: str, path: Path) -> Path:
    """One small panel per success criterion: value per iteration, dashed target,
    green circle = met, red cross = not met (shape and colour, never colour alone)."""
    n = len(d.series)
    cols = min(n, 3)
    rows = -(-n // cols)
    x = np.arange(len(d.iterations))
    with style.styled():
        fig = style.new_figure(width=max(3.4 * cols, 4.8), height=0.4 + 2.6 * rows)
        axes = fig.subplots(rows, cols, squeeze=False).ravel()
        for ax, s in zip(axes, d.series, strict=False):
            c = s.criterion
            pts = [
                (i, v, p)
                for i, (v, p) in enumerate(zip(s.observed, s.passed, strict=True))
                if v is not None
            ]
            if len(pts) > 1:
                ax.plot(
                    [i for i, _, _ in pts],
                    [v for _, v, _ in pts],
                    color=style.SERIES[0],
                    linewidth=1.5,
                    zorder=2,
                )
            for i, v, passed in pts:
                if passed:
                    ax.scatter(
                        [i],
                        [v],
                        s=64,
                        color=style.GOOD,
                        edgecolor=style.SURFACE,
                        linewidth=1.5,
                        zorder=3,
                    )
                else:
                    ax.scatter(
                        [i],
                        [v],
                        s=64,
                        marker="X",
                        color=style.BAD,
                        edgecolor=style.SURFACE,
                        linewidth=1.0,
                        zorder=3,
                    )
            style.reference_line(ax, c.target, f"target {c.op} {c.target:g}")
            values = [v for _, v, _ in pts] + [c.target]
            low, high = min(values), max(values)
            pad = 0.15 * (high - low or abs(high) or 1.0)
            ax.set_ylim(low - pad, high + 2 * pad)
            ax.set_xticks(x, [f"it {it}" for it in d.iterations])
            ax.set_xlim(-0.5, len(x) - 0.5)
            ax.set_title(c.metric, loc="left", fontsize=9, color=style.INK)
            ax.set_xlabel("Iteration")
        for ax in axes[n:]:
            ax.set_visible(False)
        fig.legend(
            handles=[
                Line2D(
                    [],
                    [],
                    marker="o",
                    linestyle="none",
                    markersize=7,
                    color=style.GOOD,
                    label="criterion met",
                ),
                Line2D(
                    [],
                    [],
                    marker="X",
                    linestyle="none",
                    markersize=7,
                    color=style.BAD,
                    label="not met",
                ),
            ],
            loc="outside lower center",
            ncols=2,
        )
        return style.save(fig, path, title)


# --- registration ----------------------------------------------------------------------------


def registration(d: RegistrationData, title: str, path: Path) -> Path:
    """Camera frame with numbered detector windows; zoomed crops around each window.

    The frame and every crop share one grey scale (0..display_max): a dark crop is a dark
    window, not a crop stretched differently. Each crop is titled with its window mean.
    """
    height, width = d.image.shape
    vmax = d.display_max
    means = d.window_means
    n = d.n_windows
    crop_cols = min(n, 8)
    crop_rows = -(-n // crop_cols) if d.crop_half is not None else 0
    frame_w = 9.6
    frame_h = min(6.0, max(2.5, frame_w * height / width))
    if d.crop_half is None:  # frame only: width follows the frame's aspect ratio
        frame_w = min(frame_w, max(4.0, frame_h * width / height))
    with style.styled():
        fig = style.new_figure(width=frame_w + 1.4, height=frame_h + 1.3 * crop_rows + 0.6)
        grid = fig.add_gridspec(
            1 + crop_rows, crop_cols, height_ratios=[frame_h] + [1.3] * crop_rows
        )
        ax = fig.add_subplot(grid[0, :])
        image = ax.imshow(d.image, cmap="gray", vmin=0.0, vmax=vmax, interpolation="nearest")
        ax.grid(False)
        h = d.half_window
        tiny = d.crop_half is not None  # small windows in a big frame
        for k, (x, y) in enumerate(d.centres):
            ax.add_patch(
                Rectangle(
                    (x - h, y - h),
                    2 * h,
                    2 * h,
                    fill=False,
                    edgecolor=style.SERIES[1],
                    linewidth=1.2,
                    zorder=4,
                )
            )
            if tiny:  # a ring makes a 3 x 3 window visible in a full frame
                ax.scatter(
                    [x],
                    [y],
                    s=260,
                    facecolor="none",
                    edgecolor=style.SERIES[1],
                    linewidth=1.2,
                    zorder=4,
                )
            ax.annotate(
                str(k),
                xy=(x, y),
                xytext=(10, 10) if tiny else (0, 0),
                textcoords="offset points",
                ha="center",
                va="center",
                fontsize=8 if tiny else 7,
                color=style.INK,
                bbox=_label_box(),
                zorder=5,
            )
        unit = "mode" if d.simulated else "pixel"  # the simulated camera has one value per mode
        ax.set_xlabel(f"Camera x ({unit})")
        ax.set_ylabel(f"Camera y ({unit})")
        bar = fig.colorbar(image, ax=ax, shrink=0.9)
        bar.set_label(f"Camera signal ({d.unit})")
        bar.outline.set_visible(False)
        if d.crop_half is not None:
            c = d.crop_half
            for k in range(n):
                cax = fig.add_subplot(grid[1 + k // crop_cols, k % crop_cols])
                cax.set_xticks([])
                cax.set_yticks([])
                cax.grid(False)
                for spine in cax.spines.values():
                    spine.set_visible(False)
                x, y = d.centres[k]
                cx, cy = int(round(x)), int(round(y))
                crop = np.full((2 * c + 1, 2 * c + 1), np.nan)
                y0, x0 = cy - c, cx - c
                sy0, sx0 = max(y0, 0), max(x0, 0)
                sy1, sx1 = min(cy + c + 1, height), min(cx + c + 1, width)
                if sy1 > sy0 and sx1 > sx0:
                    crop[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0] = d.image[sy0:sy1, sx0:sx1]
                cax.imshow(
                    crop,
                    cmap="gray",
                    vmin=0.0,
                    vmax=vmax,
                    interpolation="nearest",
                    extent=(x0 - 0.5, x0 + 2 * c + 0.5, y0 + 2 * c + 0.5, y0 - 0.5),
                )
                cax.add_patch(
                    Rectangle(
                        (x - h, y - h),
                        2 * h,
                        2 * h,
                        fill=False,
                        edgecolor=style.SERIES[1],
                        linewidth=1.5,
                    )
                )
                mean = "outside" if np.isnan(means[k]) else f"{means[k]:.3g} {d.unit}"
                cax.set_title(f"{k}: {mean}", fontsize=8, color=style.INK, pad=2)
        return style.save(fig, path, title)


def _label_box() -> dict[str, object]:
    return {"facecolor": style.SURFACE, "edgecolor": "none", "pad": 0.8, "alpha": 0.8}
