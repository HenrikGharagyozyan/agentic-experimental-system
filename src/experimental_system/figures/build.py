"""Build every figure of a run: data -> title/caption -> PNG in ``runs/<id>/figures/``.

A figure that fails to build never breaks the run or the report: the error is logged and
listed in the report, the other figures are still drawn.
"""

import logging
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from experimental_system.figures import captions, plots
from experimental_system.figures.captions import FigureText
from experimental_system.figures.data import (
    ArrayLoader,
    IterationData,
    criteria_data,
    iteration_data,
)
from experimental_system.schemas.state import ExperimentState

FIGURES_DIR = "figures"

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class FigureRef:
    path: str  # relative to the run directory, e.g. "figures/it00_s3_tm_power.png"
    iteration: int | None  # None: a run-level figure (criteria across iterations)
    title: str
    caption: str


@dataclass(frozen=True)
class FigureSet:
    figures: list[FigureRef] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    def for_iteration(self, iteration: int | None) -> list[FigureRef]:
        return [f for f in self.figures if f.iteration == iteration]


# (file stem, data, text function, plot function) for one figure
_Job = tuple[str, Any, Callable[[Any], FigureText], Callable[[Any, str, Path], Path]]


def _iteration_jobs(data: IterationData) -> Iterator[_Job]:
    """Figures of one iteration, in the order they appear in the report."""
    it = f"it{data.iteration:02d}"
    for step, reg in data.registration:
        yield f"{it}_{step}_registration", reg, captions.registration, plots.registration
    for step, tm in data.tm:
        yield f"{it}_{step}_tm_power", tm, captions.tm_power, plots.tm_power
        yield f"{it}_{step}_tm_blind_r", tm, captions.tm_blind_r, plots.tm_blind_r
        yield f"{it}_{step}_tm_scatter", tm, captions.tm_scatter, plots.tm_scatter
    for step, corr in data.tm_correlation:
        yield f"{it}_{step}_tm_correlation", corr, captions.tm_correlation, plots.tm_correlation
    for step, series in data.series:
        yield (
            f"{it}_{step}_series_locality",
            series,
            captions.series_locality,
            plots.series_locality,
        )
        yield f"{it}_{step}_series_gates", series, captions.series_gates, plots.series_gates
    for step, st in data.stability:
        yield f"{it}_{step}_stability", st, captions.stability, plots.stability
    lab = dict(data.lab_ising)
    for step, ising in data.ising:
        yield f"{it}_{step}_ising_signal", ising, captions.ising_signal, plots.ising_signal
        yield f"{it}_{step}_ising_energy", ising, captions.ising_energy, plots.ising_energy
        if step not in lab:  # lab zones: the mask figure shows the spins where they are
            yield f"{it}_{step}_ising_spins", ising, captions.ising_spins, plots.ising_spins
            continue
        yield (
            f"{it}_{step}_lab_ising_mask",
            lab[step],
            captions.lab_ising_mask,
            plots.lab_ising_mask,
        )
        if lab[step].coupling_estimate is not None:
            yield (
                f"{it}_{step}_lab_ising_couplings",
                lab[step],
                captions.lab_ising_couplings,
                plots.lab_ising_couplings,
            )
    if data.signal is not None:
        yield f"{it}_signal", data.signal, captions.signal, plots.signal


def build_figures(state: ExperimentState, load: ArrayLoader, run_dir: Path) -> FigureSet:
    """Draw every figure of the run into ``run_dir/figures`` (old PNGs there are replaced)."""
    out = run_dir / FIGURES_DIR
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("*.png"):  # generated files only: keep the folder in step with the report
        old.unlink()
    result = FigureSet()

    def draw(job: _Job, iteration: int | None) -> None:
        stem, data, text_of, plot = job
        try:
            text = text_of(data)
            plot(data, text.title, out / f"{stem}.png")
        except Exception as exc:  # a broken figure must not break the report
            log.warning("figure %s failed: %s", stem, exc, exc_info=True)
            result.errors.append(f"{stem}: {type(exc).__name__}: {exc}")
            return
        result.figures.append(
            FigureRef(f"{FIGURES_DIR}/{stem}.png", iteration, text.title, text.caption)
        )

    for record in state.history:
        try:
            data = iteration_data(record, load)
        except Exception as exc:
            log.warning("figure data of iteration %d failed: %s", record.iteration, exc)
            result.errors.append(f"it{record.iteration:02d}: {type(exc).__name__}: {exc}")
            continue
        for job in _iteration_jobs(data):
            draw(job, record.iteration)
    criteria = criteria_data(state)
    if criteria is not None:
        draw(("run_criteria", criteria, captions.criteria, plots.criteria), None)
    return result
