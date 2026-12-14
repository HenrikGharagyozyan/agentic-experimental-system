"""The numbers behind every report figure, extracted deterministically from a run.

No plotting here. Every value comes from the stored measurements and arrays through the
same ``scientific_core`` functions that produce ``Metrics``, so a figure, its caption and
the report tables cannot disagree. An LLM never touches these numbers.

One dataclass per figure family; :func:`iteration_data` collects all of them for one
iteration, :func:`criteria_data` the success criteria across iterations.
"""

import dataclasses
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt

from experimental_system.schemas.execution import Measurement
from experimental_system.schemas.state import ExperimentState, IterationRecord
from experimental_system.schemas.task import SuccessCriterion
from experimental_system.scientific_core import cell_stability, ising, metrics, tm_protocol
from experimental_system.scientific_core.evaluation import (
    array_ref,
    group_by_command,
    is_trusted_point,
    series_points,
    split_slices,
)
from experimental_system.scientific_core.optics import CAMERA_MAX_COUNTS
from experimental_system.scientific_core.signal import signal_quality

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]
SpinArray = npt.NDArray[np.int8]
ArrayLoader = Callable[[str], npt.NDArray[Any]]
Step = dict[str, Measurement]

BLIND_SETS = ("blind_full", "blind_half")


# --- transmission matrix ---------------------------------------------------------------------


@dataclass(frozen=True)
class TmData:
    """One TM measured with the lab protocol: locality and blind-set quality per detector."""

    power: FloatArray  # (M, N) [detector, input], every row sums to 1
    local: FloatArray | None  # (M,) power from the detector's own input (square grids only)
    r: dict[str, FloatArray]  # blind set -> (M,) Pearson r of measured vs predicted
    flagged: dict[str, BoolArray]  # blind set -> (M,) detector has a large-residual flag
    observed: dict[str, FloatArray]  # blind set -> (L, M) measured intensity
    predicted: dict[str, FloatArray]  # blind set -> (L, M) predicted intensity
    unit: str  # intensity unit ("counts" in simulation, "DN" in the lab)
    gate_r: float = tm_protocol.GATE_R
    reference_r: dict[str, FloatArray] | None = None  # the lab's own r (lab script only)
    # blind set -> gate result from tm_protocol.blind_quality (empty: not evaluated)
    correlation_gate: dict[str, bool] = field(default_factory=dict)
    joint_gate: dict[str, bool] = field(default_factory=dict)

    @property
    def n_detectors(self) -> int:
        return int(self.power.shape[0])

    @property
    def locality_d(self) -> float | None:
        return None if self.local is None else float(self.local.mean())

    @property
    def row_max(self) -> FloatArray:
        """(M,) power fraction of each detector's strongest cell (1 = all from one input)."""
        return np.asarray(self.power.max(axis=1), dtype=np.float64)

    @property
    def dominant_share(self) -> float:
        """Mean over detectors of the strongest cell's power fraction (1/N if uniform)."""
        return float(self.row_max.mean())

    @property
    def dominant_on_diagonal(self) -> int | None:
        """Detectors whose strongest cell is their own input (square grids only)."""
        if self.local is None:
            return None
        return int((self.power.argmax(axis=1) == np.arange(self.n_detectors)).sum())

    @property
    def min_r(self) -> FloatArray:
        """(M,) the worse of the two blind sets per detector (the lab judges both)."""
        return np.minimum(self.r["blind_full"], self.r["blind_half"])

    @property
    def worst(self) -> int:
        return int(np.argmin(self.min_r))

    @property
    def best(self) -> int:
        return int(np.argmax(self.min_r))

    @property
    def trusted(self) -> bool | None:
        """Correlation gate passed on both blind sets: only then locality D means something."""
        return all(self.correlation_gate.values()) if self.correlation_gate else None

    def passing(self, blind: str) -> int:
        """Detectors with r >= gate on one blind set."""
        return int((self.r[blind] >= self.gate_r).sum())


def tm_data(
    codes: npt.ArrayLike,
    observed: npt.ArrayLike,
    coefficients: npt.NDArray[Any],
    split: Mapping[str, slice],
    *,
    unit: str = "counts",
    reference_r: dict[str, FloatArray] | None = None,
) -> TmData:
    """Predict with the fitted TM and judge both blind sets, exactly as the metrics do."""
    obs = np.asarray(observed, dtype=np.float64)
    prediction = tm_protocol.predict(
        tm_protocol.field(np.asarray(codes, dtype=np.uint8)), coefficients
    )
    train = obs[split["train"]]
    r, flagged, measured, predicted = {}, {}, {}, {}
    correlation_gate, joint_gate = {}, {}
    for blind in BLIND_SETS:
        o = obs[split[blind]]
        p = np.asarray(prediction[split[blind]], dtype=np.float64)
        quality = tm_protocol.blind_quality(o, p, train)
        r[blind] = quality.r
        flagged[blind] = quality.flags.any(axis=0)
        correlation_gate[blind] = quality.correlation_gate
        joint_gate[blind] = quality.joint_gate
        measured[blind], predicted[blind] = o, p
    power = tm_protocol.coupling_power(coefficients)
    square = power.shape[0] == power.shape[1]
    return TmData(
        power=power,
        local=tm_protocol.local_power(power) if square else None,
        r=r,
        flagged=flagged,
        observed=measured,
        predicted=predicted,
        unit=unit,
        reference_r=reference_r,
        correlation_gate=correlation_gate,
        joint_gate=joint_gate,
    )


def _tm_from_step(step: Step, load: ArrayLoader) -> TmData:
    return tm_data(
        load(array_ref(step, "tm_codes")),
        load(array_ref(step, "tm_observed")),
        load(array_ref(step, "tm_coefficients")),
        split_slices(step),
        unit=step["tm_observed"].unit or "a.u.",
    )


@dataclass(frozen=True)
class TmCorrelationData:
    """A TM retrieved in simulation, compared with the ground truth row by row."""

    r: FloatArray  # (M,) |<t_hat, t>| / (|t_hat| |t|) per output (phase-invariant)

    @property
    def mean(self) -> float:
        return float(self.r.mean())


def _tm_correlation_from_step(step: Step, load: ArrayLoader) -> TmCorrelationData:
    estimate = load(array_ref(step, "tm_estimate"))
    truth = load(array_ref(step, "tm_reference"))
    return TmCorrelationData(r=metrics.row_correlations(estimate, truth))


# --- voltage series --------------------------------------------------------------------------


@dataclass(frozen=True)
class SeriesPoint:
    label: str
    voltage: float  # Vpp
    up: bool  # reached from below
    locality_d: float | None
    correlation_gate: bool | None  # None: no TM at this point
    joint_gate: bool | None
    outside: bool  # above the validated voltage range
    trusted: bool


@dataclass(frozen=True)
class GateCounts:
    total: int
    correlation: int  # correlation gate passed
    joint: int  # joint gate passed
    trusted: int


@dataclass(frozen=True)
class SeriesData:
    points: tuple[SeriesPoint, ...]
    hysteresis_gap: float | None

    @property
    def trusted(self) -> int:
        return sum(p.trusted for p in self.points)

    @property
    def has_tm(self) -> bool:
        return any(p.correlation_gate is not None for p in self.points)

    def counts(self, up: bool) -> GateCounts:
        """Gate counts of the points reached from below (up) or from above."""
        pts = [p for p in self.points if p.up is up]
        return GateCounts(
            total=len(pts),
            correlation=sum(bool(p.correlation_gate) for p in pts),
            joint=sum(bool(p.joint_gate) for p in pts),
            trusted=sum(p.trusted for p in pts),
        )

    @property
    def trusted_locality(self) -> list[float]:
        return [p.locality_d for p in self.points if p.trusted and p.locality_d is not None]


def _gate(values: Mapping[str, float], name: str) -> bool | None:
    return None if name not in values else values[name] == 1.0


def _series_from_step(step: Step, load: ArrayLoader) -> SeriesData:
    points = []
    for label, v in series_points(step, load):
        points.append(
            SeriesPoint(
                label=label,
                voltage=v["voltage"],
                up=v["approach"] > 0,
                locality_d=v.get("locality_d"),
                correlation_gate=_gate(v, "correlation_gate"),
                joint_gate=_gate(v, "joint_gate"),
                outside=v["outside_validated_range"] == 1.0,
                trusted=is_trusted_point(v),
            )
        )
    with_d = [p for p in points if p.locality_d is not None]
    gap = cell_stability.hysteresis_gap(
        [p.voltage for p in with_d],
        [1 if p.up else -1 for p in with_d],
        [p.locality_d for p in with_d if p.locality_d is not None],
        [p.trusted for p in with_d],
    )
    return SeriesData(points=tuple(points), hysteresis_gap=gap)


# --- cell stability --------------------------------------------------------------------------


@dataclass(frozen=True)
class StabilityTrace:
    label: str  # "record", "from below", "from above"
    times: FloatArray  # (K,) s since the start of the record
    r_first: FloatArray  # (K,) r of every frame vs the first one
    r_tail: float  # r that decides "settled" (end vs start of the settle window)
    settled: bool
    window_start: int = 0  # first frame of the settle window (0: the whole record decides)
    r_window: FloatArray | None = None  # (K - window_start,) r vs the window's first frame


@dataclass(frozen=True)
class StabilityData:
    traces: tuple[StabilityTrace, ...]
    r_settled: float
    settle_window: float | None  # s; None: the whole record decides


def _trace(
    label: str,
    frames: npt.NDArray[Any],
    times: FloatArray,
    r_settled: float,
    settle_window: float | None,
) -> StabilityTrace:
    to_first, _ = cell_stability.frame_correlations(frames)
    if settle_window is None:
        st = cell_stability.stability(frames, r_settled)
        return StabilityTrace(label, times, to_first, st.stability_r, st.settled)
    st = cell_stability.stability(frames, r_settled, times, settle_window)
    start = cell_stability.window_start(times, settle_window, len(frames))
    r_window = np.array([cell_stability.pearson(frames[start], f) for f in frames[start:]])
    return StabilityTrace(label, times, to_first, st.stability_r_tail, st.settled, start, r_window)


def _stability_from_step(step: Step, load: ArrayLoader) -> StabilityData:
    r_settled = step["r_settled"].value
    times = np.asarray(load(array_ref(step, "stability_times")), dtype=np.float64)
    if "history_frames" in step:  # voltage_history: one record per approach
        window = step["settle_window"].value
        history = load(array_ref(step, "history_frames"))
        approach = load(array_ref(step, "series_approach"))
        traces = tuple(
            _trace("from below" if a > 0 else "from above", frames, times, r_settled, window)
            for frames, a in zip(history, approach, strict=True)
        )
        return StabilityData(traces, r_settled, window)
    frames = load(array_ref(step, "stability_frames"))
    return StabilityData((_trace("record", frames, times, r_settled, None),), r_settled, None)


# --- Ising -----------------------------------------------------------------------------------


@dataclass(frozen=True)
class IsingData:
    """One optimisation run: measured signal per step, exact energies of the final spins."""

    trajectories: FloatArray  # (R, K) best-so-far measured target signal per replica
    signal_unit: str | None
    energies: FloatArray  # (R,) H = -s^T J s of every replica's final spins (model units)
    best: int  # replica with the lowest energy
    energy_min: float | None  # exact ground-state energy (N <= ising.MAX_EXACT_SPINS)
    best_spins: SpinArray  # (N,)
    ground_spins: SpinArray | None  # (N,) aligned to best_spins by the global flip
    overlap: float | None  # |q| between the best replica and the ground state

    @property
    def n_spins(self) -> int:
        return int(self.best_spins.size)

    @property
    def grid_side(self) -> int | None:
        side = math.isqrt(self.n_spins)
        return side if side * side == self.n_spins else None

    @property
    def energy_gap(self) -> float | None:
        if self.energy_min is None or self.energy_min == 0:
            return None
        return ising.relative_energy_gap(float(self.energies[self.best]), self.energy_min)

    @property
    def at_minimum(self) -> int:
        """Replicas whose energy equals the exact minimum (to rounding)."""
        if self.energy_min is None:
            return 0
        tol = 1e-9 * max(1.0, abs(self.energy_min))
        return int((self.energies <= self.energy_min + tol).sum())


def _ising_from_step(step: Step, load: ArrayLoader) -> IsingData:
    replicas = load(array_ref(step, "ising_replicas")).astype(np.int8)
    trajectories = np.asarray(load(array_ref(step, "ising_trajectories")), dtype=np.float64)
    targets = [int(t) for t in load(array_ref(step, "ising_targets"))]
    coupling = ising.coupling_matrix(
        load(array_ref(step, "tm_reference")), targets, _weights(step, load)
    )
    energies = ising.energy(coupling, replicas)
    best = int(np.argmin(energies))
    best_spins = replicas[best]
    e_min: float | None = None
    ground: SpinArray | None = None
    overlap: float | None = None
    if replicas.shape[1] <= ising.MAX_EXACT_SPINS:
        e_min, ground = ising.exact_ground_state(coupling)
        q = ising.overlap(best_spins, ground)
        if q < 0:  # H(s) = H(-s): show the ground state in the best replica's sign
            ground = (-ground).astype(np.int8)
        overlap = abs(q)
    unit = step["best_target_signal"].unit if "best_target_signal" in step else None
    return IsingData(
        trajectories=trajectories,
        signal_unit=unit,
        energies=np.asarray(energies, dtype=np.float64),
        best=best,
        energy_min=e_min,
        best_spins=best_spins,
        ground_spins=ground,
        overlap=overlap,
    )


def _weights(step: Step, load: ArrayLoader) -> list[float] | None:
    if "ising_weights" not in step:
        return None
    return [float(w) for w in load(array_ref(step, "ising_weights"))]


# --- Ising in the lab's formulation (run_lab_ising) ------------------------------------------


@dataclass(frozen=True)
class LabIsingData:
    """run_lab_ising: spins on the lab's mask zones, and the minima by T^, T_cal and T_opt."""

    target_window: int
    best_spins: SpinArray  # (16,) zone order, the replica with the lowest true energy
    ground_spins: SpinArray  # (16,) exact ground state by T_opt, aligned to best_spins by +-
    replicas_found: int  # replicas whose final spins are the ground state up to +-sigma
    n_replicas: int
    level_gap: float  # (E2 - E1) / |E1| by T_opt
    frame_noise: float  # relative noise of one frame in the window, 1 / snr
    coupling_opt: FloatArray  # J by the true T at the end of the optimisation
    coupling_cal: FloatArray | None = None  # J by the true T at the calibration
    coupling_estimate: FloatArray | None = None  # J by the calibrated T^
    fit: ising.GroundComparison | None = None  # T^ vs T_cal
    drift: ising.GroundComparison | None = None  # T_cal vs T_opt
    level_gap_estimate: float | None = None  # by T^

    @property
    def found_best(self) -> bool:
        return ising.same_up_to_flip(self.best_spins, self.ground_spins)


def _lab_ising_from_step(step: Step, load: ArrayLoader) -> LabIsingData:
    replicas = load(array_ref(step, "ising_replicas")).astype(np.int8)
    targets = [int(t) for t in load(array_ref(step, "ising_targets"))]
    weights = _weights(step, load)
    j_opt = ising.coupling_matrix(load(array_ref(step, "tm_reference")), targets, weights)
    energies = ising.energy(j_opt, replicas)
    best = replicas[int(np.argmin(energies))]
    _, ground = ising.exact_ground_state(j_opt)
    if ising.overlap(best, ground) < 0:
        ground = (-ground).astype(np.int8)
    quality = signal_quality(
        load(array_ref(step, "noise_frames")), load(array_ref(step, "noise_modes"))
    )
    data = LabIsingData(
        target_window=targets[0],
        best_spins=best,
        ground_spins=ground,
        replicas_found=sum(ising.same_up_to_flip(r, ground) for r in replicas),
        n_replicas=len(replicas),
        level_gap=ising.level_gap(j_opt),
        frame_noise=1.0 / quality.snr,
        coupling_opt=j_opt,
    )
    if "ising_tm_estimate" not in step or "ising_tm_calibration" not in step:
        return data
    j_est = ising.coupling_matrix(load(array_ref(step, "ising_tm_estimate")), targets, weights)
    j_cal = ising.coupling_matrix(load(array_ref(step, "ising_tm_calibration")), targets, weights)
    return dataclasses.replace(
        data,
        coupling_cal=j_cal,
        coupling_estimate=j_est,
        fit=ising.compare_ground_states(j_est, j_cal),
        drift=ising.compare_ground_states(j_cal, j_opt),
        level_gap_estimate=ising.level_gap(j_est),
    )


# --- signal quality --------------------------------------------------------------------------


@dataclass(frozen=True)
class SignalRow:
    label: str  # "s4 calibrate"
    snr: float
    signal_level: float  # fraction of the 8-bit range
    saturation: float | None  # fraction of clipped values in that procedure


@dataclass(frozen=True)
class SignalData:
    rows: tuple[SignalRow, ...]
    thresholds: dict[str, SuccessCriterion] = field(default_factory=dict)  # metric -> criterion


SIGNAL_METRICS = ("snr", "signal_level", "saturation_fraction")


def _signal(
    groups: Mapping[str, Step],
    labels: Mapping[str, str],
    criteria: Sequence[SuccessCriterion],
    load: ArrayLoader,
) -> SignalData | None:
    rows = []
    for name, step in groups.items():
        if "noise_frames" not in step or "noise_modes" not in step:
            continue
        q = signal_quality(
            load(array_ref(step, "noise_frames")), load(array_ref(step, "noise_modes"))
        )
        sat = step["saturation_fraction"].value if "saturation_fraction" in step else None
        rows.append(SignalRow(labels.get(name, name), q.snr, q.signal_level, sat))
    if not rows:
        return None
    thresholds = {c.metric: c for c in criteria if c.metric in SIGNAL_METRICS}
    return SignalData(tuple(rows), thresholds)


# --- registration ----------------------------------------------------------------------------


@dataclass(frozen=True)
class RegistrationData:
    """A camera frame with the detector windows on it (are the windows where they belong?)."""

    image: FloatArray  # (H, W) camera frame
    centres: FloatArray  # (K, 2) window centres (x, y) in image pixels; row k = detector k
    half_window: float  # pixels from the centre to the window edge (1.5 for the lab's 3 x 3)
    unit: str  # "counts" (simulation), "DN" (lab)
    clip_level: float  # values >= clip_level are clipped
    crop_half: int | None = None  # half side of the zoomed crops; None: frame only
    simulated: bool = False  # windows are camera modes by construction

    @property
    def n_windows(self) -> int:
        return int(self.centres.shape[0])

    def _bounds(self, k: int) -> tuple[int, int, int, int]:
        """Pixel index ranges [y0, y1) x [x0, x1) of window k (may leave the frame).

        Pixel i spans [i - 0.5, i + 0.5]; the window spans centre +- half_window, so a
        3 x 3 window around pixel (x, y) has half_window = 1.5.
        """
        x, y = self.centres[k]
        h = self.half_window
        return (
            int(round(y - h + 0.5)),
            int(round(y + h - 0.5)) + 1,
            int(round(x - h + 0.5)),
            int(round(x + h - 0.5)) + 1,
        )

    @property
    def inside(self) -> BoolArray:
        """(K,) window lies completely inside the frame."""
        height, width = self.image.shape
        out = []
        for k in range(self.n_windows):
            y0, y1, x0, x1 = self._bounds(k)
            out.append(y0 >= 0 and x0 >= 0 and y1 <= height and x1 <= width)
        return np.asarray(out, dtype=np.bool_)

    def _pixels(self, k: int) -> FloatArray:
        y0, y1, x0, x1 = self._bounds(k)
        return self.image[max(y0, 0) : max(y1, 0), max(x0, 0) : max(x1, 0)]

    @property
    def window_means(self) -> FloatArray:
        """(K,) mean value inside each window (NaN if the window is outside the frame)."""
        return np.array(
            [
                float(px.mean()) if px.size else np.nan
                for px in map(self._pixels, range(self.n_windows))
            ]
        )

    @property
    def display_max(self) -> float:
        """Top of the one grey scale 0..display_max shared by the frame and every crop."""
        return max(float(self.image.max()), 1.0)

    @property
    def clipped_pixels(self) -> int:
        """Pixels at or above the clip level inside all windows."""
        return sum(int((self._pixels(k) >= self.clip_level).sum()) for k in range(self.n_windows))


def registration_data(
    image: npt.ArrayLike,
    centres: npt.ArrayLike,
    *,
    half_window: float,
    unit: str,
    clip_level: float = float(CAMERA_MAX_COUNTS),
    crop_half: int | None = None,
    simulated: bool = False,
) -> RegistrationData:
    img = np.asarray(image, dtype=np.float64)
    c = np.asarray(centres, dtype=np.float64)
    if img.ndim != 2:
        raise ValueError(f"need a 2-D camera frame, got shape {img.shape}")
    if c.ndim != 2 or c.shape[1] != 2:
        raise ValueError(f"centres must be (K, 2) (x, y), got shape {c.shape}")
    return RegistrationData(img, c, half_window, unit, clip_level, crop_half, simulated)


def _registration_from_step(step: Step, load: ArrayLoader) -> RegistrationData | None:
    """The simulated camera returns one value per mode on a square grid: each mode is one
    detector window by construction. None if the frame is not a square grid."""
    frame = np.asarray(load(array_ref(step, "frame")), dtype=np.float64).ravel()
    side = math.isqrt(frame.size)
    if side * side != frame.size:
        return None
    modes = np.arange(frame.size)
    centres = np.stack([modes % side, modes // side], axis=1)
    return registration_data(
        frame.reshape(side, side),
        centres,
        half_window=0.5,
        unit=step["frame"].unit or "counts",
        simulated=True,
    )


# --- one iteration ---------------------------------------------------------------------------


@dataclass(frozen=True)
class IterationData:
    """Everything one iteration can show. Lists hold (step name, data) in execution order."""

    iteration: int
    tm: list[tuple[str, TmData]] = field(default_factory=list)
    tm_correlation: list[tuple[str, TmCorrelationData]] = field(default_factory=list)
    series: list[tuple[str, SeriesData]] = field(default_factory=list)
    stability: list[tuple[str, StabilityData]] = field(default_factory=list)
    ising: list[tuple[str, IsingData]] = field(default_factory=list)
    lab_ising: list[tuple[str, LabIsingData]] = field(default_factory=list)
    registration: list[tuple[str, RegistrationData]] = field(default_factory=list)
    signal: SignalData | None = None


def _step_names(groups: Mapping[str, Step]) -> dict[str, str]:
    """Group key -> unique file-friendly name: the step id, "s4_2" if a step repeats."""
    names: dict[str, str] = {}
    seen: dict[str, int] = {}
    for key, step in groups.items():
        step_id = next((m.step_id for m in step.values() if m.step_id), None) or key.strip(":")
        seen[step_id] = seen.get(step_id, 0) + 1
        names[key] = step_id if seen[step_id] == 1 else f"{step_id}_{seen[step_id]}"
    return names


def iteration_data(record: IterationRecord, load: ArrayLoader) -> IterationData:
    """Extract the figure data of one iteration (empty if nothing was executed)."""
    if record.execution is None:
        return IterationData(iteration=record.iteration)
    groups = group_by_command(record.execution)
    names = _step_names(groups)
    actions = {s.step_id: s.action for s in record.plan.steps} if record.plan else {}
    data = IterationData(iteration=record.iteration)
    labels: dict[str, str] = {}
    for key, step in groups.items():
        name = names[key]
        step_id = next((m.step_id for m in step.values() if m.step_id), None)
        action = actions.get(step_id) if step_id else None
        labels[key] = f"{name} {action}" if action else name
        if "tm_coefficients" in step:
            data.tm.append((name, _tm_from_step(step, load)))
        elif "tm_estimate" in step and "tm_reference" in step:
            data.tm_correlation.append((name, _tm_correlation_from_step(step, load)))
        if "series_voltages" in step:
            series = _series_from_step(step, load)
            if series.has_tm:
                data.series.append((name, series))
        if "stability_times" in step:
            data.stability.append((name, _stability_from_step(step, load)))
        if "ising_replicas" in step:
            data.ising.append((name, _ising_from_step(step, load)))
            if "ising_weights" in step:  # run_lab_ising: the lab's mask zones
                data.lab_ising.append((name, _lab_ising_from_step(step, load)))
        if "frame" in step:  # a camera capture
            reg = _registration_from_step(step, load)
            if reg is not None:
                data.registration.append((name, reg))
    signal = _signal(groups, labels, record.specification.success_criteria, load)
    return dataclasses.replace(data, signal=signal)


# --- across iterations -----------------------------------------------------------------------


@dataclass(frozen=True)
class CriterionSeries:
    criterion: SuccessCriterion  # as stated in the last iteration that checked it
    observed: tuple[float | None, ...]  # per iteration; None: metric not produced
    passed: tuple[bool | None, ...]  # per iteration; None: not checked in that iteration


@dataclass(frozen=True)
class CriteriaData:
    iterations: tuple[int, ...]
    series: tuple[CriterionSeries, ...]

    @property
    def first_all_met(self) -> int | None:
        """First iteration where every criterion was checked and passed."""
        for i, it in enumerate(self.iterations):
            if self.series and all(s.passed[i] is True for s in self.series):
                return it
        return None


def criteria_data(state: ExperimentState) -> CriteriaData | None:
    """Success criteria over the iterations (None if no iteration produced metrics)."""
    records = [r for r in state.history if r.metrics is not None and r.metrics.criteria]
    if not records:
        return None
    order: dict[str, SuccessCriterion] = {}
    for r in records:
        assert r.metrics is not None
        for c in r.metrics.criteria:
            order[c.criterion.metric] = c.criterion
    series = []
    for metric, criterion in order.items():
        observed: list[float | None] = []
        passed: list[bool | None] = []
        for r in records:
            assert r.metrics is not None
            hit = next((c for c in r.metrics.criteria if c.criterion.metric == metric), None)
            observed.append(r.metrics.values.get(metric))
            passed.append(None if hit is None else hit.passed)
        series.append(CriterionSeries(criterion, tuple(observed), tuple(passed)))
    return CriteriaData(tuple(r.iteration for r in records), tuple(series))
