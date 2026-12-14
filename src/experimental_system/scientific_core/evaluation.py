"""ExecutionResult -> Metrics: deterministic numbers for the Analyst.

The backend returns raw measurements (scalars + data_refs to arrays). Here every derived
number is computed by scientific_core functions, and success criteria are evaluated in
code. An LLM never produces any of these values.
"""

import math
import operator
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
import numpy.typing as npt

from experimental_system.schemas.analysis import CriterionResult, Metrics, PointMetrics
from experimental_system.schemas.execution import ExecutionResult, Measurement
from experimental_system.schemas.task import SuccessCriterion
from experimental_system.scientific_core import cell_stability, ising, metrics, tm_protocol
from experimental_system.scientific_core.catalog import METRICS
from experimental_system.scientific_core.signal import signal_quality

ArrayLoader = Callable[[str], npt.NDArray[Any]]

_OPS: dict[str, Callable[[float, float], bool]] = {
    "<": operator.lt,
    "<=": operator.le,
    ">": operator.gt,
    ">=": operator.ge,
}


def evaluate_criteria(
    values: dict[str, float], criteria: Sequence[SuccessCriterion]
) -> list[CriterionResult]:
    """Check ``values[metric] <op> target``; a missing metric fails the criterion."""
    results = []
    for criterion in criteria:
        observed = values.get(criterion.metric)
        passed = observed is not None and _OPS[criterion.op](observed, criterion.target)
        results.append(CriterionResult(criterion=criterion, observed=observed, passed=passed))
    return results


def compute_metrics(
    execution: ExecutionResult, load: ArrayLoader, criteria: Sequence[SuccessCriterion]
) -> Metrics:
    values, points = _evaluate(execution, load)
    return Metrics(values=values, criteria=evaluate_criteria(values, criteria), points=points)


def compute_values(execution: ExecutionResult, load: ArrayLoader) -> dict[str, float]:
    """Flat metrics (the ones success criteria refer to)."""
    return _evaluate(execution, load)[0]


def compute_points(execution: ExecutionResult, load: ArrayLoader) -> list[PointMetrics]:
    """Per-point table of series procedures (voltage sweep, voltage history)."""
    return _evaluate(execution, load)[1]


def group_by_command(execution: ExecutionResult) -> OrderedDict[str, dict[str, Measurement]]:
    """One group per producing command (fallback: per step) - preserves execution order."""
    steps: OrderedDict[str, dict[str, Measurement]] = OrderedDict()
    for m in execution.measurements:
        key = f"c{m.command_index}" if m.command_index is not None else f"s:{m.step_id}"
        steps.setdefault(key, {})[m.name] = m
    return steps


def _evaluate(
    execution: ExecutionResult, load: ArrayLoader
) -> tuple[dict[str, float], list[PointMetrics]]:
    steps = group_by_command(execution)
    values: dict[str, float] = {}
    points: list[PointMetrics] = []
    frames = [m.value for m in execution.measurements if m.name == "n_frames"]
    if frames:
        values["n_measurements"] = float(sum(frames))
    saturation = [m.value for m in execution.measurements if m.name == "saturation_fraction"]
    if saturation:
        values["saturation_fraction"] = float(max(saturation))

    qualities = [
        signal_quality(load(array_ref(step, "noise_frames")), load(array_ref(step, "noise_modes")))
        for step in steps.values()
        if "noise_frames" in step and "noise_modes" in step
    ]
    if qualities:  # the worst procedure decides: one dim measurement spoils the iteration
        values["signal_level"] = min(q.signal_level for q in qualities)
        values["snr"] = min(q.snr for q in qualities)

    ising_runs = [s for s in steps.values() if "ising_replicas" in s]
    for step in steps.values():
        if "tm_estimate" in step:
            values.update(_calibration_values(step, load))
        if "tm_coefficients" in step:
            values.update(_lab_protocol_values(step, load))
        if "focus_intensity" in step:
            values.update(_focus_values(step))
        if "stability_frames" in step:
            values.update(_stability_values(step, load))
        if "series_voltages" in step:
            series = series_points(step, load)
            series_values = _series_values(step, series, load)
            flagged = series_values.pop("outside_validated_range")
            values.update(series_values)
            # any TM above the validated range taints the iteration
            values["outside_validated_range"] = max(
                values.get("outside_validated_range", 0.0), flagged
            )
            points += [PointMetrics(label=label, values=v) for label, v in series]
    if ising_runs:
        first = _ising_values(ising_runs[0], load)
        last = _ising_values(ising_runs[-1], load) if len(ising_runs) > 1 else first
        values.update(last)
        if len(ising_runs) > 1 and "replica_overlap" in first and "replica_overlap" in last:
            values["replica_overlap_change"] = last["replica_overlap"] - first["replica_overlap"]

    flags = [m.value for m in execution.measurements if m.name == "outside_validated_range"]
    if flags:  # single calibrations report the flag as a measurement
        values["outside_validated_range"] = max(
            [values.get("outside_validated_range", 0.0)] + flags
        )

    unknown = (set(values) | {k for p in points for k in p.values}) - set(METRICS)
    if unknown:  # programming error: catalog and evaluation out of sync
        raise RuntimeError(f"metrics missing from the catalog: {sorted(unknown)}")
    finite = {k: v for k, v in values.items() if math.isfinite(v)}
    return finite, points


def array_ref(step: dict[str, Measurement], name: str) -> str:
    ref = step[name].data_ref
    if ref is None:
        raise ValueError(f"measurement {name!r} has no data_ref")
    return ref


def _calibration_values(step: dict[str, Measurement], load: ArrayLoader) -> dict[str, float]:
    out = {"calibration_iterations": step["calibration_iterations"].value}
    if "calibration_converged_fraction" in step:  # GGS only: the lab fit has no stopping rule
        out["calibration_converged_fraction"] = step["calibration_converged_fraction"].value
    if "tm_reference" in step:
        estimate = load(array_ref(step, "tm_estimate"))
        truth = load(array_ref(step, "tm_reference"))
        out["tm_correlation"] = float(metrics.row_correlations(estimate, truth).mean())
    return out


def _lab_protocol_values(step: dict[str, Measurement], load: ArrayLoader) -> dict[str, float]:
    """Blind-set quality of the lab TM protocol (docs/lab/TM_PROTOCOL_NOTES.md)."""
    return _lab_values(
        np.asarray(load(array_ref(step, "tm_codes")), dtype=np.uint8),
        np.asarray(load(array_ref(step, "tm_observed")), dtype=np.float64),
        load(array_ref(step, "tm_coefficients")),
        split_slices(step),
    )


def split_slices(step: dict[str, Measurement]) -> dict[str, slice]:
    n_blind = int(step["tm_blind_masks"].value)
    return tm_protocol.SplitCounts(
        train=int(step["tm_train_masks"].value),
        validation=int(step["tm_validation_masks"].value),
        blind_full=n_blind,
        blind_half=n_blind,
    ).slices()


def _lab_values(
    codes: npt.NDArray[np.uint8],
    observed: npt.NDArray[np.float64],
    coefficients: npt.NDArray[Any],
    split: dict[str, slice],
) -> dict[str, float]:
    """Blind quality and locality of one lab TM.

    The lab judges the two blind sets apart (full codes, half codes): mean r / fraction
    are the minimum over both, and a gate is 1 only if it passes on both.
    """
    prediction = tm_protocol.predict(tm_protocol.field(codes), coefficients)
    train = observed[split["train"]]
    quality = [
        tm_protocol.blind_quality(observed[split[name]], prediction[split[name]], train)
        for name in ("blind_full", "blind_half")
    ]
    out = {
        "blind_r_mean": min(q.mean_r for q in quality),
        "blind_r90_fraction": min(q.fraction_r90 for q in quality),
        "correlation_gate": float(all(q.correlation_gate for q in quality)),
        "joint_gate": float(all(q.joint_gate for q in quality)),
    }
    n_controls, n_outputs = coefficients.shape[0] - 1, coefficients.shape[1]
    if n_controls == n_outputs:  # output m faces control m only when the grids coincide
        power = tm_protocol.coupling_power(coefficients)
        out["locality_d"] = float(tm_protocol.local_power(power).mean())
    return out


def _stability_dict(
    frames: npt.NDArray[Any],
    r_settled: float,
    times: npt.NDArray[Any] | None = None,
    settle_window: float | None = None,
) -> dict[str, float]:
    st = cell_stability.stability(frames, r_settled, times, settle_window)
    out = {
        "stability_r": st.stability_r,
        "stability_r_previous": st.stability_r_previous,
        "settled": float(st.settled),
        "brightness_change": st.brightness_change,
    }
    if settle_window is not None:
        out["stability_r_tail"] = st.stability_r_tail
    return out


def _stability_values(step: dict[str, Measurement], load: ArrayLoader) -> dict[str, float]:
    """qualify_cell: one fixed-mask record."""
    return _stability_dict(load(array_ref(step, "stability_frames")), step["r_settled"].value)


def series_points(
    step: dict[str, Measurement], load: ArrayLoader
) -> list[tuple[str, dict[str, float]]]:
    """(label, values) per point of tm_voltage_sweep / voltage_history."""
    voltages = load(array_ref(step, "series_voltages"))
    approach = load(array_ref(step, "series_approach"))
    outside = load(array_ref(step, "series_outside"))
    history = load(array_ref(step, "history_frames")) if "history_frames" in step else None
    tm = None
    if "series_tm_coefficients" in step:
        tm = (
            load(array_ref(step, "series_tm_codes")),
            load(array_ref(step, "series_tm_observed")),
            load(array_ref(step, "series_tm_coefficients")),
            split_slices(step),
        )
    points = []
    for i, (v, a, o) in enumerate(zip(voltages, approach, outside, strict=True)):
        values = {
            "voltage": float(v),
            "approach": float(a),
            "outside_validated_range": float(o),
        }
        if history is not None:
            values.update(
                _stability_dict(
                    history[i],
                    step["r_settled"].value,
                    load(array_ref(step, "stability_times")),
                    step["settle_window"].value,
                )
            )
            label = f"from {'below' if a > 0 else 'above'} {float(v):g} Vpp"
        else:
            label = f"{'up' if a > 0 else 'down'} {float(v):g} Vpp"
        if tm is not None:
            codes, observed, coefficients, split = tm
            values.update(
                _lab_values(
                    np.asarray(codes[i], dtype=np.uint8),
                    np.asarray(observed[i], dtype=np.float64),
                    coefficients[i],
                    split,
                )
            )
        points.append((label, values))
    return points


def is_trusted_point(values: Mapping[str, float]) -> bool:
    """A series point whose TM can be believed: correlation gate passed and the voltage
    inside the validated range. Only there locality_d means something."""
    return values.get("correlation_gate") == 1.0 and values.get("outside_validated_range") == 0.0


def _series_values(
    step: dict[str, Measurement],
    points: list[tuple[str, dict[str, float]]],
    load: ArrayLoader,
) -> dict[str, float]:
    """Series summary over the points; locality only from trusted points."""
    values = [v for _, v in points]
    out = {"outside_validated_range": max(v["outside_validated_range"] for v in values)}
    if any("blind_r_mean" in v for v in values):
        trusted = [is_trusted_point(v) for v in values]
        out["series_points"] = float(len(values))
        out["series_trusted_points"] = float(sum(trusted))
        out["series_correlation_passed"] = float(sum(v["correlation_gate"] for v in values))
        out["series_joint_passed"] = float(sum(v["joint_gate"] for v in values))
        with_d = [(v, t) for v, t in zip(values, trusted, strict=True) if "locality_d" in v]
        trusted_d = [v["locality_d"] for v, t in with_d if t]
        if len(trusted_d) >= 2:
            out["series_locality_d_span"] = max(trusted_d) - min(trusted_d)
        gap = cell_stability.hysteresis_gap(
            [v["voltage"] for v, _ in with_d],
            [int(v["approach"]) for v, _ in with_d],
            [v["locality_d"] for v, _ in with_d],
            [t for _, t in with_d],
        )
        if gap is not None:
            out["hysteresis_gap"] = gap
    if "history_frames" in step:
        history = load(array_ref(step, "history_frames"))
        out["history_r_start"], out["history_r_end"] = cell_stability.history_correlation(
            history[0], history[1]
        )
        for name in ("stability_r", "stability_r_previous", "stability_r_tail", "settled"):
            out[name] = min(v[name] for v in values)  # the worse approach decides
        out["brightness_change"] = max((v["brightness_change"] for v in values), key=abs)
    return out


def _focus_values(step: dict[str, Measurement]) -> dict[str, float]:
    eta = metrics.enhancement(step["focus_intensity"].value, step["reference_intensity"].value)
    theory = metrics.theoretical_enhancement_phase_only(
        int(step["n_pixels"].value), int(step["n_foci"].value)
    )
    return {"enhancement": eta, "enhancement_theory": theory, "enhancement_ratio": eta / theory}


def _ising_values(step: dict[str, Measurement], load: ArrayLoader) -> dict[str, float]:
    replicas = load(array_ref(step, "ising_replicas")).astype(np.int8)
    trajectories = load(array_ref(step, "ising_trajectories"))
    targets = [int(t) for t in load(array_ref(step, "ising_targets"))]
    weights = (
        [float(w) for w in load(array_ref(step, "ising_weights"))]
        if "ising_weights" in step
        else None
    )
    tm = load(array_ref(step, "tm_reference"))
    coupling = ising.coupling_matrix(tm, targets, weights)
    energies = ising.energy(coupling, replicas)
    best = int(np.argmin(energies))
    out = {
        "energy": float(energies[best]),
        "magnetization": ising.magnetization(replicas[best]),
        "plateau_fraction": float(np.mean([metrics.has_plateau(-traj) for traj in trajectories])),
    }
    if "best_target_signal" in step:
        out["target_signal"] = step["best_target_signal"].value
    if replicas.shape[1] <= ising.MAX_EXACT_SPINS:
        e_min, ground = ising.exact_ground_state(coupling)
        out["energy_min_exact"] = e_min
        out["energy_gap"] = ising.relative_energy_gap(out["energy"], e_min)
        out["ground_state_overlap"] = abs(ising.overlap(replicas[best], ground))
        out["level_gap"] = ising.level_gap(coupling)
        if "ising_improvements" in step:
            out.update(
                _replicas_at_minimum(replicas, ground, load(array_ref(step, "ising_improvements")))
            )
        if "ising_tm_estimate" in step and "ising_tm_calibration" in step:
            out.update(_fit_and_drift(step, load, targets, weights, coupling))
            estimate = load(array_ref(step, "ising_tm_estimate"))
            out["level_gap_estimate"] = ising.level_gap(
                ising.coupling_matrix(estimate, targets, weights)
            )
    if replicas.shape[0] >= 2:
        roi = ising.region_of_interest(tm, targets)
        out["replica_overlap"] = float(ising.replica_overlaps(replicas, roi).mean())
    return out


def _replicas_at_minimum(
    replicas: npt.NDArray[np.int8], ground: npt.NDArray[np.int8], improvements: npt.NDArray[Any]
) -> dict[str, float]:
    """A replica found the minimum if its final spins are the exact ground state up to
    +-sigma (not by an energy threshold). Steps = the first evaluation at which its
    best-so-far was that state (improvements rows: [replica, evaluation, spins...])."""
    found = [ising.same_up_to_flip(r, ground) for r in replicas]
    out = {"replicas_at_minimum_fraction": float(np.mean(found))}
    steps = []
    for index, hit in enumerate(found):
        if not hit:
            continue
        rows = improvements[improvements[:, 0] == index]
        first = next(
            int(row[1]) for row in rows if ising.same_up_to_flip(row[2:].astype(np.int8), ground)
        )
        steps.append(first)
    if steps:
        out["steps_to_minimum"] = float(np.median(steps))
    return out


def _fit_and_drift(
    step: dict[str, Measurement],
    load: ArrayLoader,
    targets: list[int],
    weights: list[float] | None,
    coupling_opt: npt.NDArray[np.float64],
) -> dict[str, float]:
    """Fit error: exact minimum of T^ vs that of T at calibration. Cell drift: T at
    calibration vs T at optimisation. Same windows and weights as the optimisation."""
    j_estimate = ising.coupling_matrix(load(array_ref(step, "ising_tm_estimate")), targets, weights)
    j_cal = ising.coupling_matrix(load(array_ref(step, "ising_tm_calibration")), targets, weights)
    out: dict[str, float] = {}
    for name, model, reference in (
        ("fit", j_estimate, j_cal),
        ("drift", j_cal, coupling_opt),
    ):
        result = ising.compare_ground_states(model, reference)
        out[f"{name}_ground_same"] = float(result.same)
        out[f"{name}_ground_overlap"] = result.overlap
        out[f"{name}_ground_gap"] = result.gap
    return out
